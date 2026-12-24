/*
 *  Copyright (C) 2013-2018 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

// http://developer.android.com/reference/android/media/MediaCodec.html
//
// Android MediaCodec class can be used to access low-level media codec,
// i.e. encoder/decoder components. (android.media.MediaCodec). Requires SDK21+
//

#include "DVDVideoCodecAndroidMediaCodec.h"
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
#include "cores/VideoSettings.h"
#include "cores/VideoPlayer/VideoRenderers/HwDecRender/MediaCodecVulkanVideoBuffer.h"
#include "MediaCodecImageReader.h"
#include "settings/lib/SettingsManager.h"
#include "windowing/GraphicContext.h"
#include "windowing/WinSystem.h"
#endif

#include "DVDCodecs/DVDFactoryCodec.h"
#include "ServiceBroker.h"
#include "cores/VideoPlayer/Buffers/VideoBuffer.h"
#include "cores/VideoPlayer/Interface/DemuxCrypto.h"
#include "cores/VideoPlayer/Interface/TimingConstants.h"
#include "cores/VideoPlayer/VideoRenderers/RenderFlags.h"
#include "cores/VideoPlayer/VideoRenderers/RenderManager.h"
#include "media/decoderfilter/DecoderFilterManager.h"
#include "messaging/ApplicationMessenger.h"
#include "settings/AdvancedSettings.h"
#include "settings/SettingUtils.h"
#include "settings/Settings.h"
#include "settings/SettingsComponent.h"
#include "settings/lib/Setting.h"
#include "utils/BitstreamConverter.h"
#include "utils/CPUInfo.h"
#include "utils/StringUtils.h"
#include "utils/TimeUtils.h"
#include "utils/log.h"
#include "windowing/android/AndroidUtils.h"

#include "platform/android/activity/JNIXBMCSurfaceTextureOnFrameAvailableListener.h"
#include "platform/android/activity/XBMCApp.h"

#include <array>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
#include <sys/system_properties.h>
#endif
#include <androidjni/ByteBuffer.h>
#include <androidjni/MediaCodec.h>
#include <androidjni/MediaCodecBufferInfo.h>
#include <androidjni/MediaCodecCryptoInfo.h>
#include <androidjni/MediaCodecInfo.h>
#include <androidjni/MediaCodecList.h>
#include <androidjni/MediaCrypto.h>
#include <androidjni/Surface.h>
#include <androidjni/SurfaceTexture.h>
#include <androidjni/UUID.h>

extern "C"
{
#include <libavutil/intreadwrite.h>
}

using namespace KODI::MESSAGING;

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
namespace
{
constexpr int OUTPUT_SLOT_UNAVAILABLE = -3;
constexpr int OUTPUT_IMAGE_PENDING = -4;

std::string ReadVideoPathRequest()
{
  struct PropertyValue
  {
    std::string value;
  } result;
  const prop_info* property = __system_property_find("debug.koditegra.video_path");
  if (property)
  {
    __system_property_read_callback(
        property,
        [](void* cookie, const char*, const char* value, uint32_t) {
          static_cast<PropertyValue*>(cookie)->value = value;
        },
        &result);
  }
  return result.value;
}

void LogVulkanWallSamples(const char* name, std::vector<uint64_t> samples)
{
  if (samples.empty())
    return;
  std::sort(samples.begin(), samples.end());
  const auto percentileMs = [&samples](double percentile) {
    const size_t index = std::min(samples.size() - 1,
                                   static_cast<size_t>(std::ceil(percentile * samples.size())) - 1);
    return static_cast<double>(samples[index]) / 1.0e6;
  };
  CLog::Log(LOGINFO,
            "MediaCodec Vulkan {} wall ms: n={} p50={:.3f} p95={:.3f} p99={:.3f} "
            "(after 120-frame warmup; CPU wall; not GPU execution time)",
            name, samples.size(), percentileMs(0.50), percentileMs(0.95), percentileMs(0.99));
}
} // namespace
#endif

enum MEDIACODEC_STATES
{
  MEDIACODEC_STATE_UNINITIALIZED,
  MEDIACODEC_STATE_CONFIGURED,
  MEDIACODEC_STATE_FLUSHED,
  MEDIACODEC_STATE_RUNNING,
  MEDIACODEC_STATE_WAIT_ENDOFSTREAM,
  MEDIACODEC_STATE_ENDOFSTREAM,
  MEDIACODEC_STATE_ERROR,
  MEDIACODEC_STATE_STOPPED
};

/*****************************************************************************/
/*****************************************************************************/
class CDVDMediaCodecOnFrameAvailable : public CEvent,
                                       public jni::CJNIXBMCSurfaceTextureOnFrameAvailableListener
{
public:
  CDVDMediaCodecOnFrameAvailable(std::shared_ptr<CJNISurfaceTexture> &surfaceTexture)
    : CJNIXBMCSurfaceTextureOnFrameAvailableListener()
    , m_surfaceTexture(surfaceTexture)
  {
    m_surfaceTexture->setOnFrameAvailableListener(*this);
  }

  ~CDVDMediaCodecOnFrameAvailable() override
  {
    // unhook the callback
    CJNIXBMCSurfaceTextureOnFrameAvailableListener nullListener(jni::jhobject(NULL));
    m_surfaceTexture->setOnFrameAvailableListener(nullListener);
  }

protected:
  void onFrameAvailable(CJNISurfaceTexture) override { Set(); }

private:
  std::shared_ptr<CJNISurfaceTexture> m_surfaceTexture;
};

/*****************************************************************************/
/*****************************************************************************/
void CMediaCodecVideoBuffer::Set(int bufferId,
                                 int textureId,
                                 std::shared_ptr<CJNISurfaceTexture> surfacetexture,
                                 std::shared_ptr<CDVDMediaCodecOnFrameAvailable> frameready,
                                 std::shared_ptr<jni::CJNIXBMCVideoView> videoview)
{
  m_bufferId = bufferId;
  m_textureId = textureId;
  m_surfacetexture = std::move(surfacetexture);
  m_frameready = std::move(frameready);
  m_videoview = std::move(videoview);
}

bool CMediaCodecVideoBuffer::WaitForFrame(int millis)
{
  return m_frameready->Wait(std::chrono::milliseconds(millis));
}

void CMediaCodecVideoBuffer::ReleaseOutputBuffer(bool render, int64_t displayTime, CMediaCodecVideoBufferPool* pool)
{
  auto* bufferPool{static_cast<CMediaCodecVideoBufferPool*>(pool ? pool : m_pool.get())};
  std::unique_lock lock(bufferPool->GetCriticalSection());

  std::shared_ptr<CJNIMediaCodec> codec(bufferPool->GetMediaCodec());

  if (m_bufferId < 0 || !codec)
    return;

  // release OutputBuffer and render if indicated
  // then wait for rendered frame to become available.

  if (render)
    if (m_frameready)
      m_frameready->Reset();

  if (CServiceBroker::GetLogging().CanLogComponent(LOGVIDEO))
  {
    int64_t diff = displayTime ? displayTime - CurrentHostCounter() : 0;
    CLog::Log(
        LOGDEBUG,
        "CMediaCodecVideoBuffer::ReleaseOutputBuffer index({}), render({}), time:{}, offset:{}",
        m_bufferId, render, displayTime, diff);
  }

  if (!render || displayTime == 0)
    codec->releaseOutputBuffer(m_bufferId, render);
  else
    codec->releaseOutputBufferAtTime(m_bufferId, displayTime);
  m_bufferId = -1; //mark released

  if (xbmc_jnienv()->ExceptionCheck())
  {
    CLog::Log(LOGERROR, "CMediaCodecVideoBuffer::ReleaseOutputBuffer error in render({})", render);
    xbmc_jnienv()->ExceptionDescribe();
    xbmc_jnienv()->ExceptionClear();
  }
}

int CMediaCodecVideoBuffer::GetBufferId() const
{
  // since m_texture never changes,
  // we do not need a m_section lock here.
  return m_bufferId;
}

int CMediaCodecVideoBuffer::GetTextureId() const
{
  // since m_texture never changes,
  // we do not need a m_section lock here.
  return m_textureId;
}

void CMediaCodecVideoBuffer::GetTransformMatrix(float *textureMatrix)
{
  m_surfacetexture->getTransformMatrix(textureMatrix);
}

void CMediaCodecVideoBuffer::UpdateTexImage()
{
  // updateTexImage will check and spew any prior gl errors,
  // clear them before we call updateTexImage.
  glGetError();

  // this is key, after calling releaseOutputBuffer, we must
  // wait a little for MediaCodec to render to the surface.
  // Then we can updateTexImage without delay. If we do not
  // wait, then video playback gets jerky. To optimize this,
  // we hook the SurfaceTexture OnFrameAvailable callback
  // using CJNISurfaceTextureOnFrameAvailableListener and wait
  // on a CEvent to fire. 50ms seems to be a good max fallback.
  WaitForFrame(50);

  m_surfacetexture->updateTexImage();
  if (xbmc_jnienv()->ExceptionCheck())
  {
    CLog::Log(LOGERROR, "CMediaCodecVideoBuffer::UpdateTexImage updateTexImage:ExceptionCheck");
    xbmc_jnienv()->ExceptionDescribe();
    xbmc_jnienv()->ExceptionClear();
  }
}

void CMediaCodecVideoBuffer::RenderUpdate(const CRect &DestRect, int64_t displayTime)
{
  CRect surfRect = m_videoview->getSurfaceRect();
  if (DestRect != surfRect)
  {
    CRect adjRect = CXBMCApp::Get().MapRenderToDroid(DestRect);
    if (adjRect != surfRect)
    {
      m_videoview->setSurfaceRect(adjRect);
      CLog::Log(LOGDEBUG, LOGVIDEO,
                "CMediaCodecVideoBuffer::RenderUpdate: Dest - {:f}+{:f}-{:f}x{:f}", DestRect.x1,
                DestRect.y1, DestRect.Width(), DestRect.Height());
      CLog::Log(LOGDEBUG, LOGVIDEO,
                "CMediaCodecVideoBuffer::RenderUpdate: Adj  - {:f}+{:f}-{:f}x{:f}", adjRect.x1,
                adjRect.y1, adjRect.Width(), adjRect.Height());

      // setVideoViewSurfaceRect is async, so skip rendering this frame
      ReleaseOutputBuffer(false, 0);
    }
    else
      ReleaseOutputBuffer(true, displayTime);
  }
  else
    ReleaseOutputBuffer(true, displayTime);
}

/*****************************************************************************/
/*****************************************************************************/
CMediaCodecVideoBufferPool::~CMediaCodecVideoBufferPool()
{
  CLog::Log(LOGDEBUG,
            "CMediaCodecVideoBufferPool::~CMediaCodecVideoBufferPool Releasing {} buffers",
            static_cast<unsigned int>(m_videoBuffers.size()));
  for (auto buffer : m_videoBuffers)
    delete buffer;
}

CVideoBuffer* CMediaCodecVideoBufferPool::Get()
{
  std::unique_lock lock(m_criticalSection);

  if (m_freeBuffers.empty())
  {
    m_freeBuffers.push_back(m_videoBuffers.size());
    m_videoBuffers.push_back(new CMediaCodecVideoBuffer(static_cast<int>(m_videoBuffers.size())));
  }
  int bufferIdx(m_freeBuffers.back());
  m_freeBuffers.pop_back();

  m_videoBuffers[bufferIdx]->Acquire(shared_from_this());

  return m_videoBuffers[bufferIdx];
}

void CMediaCodecVideoBufferPool::Return(int id)
{
  std::unique_lock lock(m_criticalSection);
  m_videoBuffers[id]->ReleaseOutputBuffer(false, 0, this);
  m_freeBuffers.push_back(id);
}

std::shared_ptr<CJNIMediaCodec> CMediaCodecVideoBufferPool::GetMediaCodec()
{
  std::unique_lock lock(m_criticalSection);
  return m_codec;
}

void CMediaCodecVideoBufferPool::ResetMediaCodec()
{
  ReleaseMediaCodecBuffers();

  std::unique_lock lock(m_criticalSection);
  m_codec = nullptr;
}

void CMediaCodecVideoBufferPool::ReleaseMediaCodecBuffers()
{
  std::unique_lock lock(m_criticalSection);
  for (auto buffer : m_videoBuffers)
    buffer->ReleaseOutputBuffer(false, 0, this);
}

void CMediaCodecVideoBufferPool::InvalidateMediaCodecBuffers()
{
  std::unique_lock lock(m_criticalSection);
  for (auto buffer : m_videoBuffers)
    buffer->InvalidateOutputBuffer();
}

/*****************************************************************************/
/*****************************************************************************/
CDVDVideoCodecAndroidMediaCodec::CDVDVideoCodecAndroidMediaCodec(CProcessInfo& processInfo,
                                                                 bool surface_render)
  : CDVDVideoCodec(processInfo),
    m_formatname("mediacodec"),
    m_jnivideoview(nullptr),
    m_bitstream(nullptr),
    m_render_surface(surface_render)
{
  m_videobuffer.Reset();
}

CDVDVideoCodecAndroidMediaCodec::~CDVDVideoCodecAndroidMediaCodec()
{
  Dispose();

  if (m_crypto)
  {
    delete m_crypto;
    m_crypto = nullptr;
  }
  if (m_mpeg2_sequence)
  {
    delete (m_mpeg2_sequence);
    m_mpeg2_sequence = nullptr;
  }
}

std::unique_ptr<CDVDVideoCodec> CDVDVideoCodecAndroidMediaCodec::Create(CProcessInfo& processInfo)
{
  return std::make_unique<CDVDVideoCodecAndroidMediaCodec>(processInfo);
}

bool CDVDVideoCodecAndroidMediaCodec::Register()
{
  CDVDFactoryCodec::RegisterHWVideoCodec("mediacodec_dec", &CDVDVideoCodecAndroidMediaCodec::Create);
  return true;
}

std::atomic<bool> CDVDVideoCodecAndroidMediaCodec::m_InstanceGuard(false);

bool CDVDVideoCodecAndroidMediaCodec::Open(CDVDStreamInfo &hints, CDVDCodecOptions &options)
{
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  m_useVulkanVideoPath = false;
  m_advancedUpscalerRequested = false;
  m_vulkanPresetDirty.store(false, std::memory_order_relaxed);
  m_vulkanOutputFormatState = VulkanOutputFormatState::Unknown;
  m_videoPathRequest = ReadVideoPathRequest();
  m_videoPathReason.clear();
  if (!m_videoPathRequest.empty() && m_videoPathRequest != "surfacetexture" &&
      m_videoPathRequest != "vulkan")
  {
    m_videoPathReason = "unknown request ignored";
    CLog::Log(LOGWARNING, "Ignoring unknown debug.koditegra.video_path value: {}",
              m_videoPathRequest);
  }
  m_releasedPreviousVideoBuffer = false;
  m_vulkanImageAcquireWallNs.clear();
  m_vulkanProcessSubmitWaitWallNs.clear();
  m_vulkanTimingFrames = 0;
  m_vulkanSlotWaitStart = {};
  m_loggedVulkanSlotWait = false;
  m_vulkanVideoBufferPool.reset();
#endif
  std::vector<CJNIMediaCodecInfo> codecInfos;
  int profile(0);
  CJNIUUID uuid(0, 0);

  // allow only 1 instance here
  if (m_InstanceGuard.exchange(true))
  {
    CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Open - InstanceGuard locked");
    return false;
  }
  m_opened = false;
  m_needSecureDecoder = false;

  // mediacodec crashes with null size. Trap this...
  if (!hints.width || !hints.height)
  {
    CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Open - {}", "null size, cannot handle");
    goto FAIL;
  }
  else if (!CServiceBroker::GetSettingsComponent()->GetSettings()->GetBool(
               CSettings::SETTING_VIDEOPLAYER_USEMEDIACODEC) &&
           !CServiceBroker::GetSettingsComponent()->GetSettings()->GetBool(
               CSettings::SETTING_VIDEOPLAYER_USEMEDIACODECSURFACE))
    goto FAIL;

  CLog::Log(
      LOGDEBUG,
      "CDVDVideoCodecAndroidMediaCodec::Open hints: Width {} x Height {}, Fpsrate {} / Fpsscale "
      "{}, CodecID {}, Level {}, Profile {}, PTS_invalid {}, Tag {}, Extradata-Size: {}",
      hints.width, hints.height, hints.fpsrate, hints.fpsscale, hints.codec, hints.level,
      hints.profile, hints.ptsinvalid, hints.codec_tag, hints.extradata.GetSize());

  m_render_surface = CServiceBroker::GetSettingsComponent()->GetSettings()->GetBool(CSettings::SETTING_VIDEOPLAYER_USEMEDIACODECSURFACE);
  m_state = MEDIACODEC_STATE_UNINITIALIZED;
  m_codecControlFlags = 0;
  m_hints = hints;
  m_indexInputBuffer = -1;
  m_dtsShift = DVD_NOPTS_VALUE;
  m_useDTSforPTS = false;

  switch(m_hints.codec)
  {
    case AV_CODEC_ID_MPEG2VIDEO:
      m_mime = "video/mpeg2";
      m_mpeg2_sequence = new mpeg2_sequence;
      m_mpeg2_sequence->width  = m_hints.width;
      m_mpeg2_sequence->height = m_hints.height;
      m_mpeg2_sequence->ratio  = m_hints.aspect;
      m_mpeg2_sequence->fps_scale = m_hints.fpsscale;
      m_mpeg2_sequence->fps_rate = m_hints.fpsrate;
      m_useDTSforPTS = true;
      m_formatname = "amc-mpeg2";
      break;
    case AV_CODEC_ID_MPEG4:
      m_mime = "video/mp4v-es";
      m_formatname = "amc-mpeg4";
      m_useDTSforPTS = true;
      break;
    case AV_CODEC_ID_H263:
      m_mime = "video/3gpp";
      m_formatname = "amc-h263";
      break;
    case AV_CODEC_ID_VP6:
    case AV_CODEC_ID_VP6F:
      m_mime = "video/x-vnd.on2.vp6";
      m_formatname = "amc-vp6";
      break;
    case AV_CODEC_ID_VP8:
      m_mime = "video/x-vnd.on2.vp8";
      m_formatname = "amc-vp8";
      break;
    case AV_CODEC_ID_VP9:
      switch (m_hints.profile)
      {
        case AV_PROFILE_VP9_0:
          profile = CJNIMediaCodecInfoCodecProfileLevel::VP9Profile0;
          break;
        case AV_PROFILE_VP9_1:
          profile = CJNIMediaCodecInfoCodecProfileLevel::VP9Profile1;
          break;
        case AV_PROFILE_VP9_2:
          profile = CJNIMediaCodecInfoCodecProfileLevel::VP9Profile2;
          break;
        case AV_PROFILE_VP9_3:
          profile = CJNIMediaCodecInfoCodecProfileLevel::VP9Profile3;
          break;
        default:;
      }
      m_mime = "video/x-vnd.on2.vp9";
      m_formatname = "amc-vp9";
      m_hints.extradata = {};
      break;
    case AV_CODEC_ID_AVS:
    case AV_CODEC_ID_CAVS:
    case AV_CODEC_ID_H264:
      switch (m_hints.profile)
      {
        case AV_PROFILE_H264_BASELINE:
          profile = CJNIMediaCodecInfoCodecProfileLevel::AVCProfileBaseline;
          break;
        case AV_PROFILE_H264_MAIN:
          profile = CJNIMediaCodecInfoCodecProfileLevel::AVCProfileMain;
          break;
        case AV_PROFILE_H264_EXTENDED:
          profile = CJNIMediaCodecInfoCodecProfileLevel::AVCProfileExtended;
          break;
        case AV_PROFILE_H264_HIGH:
          profile = CJNIMediaCodecInfoCodecProfileLevel::AVCProfileHigh;
          break;
        case AV_PROFILE_H264_HIGH_10:
          profile = CJNIMediaCodecInfoCodecProfileLevel::AVCProfileHigh10;
          break;
        case AV_PROFILE_H264_HIGH_422:
          profile = CJNIMediaCodecInfoCodecProfileLevel::AVCProfileHigh422;
          break;
        case AV_PROFILE_H264_HIGH_444:
          profile = CJNIMediaCodecInfoCodecProfileLevel::AVCProfileHigh444;
          break;
        // All currently not supported formats
        case AV_PROFILE_H264_HIGH_10_INTRA:
        case AV_PROFILE_H264_HIGH_422_INTRA:
        case AV_PROFILE_H264_HIGH_444_PREDICTIVE:
        case AV_PROFILE_H264_HIGH_444_INTRA:
        case AV_PROFILE_H264_CAVLC_444:
          goto FAIL;
        default:
          break;
      }
      m_mime = "video/avc";
      m_formatname = "amc-h264";
      // check for h264-avcC and convert to h264-annex-b
      if (m_hints.extradata && !m_hints.cryptoSession)
      {
        m_bitstream = std::make_unique<CBitstreamConverter>();
        if (!m_bitstream->Open(m_hints.codec, m_hints.extradata.GetData(),
                               m_hints.extradata.GetSize(), true))
        {
          m_bitstream.reset();
        }
      }
      break;
    case AV_CODEC_ID_HEVC:
    {
      switch (m_hints.profile)
      {
        case AV_PROFILE_HEVC_MAIN:
          profile = CJNIMediaCodecInfoCodecProfileLevel::HEVCProfileMain;
          break;
        case AV_PROFILE_HEVC_MAIN_10:
          profile = CJNIMediaCodecInfoCodecProfileLevel::HEVCProfileMain10;
          break;
        case AV_PROFILE_HEVC_MAIN_STILL_PICTURE:
          profile = CJNIMediaCodecInfoCodecProfileLevel::HEVCProfileMainStill;
          break;
        case AV_PROFILE_HEVC_REXT:
          // No known h/w decoder supporting Hi10P
          goto FAIL;
        default:
          break;
      }

      m_mime = "video/hevc";
      m_formatname = "amc-hevc";

      const auto settings = CServiceBroker::GetSettingsComponent()->GetSettings();
      bool convertDovi{false};
      bool removeDovi{false};
      bool removeHdr10Plus{false};
      bool doviZeroLevel5{false};

      if (settings)
      {
        convertDovi = settings->GetBool(CSettings::SETTING_VIDEOPLAYER_CONVERTDOVI);
        doviZeroLevel5 = settings->GetBool(CSettings::SETTING_VIDEOPLAYER_DOVIZEROLEVEL5);

        const std::shared_ptr<CSettingList> allowedHdrFormatsSetting(
            std::dynamic_pointer_cast<CSettingList>(
                settings->GetSetting(CSettings::SETTING_VIDEOPLAYER_ALLOWEDHDRFORMATS)));
        removeDovi = !CSettingUtils::FindIntInList(
            allowedHdrFormatsSetting, CSettings::VIDEOPLAYER_ALLOWED_HDR_TYPE_DOLBY_VISION);
        removeHdr10Plus = !CSettingUtils::FindIntInList(
            allowedHdrFormatsSetting, CSettings::VIDEOPLAYER_ALLOWED_HDR_TYPE_HDR10PLUS);
      }

      bool isDvhe = (m_hints.codec_tag == MKTAG('d', 'v', 'h', 'e'));
      bool isDvh1 = (m_hints.codec_tag == MKTAG('d', 'v', 'h', '1'));

      // some files don't have dvhe or dvh1 tag set up but have Dolby Vision side data
      if (!isDvhe && !isDvh1 && m_hints.hdrType == StreamHdrType::HDR_TYPE_DOLBYVISION)
      {
        // page 10, table 2 from https://professional.dolby.com/siteassets/content-creation/dolby-vision-for-content-creators/dolby-vision-streams-within-the-http-live-streaming-format-v2.0-13-november-2018.pdf
        if (m_hints.codec_tag == MKTAG('h', 'v', 'c', '1'))
          isDvh1 = true;
        else
          isDvhe = true;
      }

      if (!removeDovi && (isDvhe || isDvh1))
      {
        bool displaySupportsDovi{false};
        bool mediaCodecSupportsDovi{false};
        std::tie(displaySupportsDovi, mediaCodecSupportsDovi) =
            CAndroidUtils::GetDolbyVisionCapabilities();

        // For Dolby Vision profiles that don't have HDR10 fallback, always use
        // the dvhe decoder even if the display not supports Dolby Vision.
        // For profiles that has HDR10 fallback (7, 8) is better use HEVC decoder to
        // ensure HDR10 output if display is not DV capable.
        const bool notHasHDR10fallback =
            (m_hints.dovi.dv_profile == 4 || m_hints.dovi.dv_profile == 5);

        if (mediaCodecSupportsDovi && (displaySupportsDovi || notHasHDR10fallback))
        {
          m_mime = "video/dolby-vision";
          m_formatname = isDvhe ? "amc-dvhe" : "amc-dvh1";
          profile = 0; // not an HEVC profile

          switch (m_hints.dovi.dv_profile)
          {
            case 0:
            case 1:
            case 2:
            case 3:
            case 6:
              // obsolete profiles that are not supported in current applications.
              // 0 is ignored in case the AVDOVIDecoderConfigurationRecord hint is unset.
              break;
            case 4:
              profile = CJNIMediaCodecInfoCodecProfileLevel::DolbyVisionProfileDvheDtr;
              break;
            case 5:
              profile = CJNIMediaCodecInfoCodecProfileLevel::DolbyVisionProfileDvheStn;
              break;
            case 7:
              // set profile 8 when converting
              if (convertDovi && CJNIBase::GetSDKVersion() >= 27)
                profile = CJNIMediaCodecInfoCodecProfileLevel::DolbyVisionProfileDvheSt;

              // Profile 7 is not commonly supported. Not setting the profile here
              // allows to pick the first available Dolby Vision codec.
              // profile = CJNIMediaCodecInfoCodecProfileLevel::DolbyVisionProfileDvheDtb;
              break;
            case 8:
              if (CJNIBase::GetSDKVersion() >= 27)
                profile = CJNIMediaCodecInfoCodecProfileLevel::DolbyVisionProfileDvheSt;
              break;
            case 9:
              if (CJNIBase::GetSDKVersion() >= 27)
                profile = CJNIMediaCodecInfoCodecProfileLevel::DolbyVisionProfileDvavSe;
              break;
            default:
              break;
          }
        }
      }

      // check for hevc-hvcC and convert to h265-annex-b
      if (m_hints.extradata && !m_hints.cryptoSession)
      {
        m_bitstream = std::make_unique<CBitstreamConverter>();
        if (!m_bitstream->Open(m_hints.codec, m_hints.extradata.GetData(),
                               m_hints.extradata.GetSize(), true))
        {
          m_bitstream.reset();
        }

        if (m_bitstream)
        {
          m_bitstream->SetRemoveDovi(removeDovi);
          m_bitstream->SetRemoveHdr10Plus(removeHdr10Plus);
          m_bitstream->SetDoviZeroLevel5(doviZeroLevel5);

          // Only set for profile 7, container hint allows to skip parsing unnecessarily
          if (m_hints.dovi.dv_profile == 7)
          {
            CLog::Log(LOGDEBUG,
                      "CDVDVideoCodecAndroidMediaCodec::Open Dolby Vision compatibility mode "
                      "enabled: {}",
                      convertDovi);

            m_bitstream->SetConvertDovi(convertDovi);
          }
        }
      }

      break;
    }
    case AV_CODEC_ID_WMV3:
      if (m_hints.extradata.GetSize() == 4 || m_hints.extradata.GetSize() == 5)
      {
        // Convert to SMPTE 421M-2006 Annex-L
        static uint8_t annexL_hdr1[] = {0x8e, 0x01, 0x00, 0xc5, 0x04, 0x00, 0x00, 0x00};
        static uint8_t annexL_hdr2[] = {0x0c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
        m_hints.extradata = FFmpegExtraData(36);

        unsigned int offset = 0;
        char buf[4];
        memcpy(m_hints.extradata.GetData(), annexL_hdr1, sizeof(annexL_hdr1));
        offset += sizeof(annexL_hdr1);
        memcpy(m_hints.extradata.GetData() + offset, hints.extradata.GetData(), 4);
        offset += 4;
        AV_WL32(buf, hints.height);
        memcpy(m_hints.extradata.GetData() + offset, buf, 4);
        offset += 4;
        AV_WL32(buf, hints.width);
        memcpy(m_hints.extradata.GetData() + offset, buf, 4);
        offset += 4;
        memcpy(m_hints.extradata.GetData() + offset, annexL_hdr2, sizeof(annexL_hdr2));
      }

      m_mime = "video/x-ms-wmv";
      m_formatname = "amc-wmv";
      break;
    case AV_CODEC_ID_VC1:
    {
      if (m_hints.extradata.GetSize() < 16)
        goto FAIL;

      // Reduce extradata to first SEQ header
      unsigned int seq_offset = 0;
      for (; seq_offset <= m_hints.extradata.GetSize() - 4; ++seq_offset)
      {
        const uint8_t* ptr = m_hints.extradata.GetData() + seq_offset;
        if (ptr[0] == 0x00 && ptr[1] == 0x00 && ptr[2] == 0x01 && ptr[3] == 0x0f)
          break;
      }
      if (seq_offset > m_hints.extradata.GetSize() - 4)
        goto FAIL;

      if (seq_offset)
      {
        hints.extradata = FFmpegExtraData(hints.extradata.GetData() + seq_offset,
                                          hints.extradata.GetSize() - seq_offset);
      }

      m_mime = "video/wvc1";
      m_formatname = "amc-vc1";
      break;
    }
    case AV_CODEC_ID_AV1:
    {
      switch (m_hints.profile)
      {
        case AV_PROFILE_AV1_MAIN:
          profile = CJNIMediaCodecInfoCodecProfileLevel::AV1ProfileMain8;
          break;
        case AV_PROFILE_AV1_HIGH:
        case AV_PROFILE_AV1_PROFESSIONAL:
          goto FAIL;
          break;
        default:
          break;
      }
      m_mime = "video/av01";
      m_formatname = "amc-av1";

      if (m_hints.hdrType == StreamHdrType::HDR_TYPE_DOLBYVISION && m_hints.dovi.dv_profile == 10)
      {
        bool displaySupportsDovi{false};
        bool mediaCodecSupportsDovi{false};
        std::tie(displaySupportsDovi, mediaCodecSupportsDovi) =
            CAndroidUtils::GetDolbyVisionCapabilities();

        const bool notHasHDRfallback = (m_hints.dovi.dv_bl_signal_compatibility_id == 0 ||
                                        m_hints.dovi.dv_bl_signal_compatibility_id == 2 ||
                                        m_hints.dovi.dv_bl_signal_compatibility_id == 3);

        if (mediaCodecSupportsDovi && (displaySupportsDovi || notHasHDRfallback))
        {
          m_mime = "video/dolby-vision";
          m_formatname = "amc-dav1";
          profile = CJNIBase::GetSDKVersion() >= 30
                        ? CJNIMediaCodecInfoCodecProfileLevel::DolbyVisionProfileDvav110
                        : 1024;
        }
      }

      m_hints.extradata = {};
      break;
    }
    default:
      CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::Open Unknown hints.codec({})",
                hints.codec);
      goto FAIL;
      break;
  }

  if (m_crypto)
  {
    delete m_crypto;
    m_crypto = nullptr;
  }

  if (m_hints.cryptoSession)
  {
    if (m_hints.cryptoSession->keySystem == CRYPTO_SESSION_SYSTEM_WIDEVINE)
      uuid = CJNIUUID(0xEDEF8BA979D64ACELL, 0xA3C827DCD51D21EDLL);
    else if (m_hints.cryptoSession->keySystem == CRYPTO_SESSION_SYSTEM_PLAYREADY)
      uuid = CJNIUUID(0x9A04F07998404286LL, 0xAB92E65BE0885F95LL);
    else if (m_hints.cryptoSession->keySystem == CRYPTO_SESSION_SYSTEM_WISEPLAY)
      uuid = CJNIUUID(0X3D5E6D359B9A41E8LL, 0XB843DD3C6E72C42CLL);
    else if (m_hints.cryptoSession->keySystem == CRYPTO_SESSION_SYSTEM_CLEARKEY)
      uuid = CJNIUUID(0XE2719D58A985B3C9LL, 0X781AB030AF78D30ELL);
    else
    {
      CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Open Unsupported crypto-keysystem {}",
                m_hints.cryptoSession->keySystem);
      goto FAIL;
    }
    CJNIMediaCrypto crypto(uuid, std::vector<char>(m_hints.cryptoSession->sessionId.begin(),
                                                   m_hints.cryptoSession->sessionId.end()));
    m_needSecureDecoder =
        crypto.requiresSecureDecoderComponent(m_mime) &&
        (m_hints.cryptoSession->flags & DemuxCryptoSession::FLAG_SECURE_DECODER) != 0;

    CLog::Log(
        LOGINFO,
        "CDVDVideoCodecAndroidMediaCodec::Open Secure decoder requested: {} (stream flags: {})",
        m_needSecureDecoder ? "true" : "false", m_hints.cryptoSession->flags);
  }

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  if (const auto settings = CServiceBroker::GetSettingsComponent()->GetSettings())
    m_advancedUpscalerRequested = settings->GetBool(CSettings::SETTING_VIDEOPLAYER_ADVANCEDUPSCALER);

  if (m_videoPathRequest == "vulkan" || m_videoPathRequest == "surfacetexture")
  {
    if (m_needSecureDecoder || m_hints.cryptoSession)
    {
      m_videoPathReason = "secure/crypto playback guard";
      if (m_videoPathRequest == "vulkan")
      {
        CLog::Log(LOGERROR,
                  "Requested Vulkan video path rejected by secure/crypto playback guard");
        goto FAIL;
      }
    }
    else
      m_render_surface = false;
  }
  else if (m_videoPathRequest.empty() && m_advancedUpscalerRequested)
  {
    if (IsVulkanVideoPathEligible())
    {
      m_render_surface = false;
    }
    else
    {
      m_videoPathReason = "advanced upscaler skipped (stream outside 8/10-bit SDR <=1080p contract)";
      CLog::Log(LOGINFO, "CDVDVideoCodecAndroidMediaCodec::Open {}", m_videoPathReason);
    }
  }
#endif

  m_codec = nullptr;
  codecInfos = CJNIMediaCodecList(CJNIMediaCodecList::REGULAR_CODECS).getCodecInfos();

  for (const CJNIMediaCodecInfo& codec_info : codecInfos)
  {
    if (codec_info.isEncoder())
      continue;

    m_codecname = codec_info.getName();
    if (CServiceBroker::GetSettingsComponent()->GetSettings()->GetBool(
            CSettings::SETTING_VIDEOPLAYER_USEDECODERFILTER) &&
        (!CServiceBroker::GetDecoderFilterManager()->isValid(m_codecname, m_hints)))
    {
      CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::Open: Codec disabled: {}", m_codecname);
      continue;
    }

    CLog::Log(LOGINFO, "CDVDVideoCodecAndroidMediaCodec::Open Testing codec: {}", m_codecname);

    CJNIMediaCodecInfoCodecCapabilities codec_caps = codec_info.getCapabilitiesForType(m_mime);
    if (xbmc_jnienv()->ExceptionCheck())
    {
      // Unsupported type?
      xbmc_jnienv()->ExceptionDescribe();
      xbmc_jnienv()->ExceptionClear();

      if (m_mime == "video/wvc1")
      {
        // There is some confusion for video/VC1 vs. video/wvc1 especially on Sony devices, while
        // IANA defines VC-1 as video/vc1, Android API defines it as video/wvc1 - be nice and test it
        const bool isVC1 = StringUtils::Contains(m_codecname, "vc1", true);
        if (!isVC1)
          continue;

        const std::array<const std::string, 2> mimes = {"video/VC1", "video/vc1"};
        bool success = false;
        for (const auto& v : mimes)
        {
          codec_caps = codec_info.getCapabilitiesForType(v);
          if (xbmc_jnienv()->ExceptionCheck())
          {
            xbmc_jnienv()->ExceptionDescribe();
            xbmc_jnienv()->ExceptionClear();
          }
          else
          {
            m_mime = v;
            CLog::Log(LOGDEBUG, "Successfully replaced VC1 mime type to {}", m_mime);
            success = true;
            break;
          }
        }
        if (!success)
          continue;
      }
      else
      {
        continue;
      }
    }

    bool codecIsSecure(
        m_codecname.find(".secure") != std::string::npos ||
        codec_caps.isFeatureSupported(CJNIMediaCodecInfoCodecCapabilities::FEATURE_SecurePlayback));
    if (m_needSecureDecoder)
    {
      if (!codecIsSecure)
        m_codecname += ".secure";
    }
    else if (codecIsSecure)
    {
      CLog::Log(LOGINFO, "CDVDVideoCodecAndroidMediaCodec::Open skipping insecure decoder while "
                         "secure decoding is required");
      continue;
    }

    if (profile)
    {
      std::vector<CJNIMediaCodecInfoCodecProfileLevel> profileLevels = codec_caps.profileLevels();
      if (std::find_if(profileLevels.cbegin(), profileLevels.cend(),
                       [&](const CJNIMediaCodecInfoCodecProfileLevel& profileLevel) {
                         return profileLevel.profile() == profile;
                       }) == profileLevels.cend())
      {
        CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Open: Profile {} not supported",
                  profile);
        if (CServiceBroker::GetSettingsComponent()
                ->GetAdvancedSettings()
                ->m_videoBypassCodecProfile)
          CLog::Log(
              LOGINFO,
              "CDVDVideoCodecAndroidMediaCodec::Open: Ignore profile not supported for the codec");
        else
          continue;
      }
    }

    std::vector<std::string> types = codec_info.getSupportedTypes();
    // return the 1st one we find, that one is typically 'the best'
    for (size_t j = 0; j < types.size(); ++j)
    {
      if (types[j] == m_mime)
      {
        m_codec = std::make_shared<CJNIMediaCodec>(CJNIMediaCodec::createByCodecName(m_codecname));
        if (xbmc_jnienv()->ExceptionCheck())
        {
          xbmc_jnienv()->ExceptionDescribe();
          xbmc_jnienv()->ExceptionClear();
          m_codec = nullptr;
        }
        if (!m_codec)
        {
          CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Open cannot create codec");
          continue;
        }
        break;
      }
    }
    if (m_codec)
      break;
  }
  if (!m_codec)
  {
    CLog::Log(LOGERROR,
              "CDVDVideoCodecAndroidMediaCodec::Open Failed to create Android MediaCodec");
    goto FAIL;
  }

  if (m_hints.cryptoSession)
  {
    CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::Open Initializing MediaCrypto");

    m_crypto =
        new CJNIMediaCrypto(uuid, std::vector<char>(m_hints.cryptoSession->sessionId.begin(),
                                                    m_hints.cryptoSession->sessionId.end()));

    if (!m_crypto)
    {
      CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Open MediaCrypto creation failed");
      goto FAIL;
    }
  }

  if (m_render_surface)
  {
    m_jnivideoview.reset(jni::CJNIXBMCVideoView::createVideoView(this));
    if (!m_jnivideoview || !m_jnivideoview->waitForSurface(2000))
    {
      CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Open VideoView creation failed!!");
      goto FAIL;
    }
  }

  // setup a YUV420P VideoPicture buffer.
  // first make sure all properties are reset.
  m_videobuffer.Reset();

  m_videobuffer.iWidth  = m_hints.width;
  m_videobuffer.iHeight = m_hints.height;
  // these will get reset to crop values later
  m_videobuffer.iDisplayWidth  = m_hints.width;
  m_videobuffer.iDisplayHeight = m_hints.height;

  if (!ConfigureMediaCodec())
    goto FAIL;

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  CLog::Log(LOGINFO,
            "MediaCodec video path session: requested={} actual={} reason={} codec={} size={}x{}",
            m_videoPathRequest.empty() ? "settings" : m_videoPathRequest,
            m_render_surface ? "surface" : (m_useVulkanVideoPath ? "vulkan" : "surfacetexture"),
            m_videoPathReason.empty() ? "none" : m_videoPathReason, m_codecname, m_hints.width,
            m_hints.height);
#endif

  if (m_codecname.starts_with("OMX.Nvidia"))
    m_invalidPTSValue = AV_NOPTS_VALUE;
  else if (m_codecname.starts_with("OMX.MTK") || m_codecname.starts_with("c2.mtk"))
    m_invalidPTSValue = -1; //Use DTS
  else
    m_invalidPTSValue = 0;

  CLog::Log(LOGINFO, "CDVDVideoCodecAndroidMediaCodec::Open Using codec: {}", m_codecname);

  m_opened = true;

  m_processInfo.SetVideoDecoderName(m_formatname, true );
  m_processInfo.SetVideoPixelFormat(m_render_surface ? "Surface" :
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
                                    (m_useVulkanVideoPath ? "Vulkan YUV420" : "EGL")
#else
                                    "EGL"
#endif
  );
  m_processInfo.SetVideoDimensions(m_hints.width, m_hints.height);
  m_processInfo.SetVideoDeintMethod("hardware");
  m_processInfo.SetVideoDAR(m_hints.aspect);

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  if (m_useVulkanVideoPath)
  {
    if (const auto settings = CServiceBroker::GetSettingsComponent()->GetSettings())
    {
      if (auto* settingsManager = settings->GetSettingsManager())
      {
        settingsManager->RegisterCallback(this,
                                          {CSettings::SETTING_VIDEOPLAYER_ADVANCEDUPSCALERPRESET,
                                           CSettings::SETTING_VIDEOPLAYER_ADVANCEDUPSCALERMODE});
        m_registeredUpscalerPresetCallback = true;
      }
    }
    UpdateAdvancedUpscalerPreset();
  }
  else
#endif
    m_videoBufferPool = std::make_shared<CMediaCodecVideoBufferPool>(m_codec);

  UpdateFpsDuration();

  return true;

FAIL:
  m_InstanceGuard.exchange(false);
  if (m_crypto)
  {
    delete m_crypto;
    m_crypto = nullptr;
  }

  if (m_jnivideoview)
  {
    m_jnivideoview->release();
    m_jnivideoview.reset();
  }

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  if (m_codec)
  {
    m_codec->stop();
    xbmc_jnienv()->ExceptionClear();
    m_codec->release();
    xbmc_jnienv()->ExceptionClear();
  }
  m_vulkanVideoBufferPool.reset();
  m_useVulkanVideoPath = false;
  m_vulkanOutputFormatState = VulkanOutputFormatState::Unknown;
#endif
  m_codec = nullptr;

  m_bitstream.reset();

  return false;
}

void CDVDVideoCodecAndroidMediaCodec::Dispose()
{
  if (!m_opened)
    return;

  CLog::LogF(LOGDEBUG, "call");

  // invalidate any inflight outputbuffers
  FlushInternal();

  if (m_videoBufferPool)
  {
    m_videoBufferPool->ResetMediaCodec();
    m_videoBufferPool = nullptr;
  }

  m_videobuffer.iFlags = 0;

  if (m_codec)
  {
    m_codec->stop();
    xbmc_jnienv()->ExceptionClear();
    m_codec->release();
    xbmc_jnienv()->ExceptionClear();
    m_codec = nullptr;
    m_state = MEDIACODEC_STATE_STOPPED;
  }
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  if (m_registeredUpscalerPresetCallback)
  {
    if (const auto settings = CServiceBroker::GetSettingsComponent()->GetSettings())
    {
      if (auto* settingsManager = settings->GetSettingsManager())
        settingsManager->UnregisterCallback(this);
    }
    m_registeredUpscalerPresetCallback = false;
  }
  // Stop the MediaCodec producer before releasing its ImageReader surface.
  // Displayed VideoBuffers retain the pool until their final CVideoBuffer release.
  if (m_useVulkanVideoPath)
  {
    LogVulkanWallSamples("ImageReaderAcquire", m_vulkanImageAcquireWallNs);
    LogVulkanWallSamples("ProcessSubmitAndFenceWait", m_vulkanProcessSubmitWaitWallNs);
  }
  m_vulkanVideoBufferPool.reset();
  m_useVulkanVideoPath = false;
  m_advancedUpscalerRequested = false;
  m_vulkanPresetDirty.store(false, std::memory_order_relaxed);
#endif
  ReleaseSurfaceTexture();

  m_InstanceGuard.exchange(false);
  if (m_render_surface)
  {
    m_jnivideoview->release();
    m_jnivideoview.reset();
  }

  m_bitstream.reset();

  m_opened = false;
}

bool CDVDVideoCodecAndroidMediaCodec::AddData(const DemuxPacket &packet)
{
  if (!m_opened || m_state == MEDIACODEC_STATE_STOPPED)
    return false;

  double pts(packet.pts), dts(packet.dts);

  if (CServiceBroker::GetLogging().CanLogComponent(LOGVIDEO))
    CLog::Log(LOGDEBUG,
              "CDVDVideoCodecAndroidMediaCodec::AddData dts:{:0.2f} pts:{:0.2f} sz:{} "
              "indexBuffer:{} current state ({})",
              dts, pts, packet.iSize, m_indexInputBuffer, m_state);
  else if (m_state != MEDIACODEC_STATE_RUNNING)
    CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::AddData current state ({})", m_state);

  if (m_hints.ptsinvalid)
    pts = DVD_NOPTS_VALUE;

  uint8_t *pData(packet.pData);
  size_t iSize(packet.iSize);

  if (m_state == MEDIACODEC_STATE_ENDOFSTREAM || m_state == MEDIACODEC_STATE_ERROR)
  {
    // We received a packet but already reached EOS or Error. Reset...
    Reset();
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
    if (m_useVulkanVideoPath && m_state == MEDIACODEC_STATE_ERROR)
      return false;
#endif
  }

  if (pData && iSize)
  {
    if (m_indexInputBuffer >= 0)
    {
      if (!(m_state == MEDIACODEC_STATE_FLUSHED || m_state == MEDIACODEC_STATE_RUNNING))
      {
        CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::AddData: Wrong state ({})", m_state);
        return false;
      }

      if (m_mpeg2_sequence && CBitstreamConverter::mpeg2_sequence_header(pData, iSize, m_mpeg2_sequence))
      {
        m_hints.fpsrate = m_mpeg2_sequence->fps_rate;
        m_hints.fpsscale = m_mpeg2_sequence->fps_scale;
        m_hints.width    = m_mpeg2_sequence->width;
        m_hints.height   = m_mpeg2_sequence->height;
        m_hints.aspect = static_cast<double>(m_mpeg2_sequence->ratio);

        m_processInfo.SetVideoDAR(m_hints.aspect);
        UpdateFpsDuration();
      }

      // we have an input buffer, fill it.
      if (pData && m_bitstream)
      {
        m_bitstream->Convert(pData, iSize);

        if (m_state == MEDIACODEC_STATE_FLUSHED && !m_bitstream->CanStartDecode())
        {
          CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::AddData: waiting for keyframe (bitstream)");
          return true;
        }

        iSize = m_bitstream->GetConvertSize();
        pData = m_bitstream->GetConvertBuffer();
      }

      if (m_state == MEDIACODEC_STATE_FLUSHED)
        m_state = MEDIACODEC_STATE_RUNNING;

      CJNIByteBuffer buffer = m_codec->getInputBuffer(m_indexInputBuffer);
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::AddData: getInputBuffer failed");
        return false;
      }

      size_t out_size = buffer.capacity();
      if ((size_t)iSize > out_size)
      {
        CLog::Log(LOGINFO, "CDVDVideoCodecAndroidMediaCodec::AddData: iSize({}) > size({})", iSize,
                  out_size);
        iSize = out_size;
      }
      uint8_t* dst_ptr = (uint8_t*)xbmc_jnienv()->GetDirectBufferAddress(buffer.get_raw());

      CJNIMediaCodecCryptoInfo* cryptoInfo(nullptr);
      if (m_crypto && packet.cryptoInfo)
      {
        std::vector<int> clearBytes(packet.cryptoInfo->clearBytes,
                                    packet.cryptoInfo->clearBytes +
                                        packet.cryptoInfo->numSubSamples);
        std::vector<int> cipherBytes(packet.cryptoInfo->cipherBytes,
                                     packet.cryptoInfo->cipherBytes +
                                         packet.cryptoInfo->numSubSamples);

        cryptoInfo = new CJNIMediaCodecCryptoInfo();
        cryptoInfo->set(
            packet.cryptoInfo->numSubSamples, clearBytes, cipherBytes,
            std::vector<char>(std::begin(packet.cryptoInfo->kid), std::end(packet.cryptoInfo->kid)),
            std::vector<char>(std::begin(packet.cryptoInfo->iv), std::end(packet.cryptoInfo->iv)),
            packet.cryptoInfo->mode == CJNIMediaCodec::CRYPTO_MODE_AES_CBC
                ? CJNIMediaCodec::CRYPTO_MODE_AES_CBC
                : CJNIMediaCodec::CRYPTO_MODE_AES_CTR);

        CJNIMediaCodecCryptoInfoPattern cryptoInfoPattern(packet.cryptoInfo->cryptBlocks,
                                                          packet.cryptoInfo->skipBlocks);
        cryptoInfo->setPattern(cryptoInfoPattern);
      }
      if (dst_ptr)
      {
        // Codec specifics
        switch(m_hints.codec)
        {
          case AV_CODEC_ID_VC1:
          {
            if (iSize >= 4 && pData[0] == 0x00 && pData[1] == 0x00 && pData[2] == 0x01 && (pData[3] == 0x0d || pData[3] == 0x0f))
              memcpy(dst_ptr, pData, iSize);
            else
            {
              dst_ptr[0] = 0x00;
              dst_ptr[1] = 0x00;
              dst_ptr[2] = 0x01;
              dst_ptr[3] = 0x0d;
              memcpy(dst_ptr+4, pData, iSize);
              iSize += 4;
            }

            break;
          }

          default:
            memcpy(dst_ptr, pData, iSize);
            break;
        }
      }


      // Translate from VideoPlayer dts/pts to MediaCodec pts,
      // pts WILL get re-ordered by MediaCodec if needed.
      // Do not try to pass pts as a unioned double/int64_t,
      // some android devices will diddle with presentationTimeUs
      // and you will get NaN back and VideoPlayerVideo will barf.
      if (m_dtsShift == DVD_NOPTS_VALUE)
        m_dtsShift = (dts == DVD_NOPTS_VALUE) ? 0 : dts;

      int64_t presentationTimeUs = m_invalidPTSValue;
      if (pts != DVD_NOPTS_VALUE)
      {
        presentationTimeUs = (pts - m_dtsShift);
        m_useDTSforPTS = false;
      }
      else if ((presentationTimeUs < 0 || m_useDTSforPTS) && dts != DVD_NOPTS_VALUE)
        presentationTimeUs = (dts - m_dtsShift);
      else
        presentationTimeUs = 0;

      int flags = 0;
      int offset = 0;

      if (!cryptoInfo)
        m_codec->queueInputBuffer(m_indexInputBuffer, offset, iSize, presentationTimeUs, flags);
      else
      {
        m_codec->queueSecureInputBuffer(m_indexInputBuffer, offset, *cryptoInfo, presentationTimeUs,
                                        flags);
        delete cryptoInfo, cryptoInfo = nullptr;
      }
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::AddData error");
      }
      m_indexInputBuffer = -1;
    }
    else
      return false;
  }
  return true;
}

void CDVDVideoCodecAndroidMediaCodec::Reset()
{
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  m_vulkanSlotWaitStart = {};
  m_loggedVulkanSlotWait = false;
#endif
  if (!m_opened)
    return;

  if (m_codec)
  {
    // now we can flush the actual MediaCodec object
    CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::Reset Current state ({})", m_state);
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
    if (m_useVulkanVideoPath)
    {
      m_codec->flush();
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::Log(LOGERROR, "MediaCodec Vulkan reset: flush failed");
        m_state = MEDIACODEC_STATE_ERROR;
        return;
      }
      m_pendingVulkanImage = {};
      ++m_vulkanReaderGeneration;
      if (!m_vulkanVideoBufferPool || !m_vulkanVideoBufferPool->DiscardPendingImages() ||
          !m_vulkanVideoBufferPool->AdvanceGeneration())
      {
        CLog::Log(LOGERROR,
                  "MediaCodec Vulkan reset: could not drain stale frames or advance generation");
        m_state = MEDIACODEC_STATE_ERROR;
        return;
      }
    }
    else
#endif
    {
      // No output buffer may be released between flush() and its invalidation
      std::unique_lock lock(m_videoBufferPool->GetCriticalSection());

      m_codec->flush();
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Reset: flush failed");
      }

      // flush() hands all output buffers back to MediaCodec, their indices are invalid now
      m_videoBufferPool->InvalidateMediaCodecBuffers();
    }

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
    if (m_useVulkanVideoPath && m_state == MEDIACODEC_STATE_ERROR)
      return; // Reconfigure is not safe on the existing ImageReader surface.
#endif
    if (m_state == MEDIACODEC_STATE_ERROR)
    {
      m_codec->stop();
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Reset: stop failed");
      }
      ConfigureMediaCodec();
    }
    else
    {
      CJNIMediaFormat mediaFormat = m_codec->getOutputFormat();
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::Reset: getOutputFormat failed");
      }
      else
        InjectExtraData(mediaFormat);
    }

    m_state = MEDIACODEC_STATE_FLUSHED;

    // Invalidate our local VideoPicture bits
    m_videobuffer.pts = DVD_NOPTS_VALUE;

    m_dtsShift = DVD_NOPTS_VALUE;
    m_indexInputBuffer = -1;

    if (m_bitstream)
      m_bitstream->ResetStartDecode();
  }
}

bool CDVDVideoCodecAndroidMediaCodec::Reconfigure(CDVDStreamInfo &hints)
{
  // The codec and the bitstream converter are set up with the SPS/PPS of the extradata
  if (m_hints.Equal(hints, CDVDStreamInfo::COMPARE_ALL & ~CDVDStreamInfo::COMPARE_ID))
  {
    CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::Reconfigure: true");
    m_hints = hints;
    return true;
  }
  CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::Reconfigure: false");
  return false;
}

CDVDVideoCodec::VCReturn CDVDVideoCodecAndroidMediaCodec::GetPicture(VideoPicture* pVideoPicture)
{
  if (!m_opened)
    return VC_NONE;

  if (m_state == MEDIACODEC_STATE_ERROR || m_state == MEDIACODEC_STATE_ENDOFSTREAM)
    return VC_EOF;

  if (m_OutputDuration < m_fpsDuration || (m_codecControlFlags & DVD_CODEC_CTRL_DRAIN) != 0)
  {
    m_videobuffer.videoBuffer = pVideoPicture->videoBuffer;
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
    m_releasedPreviousVideoBuffer = false;
#endif

    int retgp = GetOutputPicture();

    if (retgp > 0)
    {
      pVideoPicture->videoBuffer = nullptr;
      pVideoPicture->SetParams(m_videobuffer);
      pVideoPicture->videoBuffer = m_videobuffer.videoBuffer;

      int bufferId = -1;
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
      if (m_useVulkanVideoPath)
        bufferId = static_cast<CMediaCodecVulkanVideoBuffer*>(m_videobuffer.videoBuffer)
                       ->GetToken()
                       .slot;
      else
#endif
        bufferId = static_cast<CMediaCodecVideoBuffer*>(m_videobuffer.videoBuffer)->GetBufferId();
      CLog::Log(LOGDEBUG, LOGVIDEO,
                "CDVDVideoCodecAndroidMediaCodec::GetPicture index: {}, pts:{:0.4f}", bufferId,
                pVideoPicture->pts);

      m_videobuffer.videoBuffer = nullptr;

      return VC_PICTURE;
    }
    else
    {
      m_videobuffer.videoBuffer = nullptr;
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
      if (m_releasedPreviousVideoBuffer)
        pVideoPicture->videoBuffer = nullptr;
      m_releasedPreviousVideoBuffer = false;
      if (retgp == OUTPUT_IMAGE_PENDING)
      {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return VC_NONE;
      }
      if (retgp == OUTPUT_SLOT_UNAVAILABLE &&
          ((m_codecControlFlags & DVD_CODEC_CTRL_DRAIN) ||
           m_state == MEDIACODEC_STATE_WAIT_ENDOFSTREAM))
      {
        if (std::chrono::steady_clock::now() - m_vulkanSlotWaitStart >= std::chrono::seconds(1))
        {
          CLog::Log(LOGWARNING, "MediaCodec Vulkan could not drain while output slots were busy");
          m_vulkanSlotWaitStart = {};
          m_loggedVulkanSlotWait = false;
          return VC_ERROR;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return VC_NONE;
      }
#endif
      if (retgp == -1 || m_state == MEDIACODEC_STATE_WAIT_ENDOFSTREAM) // EOS
      {
        m_state = (retgp == -2) ? MEDIACODEC_STATE_ERROR : MEDIACODEC_STATE_ENDOFSTREAM;
        CLog::Log(LOGDEBUG, LOGVIDEO, "CDVDVideoCodecAndroidMediaCodec::GetPicture VC_EOF");
        return VC_EOF;
      }
    }
  }
  else
    m_OutputDuration = 0;

  if ((m_codecControlFlags & DVD_CODEC_CTRL_DRAIN) == 0)
  {
    // try to fetch an input buffer
    if (m_indexInputBuffer < 0)
    {
      m_indexInputBuffer =
          m_codec->dequeueInputBuffer((m_codecControlFlags & DVD_CODEC_CTRL_DROP) ? 0 : 5000);
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::Log(LOGERROR,
                  "CDVDVideoCodecAndroidMediaCodec::GetPicture dequeueInputBuffer failed");
        m_indexInputBuffer = -1;
      }
    }

    if (m_indexInputBuffer >= 0)
    {
      CLog::Log(LOGDEBUG, LOGVIDEO, "CDVDVideoCodecAndroidMediaCodec::GetPicture VC_BUFFER");
      return VC_BUFFER;
    }
  }
  else if (m_state == MEDIACODEC_STATE_RUNNING)
  {
    SignalEndOfStream();
    m_state = MEDIACODEC_STATE_WAIT_ENDOFSTREAM;
  }
  else if (m_state == MEDIACODEC_STATE_FLUSHED)
    return VC_EOF;

  return VC_NONE;
}

void CDVDVideoCodecAndroidMediaCodec::SetCodecControl(int flags)
{
  if (m_codecControlFlags != flags)
  {
    CLog::LogFC(LOGDEBUG, LOGVIDEO, "{:x}->{:x}", m_codecControlFlags, flags);
    m_codecControlFlags = flags;
  }
}

unsigned CDVDVideoCodecAndroidMediaCodec::GetAllowedReferences()
{
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  if (m_useVulkanVideoPath)
    return m_vulkanAllowedReferences;
#endif
  return 4;
}

void CDVDVideoCodecAndroidMediaCodec::FlushInternal()
{
  SignalEndOfStream();

  m_OutputDuration = 0;
  m_lastPTS = -1;
  m_dtsShift = DVD_NOPTS_VALUE;
}

void CDVDVideoCodecAndroidMediaCodec::SignalEndOfStream()
{
  CLog::LogF(LOGDEBUG, "state: {}", m_state);
  if (m_codec && (m_state == MEDIACODEC_STATE_RUNNING))
  {
    // Release all mediaodec output buffers to allow drain if we don't get inputbuffer early
    if (m_videoBufferPool)
    {
      CLog::LogF(LOGDEBUG, "ReleaseMediaCodecBuffers");
      m_videoBufferPool->ReleaseMediaCodecBuffers();
    }

    if (m_indexInputBuffer < 0)
    {
      m_indexInputBuffer = m_codec->dequeueInputBuffer(100000);
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::LogF(LOGERROR, "dequeueInputBuffer failed");
      }
    }

    xbmc_jnienv()->ExceptionClear();

    if (m_indexInputBuffer >= 0)
    {
      m_codec->queueInputBuffer(m_indexInputBuffer, 0, 0, 0,
                                CJNIMediaCodec::BUFFER_FLAG_END_OF_STREAM);
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::LogF(LOGERROR, "queueInputBuffer failed");
      }
      else
      {
        m_indexInputBuffer = -1;
        CLog::LogF(LOGDEBUG, "BUFFER_FLAG_END_OF_STREAM send");
      }
    }
    else
      CLog::LogF(LOGWARNING, "invalid index: {}", m_indexInputBuffer);
  }
}

void CDVDVideoCodecAndroidMediaCodec::InjectExtraData(CJNIMediaFormat& mediaformat)
{
  if (!m_hints.extradata)
    return;

  CLog::LogF(LOGDEBUG, "call");
  size_t size = m_hints.extradata.GetSize();
  void* src_ptr = m_hints.extradata.GetData();
  if (m_bitstream)
  {
    size = m_bitstream->GetExtraSize();
    src_ptr = m_bitstream->GetExtraData();
  }
  // Allocate a byte buffer via allocateDirect in java instead of NewDirectByteBuffer,
  // since the latter doesn't allocate storage of its own, and we don't know how long
  // the codec uses the buffer.
  CJNIByteBuffer bytebuffer = CJNIByteBuffer::allocateDirect(size);
  void* dts_ptr = xbmc_jnienv()->GetDirectBufferAddress(bytebuffer.get_raw());
  memcpy(dts_ptr, src_ptr, size);
  // codec will automatically handle buffers as extradata
  // using entries with keys "csd-0", "csd-1", etc.
  mediaformat.setByteBuffer("csd-0", bytebuffer);
}

std::vector<uint8_t> CDVDVideoCodecAndroidMediaCodec::GetHDRStaticMetadata()
{
  std::vector<uint8_t> metadata;
  if (m_hints.masteringMetadata)
  {
    // for more information, see CTA+861.3-A standard document
    static const double MAX_CHROMATICITY = 50000;
    static const double MAX_LUMINANCE = 10000;
    metadata.resize(25);
    metadata[0] = 0;
    unsigned short* data = reinterpret_cast<unsigned short*>(&metadata[1]);
    data[0] = static_cast<unsigned short>(
        av_q2d(m_hints.masteringMetadata->display_primaries[0][0]) * MAX_CHROMATICITY + 0.5);
    data[1] = static_cast<unsigned short>(
        av_q2d(m_hints.masteringMetadata->display_primaries[0][1]) * MAX_CHROMATICITY + 0.5);
    data[2] = static_cast<unsigned short>(
        av_q2d(m_hints.masteringMetadata->display_primaries[1][0]) * MAX_CHROMATICITY + 0.5);
    data[3] = static_cast<unsigned short>(
        av_q2d(m_hints.masteringMetadata->display_primaries[1][1]) * MAX_CHROMATICITY + 0.5);
    data[4] = static_cast<unsigned short>(
        av_q2d(m_hints.masteringMetadata->display_primaries[2][0]) * MAX_CHROMATICITY + 0.5);
    data[5] = static_cast<unsigned short>(
        av_q2d(m_hints.masteringMetadata->display_primaries[2][1]) * MAX_CHROMATICITY + 0.5);
    data[6] = static_cast<unsigned short>(
        av_q2d(m_hints.masteringMetadata->white_point[0]) * MAX_CHROMATICITY + 0.5);
    data[7] = static_cast<unsigned short>(
        av_q2d(m_hints.masteringMetadata->white_point[1]) * MAX_CHROMATICITY + 0.5);
    data[8] = static_cast<unsigned short>(av_q2d(m_hints.masteringMetadata->max_luminance) + 0.5);
    data[9] = static_cast<unsigned short>(
        av_q2d(m_hints.masteringMetadata->min_luminance) * MAX_LUMINANCE + 0.5);
    // we can have HDR content that does not provide content light level metadata
    if (m_hints.contentLightMetadata)
    {
      data[10] = static_cast<unsigned short>(m_hints.contentLightMetadata->MaxCLL);
      data[11] = static_cast<unsigned short>(m_hints.contentLightMetadata->MaxFALL);
    }
  }
  return metadata;
}

bool CDVDVideoCodecAndroidMediaCodec::ConfigureMediaCodec(void)
{
  // setup a MediaFormat to match the video content,
  // used by codec during configure
  CJNIMediaFormat mediaformat =
      CJNIMediaFormat::createVideoFormat(m_mime, m_hints.width, m_hints.height);
  mediaformat.setInteger(CJNIMediaFormat::KEY_MAX_INPUT_SIZE, 0);

  if (m_render_surface)
  {
    // Handle rotation
    mediaformat.setInteger(CJNIMediaFormat::KEY_ROTATION, m_hints.orientation);
    mediaformat.setFeatureEnabled(CJNIMediaCodecInfoCodecCapabilities::FEATURE_TunneledPlayback,
                                  false);
    if (m_needSecureDecoder)
      mediaformat.setFeatureEnabled(CJNIMediaCodecInfoCodecCapabilities::FEATURE_SecurePlayback,
                                    true);
  }

  switch (m_hints.colorRange)
  {
    case AVCOL_RANGE_UNSPECIFIED:
      CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::ConfigureMediaCodec Color range: "
                          "AVCOL_RANGE_UNSPECIFIED");
      break;
    case AVCOL_RANGE_MPEG:
      mediaformat.setInteger(CJNIMediaFormat::KEY_COLOR_RANGE,
                             CJNIMediaFormat::COLOR_RANGE_LIMITED);
      break;
    case AVCOL_RANGE_JPEG:
      mediaformat.setInteger(CJNIMediaFormat::KEY_COLOR_RANGE, CJNIMediaFormat::COLOR_RANGE_FULL);
      break;
    default:
      CLog::Log(LOGWARNING,
                "CDVDVideoCodecAndroidMediaCodec::ConfigureMediaCodec Unhandled Color range: {}",
                m_hints.colorRange);
      break;
  }

  switch (m_hints.colorPrimaries)
  {
    case AVCOL_PRI_UNSPECIFIED:
      CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::ConfigureMediaCodec Color primaries: "
                          "AVCOL_PRI_UNSPECIFIED");
      break;
    case AVCOL_PRI_BT709:
      mediaformat.setInteger(CJNIMediaFormat::KEY_COLOR_STANDARD,
                             CJNIMediaFormat::COLOR_STANDARD_BT709);
      break;
    case AVCOL_PRI_BT2020:
      mediaformat.setInteger(CJNIMediaFormat::KEY_COLOR_STANDARD,
                             CJNIMediaFormat::COLOR_STANDARD_BT2020);
      break;
    default:
      CLog::Log(
          LOGWARNING,
          "CDVDVideoCodecAndroidMediaCodec::ConfigureMediaCodec Unhandled Color primaries: {}",
          m_hints.colorPrimaries);
      break;
  }

  switch (m_hints.colorTransferCharacteristic)
  {
    case AVCOL_TRC_UNSPECIFIED:
      CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec::ConfigureMediaCodec Transfer "
                          "characteristic: AVCOL_TRC_UNSPECIFIED");
      break;
    case AVCOL_TRC_LINEAR:
      mediaformat.setInteger(CJNIMediaFormat::KEY_COLOR_TRANSFER,
                             CJNIMediaFormat::COLOR_TRANSFER_LINEAR);
      break;
    case AVCOL_TRC_BT709:
    case AVCOL_TRC_SMPTE170M:
      mediaformat.setInteger(CJNIMediaFormat::KEY_COLOR_TRANSFER,
                             CJNIMediaFormat::COLOR_TRANSFER_SDR_VIDEO);
      break;
    case AVCOL_TRC_SMPTE2084:
      mediaformat.setInteger(CJNIMediaFormat::KEY_COLOR_TRANSFER,
                             CJNIMediaFormat::COLOR_TRANSFER_ST2084);
      break;
    case AVCOL_TRC_ARIB_STD_B67:
      mediaformat.setInteger(CJNIMediaFormat::KEY_COLOR_TRANSFER,
                             CJNIMediaFormat::COLOR_TRANSFER_HLG);
      break;
    default:
      CLog::Log(LOGWARNING,
                "CDVDVideoCodecAndroidMediaCodec::ConfigureMediaCodec Unhandled Transfer "
                "characteristic: {}",
                m_hints.colorTransferCharacteristic);
      break;
  }

  std::vector<uint8_t> hdr_static_data = GetHDRStaticMetadata();
  if (!hdr_static_data.empty())
  {
    CJNIByteBuffer bytebuffer = CJNIByteBuffer::allocateDirect(hdr_static_data.size());
    void* dts_ptr = xbmc_jnienv()->GetDirectBufferAddress(bytebuffer.get_raw());
    memcpy(dts_ptr, hdr_static_data.data(), hdr_static_data.size());
    mediaformat.setByteBuffer(CJNIMediaFormat::KEY_HDR_STATIC_INFO, bytebuffer);
  }

  // handle codec extradata
  InjectExtraData(mediaformat);

  if (m_render_surface)
  {
    m_jnivideosurface = m_jnivideoview->getSurface();
    if (!m_jnivideosurface)
    {
      CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec: VideoView getSurface failed!!");
      m_jnivideoview->release();
      m_jnivideoview.reset();
      return false;
    }
    m_formatname += "(S)";
  }
  else
  {
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
    const bool requestVulkan = m_videoPathRequest == "vulkan";
    const bool requestSurfaceTexture = m_videoPathRequest == "surfacetexture";
    const bool wantVulkan = requestVulkan || (m_videoPathRequest.empty() && m_advancedUpscalerRequested);
    const bool eligible = IsVulkanVideoPathEligible();
    if (requestVulkan && !eligible)
    {
      m_videoPathReason = "Vulkan request is outside the validated input contract";
      CLog::Log(LOGERROR, "Requested Vulkan video path is not eligible: {}",
                m_videoPathReason);
      return false;
    }
    if (requestSurfaceTexture)
      m_videoPathReason = "explicit SurfaceTexture request";
    else if (requestVulkan && eligible)
      m_videoPathReason = "explicit Vulkan request";
    else if (wantVulkan && eligible)
      m_videoPathReason = "advanced upscaler setting";
    else if (m_videoPathRequest.empty())
      m_videoPathReason = "existing settings path";

    if (wantVulkan && eligible)
    {
      CMediaCodecVulkanProcessor::ColorParams initialColorParams{};
      initialColorParams.bt2020 = m_hints.colorSpace == AVCOL_SPC_BT2020_NCL ||
                                  m_hints.colorSpace == AVCOL_SPC_BT2020_CL;
      initialColorParams.bt601 =
          !initialColorParams.bt2020 &&
          (m_hints.colorSpace == AVCOL_SPC_SMPTE170M || m_hints.colorSpace == AVCOL_SPC_BT470BG ||
           (m_hints.colorSpace == AVCOL_SPC_UNSPECIFIED && m_hints.height < 720 &&
            m_hints.width <= 720));
      initialColorParams.fullRange = m_hints.colorRange == AVCOL_RANGE_JPEG;
      initialColorParams.isHdr = m_hints.hdrType == StreamHdrType::HDR_TYPE_HDR10 ||
                                 m_hints.hdrType == StreamHdrType::HDR_TYPE_HLG ||
                                 m_hints.colorTransferCharacteristic == AVCOL_TRC_SMPTE2084 ||
                                 m_hints.colorTransferCharacteristic == AVCOL_TRC_ARIB_STD_B67;

      const auto initSettings = CServiceBroker::GetSettingsComponent()->GetSettings();
      const int lookAheadBuffers =
          initSettings
              ? std::clamp(initSettings->GetInt("videoplayer.advancedupscalerbuffers"), 4, 15)
              : 6;
      const size_t poolSlots = static_cast<size_t>(lookAheadBuffers + 1);
      auto reader = std::make_shared<CMediaCodecImageReader>();
      auto pool = std::make_shared<CMediaCodecVulkanVideoBufferPool>(
          m_hints.width, m_hints.height, poolSlots, reader);
      pool->SetColorParams(initialColorParams);
      pool->SetLookAheadBuffers(lookAheadBuffers);
      const bool useNativePassthrough =
          initSettings &&
          static_cast<EADVANCEDUPSCALERPRESET>(
              initSettings->GetInt(CSettings::SETTING_VIDEOPLAYER_ADVANCEDUPSCALERPRESET)) ==
              VS_ADVANCEDUPSCALER_NATIVE;
      std::string error;
      if (reader->Initialize(m_hints.width, m_hints.height, 8) &&
          pool->Initialize(error, useNativePassthrough))
      {
        jobject surface = pool->CreateSurface(xbmc_jnienv());
        if (surface)
        {
          m_jnivideosurface = CJNISurface(jni::jhobject::fromJNI(surface));
          xbmc_jnienv()->DeleteLocalRef(surface);
          m_vulkanVideoBufferPool = std::move(pool);
          m_vulkanAllowedReferences = static_cast<unsigned int>(lookAheadBuffers);
          m_useVulkanVideoPath = true;
          m_formatname += "(ImageReader/Vulkan)";
          CLog::Log(LOGINFO,
                    "MediaCodec Vulkan path enabled for {}x{} SDR 8-bit input (bt601={} fullRange={})",
                    m_hints.width, m_hints.height, initialColorParams.bt601,
                    initialColorParams.fullRange);
        }
      }
      if (!m_useVulkanVideoPath)
      {
        m_videoPathReason = "Vulkan setup failed: " + error;
        pool.reset();
        reader.reset();
        if (requestVulkan)
        {
          CLog::Log(LOGERROR, "Requested Vulkan video path failed: {}", m_videoPathReason);
          return false;
        }
        CLog::Log(LOGWARNING, "MediaCodec Vulkan setup failed; using SurfaceTexture path: {}",
                  m_videoPathReason);
      }
    }
#endif
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
    if (!m_useVulkanVideoPath)
      InitSurfaceTexture();
#else
    InitSurfaceTexture();
#endif
  }

  // configure and start the codec.
  // use the MediaFormat that we have setup.
  // use a null MediaCrypto, our content is not encrypted.
  m_codec->configure(mediaformat, m_jnivideosurface,
                     m_crypto ? *m_crypto : CJNIMediaCrypto(jni::jhobject(NULL)), 0);

  if (xbmc_jnienv()->ExceptionCheck())
  {
    xbmc_jnienv()->ExceptionDescribe();
    xbmc_jnienv()->ExceptionClear();
    CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::ConfigureMediaCodec: configure failed");
    return false;
  }
  m_state = MEDIACODEC_STATE_CONFIGURED;

  m_codec->start();
  if (xbmc_jnienv()->ExceptionCheck())
  {
    xbmc_jnienv()->ExceptionDescribe();
    xbmc_jnienv()->ExceptionClear();
    Dispose();
    CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec:ConfigureMediaCodec: start failed");
    return false;
  }
  m_state = MEDIACODEC_STATE_FLUSHED;

  // There is no guarantee we'll get an INFO_OUTPUT_FORMAT_CHANGED (up to Android 4.3)
  // Configure the output with defaults
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  if (m_useVulkanVideoPath)
  {
    CJNIMediaFormat outputFormat = m_codec->getOutputFormat();
    if (xbmc_jnienv()->ExceptionCheck())
    {
      xbmc_jnienv()->ExceptionDescribe();
      xbmc_jnienv()->ExceptionClear();
      CLog::Log(LOGERROR, "MediaCodec Vulkan path could not read configured output format");
      return false;
    }
    // getOutputFormat() immediately after start can still describe a provisional
    // format (the Nvidia decoder reports BT.601 before its format-change event).
    // Record it, but do not use it to publish frames or reject the decoder yet.
    ConfigureOutputFormat(outputFormat, true);
  }
  else
#endif
  ConfigureOutputFormat(mediaformat);

  return true;
}

int CDVDVideoCodecAndroidMediaCodec::GetOutputPicture(void)
{
  int rtn = 0;
  int64_t timeout_us = (m_state == MEDIACODEC_STATE_WAIT_ENDOFSTREAM) ? 100000 : 10000;

  const bool drop = (m_codecControlFlags & DVD_CODEC_CTRL_DROP) != 0;
  if (drop)
    timeout_us = 0;

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  const bool slotAvailable = !m_useVulkanVideoPath || !m_vulkanVideoBufferPool ||
                             m_vulkanVideoBufferPool->HasAvailableSlot();
  if (!slotAvailable && !drop)
  {
    const auto now = std::chrono::steady_clock::now();
    if (m_vulkanSlotWaitStart == std::chrono::steady_clock::time_point{})
      m_vulkanSlotWaitStart = now;
    if (!m_loggedVulkanSlotWait && now - m_vulkanSlotWaitStart >= std::chrono::milliseconds(250))
    {
      CLog::Log(LOGINFO, "MediaCodec Vulkan output slot wait exceeded 250 ms");
      m_loggedVulkanSlotWait = true;
    }
    return OUTPUT_SLOT_UNAVAILABLE;
  }
  if (slotAvailable)
  {
    if (m_loggedVulkanSlotWait)
    {
      const auto waitMs = std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - m_vulkanSlotWaitStart);
      CLog::Log(LOGINFO, "MediaCodec Vulkan output slot available after {} ms", waitMs.count());
    }
    m_vulkanSlotWaitStart = {};
    m_loggedVulkanSlotWait = false;
  }

  auto acquireAndProcessPendingVulkan = [&]() -> int {
    AImage* image = nullptr;
    int64_t imageTimestampNs = 0;
    const auto acquireStart = std::chrono::steady_clock::now();
    auto status = m_vulkanVideoBufferPool->GetReader()->AcquireNextImage(
        &image, imageTimestampNs, std::chrono::milliseconds(50));
    const auto acquireNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - acquireStart)
                               .count();
    if (m_pendingVulkanImage.collectWallSample && m_vulkanImageAcquireWallNs.size() < 2048)
      m_vulkanImageAcquireWallNs.push_back(static_cast<uint64_t>(acquireNs));

    if (status == AMEDIA_IMGREADER_NO_BUFFER_AVAILABLE || (status == AMEDIA_OK && !image))
    {
      ++m_pendingVulkanImage.retries;
      const auto elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - m_pendingVulkanImage.releasedAt)
                                 .count();
      if (elapsedMs < 1000 && m_pendingVulkanImage.retries < 20)
      {
        m_pendingVulkanImage.active = true;
        return OUTPUT_IMAGE_PENDING;
      }
      CLog::Log(LOGWARNING,
                "MediaCodec Vulkan ImageReader timed out after {} retries ({} ms); dropping frame and resyncing",
                m_pendingVulkanImage.retries, elapsedMs);
      const bool wasEos = m_pendingVulkanImage.endOfStream;
      m_pendingVulkanImage = {};
      ++m_vulkanReaderGeneration;
      m_vulkanVideoBufferPool->DiscardPendingImages();
      return wasEos ? -1 : 0;
    }

    if (status != AMEDIA_OK || !image)
    {
      CLog::Log(LOGERROR, "MediaCodec Vulkan ImageReader acquire failed: {}", status);
      m_pendingVulkanImage = {};
      m_state = MEDIACODEC_STATE_ERROR;
      return -2;
    }

    // AImageReader timestamps are monotonic nanoseconds; MediaCodec reports
    // presentation timestamps in microseconds. Drain stale late images if needed.
    const int64_t expectedTimestampNs =
        m_pendingVulkanImage.codecPtsUs == AV_NOPTS_VALUE ? -1 : m_pendingVulkanImage.codecPtsUs * 1000;
    if (expectedTimestampNs >= 0 && imageTimestampNs < expectedTimestampNs - 2'000'000)
    {
      AImage_delete(image);
      image = nullptr;
      for (int drain = 0; drain < 4; ++drain)
      {
        const auto dStatus = m_vulkanVideoBufferPool->GetReader()->AcquireNextImage(
            &image, imageTimestampNs, std::chrono::milliseconds(5));
        if (dStatus == AMEDIA_IMGREADER_NO_BUFFER_AVAILABLE || !image)
        {
          m_pendingVulkanImage.active = true;
          return OUTPUT_IMAGE_PENDING;
        }
        if (dStatus != AMEDIA_OK)
        {
          CLog::Log(LOGERROR, "MediaCodec Vulkan ImageReader resync acquire failed: {}", dStatus);
          m_pendingVulkanImage = {};
          m_state = MEDIACODEC_STATE_ERROR;
          return -2;
        }
        if (imageTimestampNs >= expectedTimestampNs - 2'000'000)
          break;
        AImage_delete(image);
        image = nullptr;
      }
    }

    if (!image)
    {
      m_pendingVulkanImage.active = true;
      return OUTPUT_IMAGE_PENDING;
    }

    if (expectedTimestampNs < 0 || std::llabs(imageTimestampNs - expectedTimestampNs) > 2'000'000)
    {
      AImage_delete(image);
      CLog::Log(LOGWARNING,
                "MediaCodec Vulkan PTS mismatch: codec={}ns image={}ns; dropping frame",
                expectedTimestampNs, imageTimestampNs);
      const bool wasEos = m_pendingVulkanImage.endOfStream;
      m_pendingVulkanImage = {};
      return wasEos ? -1 : 0;
    }

    if (m_pendingVulkanImage.retries > 0)
    {
      const auto recoveredMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now() - m_pendingVulkanImage.releasedAt)
                                   .count();
      CLog::Log(LOGINFO, "MediaCodec Vulkan ImageReader recovered after {} retries ({} ms)",
                m_pendingVulkanImage.retries, recoveredMs);
    }

    const bool collectWallSample = m_pendingVulkanImage.collectWallSample;
    const bool wasEos = m_pendingVulkanImage.endOfStream;
    m_pendingVulkanImage = {};

    auto* vulkanBuffer = static_cast<CMediaCodecVulkanVideoBuffer*>(m_vulkanVideoBufferPool->Get());
    if (!vulkanBuffer)
    {
      AImage_delete(image);
      CLog::Log(LOGERROR, "MediaCodec Vulkan output ring is exhausted");
      m_state = MEDIACODEC_STATE_ERROR;
      return -2;
    }

    std::string processError;
    const auto processStart = std::chrono::steady_clock::now();
    const auto processResult = m_vulkanVideoBufferPool->Process(*vulkanBuffer, image, processError);
    const auto processNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - processStart)
                               .count();
    if (collectWallSample && m_vulkanProcessSubmitWaitWallNs.size() < 2048)
      m_vulkanProcessSubmitWaitWallNs.push_back(static_cast<uint64_t>(processNs));
    if (processResult != CMediaCodecVulkanProcessor::ProcessResult::InputRetained &&
        processResult != CMediaCodecVulkanProcessor::ProcessResult::CompleteAsync)
      AImage_delete(image);
    if (processResult != CMediaCodecVulkanProcessor::ProcessResult::Complete &&
        processResult != CMediaCodecVulkanProcessor::ProcessResult::CompleteAsync)
    {
      vulkanBuffer->Release();
      CLog::Log(LOGERROR, "MediaCodec Vulkan frame processing failed: {}", processError);
      m_state = MEDIACODEC_STATE_ERROR;
      return -2;
    }
    m_videobuffer.videoBuffer = vulkanBuffer;
    const int curEffContent = m_vulkanVideoBufferPool->GetEffectiveContentMode();
    if (curEffContent != m_lastVulkanEffectiveContentMode)
    {
      m_lastVulkanEffectiveContentMode = curEffContent;
      UpdateAdvancedUpscalerPreset();
    }
    if (wasEos)
      m_state = MEDIACODEC_STATE_ENDOFSTREAM;
    return 1;
  };

  if (m_useVulkanVideoPath && m_pendingVulkanImage.active && m_vulkanVideoBufferPool)
  {
    if (drop)
    {
      AImage* stale = nullptr;
      int64_t ts = 0;
      if (m_vulkanVideoBufferPool->GetReader()->AcquireNextImage(
              &stale, ts, std::chrono::milliseconds(1)) == AMEDIA_OK &&
          stale)
        AImage_delete(stale);
      const bool wasEos = m_pendingVulkanImage.endOfStream;
      m_pendingVulkanImage = {};
      return wasEos ? -1 : 0;
    }
    if (m_videobuffer.videoBuffer)
    {
      m_videobuffer.videoBuffer->Release();
      m_releasedPreviousVideoBuffer = true;
      m_videobuffer.videoBuffer = nullptr;
    }
    m_videobuffer.dts = DVD_NOPTS_VALUE;
    m_videobuffer.pts = m_pendingVulkanImage.displayPts;
    return acquireAndProcessPendingVulkan();
  }
#endif

  CJNIMediaCodecBufferInfo bufferInfo;

  ssize_t index = m_codec->dequeueOutputBuffer(bufferInfo, timeout_us);
  if (xbmc_jnienv()->ExceptionCheck())
  {
    xbmc_jnienv()->ExceptionDescribe();
    xbmc_jnienv()->ExceptionClear();
    CLog::Log(LOGERROR,
              "CDVDVideoCodecAndroidMediaCodec:GetOutputPicture dequeueOutputBuffer failed");
    return -2;
  }

  if (index >= 0)
  {
    const int flags = bufferInfo.flags();
    bool endOfStreamFrame = false;
    if (flags & CJNIMediaCodec::BUFFER_FLAG_END_OF_STREAM)
    {
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
      if (m_useVulkanVideoPath && bufferInfo.size() > 0)
        endOfStreamFrame = true;
      else
#endif
      {
        CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec:: BUFFER_FLAG_END_OF_STREAM");
        m_codec->releaseOutputBuffer(index, false);
        if (xbmc_jnienv()->ExceptionCheck())
        {
          xbmc_jnienv()->ExceptionDescribe();
          xbmc_jnienv()->ExceptionClear();
          CLog::Log(
              LOGERROR,
              "CDVDVideoCodecAndroidMediaCodec::GetOutputPicture: releaseOutputBuffer (eof) failed");
        }
        m_state = MEDIACODEC_STATE_ENDOFSTREAM;
        return -1;
      }
    }

    if (drop)
    {
      m_codec->releaseOutputBuffer(index, false);
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
        CLog::Log(
            LOGERROR,
            "CDVDVideoCodecAndroidMediaCodec::GetOutputPicture: releaseOutputBuffer (drop) failed");
        return -2;
      }
      return endOfStreamFrame ? -1 : 0;
    }

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
    if (m_useVulkanVideoPath &&
        m_vulkanOutputFormatState != VulkanOutputFormatState::Validated)
    {
      m_codec->releaseOutputBuffer(index, false);
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionDescribe();
        xbmc_jnienv()->ExceptionClear();
      }
      CLog::Log(LOGERROR,
                "MediaCodec Vulkan rejected output buffer before validated format (state={} size={} flags={})",
                m_vulkanOutputFormatState == VulkanOutputFormatState::Unknown ? "unknown"
                                                                               : "rejected",
                bufferInfo.size(), flags);
      m_state = MEDIACODEC_STATE_ERROR;
      return -2;
    }
#endif

    int64_t pts = bufferInfo.presentationTimeUs();
    m_videobuffer.dts = DVD_NOPTS_VALUE;
    m_videobuffer.pts = DVD_NOPTS_VALUE;
    if (pts != AV_NOPTS_VALUE)
    {
      m_videobuffer.pts = pts;
      m_videobuffer.pts += m_dtsShift;
      if (m_lastPTS >= 0 && pts > m_lastPTS)
        m_OutputDuration += pts - m_lastPTS;
      m_lastPTS = pts;
    }

    if (m_videobuffer.videoBuffer)
    {
      m_videobuffer.videoBuffer->Release();
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
      m_releasedPreviousVideoBuffer = true;
#endif
      m_videobuffer.videoBuffer = nullptr;
    }

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
    if (m_useVulkanVideoPath)
    {
      if (m_vulkanPresetDirty.exchange(false, std::memory_order_relaxed) ||
          (m_vulkanTimingFrames > 0 && (m_vulkanTimingFrames % 30) == 0))
        UpdateAdvancedUpscalerPreset();
      const bool collectWallSample = m_vulkanTimingFrames >= 120;
      ++m_vulkanTimingFrames;
      m_codec->releaseOutputBuffer(index, true);
      if (xbmc_jnienv()->ExceptionCheck())
      {
        xbmc_jnienv()->ExceptionClear();
        CLog::Log(LOGERROR, "MediaCodec Vulkan output release failed");
        return -2;
      }

      m_pendingVulkanImage = {true,
                              pts,
                              m_videobuffer.pts,
                              endOfStreamFrame,
                              collectWallSample,
                              m_vulkanReaderGeneration,
                              std::chrono::steady_clock::now(),
                              0};
      return acquireAndProcessPendingVulkan();
    }
    else
#endif
    {
    m_videobuffer.videoBuffer = m_videoBufferPool->Get();
    static_cast<CMediaCodecVideoBuffer*>(m_videobuffer.videoBuffer)->Set(index, m_textureId,  m_surfaceTexture, m_frameAvailable, m_jnivideoview);
    }

    if (endOfStreamFrame)
      m_state = MEDIACODEC_STATE_ENDOFSTREAM;
    rtn = 1;
  }
  else if (index == CJNIMediaCodec::INFO_OUTPUT_FORMAT_CHANGED)
  {
    CJNIMediaFormat mediaformat = m_codec->getOutputFormat();
    if (xbmc_jnienv()->ExceptionCheck())
    {
      xbmc_jnienv()->ExceptionDescribe();
      xbmc_jnienv()->ExceptionClear();
      CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::GetOutputPicture(INFO_OUTPUT_FORMAT_CHANGED) ExceptionCheck: getOutputBuffers");
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
      if (m_useVulkanVideoPath)
      {
        m_vulkanOutputFormatState = VulkanOutputFormatState::Rejected;
        m_state = MEDIACODEC_STATE_ERROR;
        return -2;
      }
#endif
    }
    else
    {
      ConfigureOutputFormat(mediaformat);
#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
      if (m_useVulkanVideoPath &&
          m_vulkanOutputFormatState != VulkanOutputFormatState::Validated)
      {
        CLog::Log(LOGERROR, "MediaCodec output format changed outside Vulkan YUV path contract");
        m_state = MEDIACODEC_STATE_ERROR;
        return -2;
      }
#endif
    }
  }
  else if (index == CJNIMediaCodec::INFO_TRY_AGAIN_LATER ||
           index == CJNIMediaCodec::INFO_OUTPUT_BUFFERS_CHANGED)
  {
    // ignore
    rtn = 0;
  }
  else
  {
    // we should never get here
    CLog::Log(LOGERROR, "CDVDVideoCodecAndroidMediaCodec::GetOutputPicture unknown index({})",
              index);
    rtn = -2;
  }

  return rtn;
}

void CDVDVideoCodecAndroidMediaCodec::ConfigureOutputFormat(CJNIMediaFormat& mediaformat,
                                                            bool provisional)
{
  int width       = 0;
  int height      = 0;
  int stride      = 0;
  int slice_height= 0;
  int color_format= 0;
  int crop_left   = 0;
  int crop_top    = 0;
  int crop_right  = 0;
  int crop_bottom = 0;
  int disp_width = 0;
  int disp_height = 0;

  if (mediaformat.containsKey(CJNIMediaFormat::KEY_WIDTH))
    width = mediaformat.getInteger(CJNIMediaFormat::KEY_WIDTH);
  if (mediaformat.containsKey(CJNIMediaFormat::KEY_HEIGHT))
    height = mediaformat.getInteger(CJNIMediaFormat::KEY_HEIGHT);
  if (mediaformat.containsKey(CJNIMediaFormat::KEY_COLOR_FORMAT))
    color_format = mediaformat.getInteger(CJNIMediaFormat::KEY_COLOR_FORMAT);
  if (mediaformat.containsKey(CJNIMediaFormat::KEY_STRIDE))
    stride = mediaformat.getInteger(CJNIMediaFormat::KEY_STRIDE);
  if (mediaformat.containsKey(CJNIMediaFormat::KEY_SLICE_HEIGHT))
    slice_height = mediaformat.getInteger(CJNIMediaFormat::KEY_SLICE_HEIGHT);

  // Use the crop keys directly instead of the constants defined in the MediaFormat class.
  // These constants were formally introduced in API 33, but they had already been used
  // directly in previous versions.
  if (mediaformat.containsKey("crop-left"))
    crop_left = mediaformat.getInteger("crop-left");
  if (mediaformat.containsKey("crop-top"))
    crop_top = mediaformat.getInteger("crop-top");
  if (mediaformat.containsKey("crop-right"))
    crop_right = mediaformat.getInteger("crop-right");
  if (mediaformat.containsKey("crop-bottom"))
    crop_bottom = mediaformat.getInteger("crop-bottom");

  // Note: These properties are not documented in the Android SDK but
  // are available in the MediaFormat object.
  // This is how it's done in ffmpeg too.
  if (mediaformat.containsKey("display-width"))
    disp_width = mediaformat.getInteger("display-width");
  if (mediaformat.containsKey("display-height"))
    disp_height = mediaformat.getInteger("display-height");

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  if (m_useVulkanVideoPath)
  {
    constexpr int colorStandardUnspecified = 0;
    constexpr int colorStandardBt601Pal = 2;
    constexpr int colorStandardBt601Ntsc = 4;
    constexpr int colorRangeUnspecified = 0;
    constexpr int colorTransferUnspecified = 0;

    const bool standardPresent = mediaformat.containsKey(CJNIMediaFormat::KEY_COLOR_STANDARD);
    const bool rangePresent = mediaformat.containsKey(CJNIMediaFormat::KEY_COLOR_RANGE);
    const bool transferPresent = mediaformat.containsKey(CJNIMediaFormat::KEY_COLOR_TRANSFER);
    const int standard = standardPresent
                             ? mediaformat.getInteger(CJNIMediaFormat::KEY_COLOR_STANDARD)
                             : -1;
    const int range = rangePresent ? mediaformat.getInteger(CJNIMediaFormat::KEY_COLOR_RANGE) : -1;
    const int transfer = transferPresent
                             ? mediaformat.getInteger(CJNIMediaFormat::KEY_COLOR_TRANSFER)
                             : -1;

    const bool is4kNative = (m_hints.width > 1920 || m_hints.height > 1080);
    CMediaCodecVulkanProcessor::ColorParams colorParams{};
    bool standardOk = false;
    if (standardPresent && standard != colorStandardUnspecified)
    {
      standardOk = standard == CJNIMediaFormat::COLOR_STANDARD_BT709 ||
                   standard == colorStandardBt601Pal || standard == colorStandardBt601Ntsc ||
                   (is4kNative && standard == CJNIMediaFormat::COLOR_STANDARD_BT2020);
      colorParams.bt2020 = (standard == CJNIMediaFormat::COLOR_STANDARD_BT2020);
      colorParams.bt601 =
          standard == colorStandardBt601Pal || standard == colorStandardBt601Ntsc;
    }
    else
    {
      standardOk = m_hints.colorSpace == AVCOL_SPC_BT709 ||
                   m_hints.colorSpace == AVCOL_SPC_SMPTE170M ||
                   m_hints.colorSpace == AVCOL_SPC_BT470BG ||
                   m_hints.colorSpace == AVCOL_SPC_UNSPECIFIED ||
                   (is4kNative && (m_hints.colorSpace == AVCOL_SPC_BT2020_NCL ||
                                   m_hints.colorSpace == AVCOL_SPC_BT2020_CL));
      colorParams.bt2020 = m_hints.colorSpace == AVCOL_SPC_BT2020_NCL ||
                           m_hints.colorSpace == AVCOL_SPC_BT2020_CL;
      colorParams.bt601 =
          !colorParams.bt2020 &&
          (m_hints.colorSpace == AVCOL_SPC_SMPTE170M || m_hints.colorSpace == AVCOL_SPC_BT470BG ||
           (m_hints.colorSpace == AVCOL_SPC_UNSPECIFIED && m_hints.height < 720 &&
            m_hints.width <= 720));
    }

    bool rangeOk = false;
    if (rangePresent && range != colorRangeUnspecified)
    {
      rangeOk = range == CJNIMediaFormat::COLOR_RANGE_LIMITED ||
                range == CJNIMediaFormat::COLOR_RANGE_FULL;
      colorParams.fullRange = range == CJNIMediaFormat::COLOR_RANGE_FULL;
    }
    else
    {
      rangeOk = m_hints.colorRange == AVCOL_RANGE_MPEG ||
                m_hints.colorRange == AVCOL_RANGE_JPEG ||
                m_hints.colorRange == AVCOL_RANGE_UNSPECIFIED;
      colorParams.fullRange = m_hints.colorRange == AVCOL_RANGE_JPEG;
    }

    bool transferOk = false;
    if (transferPresent && transfer != colorTransferUnspecified)
    {
      transferOk = transfer == CJNIMediaFormat::COLOR_TRANSFER_SDR_VIDEO ||
                   (is4kNative && (transfer == CJNIMediaFormat::COLOR_TRANSFER_ST2084 ||
                                   transfer == CJNIMediaFormat::COLOR_TRANSFER_HLG));
      colorParams.isHdr = transfer == CJNIMediaFormat::COLOR_TRANSFER_ST2084 ||
                          transfer == CJNIMediaFormat::COLOR_TRANSFER_HLG;
    }
    else
    {
      transferOk = m_hints.colorTransferCharacteristic == AVCOL_TRC_BT709 ||
                   m_hints.colorTransferCharacteristic == AVCOL_TRC_SMPTE170M ||
                   m_hints.colorTransferCharacteristic == AVCOL_TRC_UNSPECIFIED ||
                   (is4kNative &&
                    (m_hints.colorTransferCharacteristic == AVCOL_TRC_SMPTE2084 ||
                     m_hints.colorTransferCharacteristic == AVCOL_TRC_ARIB_STD_B67));
      colorParams.isHdr = m_hints.hdrType == StreamHdrType::HDR_TYPE_HDR10 ||
                          m_hints.hdrType == StreamHdrType::HDR_TYPE_HLG ||
                          m_hints.colorTransferCharacteristic == AVCOL_TRC_SMPTE2084 ||
                          m_hints.colorTransferCharacteristic == AVCOL_TRC_ARIB_STD_B67;
    }

    const bool colorsMatch = standardOk && rangeOk && transferOk;
    const int effectiveCropRight = crop_right != 0 ? crop_right : width - 1;
    const int effectiveCropBottom = crop_bottom != 0 ? crop_bottom : height - 1;
    const int effectiveWidth = effectiveCropRight + 1 - crop_left;
    const int effectiveHeight = effectiveCropBottom + 1 - crop_top;
    const int maxW = is4kNative ? 4096 : 1920;
    const int maxH = is4kNative ? 2160 : 1080;
    const bool fullFrame = crop_left == 0 && crop_top == 0 &&
                           effectiveWidth == m_hints.width && effectiveHeight == m_hints.height &&
                           effectiveWidth <= maxW && effectiveHeight <= maxH;
    const bool contractMatches = colorsMatch && fullFrame && !m_hints.interlaced &&
                                 (m_hints.bitdepth == 8 || m_hints.bitdepth == 10);
    if (contractMatches && m_vulkanVideoBufferPool)
      m_vulkanVideoBufferPool->SetColorParams(colorParams);

    if (!provisional)
      m_vulkanOutputFormatState = contractMatches ? VulkanOutputFormatState::Validated
                                                 : VulkanOutputFormatState::Rejected;

    CLog::Log(provisional ? LOGWARNING : (contractMatches ? LOGINFO : LOGERROR),
              "MediaCodec Vulkan output format phase={} state={} size={}x{} crop={},{},{},{} "
              "effective={}x{} colorFormat={} standard={}/{} range={}/{} transfer={}/{} "
              "bt601={} fullRange={} fullFrame={} match={}",
              provisional ? "initial-provisional" : "format-change",
              provisional ? (m_vulkanOutputFormatState == VulkanOutputFormatState::Validated
                                 ? "validated-retained"
                                 : (m_vulkanOutputFormatState == VulkanOutputFormatState::Rejected
                                        ? "rejected-retained"
                                        : "unknown"))
                          : (contractMatches ? "validated" : "rejected"),
              width, height, crop_left, crop_top, crop_right, crop_bottom, effectiveWidth,
              effectiveHeight, color_format, standardPresent, standard, rangePresent, range,
              transferPresent, transfer, colorParams.bt601, colorParams.fullRange, fullFrame,
              contractMatches);
  }
#endif

  if (!crop_right)
    crop_right = width-1;
  if (!crop_bottom)
    crop_bottom = height-1;

  // clear any jni exceptions
  if (xbmc_jnienv()->ExceptionCheck())
    xbmc_jnienv()->ExceptionClear();

  if (CServiceBroker::GetLogging().CanLogComponent(LOGVIDEO))
  {
    CLog::Log(LOGDEBUG,
              "CDVDVideoCodecAndroidMediaCodec:: "
              "width({}), height({}), stride({}), slice-height({}), color-format({})",
              width, height, stride, slice_height, color_format);
    CLog::Log(LOGDEBUG,
              "CDVDVideoCodecAndroidMediaCodec:: "
              "crop-left({}), crop-top({}), crop-right({}), crop-bottom({})",
              crop_left, crop_top, crop_right, crop_bottom);

    if (m_render_surface)
      CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec:: Multi-Surface Rendering");
    else
      CLog::Log(LOGDEBUG, "CDVDVideoCodecAndroidMediaCodec:: Direct Surface Rendering");
  }

  if (crop_right)
    width = crop_right  + 1 - crop_left;
  if (crop_bottom)
    height = crop_bottom + 1 - crop_top;

  m_videobuffer.iDisplayWidth  = m_videobuffer.iWidth  = width;
  m_videobuffer.iDisplayHeight = m_videobuffer.iHeight = height;

  if (disp_width > 0 && disp_height > 0 && !m_hints.forced_aspect)
  {
    m_hints.aspect = static_cast<double>(disp_width) / static_cast<double>(disp_height);
  }

  if (m_hints.aspect > 1.0 && !m_hints.forced_aspect)
  {
    m_videobuffer.iDisplayWidth  = ((int)lrint(m_videobuffer.iHeight * m_hints.aspect)) & ~3;
    if (m_videobuffer.iDisplayWidth > m_videobuffer.iWidth)
    {
      m_videobuffer.iDisplayWidth  = m_videobuffer.iWidth;
      m_videobuffer.iDisplayHeight = ((int)lrint(m_videobuffer.iWidth / m_hints.aspect)) & ~3;
    }
  }

  m_videobuffer.hdrType = m_hints.hdrType;
  m_videobuffer.color_space = m_hints.colorSpace;
  m_videobuffer.color_primaries = m_hints.colorPrimaries;
  m_videobuffer.color_transfer = m_hints.colorTransferCharacteristic;
}

void CDVDVideoCodecAndroidMediaCodec::CallbackInitSurfaceTexture(void *userdata)
{
  CDVDVideoCodecAndroidMediaCodec *ctx = static_cast<CDVDVideoCodecAndroidMediaCodec*>(userdata);
  ctx->InitSurfaceTexture();
}

void CDVDVideoCodecAndroidMediaCodec::InitSurfaceTexture(void)
{
  if (m_render_surface)
    return;

  // We MUST create the GLES texture on the main thread
  // to match where the valid GLES context is located.
  // It would be nice to move this out of here, we would need
  // to create/fetch/create from g_RenderManager. But g_RenderManager
  // does not know we are using MediaCodec until Configure and we
  // we need m_surfaceTexture valid before then. Chicken, meet Egg.
  if (CServiceBroker::GetAppMessenger()->IsProcessThread())
  {
    // localize GLuint so we do not spew gles includes in our header
    GLuint texture_id;

    glGenTextures(1, &texture_id);
    glBindTexture(  GL_TEXTURE_EXTERNAL_OES, texture_id);
    glTexParameterf(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameterf(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameterf(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameterf(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindTexture(  GL_TEXTURE_EXTERNAL_OES, 0);
    m_textureId = texture_id;

    m_surfaceTexture = std::make_shared<CJNISurfaceTexture>(m_textureId);
    // hook the surfaceTexture OnFrameAvailable callback
    m_frameAvailable = std::make_shared<CDVDMediaCodecOnFrameAvailable>(m_surfaceTexture);
    m_jnivideosurface = CJNISurface(*m_surfaceTexture);
  }
  else
  {
    ThreadMessageCallback callbackData;
    callbackData.callback = &CallbackInitSurfaceTexture;
    callbackData.userptr  = (void*)this;

    // wait for it.
    CServiceBroker::GetAppMessenger()->SendMsg(TMSG_CALLBACK, -1, -1,
                                               static_cast<void*>(&callbackData));
  }
}

void CDVDVideoCodecAndroidMediaCodec::ReleaseSurfaceTexture(void)
{
  if (m_render_surface)
    return;

  // it is safe to delete here even though these items
  // were created in the main thread instance
  m_jnivideosurface = CJNISurface(jni::jhobject(NULL));
  m_frameAvailable.reset();
  m_surfaceTexture.reset();

  if (m_textureId > 0)
  {
    GLuint texture_id = m_textureId;
    glDeleteTextures(1, &texture_id);
    m_textureId = 0;
  }
}

void CDVDVideoCodecAndroidMediaCodec::UpdateFpsDuration()
{
  if (m_hints.fpsrate > 0 && m_hints.fpsscale > 0)
    m_fpsDuration = static_cast<uint32_t>(static_cast<uint64_t>(DVD_TIME_BASE) * m_hints.fpsscale /  m_hints.fpsrate);
  else
    m_fpsDuration = 1;

  m_processInfo.SetVideoFps(static_cast<float>(m_hints.fpsrate) / m_hints.fpsscale);

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  if (m_useVulkanVideoPath)
    UpdateAdvancedUpscalerPreset();
#endif

  CLog::Log(LOGDEBUG,
            "CDVDVideoCodecAndroidMediaCodec::UpdateFpsDuration fpsRate:{} fpsscale:{}, fpsDur:{}",
            m_hints.fpsrate, m_hints.fpsscale, m_fpsDuration);
}

#if defined(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
bool CDVDVideoCodecAndroidMediaCodec::IsVulkanVideoPathEligible() const
{
  // Dolby Vision requires NVIDIA's dedicated Surface decoder path to preserve RPU/EL.
  if (m_hints.hdrType == StreamHdrType::HDR_TYPE_DOLBYVISION || m_mime == "video/dolby-vision")
    return false;

  const bool is4kNative = (m_hints.width > 1920 || m_hints.height > 1080);
  const bool supportedColorSpace =
      m_hints.colorSpace == AVCOL_SPC_BT709 || m_hints.colorSpace == AVCOL_SPC_SMPTE170M ||
      m_hints.colorSpace == AVCOL_SPC_BT470BG || m_hints.colorSpace == AVCOL_SPC_UNSPECIFIED ||
      (is4kNative && (m_hints.colorSpace == AVCOL_SPC_BT2020_NCL ||
                      m_hints.colorSpace == AVCOL_SPC_BT2020_CL));
  const bool supportedColorRange = m_hints.colorRange == AVCOL_RANGE_MPEG ||
                                   m_hints.colorRange == AVCOL_RANGE_JPEG ||
                                   m_hints.colorRange == AVCOL_RANGE_UNSPECIFIED;
  const bool supportedTransfer =
      m_hints.colorTransferCharacteristic == AVCOL_TRC_BT709 ||
      m_hints.colorTransferCharacteristic == AVCOL_TRC_SMPTE170M ||
      m_hints.colorTransferCharacteristic == AVCOL_TRC_UNSPECIFIED ||
      (is4kNative && (m_hints.colorTransferCharacteristic == AVCOL_TRC_SMPTE2084 ||
                      m_hints.colorTransferCharacteristic == AVCOL_TRC_ARIB_STD_B67));
  const bool supportedHdr =
      is4kNative ? (m_hints.hdrType == StreamHdrType::HDR_TYPE_NONE ||
                    m_hints.hdrType == StreamHdrType::HDR_TYPE_HDR10 ||
                    m_hints.hdrType == StreamHdrType::HDR_TYPE_HLG)
                 : (m_hints.hdrType == StreamHdrType::HDR_TYPE_NONE &&
                    !m_hints.masteringMetadata && !m_hints.contentLightMetadata);

  if (auto* winSystem = CServiceBroker::GetWinSystem())
  {
    std::unique_lock<CCriticalSection> lock(winSystem->GetGfxContext());
    const RESOLUTION_INFO res = winSystem->GetGfxContext().GetResInfo();
    lock.unlock();
    if (res.iScreenWidth > 0 && res.iScreenHeight > 0)
    {
      const bool displayTooSmall =
          is4kNative ? (res.iScreenWidth < m_hints.width || res.iScreenHeight < m_hints.height)
                     : (res.iScreenWidth <= m_hints.width || res.iScreenHeight <= m_hints.height);
      // Allow explicit Vulkan tests to exercise the upscaler on a smaller display.
      if (displayTooSmall && (is4kNative || m_videoPathRequest != "vulkan"))
      {
        CLog::Log(LOGINFO,
                  "CDVDVideoCodecAndroidMediaCodec: bypassing Vulkan path because display "
                  "output ({}x{}) is too small for video ({}x{})",
                  res.iScreenWidth, res.iScreenHeight, m_hints.width, m_hints.height);
        return false;
      }
    }
  }
  const int maxW = is4kNative ? 4096 : 1920;
  const int maxH = is4kNative ? 2160 : 1080;
  return !m_needSecureDecoder && !m_hints.cryptoSession && m_hints.width >= 64 &&
         m_hints.width <= maxW && m_hints.height >= 64 && m_hints.height <= maxH &&
         (m_hints.width & 1) == 0 && (m_hints.height & 1) == 0 && !m_hints.interlaced &&
         (m_hints.bitdepth == 8 || m_hints.bitdepth == 10) && m_hints.orientation == 0 &&
         supportedColorRange && supportedColorSpace && supportedTransfer && supportedHdr;
}

void CDVDVideoCodecAndroidMediaCodec::UpdateAdvancedUpscalerPreset()
{
  if (!m_useVulkanVideoPath || !m_vulkanVideoBufferPool)
    return;

  float fps = 0.0f;
  if (m_hints.fpsrate > 0 && m_hints.fpsscale > 0)
    fps = static_cast<float>(m_hints.fpsrate) / static_cast<float>(m_hints.fpsscale);
  else
    fps = m_processInfo.GetVideoFps();

  const auto settings = CServiceBroker::GetSettingsComponent()->GetSettings();
  const auto rawPreset = static_cast<EADVANCEDUPSCALERPRESET>(
      settings ? settings->GetInt(CSettings::SETTING_VIDEOPLAYER_ADVANCEDUPSCALERPRESET)
               : VS_ADVANCEDUPSCALER_AUTO);
  const EADVANCEDUPSCALERPRESET effectivePreset = ResolveAdvancedUpscalerPreset(rawPreset, fps);
  int qualityTier = 0;
  const char* effectiveName = "Normal";
  if (effectivePreset == VS_ADVANCEDUPSCALER_EXTRA_HIGH)
  {
    qualityTier = 2;
    effectiveName = "Extra High";
  }
  else if (effectivePreset == VS_ADVANCEDUPSCALER_HIGH)
  {
    qualityTier = 1;
    effectiveName = "High";
  }
  m_vulkanVideoBufferPool->SetQualityTier(rawPreset == VS_ADVANCEDUPSCALER_NATIVE ? -1 : qualityTier);
  m_vulkanVideoBufferPool->SetAutoFallbackEnabled(rawPreset == VS_ADVANCEDUPSCALER_AUTO);
  if (fps > 1.0f)
    m_vulkanVideoBufferPool->SetFrameBudgetMs(1000.0f / fps);

  const auto rawMode = static_cast<EADVANCEDUPSCALERMODE>(
      settings ? settings->GetInt(CSettings::SETTING_VIDEOPLAYER_ADVANCEDUPSCALERMODE)
               : VS_ADVANCEDUPSCALERMODE_AUTO);
  m_vulkanVideoBufferPool->SetContentMode(static_cast<int>(rawMode));
  const int effContent = m_vulkanVideoBufferPool->GetEffectiveContentMode();
  m_lastVulkanEffectiveContentMode = effContent;
  const char* contentName = (effContent == VS_ADVANCEDUPSCALERMODE_MOVIE) ? "Live-Action" : "Anime";

  const auto fallback = m_vulkanVideoBufferPool->GetAdaptiveFallback();
  const char* hdrLabel =
      (m_hints.hdrType == StreamHdrType::HDR_TYPE_HDR10 ||
       m_hints.colorTransferCharacteristic == AVCOL_TRC_SMPTE2084)
          ? "HDR10"
          : ((m_hints.hdrType == StreamHdrType::HDR_TYPE_HLG ||
              m_hints.colorTransferCharacteristic == AVCOL_TRC_ARIB_STD_B67)
                 ? "HLG"
                 : "SDR");
  m_processInfo.SetVideoPixelFormat(std::string("Vulkan 10-bit (") + hdrLabel + ")");

  if (rawPreset == VS_ADVANCEDUPSCALER_NATIVE)
  {
    m_processInfo.SetVideoUpscaler("Native Passthrough");
    return;
  }

  if (m_hints.width > 1920 || m_hints.height > 1080)
  {
    m_processInfo.SetVideoUpscaler("4K Clean");
    return;
  }

  m_processInfo.SetVideoUpscaler(CMediaCodecVulkanProcessor::FormatUpscalerLabel(
      rawPreset == VS_ADVANCEDUPSCALER_AUTO, effectiveName, qualityTier, effContent, fallback));

  CLog::Log(LOGINFO,
            "CDVDVideoCodecAndroidMediaCodec: Advanced upscaler preset raw={} effective={} mode={}({}) fps={:.3f}",
            static_cast<int>(rawPreset), effectiveName, static_cast<int>(rawMode), contentName, fps);
}

void CDVDVideoCodecAndroidMediaCodec::OnSettingChanged(
    const std::shared_ptr<const CSetting>& setting)
{
  if (!setting)
    return;
  if (setting->GetId() == CSettings::SETTING_VIDEOPLAYER_ADVANCEDUPSCALERPRESET ||
      setting->GetId() == CSettings::SETTING_VIDEOPLAYER_ADVANCEDUPSCALERMODE)
    m_vulkanPresetDirty.store(true, std::memory_order_relaxed);
}
#endif

void CDVDVideoCodecAndroidMediaCodec::surfaceChanged(CJNISurfaceHolder holder, int format, int width, int height)
{
}

void CDVDVideoCodecAndroidMediaCodec::surfaceCreated(CJNISurfaceHolder holder)
{
  if (m_state == MEDIACODEC_STATE_STOPPED)
  {
    ConfigureMediaCodec();
  }
}

void CDVDVideoCodecAndroidMediaCodec::surfaceDestroyed(CJNISurfaceHolder holder)
{
  if (m_state != MEDIACODEC_STATE_STOPPED && m_state != MEDIACODEC_STATE_UNINITIALIZED)
  {
    m_state = MEDIACODEC_STATE_STOPPED;
    if (m_jnivideosurface)
      m_jnivideosurface.release();
    m_codec->stop();
    xbmc_jnienv()->ExceptionClear();
  }
}
