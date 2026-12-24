/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#include "RendererMediaCodecVulkan.h"
#include "MediaCodecVulkanTrace.h"

#include "../RenderFactory.h"
#include "ServiceBroker.h"
#include "guilib/GUIComponent.h"
#include "guilib/GUIWindow.h"
#include "guilib/GUIWindowManager.h"
#include "guilib/WindowIDs.h"
#include "platform/android/activity/JNIXBMCVideoView.h"
#include "platform/android/activity/XBMCApp.h"
#include "rendering/gles/RenderSystemGLES.h"
#include "settings/Settings.h"
#include "settings/SettingsComponent.h"
#include "utils/GLUtils.h"
#include "utils/log.h"

#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#include <android/hardware_buffer.h>
#include <android/native_window.h>
#include <android/native_window_jni.h>
#include <android/rect.h>
#include <dlfcn.h>
#include <linux/sync_file.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/system_properties.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#include <fmt/format.h>

struct ASurfaceControl;
struct ASurfaceTransaction;
struct ASurfaceTransactionStats;

namespace
{
using GetNativeClientBuffer = EGLClientBuffer (*)(const AHardwareBuffer*);
using CreateImage = EGLImageKHR (*)(EGLDisplay, EGLContext, EGLenum, EGLClientBuffer,
                                     const EGLint*);
using DestroyImage = EGLBoolean (*)(EGLDisplay, EGLImageKHR);
using ImageTargetTexture = void (*)(GLenum, GLeglImageOES);
using CreateSync = EGLSyncKHR (*)(EGLDisplay, EGLenum, const EGLint*);
using DestroySync = EGLBoolean (*)(EGLDisplay, EGLSyncKHR);
using WaitSync = EGLint (*)(EGLDisplay, EGLSyncKHR, EGLint);
using ClientWaitSync = EGLint (*)(EGLDisplay, EGLSyncKHR, EGLint, EGLTimeKHR);

using ASurfaceTransactionOnCompleteFn = void (*)(void*, ASurfaceTransactionStats*);

CMediaCodecVulkanSlotTracker::FenceStatus PollSyncFence(int fd, int timeoutMs)
{
  pollfd pfd{fd, POLLIN, 0};
  const int pr = poll(&pfd, 1, timeoutMs);
  if (pr == 0 || (pr < 0 && errno == EINTR))
    return CMediaCodecVulkanSlotTracker::FenceStatus::Pending;
  if (pr > 0 && (pfd.revents & POLLIN) != 0 &&
      (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) == 0)
    return CMediaCodecVulkanSlotTracker::FenceStatus::Signaled;
  return CMediaCodecVulkanSlotTracker::FenceStatus::Failed;
}

int64_t GetSyncFenceSignalNs(int fd)
{
  sync_file_info info{};
  if (ioctl(fd, SYNC_IOC_FILE_INFO, &info) != 0 || info.status != 1 || !info.num_fences)
    return 0;
  std::vector<sync_fence_info> fences(info.num_fences);
  info.sync_fence_info = reinterpret_cast<uintptr_t>(fences.data());
  if (ioctl(fd, SYNC_IOC_FILE_INFO, &info) != 0)
    return 0;
  uint64_t signalNs = 0;
  for (const auto& fence : fences)
    signalNs = std::max<uint64_t>(signalNs, fence.timestamp_ns);
  return static_cast<int64_t>(signalNs);
}

std::string FormatPresentSamples(std::vector<float>& samples)
{
  if (samples.empty())
    return "n=0";

  std::sort(samples.begin(), samples.end());
  const auto percentile = [&](double p) {
    const auto rank = static_cast<size_t>(std::ceil(p * samples.size()));
    return samples[rank - 1];
  };
  return fmt::format("n={} min={:.2f} p05={:.2f} p50={:.2f} p95={:.2f} max={:.2f}",
                     samples.size(), samples.front(), percentile(0.05), percentile(0.50),
                     percentile(0.95), samples.back());
}

void SetVulkanTimingProperty(const std::string& value)
{
  if (auto* gui = CServiceBroker::GetGUI())
  {
    if (auto* home = gui->GetWindowManager().GetWindow(WINDOW_HOME))
      home->SetProperty("KodiTegra.VulkanTiming", value);
  }
}

void UpdateVulkanTimingProperty(const CMediaCodecVulkanVideoBufferPool& pool, bool force)
{
  static std::chrono::steady_clock::time_point lastUpdate{};
  const auto now = std::chrono::steady_clock::now();
  if (!force && lastUpdate != std::chrono::steady_clock::time_point{} &&
      now - lastUpdate < std::chrono::milliseconds(500))
    return;
  lastUpdate = now;

  const float gpuMs = pool.GetLastGpuTimeMs();
  const float budgetMs = pool.GetFrameBudgetMs();
  const float headroomMs = pool.GetHeadroomMs();
  if (gpuMs <= 0.05f || budgetMs <= 1.0f)
    return;

  const float marginMs = budgetMs - gpuMs;
  std::string text = fmt::format("{:.1f}/{:.1f}ms ({:+.1f})", gpuMs, budgetMs, marginMs);
  if (headroomMs > -999.0f)
    text += fmt::format(" | Buf {:+.0f}ms", headroomMs);
  SetVulkanTimingProperty(text);
}

bool IsOsdOverlayVisible()
{
  if (auto* gui = CServiceBroker::GetGUI())
  {
    const auto& wm = gui->GetWindowManager();
    return wm.HasModalDialog(true) || wm.IsWindowVisible(WINDOW_DIALOG_VIDEO_OSD) ||
           wm.IsWindowVisible(WINDOW_DIALOG_SEEK_BAR) ||
           wm.IsWindowVisible(WINDOW_DIALOG_PLAYER_PROCESS_INFO);
  }
  return false;
}

struct SurfaceControlApi
{
  ASurfaceControl* (*createFromWindow)(ANativeWindow*, const char*){nullptr};
  void (*release)(ASurfaceControl*){nullptr};
  ASurfaceTransaction* (*txCreate)(){nullptr};
  void (*txDelete)(ASurfaceTransaction*){nullptr};
  void (*txApply)(ASurfaceTransaction*){nullptr};
  void (*txSetBuffer)(ASurfaceTransaction*, ASurfaceControl*, AHardwareBuffer*, int){nullptr};
  void (*txSetGeometry)(ASurfaceTransaction*, ASurfaceControl*, const ARect*, const ARect*,
                        int32_t){nullptr};
  void (*txSetVisibility)(ASurfaceTransaction*, ASurfaceControl*, int8_t){nullptr};
  void (*txSetZOrder)(ASurfaceTransaction*, ASurfaceControl*, int32_t){nullptr};
  void (*txSetBufferTransparency)(ASurfaceTransaction*, ASurfaceControl*, int8_t){nullptr};
  void (*txSetOnComplete)(ASurfaceTransaction*, void*, ASurfaceTransactionOnCompleteFn){nullptr};
  int (*statsGetPresentFenceFd)(ASurfaceTransactionStats*){nullptr};
  int64_t (*statsGetLatchTime)(ASurfaceTransactionStats*){nullptr};
  int (*statsGetPrevReleaseFenceFd)(ASurfaceTransactionStats*, ASurfaceControl*){nullptr};
  void (*txSetBufferDataSpace)(ASurfaceTransaction*, ASurfaceControl*, int32_t){nullptr};
  void (*txSetHdrSmpte2086)(ASurfaceTransaction*, ASurfaceControl*,
                            AHdrMetadata_smpte2086*){nullptr};
  void (*txSetHdrCta861_3)(ASurfaceTransaction*, ASurfaceControl*,
                           AHdrMetadata_cta861_3*){nullptr};

  bool Loaded() const
  {
    return createFromWindow && release && txCreate && txDelete && txApply && txSetBuffer &&
           txSetGeometry && txSetVisibility && txSetZOrder && txSetBufferTransparency &&
           txSetOnComplete && statsGetPrevReleaseFenceFd;
  }
};

const SurfaceControlApi& GetSurfaceControlApi()
{
  static SurfaceControlApi api = []() {
    SurfaceControlApi loaded{};
    void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib)
      return loaded;
    auto sym = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
    };
    sym(loaded.createFromWindow, "ASurfaceControl_createFromWindow");
    sym(loaded.release, "ASurfaceControl_release");
    sym(loaded.txCreate, "ASurfaceTransaction_create");
    sym(loaded.txDelete, "ASurfaceTransaction_delete");
    sym(loaded.txApply, "ASurfaceTransaction_apply");
    sym(loaded.txSetBuffer, "ASurfaceTransaction_setBuffer");
    sym(loaded.txSetGeometry, "ASurfaceTransaction_setGeometry");
    sym(loaded.txSetVisibility, "ASurfaceTransaction_setVisibility");
    sym(loaded.txSetZOrder, "ASurfaceTransaction_setZOrder");
    sym(loaded.txSetBufferTransparency, "ASurfaceTransaction_setBufferTransparency");
    sym(loaded.txSetOnComplete, "ASurfaceTransaction_setOnComplete");
    sym(loaded.statsGetPresentFenceFd, "ASurfaceTransactionStats_getPresentFenceFd");
    sym(loaded.statsGetLatchTime, "ASurfaceTransactionStats_getLatchTime");
    sym(loaded.statsGetPrevReleaseFenceFd, "ASurfaceTransactionStats_getPreviousReleaseFenceFd");
    sym(loaded.txSetBufferDataSpace, "ASurfaceTransaction_setBufferDataSpace");
    sym(loaded.txSetHdrSmpte2086, "ASurfaceTransaction_setHdrMetadata_smpte2086");
    sym(loaded.txSetHdrCta861_3, "ASurfaceTransaction_setHdrMetadata_cta861_3");
    return loaded;
  }();
  return api;
}

bool ClearJniException(const char* where)
{
  JNIEnv* env = xbmc_jnienv();
  if (env && env->ExceptionCheck())
  {
    env->ExceptionClear();
    CLog::Log(LOGWARNING, "MediaCodec Vulkan cleared JNI exception in {}", where);
    return true;
  }
  return false;
}
} // namespace

struct CRendererMediaCodecVulkan::SurfaceHolderCallback : public CJNISurfaceHolderCallback
{
  std::atomic<bool> surfaceLost{false};

  void surfaceChanged(CJNISurfaceHolder /*holder*/, int /*format*/, int /*width*/,
                      int /*height*/) override
  {
  }
  void surfaceCreated(CJNISurfaceHolder /*holder*/) override {}
  void surfaceDestroyed(CJNISurfaceHolder /*holder*/) override
  {
    surfaceLost.store(true, std::memory_order_release);
  }
};

struct CRendererMediaCodecVulkan::SurfaceControlState
{
  struct Entry
  {
    CMediaCodecVulkanVideoBuffer* buffer{nullptr};
    CMediaCodecVulkanSlotTracker::Token token{};
    uint64_t serial{0};
    std::shared_ptr<CMediaCodecVulkanVideoBufferPool> pool;
  };
  struct PendingRelease
  {
    Entry entry;
    int releaseFenceFd{-1};
    std::chrono::steady_clock::time_point submittedAt;
    std::chrono::steady_clock::time_point callbackAt;
    std::chrono::steady_clock::time_point queuedAt;
  };

  struct Cookie
  {
    std::shared_ptr<SurfaceControlState> state;
    Entry previous;
    std::chrono::steady_clock::time_point submittedAt;
    int64_t traceFrameId{0};
    int64_t ptsMonotonicUs{0};
    int acquireFenceFd{-1};

    ~Cookie()
    {
      if (acquireFenceFd >= 0)
        close(acquireFenceFd);
    }
  };

  struct PendingPresent
  {
    int fenceFd;
    int64_t frameId;
    int64_t submitUs;
    int64_t latchUs;
    int64_t acquireUs;
    int64_t ptsMonotonicUs;
  };

  std::chrono::steady_clock::time_point presentWindowStart{};
  uint64_t presentWindowSeq{0};
  unsigned int presentSubmissions{0};
  unsigned int presentDroppedSamples{0};
  unsigned int presentNoFence{0};
  unsigned int presentNoTimestamp{0};
  int64_t lastPresentSignalUs{0};
  int64_t lastLatchSignalUs{0};
  unsigned int judderCount{0};
  unsigned int presentIntervalCount{0};
  std::atomic<float> expectedIntervalMs{41.67f};
  std::vector<float> presentMinusPtsMs;
  std::vector<float> latchMinusPtsMs;
  std::vector<float> latchMinusAcquireMs;
  std::vector<float> presentMinusLatchMs;

  void RecordDisplayTime(int64_t sampleUs,
                         bool isPresentFence,
                         int64_t latchUs,
                         int64_t acquireUs,
                         int64_t ptsMonotonicUs)
  {
    if (sampleUs <= 0 || !ptsMonotonicUs)
      return;
    int64_t& lastUs = isPresentFence ? lastPresentSignalUs : lastLatchSignalUs;
    if (sampleUs > lastUs)
    {
      if (lastUs > 0)
      {
        const float dtMs = (sampleUs - lastUs) / 1000.0f;
        if (dtMs < 500.0f)
        {
          ++presentIntervalCount;
          const float expMs = expectedIntervalMs.load(std::memory_order_relaxed);
          const float judderThr = (expMs > 35.0f) ? std::max(58.0f, expMs * 1.45f) : (expMs * 1.45f);
          if (dtMs > judderThr)
            ++judderCount;
        }
      }
      lastUs = sampleUs;
    }
    if (latchUs > 0)
    {
      latchMinusPtsMs.push_back((latchUs - ptsMonotonicUs) / 1000.0f);
      if (acquireUs > 0 && acquireUs <= latchUs)
        latchMinusAcquireMs.push_back((latchUs - acquireUs) / 1000.0f);
    }
  }

  void LogPresentStatsIfDue(bool flush)
  {
    const auto now = std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex);
    if (!presentSubmissions ||
        (!flush && now - presentWindowStart < std::chrono::seconds(60)))
      return;

    ++presentWindowSeq;
    const auto subs = presentSubmissions;
    const auto dropped = presentDroppedSamples;
    const auto noFence = presentNoFence;
    const auto noTs = presentNoTimestamp;
    const auto judder = judderCount;
    const auto intervals = presentIntervalCount;
    auto pmPts = std::move(presentMinusPtsMs);
    auto lmPts = std::move(latchMinusPtsMs);
    auto lmAcq = std::move(latchMinusAcquireMs);
    auto pmLat = std::move(presentMinusLatchMs);
    presentSubmissions = 0;
    presentDroppedSamples = 0;
    presentNoFence = 0;
    presentNoTimestamp = 0;
    judderCount = 0;
    presentIntervalCount = 0;
    presentMinusPtsMs.clear();
    latchMinusPtsMs.clear();
    latchMinusAcquireMs.clear();
    presentMinusLatchMs.clear();
    lock.unlock();

    CLog::Log(LOGINFO,
              "VulkanPresentStats: session={} win={} submitted={} dropped_samples={} "
              "no_fence={} no_ts={} judder={}/{} present_minus_pts_ms[{}] "
              "latch_minus_pts_ms[{}] latch_minus_acquire_ms[{}] present_minus_latch_ms[{}]",
              KODI::VIDEO::VULKAN_TRACE::CurrentSessionId(), presentWindowSeq,
              subs, dropped, noFence, noTs, judder, intervals,
              FormatPresentSamples(pmPts),
              FormatPresentSamples(lmPts),
              FormatPresentSamples(lmAcq),
              FormatPresentSamples(pmLat));
  }

  static void ReleaseEntry(Entry& entry, CMediaCodecVulkanSlotTracker::FenceStatus status)
  {
    if (entry.pool)
    {
      if (status == CMediaCodecVulkanSlotTracker::FenceStatus::Failed)
        CLog::Log(LOGWARNING, "MediaCodec Vulkan SurfaceControl release unconfirmed for slot {}",
                  entry.token.slot);
      entry.pool->CompleteRead(entry.token, entry.serial, status);
    }
    if (entry.buffer)
      entry.buffer->Release();
    entry = {};
  }

  ~SurfaceControlState()
  {
    for (const auto& present : presents)
    {
      if (present.frameId)
        KODI::VIDEO::VULKAN_TRACE::EndAsyncSection("KodiVulkanFrame",
                                                   static_cast<int32_t>(present.frameId));
      close(present.fenceFd);
    }
    for (auto& item : releases)
    {
      auto status = CMediaCodecVulkanSlotTracker::FenceStatus::Signaled;
      if (item.releaseFenceFd >= 0)
      {
        status = PollSyncFence(item.releaseFenceFd, 0) ==
                         CMediaCodecVulkanSlotTracker::FenceStatus::Signaled
                     ? CMediaCodecVulkanSlotTracker::FenceStatus::Signaled
                     : CMediaCodecVulkanSlotTracker::FenceStatus::Failed;
        close(item.releaseFenceFd);
      }
      ReleaseEntry(item.entry, status);
    }
    releases.clear();
    ReleaseEntry(current, CMediaCodecVulkanSlotTracker::FenceStatus::Failed);
    const auto& api = GetSurfaceControlApi();
    if (layer && api.release)
    {
      api.release(layer);
      layer = nullptr;
    }
    if (window)
    {
      ANativeWindow_release(window);
      window = nullptr;
    }
  }

  static void OnComplete(void* context, ASurfaceTransactionStats* stats)
  {
    const auto callbackAt = std::chrono::steady_clock::now();
    std::unique_ptr<Cookie> cookie(static_cast<Cookie*>(context));
    if (!cookie || !cookie->state)
      return;
    auto& state = *cookie->state;
    struct InFlightGuard
    {
      SurfaceControlState& state;
      ~InFlightGuard()
      {
        std::lock_guard<std::mutex> lock(state.mutex);
        --state.inFlightCallbacks;
      }
    } inFlightGuard{state};

    struct ReadyRelease
    {
      Entry entry;
      CMediaCodecVulkanSlotTracker::FenceStatus status;
      bool shouldLog{false};
      int64_t callbackMs{0};
      int64_t postCbMs{0};
      bool hasFence{false};
    };
    std::vector<ReadyRelease> readyReleases;

    const auto& api = GetSurfaceControlApi();
    const int64_t acquireNs =
        cookie->acquireFenceFd >= 0 ? GetSyncFenceSignalNs(cookie->acquireFenceFd) : 0;
    if (cookie->traceFrameId && acquireNs > 0)
    {
      using KODI::VIDEO::VULKAN_TRACE::Counter;
      Counter("Kodi Vulkan acquire monotonic ns", acquireNs);
      Counter("Kodi Vulkan acquire frame", cookie->traceFrameId);
    }
    {
      std::lock_guard<std::mutex> lock(state.mutex);
      bool tracedMovedToPresents = false;
      if ((cookie->traceFrameId || cookie->ptsMonotonicUs) && stats && api.statsGetPresentFenceFd)
      {
        const int fd = api.statsGetPresentFenceFd(stats);
        const int64_t latchUs = api.statsGetLatchTime ? api.statsGetLatchTime(stats) / 1000 : 0;
        if (fd >= 0)
        {
          if (state.presents.size() < 16)
          {
            const auto submitUs = std::chrono::duration_cast<std::chrono::microseconds>(
                                      cookie->submittedAt.time_since_epoch())
                                      .count();
            state.presents.push_back({fd, cookie->traceFrameId, submitUs, latchUs,
                                      acquireNs / 1000, cookie->ptsMonotonicUs});
            tracedMovedToPresents = true;
          }
          else
          {
            close(fd);
            ++state.presentDroppedSamples;
          }
        }
        else
        {
          ++state.presentNoFence;
          state.RecordDisplayTime(latchUs, false, latchUs, acquireNs / 1000,
                                  cookie->ptsMonotonicUs);
        }
      }
      if (cookie->traceFrameId && !tracedMovedToPresents)
        KODI::VIDEO::VULKAN_TRACE::EndAsyncSection(
            "KodiVulkanFrame", static_cast<int32_t>(cookie->traceFrameId));
      if (cookie->previous.buffer && stats && state.layer &&
          api.statsGetPrevReleaseFenceFd)
      {
        const int releaseFd = api.statsGetPrevReleaseFenceFd(stats, state.layer);
        if (releaseFd < 0)
        {
          readyReleases.push_back({std::move(cookie->previous),
                                   CMediaCodecVulkanSlotTracker::FenceStatus::Signaled});
        }
        else
        {
          const auto status = PollSyncFence(releaseFd, 0);
          if (status != CMediaCodecVulkanSlotTracker::FenceStatus::Pending)
          {
            close(releaseFd);
            readyReleases.push_back({std::move(cookie->previous), status});
          }
          else
          {
            state.releases.push_back({std::move(cookie->previous), releaseFd, cookie->submittedAt,
                                      callbackAt, std::chrono::steady_clock::now()});
          }
        }
      }
      else if (cookie->previous.buffer)
      {
        readyReleases.push_back({std::move(cookie->previous),
                                 CMediaCodecVulkanSlotTracker::FenceStatus::Failed});
      }

      if (!state.releases.empty())
      {
        const auto now = std::chrono::steady_clock::now();
        std::vector<PendingRelease> stillPending;
        stillPending.reserve(state.releases.size());
        for (auto& item : state.releases)
        {
          const auto status =
              item.releaseFenceFd >= 0
                  ? PollSyncFence(item.releaseFenceFd, 0)
                  : CMediaCodecVulkanSlotTracker::FenceStatus::Signaled;
          if (status != CMediaCodecVulkanSlotTracker::FenceStatus::Pending)
          {
            ReadyRelease ready{std::move(item.entry), status};
            if (now - item.submittedAt >= std::chrono::milliseconds(250) ||
                status == CMediaCodecVulkanSlotTracker::FenceStatus::Failed)
            {
              ready.shouldLog = true;
              ready.callbackMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     item.callbackAt - item.submittedAt)
                                     .count();
              ready.postCbMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                                   now - item.callbackAt)
                                   .count();
              ready.hasFence = item.releaseFenceFd >= 0;
            }
            if (item.releaseFenceFd >= 0)
              close(item.releaseFenceFd);
            readyReleases.push_back(std::move(ready));
          }
          else
          {
            stillPending.push_back(std::move(item));
          }
        }
        state.releases.swap(stillPending);
      }
    }

    for (auto& ready : readyReleases)
    {
      if (ready.shouldLog)
      {
        CLog::Log(LOGINFO,
                  "MediaCodec Vulkan SurfaceControl release (binder) slot={} generation={} "
                  "callback={} ms post-callback={} ms fence={} failed={}",
                  ready.entry.token.slot, ready.entry.token.generation, ready.callbackMs,
                  ready.postCbMs, ready.hasFence,
                  ready.status == CMediaCodecVulkanSlotTracker::FenceStatus::Failed);
      }
      ReleaseEntry(ready.entry, ready.status);
    }
  }

  ANativeWindow* window{nullptr};
  ASurfaceControl* layer{nullptr};
  std::mutex mutex;
  Entry current;
  std::vector<PendingRelease> releases;
  std::vector<PendingPresent> presents;
  int inFlightCallbacks{0};
};

CRendererMediaCodecVulkan::~CRendererMediaCodecVulkan()
{
  UnInit();
}

CBaseRenderer* CRendererMediaCodecVulkan::Create(CVideoBuffer* buffer)
{
  if (!dynamic_cast<CMediaCodecVulkanVideoBuffer*>(buffer))
    return nullptr;
  CLog::Log(LOGINFO, "MediaCodec Vulkan renderer selected");
  return new CRendererMediaCodecVulkan();
}

bool CRendererMediaCodecVulkan::Register()
{
  VIDEOPLAYER::CRendererFactory::RegisterRenderer("mediacodec_vulkan",
                                                  CRendererMediaCodecVulkan::Create);
  return true;
}

void CRendererMediaCodecVulkan::UpdateHdrMetadata(const VideoPicture& picture, int index)
{
  auto& metadata = m_metadata[index];
  // Android ADataSpace constants (Full-range RGB output from our Vulkan compute shader)
  constexpr int32_t kDataSpaceBt709Full = (1 << 16) | (3 << 22) | (1 << 27);
  constexpr int32_t kDataSpaceBt2020SdrFull = (6 << 16) | (3 << 22) | (1 << 27);
  constexpr int32_t kDataSpaceBt2020Pq = (6 << 16) | (7 << 22) | (1 << 27);
  constexpr int32_t kDataSpaceBt2020Hlg = (6 << 16) | (8 << 22) | (1 << 27);

  if (picture.hdrType == StreamHdrType::HDR_TYPE_HDR10 ||
      picture.color_transfer == AVCOL_TRC_SMPTE2084)
  {
    metadata.dataSpace = kDataSpaceBt2020Pq;
  }
  else if (picture.hdrType == StreamHdrType::HDR_TYPE_HLG ||
           picture.color_transfer == AVCOL_TRC_ARIB_STD_B67)
  {
    metadata.dataSpace = kDataSpaceBt2020Hlg;
  }
  else if (picture.color_space == AVCOL_SPC_BT2020_NCL ||
           picture.color_space == AVCOL_SPC_BT2020_CL)
  {
    metadata.dataSpace = kDataSpaceBt2020SdrFull;
  }
  else
  {
    metadata.dataSpace = kDataSpaceBt709Full;
  }

  metadata.hasSmpte2086 = false;
  if (picture.hasDisplayMetadata && picture.displayMetadata.has_primaries &&
      picture.displayMetadata.has_luminance)
  {
    const auto& md = picture.displayMetadata;
    metadata.smpte2086.displayPrimaryRed = {static_cast<float>(av_q2d(md.display_primaries[0][0])),
                                     static_cast<float>(av_q2d(md.display_primaries[0][1]))};
    metadata.smpte2086.displayPrimaryGreen = {static_cast<float>(av_q2d(md.display_primaries[1][0])),
                                       static_cast<float>(av_q2d(md.display_primaries[1][1]))};
    metadata.smpte2086.displayPrimaryBlue = {static_cast<float>(av_q2d(md.display_primaries[2][0])),
                                      static_cast<float>(av_q2d(md.display_primaries[2][1]))};
    metadata.smpte2086.whitePoint = {static_cast<float>(av_q2d(md.white_point[0])),
                              static_cast<float>(av_q2d(md.white_point[1]))};
    metadata.smpte2086.maxLuminance = static_cast<float>(av_q2d(md.max_luminance));
    metadata.smpte2086.minLuminance = static_cast<float>(av_q2d(md.min_luminance));
    metadata.hasSmpte2086 = true;
  }

  metadata.hasCta861_3 = false;
  if (picture.hasLightMetadata &&
      (picture.lightMetadata.MaxCLL > 0 || picture.lightMetadata.MaxFALL > 0))
  {
    metadata.cta861_3.maxContentLightLevel = static_cast<float>(picture.lightMetadata.MaxCLL);
    metadata.cta861_3.maxFrameAverageLightLevel = static_cast<float>(picture.lightMetadata.MaxFALL);
    metadata.hasCta861_3 = true;
  }
}

void CRendererMediaCodecVulkan::AddVideoPicture(const VideoPicture& picture, int index)
{
  if (index < 0 || index >= NUM_BUFFERS)
    return;
  ReleaseBuffer(index);
  if (!picture.videoBuffer ||
      !dynamic_cast<CMediaCodecVulkanVideoBuffer*>(picture.videoBuffer))
    return;

  UpdateHdrMetadata(picture, index);
  auto& buffer = m_buffers[index];
  buffer.videoBuffer = picture.videoBuffer;
  buffer.videoBuffer->Acquire();
}

void CRendererMediaCodecVulkan::ReleaseBuffer(int index)
{
  if (index < 0 || index >= NUM_BUFFERS)
    return;
  auto& buffer = m_buffers[index];
  if (buffer.videoBuffer)
  {
    buffer.videoBuffer->Release();
    buffer.videoBuffer = nullptr;
  }
}

bool CRendererMediaCodecVulkan::Configure(const VideoPicture& picture,
                                          float fps,
                                          unsigned int orientation)
{
  if (!CLinuxRendererGLES::Configure(picture, fps, orientation))
    return false;

  if (!m_surfaceControlTried)
  {
    m_surfaceControlTried = true;
    m_useSurfaceControl = InitSurfaceControl();
  }
  return true;
}

bool CRendererMediaCodecVulkan::ConfigChanged(const VideoPicture& picture)
{
  if (!picture.videoBuffer || !dynamic_cast<CMediaCodecVulkanVideoBuffer*>(picture.videoBuffer))
    return true;
  return CLinuxRendererGLES::ConfigChanged(picture);
}

void CRendererMediaCodecVulkan::Update()
{
  if (m_useSurfaceControl)
  {
    ManageRenderArea();
    return;
  }
  CLinuxRendererGLES::Update();
}

bool CRendererMediaCodecVulkan::Flush(bool saveBuffers)
{
  if (!saveBuffers)
  {
    if (m_useSurfaceControl)
      DetachSurfaceControlBuffer();
    DestroyImports();
  }
  return CLinuxRendererGLES::Flush(saveBuffers);
}

bool CRendererMediaCodecVulkan::Supports(ERENDERFEATURE feature) const
{
  if (m_useSurfaceControl)
  {
    return feature == RENDERFEATURE_ZOOM || feature == RENDERFEATURE_STRETCH ||
           feature == RENDERFEATURE_PIXEL_RATIO || feature == RENDERFEATURE_VERTICAL_SHIFT;
  }
  return CLinuxRendererGLES::Supports(feature);
}

bool CRendererMediaCodecVulkan::InitSurfaceControl()
{
  char prop[PROP_VALUE_MAX]{};
  __system_property_get("debug.koditegra.vulkan_overlay", prop);
  if (std::strcmp(prop, "0") == 0)
  {
    CLog::Log(LOGINFO, "MediaCodec Vulkan overlay disabled by debug.koditegra.vulkan_overlay=0");
    return false;
  }

  const auto& api = GetSurfaceControlApi();
  if (!api.Loaded())
  {
    CLog::Log(LOGINFO, "MediaCodec Vulkan ASurfaceControl API unavailable; using GLES path");
    return false;
  }

  auto callback = std::make_unique<SurfaceHolderCallback>();
  std::unique_ptr<jni::CJNIXBMCVideoView> videoView(
      jni::CJNIXBMCVideoView::createVideoView(callback.get()));
  if (ClearJniException("createVideoView") || !videoView || !videoView->waitForSurface(700))
  {
    ClearJniException("waitForSurface");
    CLog::Log(LOGWARNING, "MediaCodec Vulkan VideoView surface creation failed; falling back to GLES");
    if (videoView)
    {
      videoView->release();
      ClearJniException("release(init)");
    }
    return false;
  }

  CJNISurface jniSurface = videoView->getSurface();
  if (ClearJniException("getSurface") || !jniSurface)
  {
    CLog::Log(LOGWARNING, "MediaCodec Vulkan VideoView getSurface failed; falling back to GLES");
    videoView->release();
    ClearJniException("release(getSurface)");
    return false;
  }

  ANativeWindow* window = ANativeWindow_fromSurface(xbmc_jnienv(), jniSurface.get_raw());
  if (ClearJniException("ANativeWindow_fromSurface") || !window)
  {
    CLog::Log(LOGWARNING, "MediaCodec Vulkan ANativeWindow_fromSurface failed; falling back to GLES");
    videoView->release();
    ClearJniException("release(fromSurface)");
    return false;
  }

  ASurfaceControl* layer = api.createFromWindow(window, "KodiTegraVulkanOverlay");
  if (!layer)
  {
    CLog::Log(LOGWARNING, "MediaCodec Vulkan ASurfaceControl_createFromWindow failed; falling back to GLES");
    ANativeWindow_release(window);
    videoView->release();
    ClearJniException("release(createFromWindow)");
    return false;
  }

  auto state = std::make_shared<SurfaceControlState>();
  state->window = window;
  state->layer = layer;
  m_surfaceCallback = std::move(callback);
  m_videoView = std::move(videoView);
  m_scState = std::move(state);
  m_lastSurfaceRect = CRect{};
  m_hasPresentedToken = false;
  m_lastPresentedToken = {};
  m_lastPresentedPool.reset();
  m_loggedSurfaceControlFirstFrame = false;
  CLog::Log(LOGINFO, "MediaCodec Vulkan renderer using ASurfaceControl direct overlay (Tegra DC)");
  return true;
}

void CRendererMediaCodecVulkan::PollSurfaceControlReleases(bool waitAll)
{
  if (!m_scState)
    return;

  const auto pollEnterAt = std::chrono::steady_clock::now();
  std::vector<SurfaceControlState::PendingRelease> pending;
  {
    std::lock_guard<std::mutex> lock(m_scState->mutex);
    pending.swap(m_scState->releases);
  }

  std::vector<SurfaceControlState::PendingRelease> stillPending;
  for (auto& item : pending)
  {
    const auto status =
        item.releaseFenceFd >= 0
            ? PollSyncFence(item.releaseFenceFd, waitAll ? 100 : 0)
            : CMediaCodecVulkanSlotTracker::FenceStatus::Signaled;
    if (status != CMediaCodecVulkanSlotTracker::FenceStatus::Pending)
    {
      const auto now = std::chrono::steady_clock::now();
      if (now - item.submittedAt >= std::chrono::milliseconds(250) ||
          status == CMediaCodecVulkanSlotTracker::FenceStatus::Failed)
      {
        const auto callbackMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            item.callbackAt - item.submittedAt);
        const auto queueMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            item.queuedAt - item.callbackAt);
        const auto pollWaitMs = std::chrono::duration_cast<std::chrono::milliseconds>(
            pollEnterAt - item.queuedAt);
        const auto fenceWaitMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - pollEnterAt);
        const auto postCbMs =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - item.callbackAt);
        CLog::Log(LOGINFO,
                  "MediaCodec Vulkan SurfaceControl release slot={} generation={} callback={} ms "
                  "post-callback={} ms (queue={} ms poll_wait={} ms fence_wait={} ms) fence={} failed={}",
                  item.entry.token.slot, item.entry.token.generation, callbackMs.count(),
                  postCbMs.count(), queueMs.count(), pollWaitMs.count(), fenceWaitMs.count(),
                  item.releaseFenceFd >= 0,
                  status == CMediaCodecVulkanSlotTracker::FenceStatus::Failed);
      }
      if (item.releaseFenceFd >= 0)
        close(item.releaseFenceFd);
      SurfaceControlState::ReleaseEntry(item.entry, status);
    }
    else
    {
      stillPending.push_back(std::move(item));
    }
  }

  {
    std::lock_guard<std::mutex> lock(m_scState->mutex);
    if (!stillPending.empty())
    {
      for (auto& item : stillPending)
        m_scState->releases.push_back(std::move(item));
    }
    auto& presents = m_scState->presents;
    presents.erase(std::remove_if(presents.begin(), presents.end(),
                                 [state = m_scState.get(), waitAll](const auto& present) {
                                   using Status = CMediaCodecVulkanSlotTracker::FenceStatus;
                                   const auto status = PollSyncFence(present.fenceFd, 0);
                                   if (status == Status::Pending && !waitAll)
                                     return false;
                                   if (status == Status::Signaled)
                                   {
                                     const int64_t signalUs =
                                         GetSyncFenceSignalNs(present.fenceFd) / 1000;
                                     if (signalUs <= 0)
                                       ++state->presentNoTimestamp;
                                     if (signalUs > 0 && present.frameId)
                                     {
                                       using KODI::VIDEO::VULKAN_TRACE::Counter;
                                       Counter("Kodi Vulkan present frame", present.frameId);
                                       Counter("Kodi Vulkan present monotonic us", signalUs);
                                       Counter("Kodi Vulkan overlay submit monotonic us",
                                               present.submitUs);
                                       Counter("Kodi Vulkan latch monotonic us", present.latchUs);
                                     }
                                     const int64_t sampleUs =
                                         signalUs > 0 ? signalUs : present.latchUs;
                                     if (signalUs > 0 && present.ptsMonotonicUs)
                                     {
                                       state->presentMinusPtsMs.push_back(
                                           (signalUs - present.ptsMonotonicUs) / 1000.0f);
                                       if (present.latchUs > 0 && present.latchUs <= signalUs)
                                         state->presentMinusLatchMs.push_back(
                                             (signalUs - present.latchUs) / 1000.0f);
                                     }
                                     state->RecordDisplayTime(sampleUs, signalUs > 0, present.latchUs,
                                                              present.acquireUs,
                                                              present.ptsMonotonicUs);
                                   }
                                   if (present.frameId)
                                     KODI::VIDEO::VULKAN_TRACE::EndAsyncSection(
                                         "KodiVulkanFrame", static_cast<int32_t>(present.frameId));
                                   close(present.fenceFd);
                                   return true;
                                 }),
                   presents.end());
  }
  m_scState->LogPresentStatsIfDue(waitAll);
}

void CRendererMediaCodecVulkan::DetachSurfaceControlBuffer()
{
  if (!m_scState || !m_scState->layer)
    return;

  const auto& api = GetSurfaceControlApi();
  if (api.Loaded())
  {
    if (ASurfaceTransaction* tx = api.txCreate())
    {
      auto* cookie = new SurfaceControlState::Cookie{};
      cookie->state = m_scState;
      {
        std::lock_guard<std::mutex> lock(m_scState->mutex);
        cookie->previous = std::move(m_scState->current);
        m_scState->current = {};
        ++m_scState->inFlightCallbacks;
      }
      api.txSetVisibility(tx, m_scState->layer, 0 /* HIDE */);
      api.txSetOnComplete(tx, cookie, &SurfaceControlState::OnComplete);
      api.txSetBuffer(tx, m_scState->layer, nullptr, -1);
      cookie->submittedAt = std::chrono::steady_clock::now();
      api.txApply(tx);
      api.txDelete(tx);
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(150);
    while (std::chrono::steady_clock::now() < deadline)
    {
      PollSurfaceControlReleases(false);
      int pending = 0;
      {
        std::lock_guard<std::mutex> lock(m_scState->mutex);
        pending = m_scState->inFlightCallbacks + static_cast<int>(m_scState->releases.size());
      }
      if (pending == 0)
        break;
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    PollSurfaceControlReleases(true);
  }
  m_hasPresentedToken = false;
  m_lastPresentedToken = {};
  m_lastPresentedPool.reset();
}

void CRendererMediaCodecVulkan::RenderSurfaceControl(int index)
{
  if (m_surfaceCallback && m_surfaceCallback->surfaceLost.exchange(false, std::memory_order_acq_rel))
  {
    CLog::Log(LOGINFO, "MediaCodec Vulkan VideoView surface lost; recreating ASurfaceControl");
    DestroySurfaceControl();
    m_surfaceControlTried = true;
    m_useSurfaceControl = InitSurfaceControl();
    if (!m_useSurfaceControl)
      return;
  }

  PollSurfaceControlReleases(false);
  if (!m_scState || !m_scState->layer || !m_videoView)
    return;
  if (m_fps > 1.0f)
    m_scState->expectedIntervalMs.store(1000.0f / m_fps, std::memory_order_relaxed);

  ManageRenderArea();

  const CRect adjRect = CXBMCApp::Get().MapRenderToDroid(m_destRect);
  const bool rectChanged = (adjRect != m_lastSurfaceRect);
  if (rectChanged)
  {
    m_videoView->setSurfaceRect(adjRect);
    ClearJniException("setSurfaceRect");
    m_lastSurfaceRect = adjRect;
  }

  if (index < 0 || index >= NUM_BUFFERS)
    return;

  auto* buffer = dynamic_cast<CMediaCodecVulkanVideoBuffer*>(m_buffers[index].videoBuffer);
  if (!buffer || !buffer->IsCurrent())
    return;

  const auto owner = buffer->GetOwner();
  if (owner)
  {
    owner->SetOsdVisible(IsOsdOverlayVisible());
    UpdateVulkanTimingProperty(*owner, false);
  }

  auto& metadata = m_metadata[index];
  const auto token = buffer->GetToken();
  const bool sameFrame = m_hasPresentedToken && m_lastPresentedPool.lock() == owner &&
                         m_lastPresentedToken.slot == token.slot &&
                         m_lastPresentedToken.epoch == token.epoch &&
                         m_lastPresentedToken.generation == token.generation;

  // Avoid redundant SurfaceFlinger transactions while paused unless geometry changed.
  if (sameFrame && !rectChanged)
    return;

  AHardwareBuffer* ahb = buffer->GetHardwareBuffer();
  if (!ahb)
    return;

  const auto [contentWidth, contentHeight] = buffer->GetContentSize();
  ARect srcRect{0, 0, static_cast<int32_t>(contentWidth), static_cast<int32_t>(contentHeight)};
  if (m_sourceWidth > 0 && m_sourceHeight > 0 && !m_sourceRect.IsEmpty())
  {
    const float sx = static_cast<float>(contentWidth) / static_cast<float>(m_sourceWidth);
    const float sy = static_cast<float>(contentHeight) / static_cast<float>(m_sourceHeight);
    const int32_t l = std::clamp<int32_t>(static_cast<int32_t>(std::lround(m_sourceRect.x1 * sx)), 0,
                                          static_cast<int32_t>(contentWidth));
    const int32_t t = std::clamp<int32_t>(static_cast<int32_t>(std::lround(m_sourceRect.y1 * sy)), 0,
                                          static_cast<int32_t>(contentHeight));
    const int32_t r = std::clamp<int32_t>(static_cast<int32_t>(std::lround(m_sourceRect.x2 * sx)), l,
                                          static_cast<int32_t>(contentWidth));
    const int32_t b = std::clamp<int32_t>(static_cast<int32_t>(std::lround(m_sourceRect.y2 * sy)), t,
                                          static_cast<int32_t>(contentHeight));
    if (r > l && b > t)
      srcRect = {l, t, r, b};
  }
  const int32_t dstW = std::max<int32_t>(1, static_cast<int32_t>(std::lround(adjRect.Width())));
  const int32_t dstH = std::max<int32_t>(1, static_cast<int32_t>(std::lround(adjRect.Height())));
  const ARect dstRect{0, 0, dstW, dstH};

  const auto& api = GetSurfaceControlApi();

  // Geometry-only update on an already-submitted buffer: do not re-submit the buffer
  // without an acquire fence or re-record a read.
  if (sameFrame)
  {
    if (ASurfaceTransaction* tx = api.txCreate())
    {
      api.txSetGeometry(tx, m_scState->layer, &srcRect, &dstRect, 0);
      api.txApply(tx);
      api.txDelete(tx);
    }
    return;
  }

  const auto serial = buffer->RecordRead();
  if (!serial)
    return;

  ASurfaceTransaction* tx = api.txCreate();
  if (!tx)
  {
    buffer->CompleteRead(*serial, CMediaCodecVulkanSlotTracker::FenceStatus::Failed);
    return;
  }

  const int writeFenceFd = buffer->TakeWriteFenceFd();
  buffer->Acquire();

  auto* cookie = new SurfaceControlState::Cookie{};
  cookie->state = m_scState;
  cookie->traceFrameId = buffer->GetTraceFrameId();
  cookie->ptsMonotonicUs = buffer->GetPtsMonotonicUs();
  if (writeFenceFd >= 0 &&
      (cookie->traceFrameId || (cookie->ptsMonotonicUs && api.statsGetPresentFenceFd)))
    cookie->acquireFenceFd = dup(writeFenceFd);
  {
    std::lock_guard<std::mutex> lock(m_scState->mutex);
    cookie->previous = std::move(m_scState->current);
    m_scState->current = {buffer, token, *serial, owner};
    ++m_scState->inFlightCallbacks;
  }

  api.txSetZOrder(tx, m_scState->layer, 0);
  api.txSetGeometry(tx, m_scState->layer, &srcRect, &dstRect, 0);
  api.txSetBufferTransparency(tx, m_scState->layer, 2 /* OPAQUE */);
  api.txSetVisibility(tx, m_scState->layer, 1 /* SHOW */);
  api.txSetOnComplete(tx, cookie, &SurfaceControlState::OnComplete);
  api.txSetBuffer(tx, m_scState->layer, ahb, writeFenceFd);
  if (api.txSetBufferDataSpace && metadata.dataSpace != 0)
    api.txSetBufferDataSpace(tx, m_scState->layer, metadata.dataSpace);
  if (api.txSetHdrSmpte2086)
    api.txSetHdrSmpte2086(tx, m_scState->layer, metadata.hasSmpte2086 ? &metadata.smpte2086 : nullptr);
  if (api.txSetHdrCta861_3)
    api.txSetHdrCta861_3(tx, m_scState->layer, metadata.hasCta861_3 ? &metadata.cta861_3 : nullptr);
  cookie->submittedAt = std::chrono::steady_clock::now();
  {
    std::lock_guard<std::mutex> lock(m_scState->mutex);
    if (cookie->ptsMonotonicUs && m_scState->presentSubmissions++ == 0)
      m_scState->presentWindowStart = cookie->submittedAt;
  }
  if (const int64_t tracedFrame = buffer->GetTraceFrameId())
  {
    KODI::VIDEO::VULKAN_TRACE::Counter("Kodi Vulkan overlay submitted frame", tracedFrame);
    KODI::VIDEO::VULKAN_TRACE::BeginAsyncSection("KodiVulkanFrame",
                                                 static_cast<int32_t>(tracedFrame));
  }
  api.txApply(tx);
  api.txDelete(tx);

  m_hasPresentedToken = true;
  m_lastPresentedToken = token;
  m_lastPresentedPool = owner;
  if (!m_loggedSurfaceControlFirstFrame)
  {
    CLog::Log(LOGINFO,
              "MediaCodec Vulkan ASurfaceControl presented first frame: src={}x{} dst={}x{}",
              contentWidth, contentHeight, dstW, dstH);
    m_loggedSurfaceControlFirstFrame = true;
  }
}

void CRendererMediaCodecVulkan::DestroySurfaceControl()
{
  if (m_scState)
  {
    DetachSurfaceControlBuffer();

    // In-flight callbacks keep the layer alive so they can obtain its release fences.
    m_scState.reset();
  }

  if (m_videoView)
  {
    m_videoView->release();
    ClearJniException("release(destroy)");
    m_videoView.reset();
  }
  m_surfaceCallback.reset();
  m_hasPresentedToken = false;
  m_lastPresentedToken = {};
  m_lastPresentedPool.reset();
  m_lastSurfaceRect = CRect{};
  m_useSurfaceControl = false;
  m_surfaceControlTried = false;
}

void CRendererMediaCodecVulkan::RenderUpdate(int index, int index2, bool clear,
                                             unsigned int flags, unsigned int alpha)
{
  if (m_useSurfaceControl)
  {
    RenderSurfaceControl(index);
    return;
  }

  // CLinuxRendererGLES checks the texture id before calling Render(), which
  // normally calls UploadTexture().  Import on the GL thread before that
  // check, otherwise a newly queued AHardwareBuffer can never be drawn.
  if (IsConfigured() && index >= 0 && index < NUM_BUFFERS && m_buffers[index].videoBuffer &&
      !UploadTexture(index))
    return;
  CLinuxRendererGLES::RenderUpdate(index, index2, clear, flags, alpha);
}

CRenderInfo CRendererMediaCodecVulkan::GetRenderInfo()
{
  CRenderInfo info;
  int buffers = 6;
  if (const auto settingsComp = CServiceBroker::GetSettingsComponent())
  {
    if (const auto settings = settingsComp->GetSettings())
      buffers = settings->GetInt("videoplayer.advancedupscalerbuffers");
  }
  info.max_buffer_size = std::clamp(buffers, 4, std::min(NUM_BUFFERS, 15));
  return info;
}

void CRendererMediaCodecVulkan::UnInit()
{
  SetVulkanTimingProperty("");
  DestroySurfaceControl();
  CLinuxRendererGLES::UnInit();
  DestroyImports();
}

bool CRendererMediaCodecVulkan::LoadShadersHook()
{
  CLog::Log(LOGINFO, "MediaCodec Vulkan renderer loading external texture shader");
  m_textureTarget = GL_TEXTURE_EXTERNAL_OES;
  m_renderMethod = RENDER_CUSTOM;
  return true;
}

EShaderFormat CRendererMediaCodecVulkan::GetShaderFormat()
{
  return SHADER_RGB;
}

bool CRendererMediaCodecVulkan::CreateTexture(int index)
{
  if (index < 0 || index >= NUM_BUFFERS)
    return false;
  auto& buffer = m_buffers[index];
  buffer.image.width = m_sourceWidth;
  buffer.image.height = m_sourceHeight;
  auto& plane = buffer.fields[0][0];
  plane.texwidth = m_sourceWidth;
  plane.texheight = m_sourceHeight;
  plane.pixpertex_x = 1;
  plane.pixpertex_y = 1;
  return true;
}

void CRendererMediaCodecVulkan::DeleteTexture(int index)
{
  ReleaseBuffer(index);
}

bool CRendererMediaCodecVulkan::UploadTexture(int index)
{
  if (index < 0 || index >= NUM_BUFFERS)
    return false;
  PollReadFences();
  auto* buffer = dynamic_cast<CMediaCodecVulkanVideoBuffer*>(m_buffers[index].videoBuffer);
  if (!buffer)
    return false;
  if (!ImportSlot(*buffer))
  {
    if (!m_loggedUpload)
    {
      CLog::Log(LOGERROR, "MediaCodec Vulkan renderer could not import output slot {}", buffer->GetToken().slot);
      m_loggedUpload = true;
    }
    return false;
  }
  if (!m_loggedUpload)
  {
    CLog::Log(LOGINFO, "MediaCodec Vulkan renderer imported first output slot");
    m_loggedUpload = true;
  }

  auto& plane = m_buffers[index].fields[0][0];
  plane.id = m_imported[buffer->GetToken().slot].texture;
  plane.texwidth = m_sourceWidth;
  plane.texheight = m_sourceHeight;
  plane.rect.x1 = 0.0f;
  plane.rect.y1 = 0.0f;
  plane.rect.x2 = 1.0f;
  plane.rect.y2 = 1.0f;
  CalculateTextureSourceRects(index, 1);
  // The base helper intentionally leaves external-OES coordinates in pixels.
  // Convert its crop rectangle to normalized coordinates without discarding
  // Kodi's source crop/zoom settings.
  if (plane.texwidth > 0 && plane.texheight > 0)
  {
    const auto [contentWidth, contentHeight] = buffer->GetContentSize();
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(buffer->GetHardwareBuffer(), &desc);
    const float sx = static_cast<float>(contentWidth) / plane.texwidth;
    const float sy = static_cast<float>(contentHeight) / plane.texheight;
    // Linear filtering at the edge of a partial frame must stay inside its last texel.
    const float right = contentWidth < desc.width ? contentWidth - 0.5f : contentWidth;
    const float bottom = contentHeight < desc.height ? contentHeight - 0.5f : contentHeight;
    plane.rect.x1 = std::min(plane.rect.x1 * sx, right) / desc.width;
    plane.rect.x2 = std::min(plane.rect.x2 * sx, right) / desc.width;
    plane.rect.y1 = std::min(plane.rect.y1 * sy, bottom) / desc.height;
    plane.rect.y2 = std::min(plane.rect.y2 * sy, bottom) / desc.height;
  }
  return true;
}

bool CRendererMediaCodecVulkan::RenderHook(int index)
{
  if (index < 0 || index >= NUM_BUFFERS)
    return false;
  PollReadFences();

  auto* buffer = dynamic_cast<CMediaCodecVulkanVideoBuffer*>(m_buffers[index].videoBuffer);
  if (!buffer || !buffer->IsCurrent() || buffer->GetToken().slot >= m_imported.size())
    return false;

  if (auto owner = buffer->GetOwner())
  {
    owner->SetOsdVisible(IsOsdOverlayVisible());
    UpdateVulkanTimingProperty(*owner, false);
  }

  auto& slot = m_imported[buffer->GetToken().slot];
  auto* renderSystem = dynamic_cast<CRenderSystemGLES*>(CServiceBroker::GetRenderSystem());
  if (!renderSystem)
    return false;

  if (const int writeFenceFd = buffer->TakeWriteFenceFd(); writeFenceFd >= 0)
  {
    const EGLDisplay display = eglGetCurrentDisplay();
    auto createSync = reinterpret_cast<CreateSync>(eglGetProcAddress("eglCreateSyncKHR"));
    auto destroySync = reinterpret_cast<DestroySync>(eglGetProcAddress("eglDestroySyncKHR"));
    auto waitSync = reinterpret_cast<WaitSync>(eglGetProcAddress("eglWaitSyncKHR"));
    auto clientWaitSync =
        reinterpret_cast<ClientWaitSync>(eglGetProcAddress("eglClientWaitSyncKHR"));
    bool ready = false;
    if (display != EGL_NO_DISPLAY && createSync && destroySync && (waitSync || clientWaitSync))
    {
      // EGL takes ownership of the duplicate; keep the original for a poll or retry.
      const int eglFenceFd = dup(writeFenceFd);
      if (eglFenceFd >= 0)
      {
        const EGLint attribs[] = {EGL_SYNC_NATIVE_FENCE_FD_ANDROID, eglFenceFd, EGL_NONE};
        const EGLSyncKHR sync = createSync(display, EGL_SYNC_NATIVE_FENCE_ANDROID, attribs);
        if (sync != EGL_NO_SYNC_KHR)
        {
          ready = waitSync ? waitSync(display, sync, 0) == EGL_TRUE
                           : clientWaitSync(display, sync, 0, 0) == EGL_CONDITION_SATISFIED_KHR;
          destroySync(display, sync);
        }
        else
        {
          close(eglFenceFd);
        }
      }
    }

    if (!ready)
    {
      const auto status = PollSyncFence(writeFenceFd, 0);
      if (status == CMediaCodecVulkanSlotTracker::FenceStatus::Pending)
      {
        buffer->SetWriteFenceFd(writeFenceFd);
        return false;
      }
      ready = status == CMediaCodecVulkanSlotTracker::FenceStatus::Signaled;
    }
    close(writeFenceFd);
    if (!ready)
    {
      if (const auto serial = buffer->RecordRead())
        buffer->CompleteRead(*serial, CMediaCodecVulkanSlotTracker::FenceStatus::Failed);
      CLog::Log(LOGWARNING, "MediaCodec Vulkan GLES write fence failed for slot {}",
                buffer->GetToken().slot);
      return false;
    }
  }

  const auto serial = buffer->RecordRead();
  if (!serial)
    return false;

  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_EXTERNAL_OES, slot.texture);
  renderSystem->EnableGUIShader(ShaderMethodGLES::SM_TEXTURE_RGBA_OES);
  const GLint contrastLoc = renderSystem->GUIShaderGetContrast();
  glUniform1f(contrastLoc, m_videoSettings.m_Contrast * 0.02f);
  const GLint brightnessLoc = renderSystem->GUIShaderGetBrightness();
  glUniform1f(brightnessLoc, m_videoSettings.m_Brightness * 0.01f - 0.5f);
  glUniform1f(renderSystem->GUIShaderGetDepth(), -1.0f);
  glUniformMatrix4fv(renderSystem->GUIShaderGetCoord0Matrix(), 1, GL_FALSE, m_textureMatrix);

  const GLubyte order[4] = {0, 1, 3, 2};
  GLfloat vertices[4][4]{};
  GLfloat texCoords[4][4]{};
  const GLint position = renderSystem->GUIShaderGetPos();
  const GLint coordinates = renderSystem->GUIShaderGetCoord0();
  glVertexAttribPointer(position, 4, GL_FLOAT, GL_FALSE, 0, vertices);
  glVertexAttribPointer(coordinates, 4, GL_FLOAT, GL_FALSE, 0, texCoords);
  glEnableVertexAttribArray(position);
  glEnableVertexAttribArray(coordinates);

  for (int i = 0; i < 4; ++i)
  {
    vertices[i][0] = m_rotatedDestCoords[i].x;
    vertices[i][1] = m_rotatedDestCoords[i].y;
    vertices[i][3] = 1.0f;
  }
  const auto& plane = m_buffers[index].fields[0][0];
  texCoords[0][0] = texCoords[3][0] = plane.rect.x1;
  texCoords[0][1] = texCoords[1][1] = plane.rect.y1;
  texCoords[1][0] = texCoords[2][0] = plane.rect.x2;
  texCoords[2][1] = texCoords[3][1] = plane.rect.y2;
  for (auto& texCoord : texCoords)
  {
    texCoord[2] = 0.0f;
    texCoord[3] = 1.0f;
  }

  glDrawElements(GL_TRIANGLE_STRIP, 4, GL_UNSIGNED_BYTE, order);
  if (const int64_t tracedFrame = buffer->GetTraceFrameId())
    KODI::VIDEO::VULKAN_TRACE::Counter("Kodi Vulkan GLES draw frame", tracedFrame);
  if (!m_loggedRender)
  {
    CLog::Log(LOGINFO, "MediaCodec Vulkan renderer issued first draw, GL error {}", glGetError());
    m_loggedRender = true;
  }
  glDisableVertexAttribArray(position);
  glDisableVertexAttribArray(coordinates);
  renderSystem->DisableGUIShader();
  glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);

  GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
  if (!fence)
  {
    buffer->CompleteRead(*serial, CMediaCodecVulkanSlotTracker::FenceStatus::Failed);
    return false;
  }

  if (slot.lastRead)
    glDeleteSync(slot.lastRead);
  slot.lastRead = fence;
  slot.readSerial = *serial;
  slot.token = buffer->GetToken();
  slot.pool = buffer->GetOwner();
  return true;
}

bool CRendererMediaCodecVulkan::ImportSlot(CMediaCodecVulkanVideoBuffer& buffer)
{
  const auto& token = buffer.GetToken();
  AHardwareBuffer* hardwareBuffer = buffer.GetHardwareBuffer();
  if (!hardwareBuffer || token.slot >= m_imported.size())
    return false;

  auto& slot = m_imported[token.slot];
  auto owner = buffer.GetOwner();
  if (!owner)
    return false;
  if (slot.texture && (slot.buffer != hardwareBuffer || slot.pool != owner))
  {
    if (slot.lastRead)
      return false;
    DestroyImports();
  }

  if (!slot.texture)
  {
    const EGLDisplay display = eglGetCurrentDisplay();
    auto getClientBuffer = reinterpret_cast<GetNativeClientBuffer>(
        eglGetProcAddress("eglGetNativeClientBufferANDROID"));
    auto createImage = reinterpret_cast<CreateImage>(eglGetProcAddress("eglCreateImageKHR"));
    auto bindImage = reinterpret_cast<ImageTargetTexture>(
        eglGetProcAddress("glEGLImageTargetTexture2DOES"));
    if (display == EGL_NO_DISPLAY || !getClientBuffer || !createImage || !bindImage)
      return false;

    EGLClientBuffer client = getClientBuffer(hardwareBuffer);
    if (!client)
      return false;
    const EGLint imageAttributes[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
    const EGLImageKHR image = createImage(display, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID,
                                           client, imageAttributes);
    if (image == EGL_NO_IMAGE_KHR)
    {
      CLog::Log(LOGERROR, "MediaCodec Vulkan eglCreateImageKHR failed: 0x{:x}", eglGetError());
      return false;
    }

    // A previous Kodi draw may have left an error in this GL context. Do not
    // attribute that error to this import or discard a successfully bound image.
    const GLenum priorError = glGetError();
    if (priorError != GL_NO_ERROR)
      CLog::Log(LOGWARNING, "MediaCodec Vulkan import saw earlier GL error 0x{:x}", priorError);
    GLuint texture = 0;
    glGenTextures(1, &texture);
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, texture);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_EXTERNAL_OES, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    bindImage(GL_TEXTURE_EXTERNAL_OES, reinterpret_cast<GLeglImageOES>(image));
    glBindTexture(GL_TEXTURE_EXTERNAL_OES, 0);
    const GLenum importError = glGetError();
    if (importError != GL_NO_ERROR)
    {
      CLog::Log(LOGERROR, "MediaCodec Vulkan texture import failed: GL error 0x{:x}", importError);
      glDeleteTextures(1, &texture);
      auto destroyImage = reinterpret_cast<DestroyImage>(eglGetProcAddress("eglDestroyImageKHR"));
      if (destroyImage)
        destroyImage(display, image);
      return false;
    }
    slot.buffer = hardwareBuffer;
    slot.display = display;
    slot.image = image;
    slot.texture = texture;
    slot.pool = std::move(owner);
  }

  slot.token = token;
  return true;
}

void CRendererMediaCodecVulkan::PollReadFences()
{
  for (auto& slot : m_imported)
  {
    if (!slot.lastRead)
      continue;
    const GLenum status = glClientWaitSync(slot.lastRead, 0, 0);
    if (status == GL_ALREADY_SIGNALED || status == GL_CONDITION_SATISFIED)
    {
      if (slot.pool)
        slot.pool->CompleteRead(slot.token, slot.readSerial,
                                CMediaCodecVulkanSlotTracker::FenceStatus::Signaled);
      glDeleteSync(slot.lastRead);
      slot.lastRead = nullptr;
      slot.readSerial = 0;
    }
    else if (status == GL_WAIT_FAILED)
    {
      if (slot.pool)
        slot.pool->CompleteRead(slot.token, slot.readSerial,
                                CMediaCodecVulkanSlotTracker::FenceStatus::Failed);
      glDeleteSync(slot.lastRead);
      slot.lastRead = nullptr;
      slot.readSerial = 0;
    }
  }
}

void CRendererMediaCodecVulkan::DestroyImports()
{
  bool pending = false;
  for (const auto& slot : m_imported)
    pending = pending || slot.lastRead != nullptr;
  if (pending)
    glFinish(); // Teardown only; per-frame rendering never waits on the CPU.
  PollReadFences();

  for (auto& slot : m_imported)
  {
    if (slot.texture)
      glDeleteTextures(1, &slot.texture);
    if (slot.image != EGL_NO_IMAGE_KHR)
    {
      auto destroyImage = reinterpret_cast<DestroyImage>(eglGetProcAddress("eglDestroyImageKHR"));
      if (destroyImage)
        destroyImage(slot.display, slot.image);
    }
    slot = {};
  }
}
