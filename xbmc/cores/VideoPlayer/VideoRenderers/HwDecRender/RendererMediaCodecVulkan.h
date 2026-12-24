/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#pragma once

#include "MediaCodecVulkanVideoBuffer.h"
#include "cores/VideoPlayer/VideoRenderers/LinuxRendererGLES.h"
#include "utils/Geometry.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <android/hdr_metadata.h>

#include <array>
#include <memory>

namespace jni
{
class CJNIXBMCVideoView;
}

class CRendererMediaCodecVulkan : public CLinuxRendererGLES
{
public:
  CRendererMediaCodecVulkan() = default;
  ~CRendererMediaCodecVulkan() override;

  static CBaseRenderer* Create(CVideoBuffer* buffer);
  static bool Register();

  bool Configure(const VideoPicture& picture, float fps, unsigned int orientation) override;
  bool ConfigChanged(const VideoPicture& picture) override;
  void AddVideoPicture(const VideoPicture& picture, int index) override;
  void RenderUpdate(int index, int index2, bool clear, unsigned int flags,
                    unsigned int alpha) override;
  void Update() override;
  bool Flush(bool saveBuffers) override;
  void ReleaseBuffer(int index) override;
  CRenderInfo GetRenderInfo() override;
  void UnInit() override;
  bool IsGuiLayer() override { return m_useSurfaceControl ? false : CLinuxRendererGLES::IsGuiLayer(); }
  bool VideoBypassesFramebuffer() override { return m_useSurfaceControl; }
  bool Supports(ERENDERFEATURE feature) const override;

protected:
  bool LoadShadersHook() override;
  bool RenderHook(int index) override;
  EShaderFormat GetShaderFormat() override;
  bool UploadTexture(int index) override;
  void DeleteTexture(int index) override;
  bool CreateTexture(int index) override;

private:
  struct ImportedSlot
  {
    AHardwareBuffer* buffer{};
    EGLDisplay display{EGL_NO_DISPLAY};
    EGLImageKHR image{EGL_NO_IMAGE_KHR};
    GLuint texture{};
    GLsync lastRead{};
    uint64_t readSerial{};
    CMediaCodecVulkanSlotTracker::Token token{};
    std::shared_ptr<CMediaCodecVulkanVideoBufferPool> pool;
  };

  struct SurfaceControlState;
  struct SurfaceHolderCallback;

  void UpdateHdrMetadata(const VideoPicture& picture, int index);
  bool InitSurfaceControl();
  void RenderSurfaceControl(int index);
  void PollSurfaceControlReleases(bool waitAll);
  void DetachSurfaceControlBuffer();
  void DestroySurfaceControl();

  bool ImportSlot(CMediaCodecVulkanVideoBuffer& buffer);
  void PollReadFences();
  void DestroyImports();

  std::array<ImportedSlot, NUM_BUFFERS + 1> m_imported{};
  std::unique_ptr<SurfaceHolderCallback> m_surfaceCallback;
  std::unique_ptr<jni::CJNIXBMCVideoView> m_videoView;
  std::shared_ptr<SurfaceControlState> m_scState;
  CRect m_lastSurfaceRect;
  bool m_hasPresentedToken{false};
  CMediaCodecVulkanSlotTracker::Token m_lastPresentedToken{};
  std::weak_ptr<CMediaCodecVulkanVideoBufferPool> m_lastPresentedPool;
  bool m_surfaceControlTried{false};
  bool m_useSurfaceControl{false};
  bool m_loggedSurfaceControlFirstFrame{false};
  struct PlaneMetadata
  {
    int32_t dataSpace{0};
    bool hasSmpte2086{false};
    AHdrMetadata_smpte2086 smpte2086{};
    bool hasCta861_3{false};
    AHdrMetadata_cta861_3 cta861_3{};
  };
  std::array<PlaneMetadata, NUM_BUFFERS> m_metadata{};
  bool m_loggedUpload{false};
  bool m_loggedRender{false};
  float m_textureMatrix[16]{1.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 1.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 1.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 1.0f};
};
