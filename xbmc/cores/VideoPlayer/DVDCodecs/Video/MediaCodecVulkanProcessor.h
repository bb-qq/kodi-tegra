/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#pragma once

#include <android/hardware_buffer.h>
#include <media/NdkImage.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class CMediaCodecImageReader;

class CMediaCodecVulkanProcessor
{
public:
  enum class ProcessResult
  {
    Complete,
    CompleteAsync,
    Failed,
    InputRetained,
  };

  struct ColorParams
  {
    bool bt601{false};
    bool bt2020{false};
    bool fullRange{false};
    bool isHdr{false};
  };

  struct SwYuv420Frame
  {
    const uint8_t* y{nullptr};
    int yStride{0};
    const uint8_t* u{nullptr};
    int uStride{0};
    const uint8_t* v{nullptr};
    int vStride{0};
    bool is10Bit{false};
    bool is422{false};
  };

  CMediaCodecVulkanProcessor();
  ~CMediaCodecVulkanProcessor();

  CMediaCodecVulkanProcessor(const CMediaCodecVulkanProcessor&) = delete;
  CMediaCodecVulkanProcessor& operator=(const CMediaCodecVulkanProcessor&) = delete;

  bool Initialize(uint32_t width,
                  uint32_t height,
                  size_t outputSlotCount,
                  std::string& error,
                  bool nativePassthrough = false);
  void SetColorParams(const ColorParams& params);
  void SetHighProfile(bool enabled);
  // 0 = Normal (60p), 1 = High (30p), 2 = Extra High (24p)
  void SetQualityTier(int tier);
  // 0 = Auto (dynamic GPU classifier + hysteresis), 1 = Anime, 2 = Live-Action
  void SetContentMode(int mode);
  // Returns currently active effective content mode: 1 = Anime, 2 = Live-Action
  int GetEffectiveContentMode() const;
  // Rolling EMA GPU compute+barrier time in milliseconds (0.0f if unavailable)
  float GetLastGpuTimeMs() const;
  // True when Extra High 2-Pass UpRefine temporarily stepped down to 1-Pass to prevent drops
  bool IsAutoSafe1PassActive() const;
  void SetInputReader(std::shared_ptr<CMediaCodecImageReader> reader);
  // On InputRetained or CompleteAsync the processor owns input until drain.
  // When outWriteFenceFd is non-null and VK_KHR_external_semaphore_fd is available,
  // Process may submit asynchronously, return CompleteAsync, and export a sync_fd
  // via *outWriteFenceFd (caller owns the fd).
  ProcessResult Process(AImage* input,
                        size_t outputSlot,
                        std::string& error,
                        int* outWriteFenceFd = nullptr);
  ProcessResult ProcessSwYuv420(const SwYuv420Frame& input,
                                size_t outputSlot,
                                std::string& error,
                                int* outWriteFenceFd = nullptr);
  bool DrainPending(std::chrono::milliseconds timeout);
  bool HasPendingInput() const;
  // Called on the processing thread after the final submitted frame.
  void LogTimings() const;
  AHardwareBuffer* GetOutputBuffer(size_t outputSlot) const;
  // The caller must also retire all buffers and GL reads that reference output
  // slots before resetting the session.
  bool Reset(std::chrono::milliseconds timeout = std::chrono::milliseconds(0));

private:
  struct Impl;
  struct SessionRegistry;
  static SessionRegistry& GetSessionRegistry();
  std::unique_ptr<Impl> m_impl;
  mutable std::mutex m_colorMutex;
  ColorParams m_colorParams;
  std::atomic<int> m_requestedQualityTier{0};
  std::atomic<int> m_requestedContentMode{0};
  std::atomic<int> m_effectiveContentMode{1};
  std::atomic<float> m_emaGpuMs{0.0f};
  std::atomic<bool> m_autoSafe1Pass{false};
  bool m_sessionClaimed{false};
};
