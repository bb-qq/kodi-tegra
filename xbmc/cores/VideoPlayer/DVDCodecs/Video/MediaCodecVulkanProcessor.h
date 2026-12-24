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

  enum class AdaptiveFallback : int
  {
    None = 0,
    Safe1Pass = 1,
    StepHigh = 2,
    StepNormal = 3,
    Bypass = 4,
    Native = 5,
    Count = 6,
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
  static bool HasActiveSession();

  CMediaCodecVulkanProcessor(const CMediaCodecVulkanProcessor&) = delete;
  CMediaCodecVulkanProcessor& operator=(const CMediaCodecVulkanProcessor&) = delete;

  struct OutputSize
  {
    uint32_t width{};
    uint32_t height{};
  };

  bool Initialize(uint32_t width,
                  uint32_t height,
                  size_t outputSlotCount,
                  std::string& error,
                  bool nativePassthrough = false,
                  bool switchableNative = false);
  void SetColorParams(const ColorParams& params);
  void SetHighProfile(bool enabled);
  // -1 = Native (switchable sessions), 0 = Normal, 1 = High, 2 = Extra High.
  void SetQualityTier(int tier);
  // True = full multi-stage Auto fallback; false = Safe1Pass only (Extra High 2P -> 1P)
  void SetAutoFallbackEnabled(bool enabled);
  // Configured look-ahead buffer count (4-15) used to gate deep fallbacks by Buf headroom
  void SetLookAheadBuffers(int buffers);
  // Frame time budget in milliseconds (e.g. 41.7 ms for 24p, 16.7 ms for 60p)
  void SetFrameBudgetMs(float budgetMs);
  // Measured VFR/PTS frame budget override in milliseconds (<= 1.0f clears override)
  void SetMeasuredFrameBudgetMs(float budgetMs);
  float GetFrameBudgetMs() const;
  // Latest playback headroom in milliseconds (PTS - playingClock); pass <= -1000.0f if unavailable
  void SetHeadroomMs(float headroomMs, float displayLatencyMs);
  float GetHeadroomMs() const;
  // Measured CPU/present overhead in milliseconds used for dynamic budget margin
  void SetPresentOverheadMs(float overheadMs);
  // True while an OSD/dialog overlay is visible on top of video
  void SetOsdVisible(bool visible);
  bool IsOsdVisible() const;
  // 0 = Auto (dynamic GPU classifier + hysteresis), 1 = Anime, 2 = Live-Action
  void SetContentMode(int mode);
  // Returns currently active effective content mode: 1 = Anime, 2 = Live-Action
  int GetEffectiveContentMode() const;
  // Rolling EMA GPU compute+barrier time in milliseconds (0.0f if unavailable)
  float GetLastGpuTimeMs() const;
  // Last completed frame raw GPU time (ms) and its AdaptiveFallback stage
  float GetLastRawGpuTimeMs() const;
  AdaptiveFallback GetLastTimingStage() const;
  // Current leaky-bucket overrun debt in milliseconds
  float GetDebtMs() const;
  // Active budget-driven adaptive fallback stage
  AdaptiveFallback GetAdaptiveFallback() const;
  // True when Extra High 2-Pass UpRefine temporarily stepped down to 1-Pass
  bool IsAutoSafe1PassActive() const;
  // Shared formatter for HW/SW ProcessInfo OSD upscaler label
  static std::string FormatUpscalerLabel(bool isAutoPreset,
                                         const char* effectiveName,
                                         int qualityTier,
                                         int effectiveContentMode,
                                         AdaptiveFallback fallback);
  void SetInputReader(std::shared_ptr<CMediaCodecImageReader> reader);
  // On InputRetained or CompleteAsync the processor owns input until drain.
  // When outWriteFenceFd is non-null and VK_KHR_external_semaphore_fd is available,
  // Process may submit asynchronously, return CompleteAsync, and export a sync_fd
  // via *outWriteFenceFd (caller owns the fd).
  ProcessResult Process(AImage* input,
                        size_t outputSlot,
                        std::string& error,
                        int* outWriteFenceFd = nullptr,
                        int64_t traceFrameId = 0);
  ProcessResult ProcessSwYuv420(const SwYuv420Frame& input,
                                size_t outputSlot,
                                std::string& error,
                                int* outWriteFenceFd = nullptr,
                                int64_t traceFrameId = 0);
  bool DrainPending(std::chrono::milliseconds timeout);
  bool HasPendingInput() const;
  // Called on the processing thread after the final submitted frame.
  void LogTimings() const;
  AHardwareBuffer* GetOutputBuffer(size_t outputSlot) const;
  OutputSize GetOutputSize(size_t outputSlot) const;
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
  std::atomic<bool> m_autoFallbackEnabled{true};
  std::atomic<int> m_lookAheadBuffers{6};
  std::atomic<float> m_frameBudgetMs{41.67f};
  std::atomic<float> m_measuredFrameBudgetMs{0.0f};
  std::atomic<float> m_headroomMs{-1000.0f};
  std::atomic<float> m_displayLatencyMs{0.0f};
  std::atomic<float> m_presentOverheadMs{1.6f};
  std::atomic<bool> m_osdVisible{false};
  std::atomic<int> m_requestedContentMode{0};
  std::atomic<int> m_effectiveContentMode{1};
  std::atomic<float> m_emaGpuMs{0.0f};
  std::atomic<float> m_lastRawGpuMs{0.0f};
  std::atomic<int> m_lastTimingStage{0};
  std::atomic<float> m_debtMs{0.0f};
  std::atomic<int> m_adaptiveFallback{0};
  bool m_sessionClaimed{false};
};
