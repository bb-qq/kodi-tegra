/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#pragma once

#include "MediaCodecVulkanSlotTracker.h"
#include "cores/VideoPlayer/Buffers/VideoBuffer.h"
#include "cores/VideoPlayer/DVDCodecs/Video/MediaCodecImageReader.h"
#include "cores/VideoPlayer/DVDCodecs/Video/MediaCodecVulkanProcessor.h"

#include <android/hardware_buffer.h>

#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class CMediaCodecVulkanVideoBufferPool;

class CMediaCodecVulkanVideoBuffer : public CVideoBuffer
{
public:
  CMediaCodecVulkanVideoBuffer(int id, CMediaCodecVulkanVideoBufferPool& pool);
  ~CMediaCodecVulkanVideoBuffer() override;

  const CMediaCodecVulkanSlotTracker::Token& GetToken() const { return m_token; }
  int64_t GetTraceFrameId() const { return m_traceFrameId; }
  int64_t GetPtsMonotonicUs() const { return m_ptsMonotonicUs.load(std::memory_order_relaxed); }
  void SetPtsMonotonicUs(int64_t value)
  {
    m_ptsMonotonicUs.store(value, std::memory_order_relaxed);
  }
  AHardwareBuffer* GetHardwareBuffer() const { return m_hardwareBuffer; }
  CMediaCodecVulkanProcessor::OutputSize GetContentSize() const { return m_contentSize; }
  std::shared_ptr<CMediaCodecVulkanVideoBufferPool> GetOwner() const { return m_ownerShared.lock(); }
  void SetWriteFenceFd(int fd);
  int TakeWriteFenceFd();
  std::optional<uint64_t> RecordRead();
  bool CompleteRead(uint64_t serial, CMediaCodecVulkanSlotTracker::FenceStatus status);
  bool IsCurrent() const { return m_token.epoch != 0; }

private:
  friend class CMediaCodecVulkanVideoBufferPool;
  void SetToken(const CMediaCodecVulkanSlotTracker::Token& token,
                const std::shared_ptr<CMediaCodecVulkanVideoBufferPool>& owner);
  void SetHardwareBuffer(AHardwareBuffer* buffer) { m_hardwareBuffer = buffer; }

  CMediaCodecVulkanVideoBufferPool& m_owner;
  std::weak_ptr<CMediaCodecVulkanVideoBufferPool> m_ownerShared;
  CMediaCodecVulkanSlotTracker::Token m_token{};
  int64_t m_traceFrameId{0};
  std::atomic<int64_t> m_ptsMonotonicUs{0};
  AHardwareBuffer* m_hardwareBuffer{}; // Borrowed from the pool-owned processor.
  CMediaCodecVulkanProcessor::OutputSize m_contentSize;
  std::atomic<int> m_writeFenceFd{-1};
};

class CMediaCodecVulkanVideoBufferPool : public IVideoBufferPool
{
public:
  CMediaCodecVulkanVideoBufferPool(uint32_t width,
                                  uint32_t height,
                                  size_t slotCount,
                                  std::shared_ptr<CMediaCodecImageReader> reader);
  ~CMediaCodecVulkanVideoBufferPool() override;

  bool Initialize(std::string& error,
                  bool nativePassthrough = false,
                  bool switchableNative = false);
  jobject CreateSurface(JNIEnv* env) const;
  std::shared_ptr<CMediaCodecImageReader> GetReader() const { return m_reader; }
  void SetColorParams(const CMediaCodecVulkanProcessor::ColorParams& params);
  void SetHighProfile(bool enabled);
  void SetQualityTier(int tier);
  void SetAutoFallbackEnabled(bool enabled);
  void SetLookAheadBuffers(int buffers);
  void SetFrameBudgetMs(float budgetMs);
  void SetMeasuredFrameBudgetMs(float budgetMs);
  float GetFrameBudgetMs() const;
  void SetHeadroomMs(float headroomMs, float displayLatencyMs);
  float GetHeadroomMs() const;
  void SetPresentOverheadMs(float overheadMs);
  void SetOsdVisible(bool visible);
  bool IsOsdVisible() const;
  void SetContentMode(int mode);
  int GetEffectiveContentMode() const;
  float GetLastGpuTimeMs() const;
  float GetLastRawGpuTimeMs() const;
  CMediaCodecVulkanProcessor::AdaptiveFallback GetLastTimingStage() const;
  float GetDebtMs() const;
  float GetLastProcessWallMs() const;
  CMediaCodecVulkanProcessor::AdaptiveFallback GetAdaptiveFallback() const;
  bool IsAutoSafe1PassActive() const;
  bool HasAvailableSlot() const;
  bool DiscardPendingImages();
  bool AdvanceGeneration();
  bool CompleteRead(const CMediaCodecVulkanSlotTracker::Token& token,
                    uint64_t serial,
                    CMediaCodecVulkanSlotTracker::FenceStatus status);
  CMediaCodecVulkanProcessor::ProcessResult Process(CMediaCodecVulkanVideoBuffer& buffer,
                                                    AImage* image,
                                                    std::string& error);
  CMediaCodecVulkanProcessor::ProcessResult ProcessSwYuv420(
      CMediaCodecVulkanVideoBuffer& buffer,
      const CMediaCodecVulkanProcessor::SwYuv420Frame& input,
      std::string& error);

  CVideoBuffer* Get() override;
  void Return(int id) override;
  bool IsInitialized() const { return m_initialized; }

private:
  friend class CMediaCodecVulkanVideoBuffer;
  std::optional<uint64_t> RecordRead(const CMediaCodecVulkanSlotTracker::Token& token);

  const uint32_t m_width;
  const uint32_t m_height;
  std::shared_ptr<CMediaCodecImageReader> m_reader;
  CMediaCodecVulkanProcessor m_processor;
  CMediaCodecVulkanSlotTracker m_slots;
  uint64_t m_generation{0};
  std::vector<std::unique_ptr<CMediaCodecVulkanVideoBuffer>> m_buffers;
  std::atomic<float> m_lastProcessWallMs{0.0f};
  bool m_initialized{false};
};
