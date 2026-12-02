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
  AHardwareBuffer* GetHardwareBuffer() const { return m_hardwareBuffer; }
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
  AHardwareBuffer* m_hardwareBuffer{}; // Borrowed from the pool-owned processor.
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

  bool Initialize(std::string& error, bool nativePassthrough = false);
  jobject CreateSurface(JNIEnv* env) const;
  std::shared_ptr<CMediaCodecImageReader> GetReader() const { return m_reader; }
  void SetColorParams(const CMediaCodecVulkanProcessor::ColorParams& params);
  void SetHighProfile(bool enabled);
  void SetQualityTier(int tier);
  void SetContentMode(int mode);
  int GetEffectiveContentMode() const;
  float GetLastGpuTimeMs() const;
  float GetLastProcessWallMs() const;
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
