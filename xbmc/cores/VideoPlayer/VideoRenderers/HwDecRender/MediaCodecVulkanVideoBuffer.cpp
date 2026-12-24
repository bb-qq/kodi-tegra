/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#include "MediaCodecVulkanVideoBuffer.h"
#include "MediaCodecVulkanTrace.h"

#include <poll.h>
#include <unistd.h>

#include <chrono>
#include <mutex>

CMediaCodecVulkanVideoBuffer::CMediaCodecVulkanVideoBuffer(
    int id, CMediaCodecVulkanVideoBufferPool& pool)
  : CVideoBuffer(id), m_owner(pool)
{
  m_pixFormat = AV_PIX_FMT_RGBA;
}

CMediaCodecVulkanVideoBuffer::~CMediaCodecVulkanVideoBuffer()
{
  const int fd = m_writeFenceFd.exchange(-1, std::memory_order_acq_rel);
  if (fd >= 0)
    close(fd);
}

void CMediaCodecVulkanVideoBuffer::SetWriteFenceFd(int fd)
{
  const int prev = m_writeFenceFd.exchange(fd, std::memory_order_acq_rel);
  if (prev >= 0 && prev != fd)
    close(prev);
}

int CMediaCodecVulkanVideoBuffer::TakeWriteFenceFd()
{
  return m_writeFenceFd.exchange(-1, std::memory_order_acq_rel);
}

void CMediaCodecVulkanVideoBuffer::SetToken(
    const CMediaCodecVulkanSlotTracker::Token& token,
    const std::shared_ptr<CMediaCodecVulkanVideoBufferPool>& owner)
{
  SetWriteFenceFd(-1);
  m_token = token;
  m_traceFrameId = 0;
  m_ptsMonotonicUs.store(0, std::memory_order_relaxed);
  m_ownerShared = owner;
  m_hardwareBuffer = nullptr;
}

std::optional<uint64_t> CMediaCodecVulkanVideoBuffer::RecordRead()
{
  return m_owner.RecordRead(m_token);
}

bool CMediaCodecVulkanVideoBuffer::CompleteRead(
    uint64_t serial, CMediaCodecVulkanSlotTracker::FenceStatus status)
{
  return m_owner.CompleteRead(m_token, serial, status);
}

CMediaCodecVulkanVideoBufferPool::CMediaCodecVulkanVideoBufferPool(
    uint32_t width,
    uint32_t height,
    size_t slotCount,
    std::shared_ptr<CMediaCodecImageReader> reader)
  : m_width(width),
    m_height(height),
    m_reader(std::move(reader)),
    m_slots(static_cast<uint32_t>(slotCount))
{
}

CMediaCodecVulkanVideoBufferPool::~CMediaCodecVulkanVideoBufferPool()
{
  // If a submitted Vulkan job is still pending, wait briefly for normal async
  // completion before falling back to bounded quarantine. Reset() must never
  // return an AImage that the device may still be reading.
  constexpr auto kTeardownWait = std::chrono::milliseconds(500);
  if (m_processor.HasPendingInput())
  {
    m_processor.Reset(kTeardownWait);
    return;
  }
  if (m_processor.Reset(kTeardownWait) && m_reader)
    m_reader->Reset();
}

bool CMediaCodecVulkanVideoBufferPool::Initialize(std::string& error,
                                                  bool nativePassthrough,
                                                  bool switchableNative)
{
  if (m_initialized || (m_reader && !m_reader->IsInitialized()) || m_width == 0 || m_height == 0)
  {
    error = "ImageReader or output pool is not ready";
    return false;
  }

  if (!m_processor.Initialize(m_width, m_height, m_slots.GetSlotCount(), error, nativePassthrough,
                              switchableNative || (m_reader != nullptr)))
    return false;
  if (m_reader)
    m_processor.SetInputReader(m_reader);
  if (!m_slots.AdvanceGeneration(++m_generation))
  {
    error = "Could not initialize the output slot generation";
    m_processor.Reset(std::chrono::milliseconds(0));
    return false;
  }

  m_buffers.reserve(m_slots.GetSlotCount());
  for (uint32_t i = 0; i < m_slots.GetSlotCount(); ++i)
    m_buffers.emplace_back(std::make_unique<CMediaCodecVulkanVideoBuffer>(i, *this));
  m_initialized = true;
  return true;
}

jobject CMediaCodecVulkanVideoBufferPool::CreateSurface(JNIEnv* env) const
{
  return m_reader ? m_reader->CreateSurface(env) : nullptr;
}

bool CMediaCodecVulkanVideoBufferPool::DiscardPendingImages()
{
  if (!m_reader || !m_reader->IsInitialized())
    return false;

  // A seek/flush invalidates frames already queued by the old decoder epoch.
  // Drain only currently available images; future frames are identified by PTS.
  for (unsigned int i = 0; i < 16; ++i)
  {
    AImage* image = nullptr;
    int64_t timestampNs = 0;
    const auto status = m_reader->AcquireNextImage(&image, timestampNs,
                                                    std::chrono::milliseconds(1));
    if (status == AMEDIA_IMGREADER_NO_BUFFER_AVAILABLE)
      return true;
    if (status != AMEDIA_OK || !image)
      return false;
    AImage_delete(image);
  }
  return false;
}

bool CMediaCodecVulkanVideoBufferPool::AdvanceGeneration()
{
  if (m_generation == UINT64_MAX)
    return false;
  return m_slots.AdvanceGeneration(++m_generation);
}

void CMediaCodecVulkanVideoBufferPool::SetColorParams(
    const CMediaCodecVulkanProcessor::ColorParams& params)
{
  m_processor.SetColorParams(params);
}

void CMediaCodecVulkanVideoBufferPool::SetHighProfile(bool enabled)
{
  m_processor.SetHighProfile(enabled);
}

void CMediaCodecVulkanVideoBufferPool::SetQualityTier(int tier)
{
  m_processor.SetQualityTier(tier);
}

void CMediaCodecVulkanVideoBufferPool::SetAutoFallbackEnabled(bool enabled)
{
  m_processor.SetAutoFallbackEnabled(enabled);
}

void CMediaCodecVulkanVideoBufferPool::SetLookAheadBuffers(int buffers)
{
  m_processor.SetLookAheadBuffers(buffers);
}

void CMediaCodecVulkanVideoBufferPool::SetFrameBudgetMs(float budgetMs)
{
  m_processor.SetFrameBudgetMs(budgetMs);
}

void CMediaCodecVulkanVideoBufferPool::SetMeasuredFrameBudgetMs(float budgetMs)
{
  m_processor.SetMeasuredFrameBudgetMs(budgetMs);
}

float CMediaCodecVulkanVideoBufferPool::GetFrameBudgetMs() const
{
  return m_processor.GetFrameBudgetMs();
}

void CMediaCodecVulkanVideoBufferPool::SetHeadroomMs(float headroomMs, float displayLatencyMs)
{
  m_processor.SetHeadroomMs(headroomMs, displayLatencyMs);
}

float CMediaCodecVulkanVideoBufferPool::GetHeadroomMs() const
{
  return m_processor.GetHeadroomMs();
}

void CMediaCodecVulkanVideoBufferPool::SetPresentOverheadMs(float overheadMs)
{
  m_processor.SetPresentOverheadMs(overheadMs);
}

void CMediaCodecVulkanVideoBufferPool::SetOsdVisible(bool visible)
{
  m_processor.SetOsdVisible(visible);
}

bool CMediaCodecVulkanVideoBufferPool::IsOsdVisible() const
{
  return m_processor.IsOsdVisible();
}

void CMediaCodecVulkanVideoBufferPool::SetContentMode(int mode)
{
  m_processor.SetContentMode(mode);
}

int CMediaCodecVulkanVideoBufferPool::GetEffectiveContentMode() const
{
  return m_processor.GetEffectiveContentMode();
}

float CMediaCodecVulkanVideoBufferPool::GetLastGpuTimeMs() const
{
  return m_processor.GetLastGpuTimeMs();
}

float CMediaCodecVulkanVideoBufferPool::GetLastRawGpuTimeMs() const
{
  return m_processor.GetLastRawGpuTimeMs();
}

CMediaCodecVulkanProcessor::AdaptiveFallback
CMediaCodecVulkanVideoBufferPool::GetLastTimingStage() const
{
  return m_processor.GetLastTimingStage();
}

float CMediaCodecVulkanVideoBufferPool::GetDebtMs() const
{
  return m_processor.GetDebtMs();
}

float CMediaCodecVulkanVideoBufferPool::GetLastProcessWallMs() const
{
  return m_lastProcessWallMs.load(std::memory_order_relaxed);
}

CMediaCodecVulkanProcessor::AdaptiveFallback
CMediaCodecVulkanVideoBufferPool::GetAdaptiveFallback() const
{
  return m_processor.GetAdaptiveFallback();
}

bool CMediaCodecVulkanVideoBufferPool::IsAutoSafe1PassActive() const
{
  return m_processor.IsAutoSafe1PassActive();
}

bool CMediaCodecVulkanVideoBufferPool::HasAvailableSlot() const
{
  return m_initialized && m_slots.HasFreeSlot();
}

CMediaCodecVulkanProcessor::ProcessResult CMediaCodecVulkanVideoBufferPool::Process(
    CMediaCodecVulkanVideoBuffer& buffer, AImage* image, std::string& error)
{
  if (!m_initialized || !buffer.IsCurrent() || buffer.GetToken().slot >= m_buffers.size())
  {
    error = "Output buffer was not reserved from this initialized pool";
    return CMediaCodecVulkanProcessor::ProcessResult::Failed;
  }

  int writeFenceFd = -1;
  const auto processStart = std::chrono::steady_clock::now();
  buffer.m_traceFrameId = KODI::VIDEO::VULKAN_TRACE::NextFrameId();
  const auto result = m_processor.Process(image, buffer.GetToken().slot, error, &writeFenceFd,
                                          buffer.m_traceFrameId);
  const auto processMs = std::chrono::duration<float, std::milli>(
                             std::chrono::steady_clock::now() - processStart)
                             .count();
  const bool ok = result == CMediaCodecVulkanProcessor::ProcessResult::Complete ||
                  result == CMediaCodecVulkanProcessor::ProcessResult::CompleteAsync;
  if (!ok)
  {
    if (writeFenceFd >= 0)
      close(writeFenceFd);
    m_slots.CompleteWrite(buffer.GetToken(), CMediaCodecVulkanSlotTracker::FenceStatus::Failed);
    return result;
  }
  m_lastProcessWallMs.store(processMs, std::memory_order_relaxed);

  if (!m_slots.CompleteWrite(buffer.GetToken(), CMediaCodecVulkanSlotTracker::FenceStatus::Signaled) ||
      !m_slots.MarkCheckedOut(buffer.GetToken()))
  {
    if (writeFenceFd >= 0)
      close(writeFenceFd);
    error = "Could not publish the completed Vulkan output slot";
    return CMediaCodecVulkanProcessor::ProcessResult::Failed;
  }
  buffer.SetWriteFenceFd(writeFenceFd);
  buffer.SetHardwareBuffer(m_processor.GetOutputBuffer(buffer.GetToken().slot));
  buffer.m_contentSize = m_processor.GetOutputSize(buffer.GetToken().slot);
  if (!buffer.GetHardwareBuffer())
  {
    buffer.SetWriteFenceFd(-1);
    error = "Vulkan processor returned an empty output AHardwareBuffer";
    return CMediaCodecVulkanProcessor::ProcessResult::Failed;
  }
  return result;
}

CMediaCodecVulkanProcessor::ProcessResult CMediaCodecVulkanVideoBufferPool::ProcessSwYuv420(
    CMediaCodecVulkanVideoBuffer& buffer,
    const CMediaCodecVulkanProcessor::SwYuv420Frame& input,
    std::string& error)
{
  if (!m_initialized || !buffer.IsCurrent() || buffer.GetToken().slot >= m_buffers.size())
  {
    error = "Output buffer was not reserved from this initialized pool";
    return CMediaCodecVulkanProcessor::ProcessResult::Failed;
  }

  int writeFenceFd = -1;
  const auto processStart = std::chrono::steady_clock::now();
  buffer.m_traceFrameId = KODI::VIDEO::VULKAN_TRACE::NextFrameId();
  const auto result = m_processor.ProcessSwYuv420(input, buffer.GetToken().slot, error,
                                                  &writeFenceFd, buffer.m_traceFrameId);
  const auto processMs = std::chrono::duration<float, std::milli>(
                             std::chrono::steady_clock::now() - processStart)
                             .count();
  const bool ok = result == CMediaCodecVulkanProcessor::ProcessResult::Complete ||
                  result == CMediaCodecVulkanProcessor::ProcessResult::CompleteAsync;
  if (!ok)
  {
    if (writeFenceFd >= 0)
      close(writeFenceFd);
    m_slots.CompleteWrite(buffer.GetToken(), CMediaCodecVulkanSlotTracker::FenceStatus::Failed);
    return result;
  }
  m_lastProcessWallMs.store(processMs, std::memory_order_relaxed);

  if (!m_slots.CompleteWrite(buffer.GetToken(), CMediaCodecVulkanSlotTracker::FenceStatus::Signaled) ||
      !m_slots.MarkCheckedOut(buffer.GetToken()))
  {
    if (writeFenceFd >= 0)
      close(writeFenceFd);
    error = "Could not publish the completed Vulkan output slot";
    return CMediaCodecVulkanProcessor::ProcessResult::Failed;
  }
  buffer.SetWriteFenceFd(writeFenceFd);
  buffer.SetHardwareBuffer(m_processor.GetOutputBuffer(buffer.GetToken().slot));
  buffer.m_contentSize = m_processor.GetOutputSize(buffer.GetToken().slot);
  if (!buffer.GetHardwareBuffer())
  {
    buffer.SetWriteFenceFd(-1);
    error = "Vulkan processor returned an empty output AHardwareBuffer";
    return CMediaCodecVulkanProcessor::ProcessResult::Failed;
  }
  return result;
}

CVideoBuffer* CMediaCodecVulkanVideoBufferPool::Get()
{
  if (!m_initialized)
    return nullptr;
  const auto token = m_slots.TryReserve();
  if (!token)
    return nullptr;

  auto& buffer = *m_buffers[token->slot];
  auto self = std::static_pointer_cast<CMediaCodecVulkanVideoBufferPool>(GetPtr());
  buffer.SetToken(*token, self);
  buffer.Acquire(std::move(self));
  return &buffer;
}

void CMediaCodecVulkanVideoBufferPool::Return(int id)
{
  if (id < 0 || static_cast<size_t>(id) >= m_buffers.size())
    return;
  auto& buffer = *m_buffers[id];
  const int pendingWriteFd = buffer.TakeWriteFenceFd();
  if (pendingWriteFd >= 0)
  {
    pollfd pfd{pendingWriteFd, POLLIN, 0};
    poll(&pfd, 1, 200);
    close(pendingWriteFd);
  }
  // Returning the token makes this buffer available to the decoder thread.
  buffer.SetHardwareBuffer(nullptr);
  m_slots.Return(buffer.GetToken());
}

std::optional<uint64_t> CMediaCodecVulkanVideoBufferPool::RecordRead(
    const CMediaCodecVulkanSlotTracker::Token& token)
{
  return m_slots.RecordRead(token);
}

bool CMediaCodecVulkanVideoBufferPool::CompleteRead(
    const CMediaCodecVulkanSlotTracker::Token& token,
    uint64_t serial,
    CMediaCodecVulkanSlotTracker::FenceStatus status)
{
  return m_slots.CompleteRead(token, serial, status);
}
