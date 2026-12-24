/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#include "MediaCodecImageReader.h"

#include <android/hardware_buffer.h>
#include <android/native_window_jni.h>

#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <limits>

CMediaCodecImageReader::~CMediaCodecImageReader()
{
  Reset();
}

void CMediaCodecImageReader::OnImageAvailable(void* context, AImageReader*)
{
  auto* self = static_cast<CMediaCodecImageReader*>(context);
  if (!self)
    return;
  {
    std::lock_guard<std::mutex> lock(self->m_notifyMutex);
    ++self->m_pendingNotifications;
  }
  self->m_notifyCv.notify_one();
}

bool CMediaCodecImageReader::Initialize(int width, int height, int maxImages)
{
  Reset();
  if (width <= 0 || height <= 0 || maxImages < 2)
    return false;

  const uint64_t usage = AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE;
  if (AImageReader_newWithUsage(width, height, AIMAGE_FORMAT_YUV_420_888, usage, maxImages,
                                &m_reader) != AMEDIA_OK)
  {
    Reset();
    return false;
  }

  AImageReader_ImageListener imageListener{};
  imageListener.context = this;
  imageListener.onImageAvailable = &CMediaCodecImageReader::OnImageAvailable;
  if (AImageReader_setImageListener(m_reader, &imageListener) != AMEDIA_OK)
  {
    Reset();
    return false;
  }

  // The Vulkan input cache holds its own AHardwareBuffer references and may
  // keep a removed allocation until bounded eviction or session teardown.
  // The NDK explicitly permits this if those references are later released.
  // The callback holds no context, so it cannot outlive a C++ owner.
  AImageReader_BufferRemovedListener removed{};
  removed.onBufferRemoved = [](void*, AImageReader*, AHardwareBuffer*) {};
  if (AImageReader_setBufferRemovedListener(m_reader, &removed) != AMEDIA_OK)
  {
    Reset();
    return false;
  }

  if (AImageReader_getWindow(m_reader, &m_window) != AMEDIA_OK || !m_window)
  {
    Reset();
    return false;
  }
  ANativeWindow_acquire(m_window);
  return true;
}

void CMediaCodecImageReader::Reset()
{
  if (m_reader)
  {
    AImageReader_setImageListener(m_reader, nullptr);
    AImageReader_setBufferRemovedListener(m_reader, nullptr);
    AImageReader_delete(m_reader);
    m_reader = nullptr;
  }
  if (m_window)
  {
    ANativeWindow_release(m_window);
    m_window = nullptr;
  }
  {
    std::lock_guard<std::mutex> lock(m_notifyMutex);
    m_pendingNotifications = 0;
  }
}

jobject CMediaCodecImageReader::CreateSurface(JNIEnv* env) const
{
  return m_window && env ? ANativeWindow_toSurface(env, m_window) : nullptr;
}

media_status_t CMediaCodecImageReader::AcquireNextImage(AImage** image,
                                                         int64_t& timestampNs,
                                                         std::chrono::milliseconds timeout)
{
  if (!m_reader || !image)
    return AMEDIA_ERROR_INVALID_PARAMETER;
  if (timeout <= std::chrono::milliseconds::zero())
    return AMEDIA_ERROR_INVALID_PARAMETER;

  *image = nullptr;
  timestampNs = 0;
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  media_status_t status = AMEDIA_IMGREADER_NO_BUFFER_AVAILABLE;
  int acquireFenceFd = -1;
  for (;;)
  {
    uint64_t seenNotifications = 0;
    {
      std::lock_guard<std::mutex> lock(m_notifyMutex);
      seenNotifications = m_pendingNotifications;
    }
    status = AImageReader_acquireNextImageAsync(m_reader, image, &acquireFenceFd);
    if (status != AMEDIA_IMGREADER_NO_BUFFER_AVAILABLE)
      break;
    if (std::chrono::steady_clock::now() >= deadline)
      break;
    std::unique_lock<std::mutex> lock(m_notifyMutex);
    if (!m_notifyCv.wait_until(lock, deadline,
                               [&] { return m_pendingNotifications != seenNotifications; }))
      break;
  }

  if (status != AMEDIA_OK || !*image)
  {
    if (acquireFenceFd >= 0)
      close(acquireFenceFd);
    return status;
  }

  if (acquireFenceFd >= 0)
  {
    const auto remaining = deadline - std::chrono::steady_clock::now();
    const auto remainingMs = std::chrono::ceil<std::chrono::milliseconds>(remaining).count();
    const int pollTimeout = static_cast<int>(std::clamp<std::int64_t>(
        remainingMs, 0, std::numeric_limits<int>::max()));
    pollfd fence{acquireFenceFd, POLLIN, 0};
    const int pollResult = poll(&fence, 1, pollTimeout);
    const int events = fence.revents;
    close(acquireFenceFd);
    if (pollResult <= 0 || (events & POLLIN) == 0 ||
        (events & (POLLERR | POLLHUP | POLLNVAL)) != 0)
    {
      AImage_delete(*image);
      *image = nullptr;
      return AMEDIA_ERROR_UNKNOWN;
    }
  }

  status = AImage_getTimestamp(*image, &timestampNs);
  if (status != AMEDIA_OK)
  {
    AImage_delete(*image);
    *image = nullptr;
  }
  return status;
}
