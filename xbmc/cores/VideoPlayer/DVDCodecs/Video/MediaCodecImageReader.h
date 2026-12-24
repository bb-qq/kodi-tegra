/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#pragma once

#include <media/NdkImage.h>
#include <media/NdkImageReader.h>

#include <android/native_window.h>
#include <jni.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

class CMediaCodecImageReader
{
public:
  CMediaCodecImageReader() = default;
  ~CMediaCodecImageReader();

  CMediaCodecImageReader(const CMediaCodecImageReader&) = delete;
  CMediaCodecImageReader& operator=(const CMediaCodecImageReader&) = delete;

  bool Initialize(int width, int height, int maxImages);
  // Caller must stop the producer and delete every acquired AImage after its
  // Vulkan read completes before Reset/destruction. AImageReader_delete also
  // returns images still held by callers; this wrapper does not own them.
  void Reset();
  bool IsInitialized() const { return m_reader != nullptr; }
  jobject CreateSurface(JNIEnv* env) const;
  media_status_t AcquireNextImage(AImage** image,
                                  int64_t& timestampNs,
                                  // Must be positive; bounds image acquisition
                                  // and acquire-fence wait with one deadline.
                                  std::chrono::milliseconds timeout);

private:
  static void OnImageAvailable(void* context, AImageReader* reader);

  AImageReader* m_reader{nullptr};
  ANativeWindow* m_window{nullptr};
  std::mutex m_notifyMutex;
  std::condition_variable m_notifyCv;
  uint64_t m_pendingNotifications{0};
};
