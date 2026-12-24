/*
 *  Copyright (C) 2026 Team Kodi
 *  See LICENSES/README.md for more information.
 *  SPDX-License-Identifier: GPL-2.0-or-later
 */

#pragma once

#include <android/trace.h>
#include <dlfcn.h>

#include <atomic>
#include <cstdint>

namespace KODI::VIDEO::VULKAN_TRACE
{
inline auto CounterFunction()
{
  // ATrace_setCounter is available from API 29. Kodi also supports API 26–28.
  using SetCounter = void (*)(const char*, int64_t);
  static const auto setCounter = reinterpret_cast<SetCounter>(dlsym(RTLD_DEFAULT, "ATrace_setCounter"));
  return setCounter;
}

inline auto BeginAsyncFunction()
{
  using BeginAsync = void (*)(const char*, int32_t);
  static const auto fn =
      reinterpret_cast<BeginAsync>(dlsym(RTLD_DEFAULT, "ATrace_beginAsyncSection"));
  return fn;
}

inline auto EndAsyncFunction()
{
  using EndAsync = void (*)(const char*, int32_t);
  static const auto fn = reinterpret_cast<EndAsync>(dlsym(RTLD_DEFAULT, "ATrace_endAsyncSection"));
  return fn;
}

inline int64_t NextFrameId()
{
  static std::atomic<int64_t> sequence{0};
  return ATrace_isEnabled() && CounterFunction()
             ? sequence.fetch_add(1, std::memory_order_relaxed) + 1
             : 0;
}

inline void Counter(const char* name, int64_t value)
{
  if (const auto setCounter = CounterFunction())
    setCounter(name, value);
}

inline void BeginAsyncSection(const char* name, int32_t cookie)
{
  if (const auto fn = BeginAsyncFunction())
    fn(name, cookie);
}

inline void EndAsyncSection(const char* name, int32_t cookie)
{
  if (const auto fn = EndAsyncFunction())
    fn(name, cookie);
}

inline std::atomic<uint64_t>& SessionIdStorage()
{
  static std::atomic<uint64_t> sessionId{0};
  return sessionId;
}

inline uint64_t NextSessionId()
{
  return SessionIdStorage().fetch_add(1, std::memory_order_relaxed) + 1;
}

inline uint64_t CurrentSessionId()
{
  return SessionIdStorage().load(std::memory_order_relaxed);
}
} // namespace KODI::VIDEO::VULKAN_TRACE
