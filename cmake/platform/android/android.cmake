set(PLATFORM_REQUIRED_DEPS LibAndroidJNI OpenGLES EGL LibZip)
set(PLATFORM_OPTIONAL_DEPS_EXCLUDE CEC)
set(APP_RENDER_SYSTEM gles)
list(APPEND PLATFORM_OPTIONAL_DEPS LibDovi)

option(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT
       "Enable the isolated Android MediaCodec ImageReader/Vulkan video path" OFF)

# Store SDK compile version
set(TARGET_SDK 37)
# Minimum supported SDK version
if(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  set(TARGET_MINSDK 26)

  # TARGET_MINSDK is packaged into the manifest, but it does not control the
  # NDK headers or the platform symbols used by the native compiler. This
  # experiment calls NDK Media APIs introduced in API 26, so also require an
  # API-26-or-newer compile target. Kodi's depends toolchain encodes this in
  # the compiler name (for example aarch64-linux-android26-clang++); the
  # upstream NDK CMake toolchain exposes CMAKE_ANDROID_API instead.
  set(_mediacodec_vk_compile_api "")
  if(DEFINED CMAKE_ANDROID_API AND CMAKE_ANDROID_API MATCHES "^[0-9]+$")
    set(_mediacodec_vk_compile_api "${CMAKE_ANDROID_API}")
  elseif(CMAKE_CXX_COMPILER MATCHES "android([0-9]+)-clang")
    set(_mediacodec_vk_compile_api "${CMAKE_MATCH_1}")
  endif()
  if(_mediacodec_vk_compile_api STREQUAL "" OR _mediacodec_vk_compile_api LESS 26)
    message(FATAL_ERROR
      "KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT requires an Android NDK compile API >= 26. "
      "Detected compiler='${CMAKE_CXX_COMPILER}', CMAKE_ANDROID_API='${CMAKE_ANDROID_API}'.")
  endif()
else()
  set(TARGET_MINSDK 24)
endif()

set(${CORE_SYSTEM_NAME}_SEARCH_CONFIG NO_DEFAULT_PATH CACHE STRING "")
