set(SOURCES OSScreenSaverAndroid.cpp
            WinEventsAndroid.cpp
            WinSystemAndroid.cpp
            AndroidUtils.cpp
            VideoSyncAndroid.cpp)

set(HEADERS OSScreenSaverAndroid.h
            WinEventsAndroid.h
            WinSystemAndroid.h
            AndroidUtils.h
            VideoSyncAndroid.h)

if(TARGET ${APP_NAME_LC}::OpenGLES)
  list(APPEND SOURCES WinSystemAndroidGLESContext.cpp)
  list(APPEND HEADERS WinSystemAndroidGLESContext.h)
endif()

core_add_library(windowing_android)

if(KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
  target_compile_definitions(windowing_android PRIVATE KODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT)
endif()
