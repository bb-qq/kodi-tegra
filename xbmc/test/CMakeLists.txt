set(SOURCES TestAutoSwitch.cpp
            TestBasicEnvironment.cpp
            TestCueDocument.cpp
            TestDateTime.cpp
            TestDateTimeSpan.cpp
            TestEpisodeUtils.cpp
            TestFileItem.cpp
            TestLangInfo.cpp
            TestMediaManager.cpp
            TestMediaSource.cpp
            TestPasswordManager.cpp
            TestPlayListPlayer.cpp
            TestTextureCacheJob.cpp
            TestURL.cpp
            TestUtil.cpp
            TestMediaCodecVulkanSlotTracker.cpp
            TestUtils.cpp)

# The Android Kodi library owns this source. Other platforms need it in the
# test library so the state-machine unit tests can link without renderer code.
if(NOT CORE_SYSTEM_NAME STREQUAL android)
  list(APPEND SOURCES ../cores/VideoPlayer/VideoRenderers/HwDecRender/MediaCodecVulkanSlotTracker.cpp)
endif()

set(HEADERS TestBasicEnvironment.h
            TestUtils.h)

core_add_test_library(xbmc_test)
