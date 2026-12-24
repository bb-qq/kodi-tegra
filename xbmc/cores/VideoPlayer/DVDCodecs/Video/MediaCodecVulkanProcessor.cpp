/*
 *  Copyright (C) 2026 Team Kodi
 *  This file is part of Kodi - https://kodi.tv
 *
 *  SPDX-License-Identifier: GPL-2.0-or-later
 *  See LICENSES/README.md for more information.
 */

#include "MediaCodecVulkanProcessor.h"
#include "cores/VideoPlayer/VideoRenderers/HwDecRender/MediaCodecVulkanTrace.h"

#include "MediaCodecYuvToRgbaSpv.h"
#include "MediaCodecGpuProbeWriteSpv.h"
#include "MediaCodecJincFusedSpv.h"
#include "MediaCodecJincFused3xSpv.h"
#include "MediaCodecYuvDebandSpv.h"
#include "MediaCodecYuvDebandYSpv.h"
#include "MediaCodecYuvDebandUVSpv.h"
#include "MediaCodecYuvThinEdgesSpv.h"
#include "MediaCodecHighDeringYSpv.h"
#include "MediaCodecHighEnhanceYSpv.h"
#include "MediaCodecHighUpRefineSpv.h"
#include "MediaCodecHighUpRefinePass0Spv.h"
#include "MediaCodecHighUpRefinePass1Spv.h"
#include "MediaCodecHighDeblockFusedSpv.h"
#include "MediaCodecExtraHighDeblockFusedSpv.h"
#include "MediaCodecLiveSR2xFastSpv.h"
#include "MediaCodecLiveSR2xSpv.h"
#include "MediaCodecContentClassifySpv.h"
#include "MediaCodec4kCleanSpv.h"
#if !defined(KODITEGRA_JINC_AR_PROBE) && __has_include("cores/VideoSettings.h")
#include "cores/VideoSettings.h"
#define KODITEGRA_HAS_VIDEO_SETTINGS 1
#endif
#if !defined(KODITEGRA_JINC_AR_PROBE) && __has_include("utils/log.h")
#include "utils/log.h"
#define KODITEGRA_HAS_CLOG 1
#endif
#if defined(KODITEGRA_JINC_AR_PROBE)
#include "jinc_luma_ar_spv.h"
#include "jinc_luma_ar_half_spv.h"
#include "madvr_chroma_spv.h"
#endif
#include "MediaCodecJincYuv420Spv.h"
#include "MediaCodecImageReader.h"

#include <android/hardware_buffer.h>
#include <android/log.h>
#include <sys/system_properties.h>

#define VK_USE_PLATFORM_ANDROID_KHR 1
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>

#include <algorithm>
#include <cstring>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <mutex>
#include <vector>

namespace
{
bool CheckVk(VkResult result, const char* operation, std::string& error)
{
  if (result == VK_SUCCESS)
    return true;
  error = std::string(operation) + " failed: " + std::to_string(result);
  return false;
}

bool HasDeviceExtension(VkPhysicalDevice physical, const char* name)
{
  uint32_t count = 0;
  if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr) != VK_SUCCESS)
    return false;
  std::vector<VkExtensionProperties> properties(count);
  if (vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, properties.data()) !=
      VK_SUCCESS)
    return false;
  return std::any_of(properties.begin(), properties.end(), [name](const auto& property)
                     { return std::strcmp(property.extensionName, name) == 0; });
}

struct ImportedImage
{
  VkImage image{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
};

struct OutputSlot
{
  AHardwareBuffer* buffer{};
  VkImage image{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
  VkImageView view{VK_NULL_HANDLE};
  VkImageView extraViews[2]{};
  bool initialized{};
  CMediaCodecVulkanProcessor::OutputSize contentSize;
};

struct PendingInput
{
  AImage* image{};
};

struct InputCacheEntry
{
  AHardwareBuffer* buffer{};
  ImportedImage imported;
  VkImageView yView{VK_NULL_HANDLE};
  VkImageView uvView{VK_NULL_HANDLE};
};

struct PushConstants
{
  int32_t srcW;
  int32_t srcH;
  int32_t uvW;
  int32_t uvH;
  int32_t dstW;
  int32_t dstH;
  float yOffset;
  float yScale;
  float uvScale;
  float rV;
  float gU;
  float gV;
  float bU;
  float arStrength;
  float sharpStrength;
  float ditherScale;
};
static_assert(sizeof(PushConstants) == 64);

struct InternalImage
{
  VkImage image{VK_NULL_HANDLE};
  VkDeviceMemory memory{VK_NULL_HANDLE};
  VkImageView view{VK_NULL_HANDLE};
};

struct DebandPushConstants
{
  int32_t width;
  int32_t height;
  int32_t maxRadius;
  uint32_t frameIndex;
  float avgThr;
  float maxThr;
  float midThr;
  float strength;
};
static_assert(sizeof(DebandPushConstants) == 32);

struct ThinPushConstants
{
  int32_t width;
  int32_t height;
  float strength;
  float edgeLimit;
};
static_assert(sizeof(ThinPushConstants) == 16);

} // namespace

struct CMediaCodecVulkanProcessor::Impl
{
  uint32_t width{};
  uint32_t height{};
  uint32_t outputWidth{};
  uint32_t outputHeight{};
  uint32_t scaleFactor{1};
  bool use4kClean{};
  bool useNativePassthrough{};
  bool use10BitOutput{};
  bool useFusedJinc{};
  bool usePushConstants{};
  bool useYuv420{};
  bool useDeband{};
  bool hasStorageImageExtendedFormats{};
  bool usePackedDebandFormats{};
  static constexpr uint32_t kInFlight = 2;

  struct FrameSlot
  {
    VkCommandBuffer cmd{VK_NULL_HANDLE};
    VkFence fence{VK_NULL_HANDLE};
    VkSemaphore exportSem{VK_NULL_HANDLE};
    VkQueryPool query{VK_NULL_HANDLE};
    AImage* input{nullptr};
    const OutputSlot* outputSlot{nullptr};
    bool collectTiming{false};
    bool inFlight{false};
    VkDescriptorSet descriptorSet{VK_NULL_HANDLE};
    VkDescriptorSet debandYSet{VK_NULL_HANDLE};
    VkDescriptorSet debandUVSet{VK_NULL_HANDLE};
    VkDescriptorSet thinYSet{VK_NULL_HANDLE};
    VkDescriptorSet highDeringYSet{VK_NULL_HANDLE};
    VkDescriptorSet highUpRefSet{VK_NULL_HANDLE};
    VkDescriptorSet highUpRefPass0Set{VK_NULL_HANDLE};
    VkDescriptorSet highUpRefPass1Set{VK_NULL_HANDLE};
    VkDescriptorSet cnnSet{VK_NULL_HANDLE};
    VkDescriptorSet liveSrSet{VK_NULL_HANDLE};
    VkDescriptorSet classifySet{VK_NULL_HANDLE};
    VkBuffer classifyBuf{VK_NULL_HANDLE};
    VkDeviceMemory classifyMem{VK_NULL_HANDLE};
    uint32_t* classifyMapped{nullptr};
    bool classifyDispatched{false};
    bool staticWritten{false};
    bool highWritten{false};
    bool extraHighWritten{false};
    bool liveSrWritten{false};
    bool classifyWritten{false};
    bool lastRunDeband{false};
    bool lastRunNative{false};
    bool lastRunHigh{false};
    bool lastRunExtraHigh{false};
    bool lastOsdVisible{false};
    int64_t traceFrameId{0};
    int traceFallback{0};
    uint64_t configEpoch{0};
    bool lastRunLive{false};
    bool lastRunLiveSr{false};
    VkImageView lastY{VK_NULL_HANDLE};
    VkImageView lastUv{VK_NULL_HANDLE};
    VkImageView lastOut{VK_NULL_HANDLE};
    VkBuffer swStagingBuf{VK_NULL_HANDLE};
    VkDeviceMemory swStagingMem{VK_NULL_HANDLE};
    uint8_t* swStagingMapped{nullptr};
    VkDeviceSize swStagingSize{0};
    InternalImage swY;
    InternalImage swUV;
    bool swIs10Bit{false};
    bool swIs422{false};
  };

  bool useThinEdges{};
  bool useHighProfile{};
  bool useExtraHighProfile{};
  bool useLiveHighProfile{};
  bool useLiveExtraHighProfile{};
  bool highProfileReady{};
  bool highProfileFailed{};
  bool extraHighUpRefReady{};
  bool extraHighUpRefFailed{};
  bool liveSrReady{};
  bool liveSrFailed{};
  bool classifyReady{};
  bool classifyFailed{};
  bool highProfileOverride{};
  // Dynamic Anime (1) vs Live-Action (2) EMA + Schmitt-trigger hysteresis classifier state
  double classifyEmaLogit{0.0};
  int classifyValidSamples{0};
  int classifyActiveMode{2}; // Default to Live-Action (safe fail-safe until Anime confirmed)
  int classifyPendingSwitch{0};
  int effectiveContentMode{1};
  float emaGpuMs{0.0f};
  float emaOverheadMs{1.6f};
  float frameDrainWaitMs{0.0f};
  float lastRawGpuMs{0.0f};
  int lastTimingStage{0};
  int lookAheadBuffers{6};
  float frameBudgetMs{41.67f};
  float latestHeadroomMs{-1000.0f};
  float headroomFastEmaMs{-1000.0f};
  float headroomSlowEmaMs{-1000.0f};
  float displayLeadMs{0.0f};
  bool haveDisplayLead{false};
  bool latestOsdVisible{false};
  bool prevOsdVisible{false};
  bool allowFullFallback{true};
  bool lastAllowFullFallback{true};
  bool tracePinHigh{false};
  CMediaCodecVulkanProcessor::AdaptiveFallback adaptiveFallback{
      CMediaCodecVulkanProcessor::AdaptiveFallback::None};
  static constexpr int kFallbackStageCount =
      static_cast<int>(CMediaCodecVulkanProcessor::AdaptiveFallback::Count);
  float stageGpuEmaMs[kFallbackStageCount]{};
  int stageHoldBackoff[kFallbackStageCount]{90, 90, 90, 90, 90, 90};
  float debtMs{0.0f};
  int stageHoldFrames{0};
  bool probeActive{false};
  int probeWarmupFrames{0};
  int probeFramesLeft{0};
  int probeOverruns{0};
  float probeOverrunDebtMs{0.0f};
  int normalMildAbortCount{0};
  CMediaCodecVulkanProcessor::AdaptiveFallback probeReturnStage{
      CMediaCodecVulkanProcessor::AdaptiveFallback::None};
  int lastRequestedTier{-1};
  int lastEffectiveContentMode{-1};
  uint64_t configEpoch{1};
  bool hasExternalSemaphoreFd{};
  PFN_vkGetSemaphoreFdKHR getSemaphoreFdKHR{nullptr};
  uint32_t debandFrameIndex{};
  float arStrength{0.85f};
  float sharpStrength{0.28f};
  float ditherScale{1.0f / 255.0f};
  VkInstance instance{VK_NULL_HANDLE};
  VkPhysicalDevice physical{VK_NULL_HANDLE};
  VkDevice device{VK_NULL_HANDLE};
  VkQueue queue{VK_NULL_HANDLE};
  uint32_t queueFamily{};
  VkSampler sampler{VK_NULL_HANDLE};
  VkDescriptorSetLayout descriptorLayout{VK_NULL_HANDLE};
  VkPipelineLayout pipelineLayout{VK_NULL_HANDLE};
  VkShaderModule shader{VK_NULL_HANDLE};
  VkPipeline pipeline{VK_NULL_HANDLE};
  VkShaderModule nativeShader{VK_NULL_HANDLE};
  VkPipeline nativePipeline{VK_NULL_HANDLE};
  bool switchableNative{false};
  VkDescriptorSetLayout debandSetLayout{VK_NULL_HANDLE};
  VkPipelineLayout debandPipelineLayout{VK_NULL_HANDLE};
  VkShaderModule debandShader{VK_NULL_HANDLE};
  VkPipeline debandPipeline{VK_NULL_HANDLE};
  VkShaderModule debandYShader{VK_NULL_HANDLE};
  VkPipeline debandYPipeline{VK_NULL_HANDLE};
  VkShaderModule debandUVShader{VK_NULL_HANDLE};
  VkPipeline debandUVPipeline{VK_NULL_HANDLE};
  VkPipelineLayout thinPipelineLayout{VK_NULL_HANDLE};
  VkShaderModule thinShader{VK_NULL_HANDLE};
  VkPipeline thinPipeline{VK_NULL_HANDLE};
  VkShaderModule highDeringShader{VK_NULL_HANDLE};
  VkPipeline highDeringPipeline{VK_NULL_HANDLE};
  VkShaderModule highEnhanceShader{VK_NULL_HANDLE};
  VkPipeline highEnhancePipeline{VK_NULL_HANDLE};
  VkShaderModule highUpRefShader{VK_NULL_HANDLE};
  VkPipeline highUpRefPipeline{VK_NULL_HANDLE};
  VkShaderModule highUpRefPass0Shader{VK_NULL_HANDLE};
  VkPipeline highUpRefPass0Pipeline{VK_NULL_HANDLE};
  VkPipelineLayout highUpRefPass1Layout{VK_NULL_HANDLE};
  VkShaderModule highUpRefPass1Shader{VK_NULL_HANDLE};
  VkPipeline highUpRefPass1Pipeline{VK_NULL_HANDLE};
  VkPipelineLayout liveSrPipelineLayout{VK_NULL_HANDLE};
  VkShaderModule liveSrFastShader{VK_NULL_HANDLE};
  VkPipeline liveSrFastPipeline{VK_NULL_HANDLE};
  VkShaderModule liveSrShader{VK_NULL_HANDLE};
  VkPipeline liveSrPipeline{VK_NULL_HANDLE};
  VkDescriptorSetLayout classifySetLayout{VK_NULL_HANDLE};
  VkPipelineLayout classifyPipelineLayout{VK_NULL_HANDLE};
  VkShaderModule classifyShader{VK_NULL_HANDLE};
  VkPipeline classifyPipeline{VK_NULL_HANDLE};
  VkDescriptorSetLayout cnnSetLayout{VK_NULL_HANDLE};
  VkPipelineLayout cnnPipelineLayout{VK_NULL_HANDLE};
  VkShaderModule cnnShaders[4]{};
  VkPipeline cnnPipelines[4]{};
  VkDescriptorPool descriptorPool{VK_NULL_HANDLE};
  InternalImage debandY;
  InternalImage debandUV;
  InternalImage thinY;
  InternalImage highDeringY;
  InternalImage highUpscaled;
  InternalImage highUpscaled2;
  InternalImage cnnFeat[4];
  VkCommandPool commandPool{VK_NULL_HANDLE};
  FrameSlot frames[kInFlight]{};
  uint32_t frameCursor{0};
  float timestampPeriod{};
  uint32_t timestampBits{};
  uint64_t timingFrame{};
  std::vector<uint64_t> gpuTimingNs;
  std::vector<uint64_t> importWallNs;
  VkImageUsageFlags outputImageUsage{};
  uint64_t outputAhbUsage{};
  bool poisoned{};
  std::shared_ptr<CMediaCodecImageReader> inputReader;
  std::vector<OutputSlot> outputs;
  std::vector<InputCacheEntry> inputCache;
  uint64_t inputCacheHits{};
  uint64_t inputCacheMisses{};

  void DestroyInternalImage(InternalImage& img)
  {
    if (device != VK_NULL_HANDLE && img.view != VK_NULL_HANDLE)
      vkDestroyImageView(device, img.view, nullptr);
    if (device != VK_NULL_HANDLE && img.image != VK_NULL_HANDLE)
      vkDestroyImage(device, img.image, nullptr);
    if (device != VK_NULL_HANDLE && img.memory != VK_NULL_HANDLE)
      vkFreeMemory(device, img.memory, nullptr);
    img = {};
  }

  void DestroyInput(InputCacheEntry& entry)
  {
    if (entry.yView != VK_NULL_HANDLE)
      vkDestroyImageView(device, entry.yView, nullptr);
    if (entry.uvView != VK_NULL_HANDLE)
      vkDestroyImageView(device, entry.uvView, nullptr);
    if (entry.imported.image != VK_NULL_HANDLE)
      vkDestroyImage(device, entry.imported.image, nullptr);
    if (entry.imported.memory != VK_NULL_HANDLE)
      vkFreeMemory(device, entry.imported.memory, nullptr);
    if (entry.buffer)
      AHardwareBuffer_release(entry.buffer);
    entry = {};
  }

  void ProcessClassifyResult(FrameSlot& slot)
  {
    if (!slot.classifyDispatched || !slot.classifyMapped)
      return;
    slot.classifyDispatched = false;
    const uint32_t totalCount = slot.classifyMapped[0];
    const uint32_t litCount = slot.classifyMapped[1];
    const uint32_t grainDenom = slot.classifyMapped[2];
    const uint32_t flatCount = slot.classifyMapped[3];
    const uint32_t midCount = slot.classifyMapped[4];
    const uint32_t strongCount = slot.classifyMapped[5];
    const uint32_t grainCount = slot.classifyMapped[6];
    const uint32_t chromaCount = slot.classifyMapped[7];
    const uint32_t chromaFlatCount = slot.classifyMapped[8];
    const uint32_t minY = slot.classifyMapped[9];
    const uint32_t maxY = slot.classifyMapped[10];

    // Skip fades / near-black frames where fewer than 12% of pixels are lit
    if (totalCount < 200u || litCount < std::max<uint32_t>(120u, totalCount * 12u / 100u) ||
        maxY <= minY + 20u)
      return;

    const double flatRatio = static_cast<double>(flatCount) / static_cast<double>(litCount);
    const double midRatio = static_cast<double>(midCount) / static_cast<double>(litCount);
    const double strongRatio = static_cast<double>(strongCount) / static_cast<double>(litCount);
    const double edgeBimodality = strongRatio / (midRatio + 0.04);
    const double grainRatio =
        grainDenom > 0u ? static_cast<double>(grainCount) / static_cast<double>(grainDenom) : 0.0;
    const double chromaFlatRatio =
        chromaCount > 0u ? static_cast<double>(chromaFlatCount) / static_cast<double>(chromaCount)
                         : 0.5;

    const double logit = (flatRatio - 0.45) * 4.8 + (0.30 - midRatio) * 5.2 +
                         (0.055 - grainRatio) * 11.0 +
                         (std::min(edgeBimodality, 1.5) - 0.38) * 1.2 +
                         (chromaFlatRatio - 0.65) * 2.2;

    constexpr double kEmaAlpha = 0.08;
    constexpr double kEnterAnimeProb = 0.72;
    constexpr double kEnterLiveProb = 0.35;
    constexpr int kSwitchToAnimeFrames = 18;
    constexpr int kSwitchToLiveFrames = 12;

    if (classifyValidSamples == 0)
      classifyEmaLogit = logit;
    else
      classifyEmaLogit = classifyEmaLogit * (1.0 - kEmaAlpha) + logit * kEmaAlpha;
    ++classifyValidSamples;

    const double clamped = std::clamp(classifyEmaLogit, -12.0, 12.0);
    const double emaAnimeProb = 1.0 / (1.0 + std::exp(-clamped));
    if (classifyValidSamples == 1)
    {
      classifyActiveMode = (emaAnimeProb >= 0.5) ? 1 : 2;
      classifyPendingSwitch = 0;
    }
    else if (classifyActiveMode == 2) // Live-Action -> Anime
    {
      if (emaAnimeProb >= kEnterAnimeProb)
      {
        if (++classifyPendingSwitch >= kSwitchToAnimeFrames)
        {
          classifyActiveMode = 1;
          classifyPendingSwitch = 0;
          __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                              "Auto content classifier switched to Anime (prob=%.0f%%)",
                              emaAnimeProb * 100.0);
        }
      }
      else
      {
        classifyPendingSwitch = 0;
      }
    }
    else // Anime -> Live-Action
    {
      if (emaAnimeProb <= kEnterLiveProb)
      {
        if (++classifyPendingSwitch >= kSwitchToLiveFrames)
        {
          classifyActiveMode = 2;
          classifyPendingSwitch = 0;
          __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                              "Auto content classifier switched to Live-Action (prob=%.0f%%)",
                              (1.0 - emaAnimeProb) * 100.0);
        }
      }
      else
      {
        classifyPendingSwitch = 0;
      }
    }
  }

  void CollectSlotTiming(FrameSlot& slot)
  {
    using KODI::VIDEO::VULKAN_TRACE::Counter;
    const int64_t tracedFrame = slot.traceFrameId;
    ProcessClassifyResult(slot);
    if (slot.query != VK_NULL_HANDLE)
    {
      uint64_t timestamps[2]{};
      if (vkGetQueryPoolResults(device, slot.query, 0, 2, sizeof(timestamps), timestamps,
                                sizeof(uint64_t), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS)
      {
        const uint64_t mask = timestampBits >= 64 ? UINT64_MAX : ((uint64_t{1} << timestampBits) - 1);
        const uint64_t ticks = (timestamps[1] - timestamps[0]) & mask;
        const uint64_t ns = static_cast<uint64_t>(ticks * static_cast<double>(timestampPeriod));
        if (tracedFrame)
        {
          Counter("Kodi Vulkan timing frame", tracedFrame);
          Counter("Kodi Vulkan GPU us", ns / 1000);
          Counter("Kodi Vulkan fallback used", slot.traceFallback);
          Counter("Kodi Vulkan High shader", slot.lastRunHigh);
          Counter("Kodi Vulkan two pass", slot.lastRunExtraHigh);
          Counter("Kodi Vulkan live action", slot.lastRunLive);
        }
        if (slot.collectTiming && gpuTimingNs.size() < 2048)
          gpuTimingNs.push_back(ns);

        const float rawGpuMs = static_cast<float>(ns) * 1e-6f;
        if (rawGpuMs > 0.05f)
        {
          const float gpuMs = std::min(rawGpuMs, 200.0f);
          emaGpuMs = (emaGpuMs <= 0.0f) ? gpuMs : (emaGpuMs * 0.85f + gpuMs * 0.15f);
          lastRawGpuMs = rawGpuMs;
          lastTimingStage = slot.traceFallback;

          // Ignore in-flight samples from an earlier tier/content-mode/epoch before updating
          // per-stage cost EMA or running the controller (Blocking #5).
          if (slot.configEpoch != configEpoch)
          {
            slot.collectTiming = false;
            return;
          }

          // Update per-stage cost model only from clean (non-OSD, post-warmup) frames.
          if (!slot.lastOsdVisible && !(probeActive && probeWarmupFrames > 0) &&
              slot.traceFallback >= 0 && slot.traceFallback < kFallbackStageCount)
          {
            float& sEma = stageGpuEmaMs[slot.traceFallback];
            sEma = (sEma <= 0.0f) ? gpuMs : (sEma * 0.88f + gpuMs * 0.12f);
          }

          // Budget-aware adaptive fallback with learned per-stage cost model,
          // leaky-bucket debt accumulation, probing restore with exponential backoff,
          // and optional Native + Tegra DC last-resort fallback.
          using FB = CMediaCodecVulkanProcessor::AdaptiveFallback;
          const bool manualNative = (lastRequestedTier < 0);
          if (!tracePinHigh && !highProfileOverride && !use4kClean && !useNativePassthrough &&
              !manualNative && useDeband)
          {
            const int curIdx = static_cast<int>(adaptiveFallback);
            // Ignore in-flight samples that belong to an older stage (B2).
            if (slot.traceFallback != curIdx)
            {
              slot.collectTiming = false;
              return;
            }

            const float budget = std::clamp(frameBudgetMs, 10.0f, 100.0f);
            const float marginMs = std::clamp(emaOverheadMs, 1.5f, 5.0f);
            const float targetGpuMs = budget - marginMs;
            if (tracedFrame)
              Counter("Kodi Vulkan target us", std::lround(targetGpuMs * 1000.0f));
            const float overrun = gpuMs - targetGpuMs;
            const bool hasHeadroom = (latestHeadroomMs > -999.0f);
            // Headroom includes the renderer's lead. The queue adds slack on top of it.
            const float quarterMs = 0.25f * lookAheadBuffers * budget;
            const float emergencyMs = 1.5f * budget;
            const float queueFloorMs = std::max(emergencyMs, quarterMs);
            const float deepFallbackMs =
                haveDisplayLead ? std::max(emergencyMs, displayLeadMs + queueFloorMs)
                                : std::max(3.0f * budget, quarterMs);
            const float slackAboveDeepMs =
                std::max(0.0f, (static_cast<float>(lookAheadBuffers - 1) * budget) - queueFloorMs);
            const float earlyHighBandMs =
                std::clamp(0.5f * slackAboveDeepMs, 0.75f * budget, 3.5f * budget);
            const bool allowDeepDrop = !hasHeadroom || latestHeadroomMs < deepFallbackMs;
            const bool bufEmergency = !hasHeadroom || latestHeadroomMs < emergencyMs;
            const bool canUseHigh = lastRequestedTier >= 1 && (!slot.lastRunLive || scaleFactor == 2);
            const bool canStepHigh = canUseHigh && lastRequestedTier >= 2;
            const bool canUseSafe1Pass = canStepHigh && !slot.lastRunLive;
            const bool headroomDecreasing =
                (headroomFastEmaMs > -999.0f && headroomSlowEmaMs > -999.0f &&
                 headroomFastEmaMs < headroomSlowEmaMs - 2.0f);
            const bool allowEarlyHigh =
                allowFullFallback && canUseSafe1Pass && !slot.lastRunLive &&
                adaptiveFallback == FB::Safe1Pass && hasHeadroom &&
                latestHeadroomMs >= deepFallbackMs &&
                latestHeadroomMs < deepFallbackMs + earlyHighBandMs && headroomDecreasing;
            const float normalDeltaMs = canStepHigh ? 10.0f : 14.0f;

            const struct
            {
              FB id;
              bool available;
              bool canStepDown;
              float defaultDeltaMs; // Symmetric save/restore prior (B1)
            } stages[] = {
                {FB::None, true, true, 0.0f},
                {FB::Safe1Pass, canUseSafe1Pass, canUseSafe1Pass, 6.0f},
                {FB::StepHigh, allowFullFallback && canStepHigh,
                 allowFullFallback && canStepHigh &&
                     (allowDeepDrop || allowEarlyHigh || slot.lastRunLive),
                 4.0f},
                {FB::StepNormal, allowFullFallback && canUseHigh,
                 allowFullFallback && canUseHigh && allowDeepDrop, normalDeltaMs},
                {FB::Bypass, allowFullFallback, allowFullFallback && bufEmergency, 8.0f},
                {FB::Native, allowFullFallback && switchableNative,
                 allowFullFallback && switchableNative && bufEmergency, 6.0f},
            };

            auto logTransition = [&](const char* event, FB from, FB to, const char* reason) {
              if (tracedFrame)
              {
                Counter("Kodi Vulkan fallback from", static_cast<int>(from));
                Counter("Kodi Vulkan fallback to", static_cast<int>(to));
                Counter("Kodi Vulkan fallback trigger frame", tracedFrame);
              }
              __android_log_print(
                  ANDROID_LOG_INFO, "KodiVulkanVideo",
                  "Adaptive fallback %s: %d->%d (%s gpu=%.1f target=%.1f debt=%.1f hr=%.1f osd=%d)",
                  event, static_cast<int>(from), static_cast<int>(to), reason,
                  static_cast<double>(gpuMs), static_cast<double>(targetGpuMs),
                  static_cast<double>(debtMs), static_cast<double>(latestHeadroomMs),
                  latestOsdVisible ? 1 : 0);
#if defined(KODITEGRA_HAS_CLOG)
              CLog::Log(
                  LOGINFO,
                  "VulkanAdaptiveFallback: {} {}->{} reason={} gpu={:.1f}ms target={:.1f}ms "
                  "debt={:.1f}ms headroom={:.1f}ms osd={} lead={:.1f}ms deep={:.1f}ms",
                  event, static_cast<int>(from), static_cast<int>(to), reason,
                  static_cast<double>(gpuMs), static_cast<double>(targetGpuMs),
                  static_cast<double>(debtMs), static_cast<double>(latestHeadroomMs),
                  latestOsdVisible ? 1 : 0, haveDisplayLead ? displayLeadMs : 0.0f, deepFallbackMs);
#endif
            };

            // Estimate GPU delta between a heavier stage (hiIdx) and lighter stage (loIdx).
            auto estimateDelta = [&](int hiIdx, int loIdx) -> float {
              if (hiIdx >= 0 && hiIdx < kFallbackStageCount && loIdx >= 0 &&
                  loIdx < kFallbackStageCount && stageGpuEmaMs[hiIdx] > 0.05f &&
                  stageGpuEmaMs[loIdx] > 0.05f)
              {
                return std::clamp(stageGpuEmaMs[hiIdx] - stageGpuEmaMs[loIdx], 1.5f, 30.0f);
              }
              float prior = 0.0f;
              for (int i = hiIdx + 1; i <= loIdx && i < kFallbackStageCount; ++i)
              {
                if (stages[i].available)
                  prior += stages[i].defaultDeltaMs;
              }
              return std::max(1.5f, prior);
            };

            const auto current = std::find_if(std::begin(stages), std::end(stages),
                                              [&](const auto& stage) {
                                                return stage.id == adaptiveFallback;
                                              });

            // 1. Active probing restore window with DVFS warm-up and backoff cap (B3).
            if (probeActive)
            {
              const float probeFloorMs = haveDisplayLead ? deepFallbackMs : budget * 1.2f;
              const bool lowProbeHeadroom =
                  hasHeadroom && latestHeadroomMs < probeFloorMs && overrun > 0.0f;
              bool abortProbe = false;
              if (probeWarmupFrames > 0)
              {
                --probeWarmupFrames;
                abortProbe = lowProbeHeadroom;
              }
              else if (probeReturnStage == FB::StepNormal && adaptiveFallback == FB::StepHigh)
              {
                probeOverrunDebtMs = std::max(0.0f, probeOverrunDebtMs + overrun);
                abortProbe = lowProbeHeadroom || (probeOverrunDebtMs >= budget * 0.5f);
              }
              else if ((overrun > 0.0f && ++probeOverruns >= 3) || lowProbeHeadroom)
              {
                abortProbe = true;
              }

              if (abortProbe)
              {
                const FB from = adaptiveFallback;
                const FB back = probeReturnStage;
                const int backIdx = static_cast<int>(back);
                if (backIdx >= 0 && backIdx < kFallbackStageCount)
                {
                  const bool mildFirstNormalAbort =
                      !lowProbeHeadroom && back == FB::StepNormal && from == FB::StepHigh &&
                      normalMildAbortCount == 0 && stageHoldBackoff[backIdx] <= 90;
                  if (mildFirstNormalAbort)
                  {
                    ++normalMildAbortCount;
                    stageHoldBackoff[backIdx] = 90;
                  }
                  else
                  {
                    if (back == FB::StepNormal)
                      ++normalMildAbortCount;
                    stageHoldBackoff[backIdx] = std::min(stageHoldBackoff[backIdx] * 2, 360);
                  }
                }
                probeActive = false;
                probeWarmupFrames = 0;
                probeFramesLeft = 0;
                probeOverruns = 0;
                probeOverrunDebtMs = 0.0f;
                stageHoldFrames = 0;
                adaptiveFallback = back;
                logTransition("probe_abort", from, back, lowProbeHeadroom ? "headroom" : "overrun");
                debtMs = 0.0f;
              }
              else if (--probeFramesLeft <= 0)
              {
                const int backIdx = static_cast<int>(probeReturnStage);
                if (backIdx >= 0 && backIdx < kFallbackStageCount)
                  stageHoldBackoff[backIdx] = std::max(90, stageHoldBackoff[backIdx] / 2);
                if (probeReturnStage == FB::StepNormal)
                  normalMildAbortCount = 0;
                probeActive = false;
                probeWarmupFrames = 0;
                probeOverruns = 0;
                probeOverrunDebtMs = 0.0f;
              }
            }
            else
            {
              // 2. Headroom-driven leaky-bucket debt: absorb transient spikes with buffer
              // cushion, and step down immediately when headroom actually shrinks.
              debtMs = std::clamp(debtMs + overrun, 0.0f, budget * 2.5f);
              float debtTrigger = 3.0f;
              if (hasHeadroom && latestHeadroomMs >= budget * 3.0f)
                debtTrigger = budget * 0.75f;
              else if (hasHeadroom && latestHeadroomMs >= budget * 1.5f)
                debtTrigger = std::max(8.0f, budget * 0.30f);

              const bool severeSpike =
                  (gpuMs > budget * 1.25f && debtMs >= 6.0f &&
                   (!hasHeadroom || latestHeadroomMs < budget * 3.0f));
              const bool lowHeadroom =
                  (hasHeadroom && latestHeadroomMs < budget * 0.8f && overrun > 0.0f);

              if (overrun > 0.0f && (debtMs >= debtTrigger || severeSpike || lowHeadroom))
              {
                const float needSave = std::max(overrun, debtMs * 0.5f) + 2.0f;
                FB next = adaptiveFallback;
                for (auto stage = std::next(current); stage != std::end(stages); ++stage)
                {
                  if (!stage->canStepDown)
                    continue;
                  next = stage->id;
                  if (estimateDelta(curIdx, static_cast<int>(stage->id)) >= needSave)
                    break;
                }

                if (next != adaptiveFallback)
                {
                  const FB from = adaptiveFallback;
                  const char* reason =
                      lowHeadroom ? "headroom" : (severeSpike ? "spike" : "debt");
                  adaptiveFallback = next;
                  stageHoldFrames = 0;
                  logTransition("engaged", from, next, reason);
                  debtMs = 0.0f;
                }
              }
              else if (adaptiveFallback != FB::None && debtMs <= 0.5f)
              {
                // 3. Minimum hold + probing restore (allowed during OSD; boosted on close).
                ++stageHoldFrames;
                const int minHold = std::max(90, stageHoldBackoff[curIdx]);
                const float restoreFloorMs = haveDisplayLead ? deepFallbackMs + 0.25f * budget : budget;
                const bool headroomOk = !hasHeadroom || latestHeadroomMs >= restoreFloorMs;
                if (stageHoldFrames >= minHold && headroomOk)
                {
                  auto restore = std::prev(current);
                  while (!restore->available)
                    --restore;

                  const int restoreIdx = static_cast<int>(restore->id);
                  const float restoreDelta = estimateDelta(restoreIdx, curIdx);
                  const float restoreMargin =
                      (adaptiveFallback == FB::Safe1Pass && canUseSafe1Pass) ? 3.5f : 2.0f;
                  const bool costFits = (gpuMs + restoreDelta < targetGpuMs - restoreMargin);
                  const bool dvfsProbeDue = (stageHoldFrames >= minHold * 2);

                  if (costFits || dvfsProbeDue)
                  {
                    const FB from = adaptiveFallback;
                    probeReturnStage = from;
                    probeActive = true;
                    probeWarmupFrames = 8;
                    probeFramesLeft = 36;
                    probeOverruns = 0;
                    probeOverrunDebtMs = 0.0f;
                    stageHoldFrames = 0;
                    adaptiveFallback = restore->id;
                    logTransition("probe_restore", from, restore->id,
                                  costFits ? "cost_fits" : "dvfs_probe");
                  }
                }
              }
              else if (debtMs > 0.5f)
              {
                stageHoldFrames = 0;
              }
            }
          }
          else
          {
            debtMs = 0.0f;
            stageHoldFrames = 0;
            probeActive = false;
            probeWarmupFrames = 0;
            probeFramesLeft = 0;
            probeOverruns = 0;
            probeOverrunDebtMs = 0.0f;
            normalMildAbortCount = 0;
            adaptiveFallback = FB::None;
          }
        }
      }
    }
    slot.collectTiming = false;
  }

  bool DrainSlot(FrameSlot& slot, std::chrono::milliseconds timeout)
  {
    if (!slot.inFlight)
      return true;
    const uint64_t timeoutNs = timeout <= std::chrono::milliseconds::zero()
                                   ? 0
                                   : static_cast<uint64_t>(
                                         std::chrono::duration_cast<std::chrono::nanoseconds>(
                                             timeout)
                                             .count());
    const auto waitStart = std::chrono::steady_clock::now();
    const VkResult result = vkWaitForFences(device, 1, &slot.fence, VK_TRUE, timeoutNs);
    frameDrainWaitMs +=
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - waitStart)
            .count();
    if (result != VK_SUCCESS)
      return false;
    CollectSlotTiming(slot);
    if (slot.input)
    {
      AImage_delete(slot.input);
      slot.input = nullptr;
    }
    slot.inFlight = false;
    return true;
  }

  bool DrainPending(std::chrono::milliseconds timeout)
  {
    for (auto& slot : frames)
    {
      if (!DrainSlot(slot, timeout))
        return false;
    }
    return true;
  }

  bool HasPendingInput() const
  {
    for (const auto& slot : frames)
      if (slot.inFlight || slot.input != nullptr)
        return true;
    return false;
  }

  void LogTimings() const
  {
    const auto logSamples = [](const char* name, std::vector<uint64_t> samples)
    {
      if (samples.empty())
        return;
      std::sort(samples.begin(), samples.end());
      const auto pct = [&](size_t percent) { return samples[(samples.size() - 1) * percent / 100] / 1000000.0; };
      __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                          "%s ms: n=%zu p50=%.3f p95=%.3f p99=%.3f after 120-frame warmup",
                          name, samples.size(), pct(50), pct(95), pct(99));
    };
    logSamples("InputImport CPU wall", importWallNs);
    logSamples("GPU barriers and compute timestamp", gpuTimingNs);
    __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                        "Input AHB cache: hits=%llu misses=%llu retained=%zu",
                        static_cast<unsigned long long>(inputCacheHits),
                        static_cast<unsigned long long>(inputCacheMisses), inputCache.size());
  }

  bool Reset(std::chrono::milliseconds timeout)
  {
    if (!DrainPending(timeout))
      return false;
    LogTimings();
    for (auto& entry : inputCache)
      DestroyInput(entry);
    inputCache.clear();
    for (auto& f : cnnFeat)
      DestroyInternalImage(f);
    DestroyInternalImage(highUpscaled2);
    DestroyInternalImage(highUpscaled);
    DestroyInternalImage(highDeringY);
    DestroyInternalImage(thinY);
    DestroyInternalImage(debandY);
    DestroyInternalImage(debandUV);

    for (auto& slot : outputs)
    {
      for (auto view : slot.extraViews)
        if (device != VK_NULL_HANDLE && view != VK_NULL_HANDLE)
          vkDestroyImageView(device, view, nullptr);
      if (device != VK_NULL_HANDLE && slot.view != VK_NULL_HANDLE)
        vkDestroyImageView(device, slot.view, nullptr);
      if (device != VK_NULL_HANDLE && slot.image != VK_NULL_HANDLE)
        vkDestroyImage(device, slot.image, nullptr);
      if (device != VK_NULL_HANDLE && slot.memory != VK_NULL_HANDLE)
        vkFreeMemory(device, slot.memory, nullptr);
      if (slot.buffer)
        AHardwareBuffer_release(slot.buffer);
      slot = {};
    }
    outputs.clear();

    for (auto& slot : frames)
    {
      if (device != VK_NULL_HANDLE && slot.swStagingMapped && slot.swStagingMem != VK_NULL_HANDLE)
        vkUnmapMemory(device, slot.swStagingMem);
      if (device != VK_NULL_HANDLE && slot.swStagingBuf != VK_NULL_HANDLE)
        vkDestroyBuffer(device, slot.swStagingBuf, nullptr);
      if (device != VK_NULL_HANDLE && slot.swStagingMem != VK_NULL_HANDLE)
        vkFreeMemory(device, slot.swStagingMem, nullptr);
      DestroyInternalImage(slot.swY);
      DestroyInternalImage(slot.swUV);
      if (device != VK_NULL_HANDLE && slot.classifyMapped && slot.classifyMem != VK_NULL_HANDLE)
        vkUnmapMemory(device, slot.classifyMem);
      if (device != VK_NULL_HANDLE && slot.classifyBuf != VK_NULL_HANDLE)
        vkDestroyBuffer(device, slot.classifyBuf, nullptr);
      if (device != VK_NULL_HANDLE && slot.classifyMem != VK_NULL_HANDLE)
        vkFreeMemory(device, slot.classifyMem, nullptr);
      if (device != VK_NULL_HANDLE && slot.fence != VK_NULL_HANDLE)
        vkDestroyFence(device, slot.fence, nullptr);
      if (device != VK_NULL_HANDLE && slot.exportSem != VK_NULL_HANDLE)
        vkDestroySemaphore(device, slot.exportSem, nullptr);
      if (device != VK_NULL_HANDLE && slot.query != VK_NULL_HANDLE)
        vkDestroyQueryPool(device, slot.query, nullptr);
      slot = {};
    }
    if (device != VK_NULL_HANDLE && commandPool != VK_NULL_HANDLE)
      vkDestroyCommandPool(device, commandPool, nullptr);
    if (device != VK_NULL_HANDLE && descriptorPool != VK_NULL_HANDLE)
      vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    for (int i = 0; i < 4; ++i)
    {
      if (device != VK_NULL_HANDLE && cnnPipelines[i] != VK_NULL_HANDLE)
        vkDestroyPipeline(device, cnnPipelines[i], nullptr);
      if (device != VK_NULL_HANDLE && cnnShaders[i] != VK_NULL_HANDLE)
        vkDestroyShaderModule(device, cnnShaders[i], nullptr);
      cnnPipelines[i] = VK_NULL_HANDLE;
      cnnShaders[i] = VK_NULL_HANDLE;
    }
    if (device != VK_NULL_HANDLE && cnnPipelineLayout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(device, cnnPipelineLayout, nullptr);
    if (device != VK_NULL_HANDLE && cnnSetLayout != VK_NULL_HANDLE)
      vkDestroyDescriptorSetLayout(device, cnnSetLayout, nullptr);
    cnnPipelineLayout = VK_NULL_HANDLE;
    cnnSetLayout = VK_NULL_HANDLE;
    if (device != VK_NULL_HANDLE && highUpRefPipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, highUpRefPipeline, nullptr);
    if (device != VK_NULL_HANDLE && highUpRefShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, highUpRefShader, nullptr);
    if (device != VK_NULL_HANDLE && highUpRefPass0Pipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, highUpRefPass0Pipeline, nullptr);
    if (device != VK_NULL_HANDLE && highUpRefPass0Shader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, highUpRefPass0Shader, nullptr);
    if (device != VK_NULL_HANDLE && highUpRefPass1Pipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, highUpRefPass1Pipeline, nullptr);
    if (device != VK_NULL_HANDLE && highUpRefPass1Shader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, highUpRefPass1Shader, nullptr);
    if (device != VK_NULL_HANDLE && highUpRefPass1Layout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(device, highUpRefPass1Layout, nullptr);
    if (device != VK_NULL_HANDLE && liveSrFastPipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, liveSrFastPipeline, nullptr);
    if (device != VK_NULL_HANDLE && liveSrFastShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, liveSrFastShader, nullptr);
    if (device != VK_NULL_HANDLE && liveSrPipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, liveSrPipeline, nullptr);
    if (device != VK_NULL_HANDLE && liveSrShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, liveSrShader, nullptr);
    if (device != VK_NULL_HANDLE && liveSrPipelineLayout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(device, liveSrPipelineLayout, nullptr);
    if (device != VK_NULL_HANDLE && classifyPipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, classifyPipeline, nullptr);
    if (device != VK_NULL_HANDLE && classifyShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, classifyShader, nullptr);
    if (device != VK_NULL_HANDLE && classifyPipelineLayout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(device, classifyPipelineLayout, nullptr);
    if (device != VK_NULL_HANDLE && classifySetLayout != VK_NULL_HANDLE)
      vkDestroyDescriptorSetLayout(device, classifySetLayout, nullptr);
    if (device != VK_NULL_HANDLE && highEnhancePipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, highEnhancePipeline, nullptr);
    if (device != VK_NULL_HANDLE && highEnhanceShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, highEnhanceShader, nullptr);
    if (device != VK_NULL_HANDLE && highDeringPipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, highDeringPipeline, nullptr);
    if (device != VK_NULL_HANDLE && highDeringShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, highDeringShader, nullptr);
    if (device != VK_NULL_HANDLE && thinPipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, thinPipeline, nullptr);
    if (device != VK_NULL_HANDLE && thinShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, thinShader, nullptr);
    if (device != VK_NULL_HANDLE && thinPipelineLayout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(device, thinPipelineLayout, nullptr);
    if (device != VK_NULL_HANDLE && debandUVPipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, debandUVPipeline, nullptr);
    if (device != VK_NULL_HANDLE && debandUVShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, debandUVShader, nullptr);
    if (device != VK_NULL_HANDLE && debandYPipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, debandYPipeline, nullptr);
    if (device != VK_NULL_HANDLE && debandYShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, debandYShader, nullptr);
    if (device != VK_NULL_HANDLE && debandPipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, debandPipeline, nullptr);
    if (device != VK_NULL_HANDLE && debandShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, debandShader, nullptr);
    if (device != VK_NULL_HANDLE && debandPipelineLayout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(device, debandPipelineLayout, nullptr);
    if (device != VK_NULL_HANDLE && debandSetLayout != VK_NULL_HANDLE)
      vkDestroyDescriptorSetLayout(device, debandSetLayout, nullptr);
    if (device != VK_NULL_HANDLE && pipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, pipeline, nullptr);
    if (device != VK_NULL_HANDLE && shader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, shader, nullptr);
    if (device != VK_NULL_HANDLE && nativePipeline != VK_NULL_HANDLE)
      vkDestroyPipeline(device, nativePipeline, nullptr);
    if (device != VK_NULL_HANDLE && nativeShader != VK_NULL_HANDLE)
      vkDestroyShaderModule(device, nativeShader, nullptr);
    if (device != VK_NULL_HANDLE && pipelineLayout != VK_NULL_HANDLE)
      vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    if (device != VK_NULL_HANDLE && descriptorLayout != VK_NULL_HANDLE)
      vkDestroyDescriptorSetLayout(device, descriptorLayout, nullptr);
    if (device != VK_NULL_HANDLE && sampler != VK_NULL_HANDLE)
      vkDestroySampler(device, sampler, nullptr);
    if (device != VK_NULL_HANDLE)
      vkDestroyDevice(device, nullptr);
    if (instance != VK_NULL_HANDLE)
      vkDestroyInstance(instance, nullptr);
#if defined(KODITEGRA_HAS_VIDEO_SETTINGS)
    AdvancedUpscalerActiveContentMode().store(0, std::memory_order_relaxed);
#endif
    *this = {};
    return true;
  }

  bool CreateDevice(std::string& error)
  {
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "KodiMediaCodecVulkan";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo instanceInfo{};
    instanceInfo.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instanceInfo.pApplicationInfo = &app;
    if (!CheckVk(vkCreateInstance(&instanceInfo, nullptr, &instance), "vkCreateInstance", error))
      return false;

    uint32_t physicalCount = 0;
    if (!CheckVk(vkEnumeratePhysicalDevices(instance, &physicalCount, nullptr),
                 "vkEnumeratePhysicalDevices(count)", error) ||
        physicalCount == 0)
    {
      if (error.empty())
        error = "No Vulkan physical device is available";
      return false;
    }
    std::vector<VkPhysicalDevice> physicals(physicalCount);
    if (!CheckVk(vkEnumeratePhysicalDevices(instance, &physicalCount, physicals.data()),
                 "vkEnumeratePhysicalDevices", error))
      return false;

    for (VkPhysicalDevice candidate : physicals)
    {
      VkPhysicalDeviceProperties candidateProperties{};
      vkGetPhysicalDeviceProperties(candidate, &candidateProperties);
      if (candidateProperties.apiVersion < VK_API_VERSION_1_1)
        continue;
      if (!HasDeviceExtension(
              candidate, VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME) ||
          !HasDeviceExtension(candidate, VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME))
        continue;
      uint32_t queueCount = 0;
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueCount, nullptr);
      std::vector<VkQueueFamilyProperties> queueProperties(queueCount);
      vkGetPhysicalDeviceQueueFamilyProperties(candidate, &queueCount, queueProperties.data());
      for (uint32_t index = 0; index < queueCount; ++index)
      {
        const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if ((queueProperties[index].queueFlags & required) == required)
        {
          physical = candidate;
          queueFamily = index;
          timestampBits = queueProperties[index].timestampValidBits;
          timestampPeriod = candidateProperties.limits.timestampPeriod;
          break;
        }
      }
      if (physical != VK_NULL_HANDLE)
        break;
    }
    if (physical == VK_NULL_HANDLE)
    {
      error = "No Vulkan device has AHardwareBuffer interop and graphics/compute queue support";
      return false;
    }

    VkPhysicalDeviceFeatures supportedFeatures{};
    vkGetPhysicalDeviceFeatures(physical, &supportedFeatures);
    VkPhysicalDeviceFeatures enabledFeatures{};
    if (supportedFeatures.shaderStorageImageExtendedFormats == VK_TRUE)
    {
      enabledFeatures.shaderStorageImageExtendedFormats = VK_TRUE;
      hasStorageImageExtendedFormats = true;
    }

    constexpr float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo{};
    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = queueFamily;
    queueInfo.queueCount = 1;
    queueInfo.pQueuePriorities = &priority;
    hasExternalSemaphoreFd =
        HasDeviceExtension(physical, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    std::vector<const char*> extensions = {
        VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
        VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME};
    if (hasExternalSemaphoreFd)
      extensions.push_back(VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME);
    VkDeviceCreateInfo deviceInfo{};
    deviceInfo.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    deviceInfo.queueCreateInfoCount = 1;
    deviceInfo.pQueueCreateInfos = &queueInfo;
    deviceInfo.enabledExtensionCount = static_cast<uint32_t>(extensions.size());
    deviceInfo.ppEnabledExtensionNames = extensions.data();
    deviceInfo.pEnabledFeatures = &enabledFeatures;
    if (!CheckVk(vkCreateDevice(physical, &deviceInfo, nullptr, &device), "vkCreateDevice", error))
      return false;
    vkGetDeviceQueue(device, queueFamily, 0, &queue);
    if (hasExternalSemaphoreFd)
    {
      getSemaphoreFdKHR = reinterpret_cast<PFN_vkGetSemaphoreFdKHR>(
          vkGetDeviceProcAddr(device, "vkGetSemaphoreFdKHR"));
      if (!getSemaphoreFdKHR)
        hasExternalSemaphoreFd = false;
    }
    if (timestampBits > 0 && timestampPeriod > 0.0f)
    {
      VkQueryPoolCreateInfo queryInfo{};
      queryInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
      queryInfo.queryCount = 2;
      for (auto& slot : frames)
      {
        if (vkCreateQueryPool(device, &queryInfo, nullptr, &slot.query) != VK_SUCCESS)
          slot.query = VK_NULL_HANDLE;
      }
    }
    return true;
  }

  bool QueryAhb(AHardwareBuffer* buffer,
                VkAndroidHardwareBufferPropertiesANDROID& properties,
                VkAndroidHardwareBufferFormatPropertiesANDROID& format,
                std::string& error)
  {
    const auto getProperties = reinterpret_cast<PFN_vkGetAndroidHardwareBufferPropertiesANDROID>(
        vkGetDeviceProcAddr(device, "vkGetAndroidHardwareBufferPropertiesANDROID"));
    if (!getProperties)
    {
      error = "vkGetAndroidHardwareBufferPropertiesANDROID is unavailable";
      return false;
    }
    properties = {};
    properties.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
    format = {};
    format.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID;
    properties.pNext = &format;
    return CheckVk(getProperties(device, buffer, &properties),
                   "vkGetAndroidHardwareBufferPropertiesANDROID", error);
  }

  bool ImportImage(AHardwareBuffer* buffer,
                   const VkAndroidHardwareBufferPropertiesANDROID& properties,
                   const VkAndroidHardwareBufferFormatPropertiesANDROID& format,
                   VkImageUsageFlags usage,
                   VkImage& image,
                   VkDeviceMemory& memory,
                   std::string& error,
                   bool extendedUsage = false)
  {
    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(buffer, &desc);
    VkExternalMemoryImageCreateInfo external{};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    external.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.pNext = &external;
    imageInfo.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT |
                      (extendedUsage ? VK_IMAGE_CREATE_EXTENDED_USAGE_BIT : 0);
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format.format;
    imageInfo.extent = {desc.width, desc.height, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = usage;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!CheckVk(vkCreateImage(device, &imageInfo, nullptr, &image), "vkCreateImage(AHB)", error))
      return false;

    VkPhysicalDeviceMemoryProperties memoryProperties{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memoryProperties);
    uint32_t memoryType = memoryProperties.memoryTypeCount;
    for (uint32_t index = 0; index < memoryProperties.memoryTypeCount; ++index)
    {
      if ((properties.memoryTypeBits & (1u << index)) != 0)
      {
        memoryType = index;
        break;
      }
    }
    if (memoryType == memoryProperties.memoryTypeCount)
    {
      error = "No Vulkan memory type is compatible with the AHardwareBuffer";
      return false;
    }
    VkImportAndroidHardwareBufferInfoANDROID importInfo{};
    importInfo.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
    importInfo.buffer = buffer;
    VkMemoryDedicatedAllocateInfo dedicated{};
    dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
    dedicated.image = image;
    dedicated.pNext = &importInfo;
    VkMemoryAllocateInfo allocateInfo{};
    allocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocateInfo.pNext = &dedicated;
    allocateInfo.allocationSize = properties.allocationSize;
    allocateInfo.memoryTypeIndex = memoryType;
    if (!CheckVk(vkAllocateMemory(device, &allocateInfo, nullptr, &memory),
                 "vkAllocateMemory(AHB)", error))
      return false;
    return CheckVk(vkBindImageMemory(device, image, memory, 0), "vkBindImageMemory(AHB)", error);
  }

  bool CreateInternalImage(uint32_t imgWidth,
                           uint32_t imgHeight,
                           VkFormat format,
                           VkImageUsageFlags usage,
                           InternalImage& img,
                           std::string& error)
  {
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = format;
    imageInfo.extent = {imgWidth, imgHeight, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = usage;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (!CheckVk(vkCreateImage(device, &imageInfo, nullptr, &img.image),
                 "vkCreateImage(deband)", error))
      return false;

    VkMemoryRequirements memReqs{};
    vkGetImageMemoryRequirements(device, img.image, &memReqs);
    VkPhysicalDeviceMemoryProperties memoryProperties{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memoryProperties);
    uint32_t memoryType = memoryProperties.memoryTypeCount;
    for (uint32_t index = 0; index < memoryProperties.memoryTypeCount; ++index)
    {
      if ((memReqs.memoryTypeBits & (1u << index)) != 0 &&
          (memoryProperties.memoryTypes[index].propertyFlags &
           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0)
      {
        memoryType = index;
        break;
      }
    }
    if (memoryType == memoryProperties.memoryTypeCount)
    {
      for (uint32_t index = 0; index < memoryProperties.memoryTypeCount; ++index)
      {
        if ((memReqs.memoryTypeBits & (1u << index)) != 0)
        {
          memoryType = index;
          break;
        }
      }
    }
    if (memoryType == memoryProperties.memoryTypeCount)
    {
      error = "No Vulkan memory type is compatible with the deband intermediate image";
      return false;
    }

    VkMemoryAllocateInfo allocateInfo{};
    allocateInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocateInfo.allocationSize = memReqs.size;
    allocateInfo.memoryTypeIndex = memoryType;
    if (!CheckVk(vkAllocateMemory(device, &allocateInfo, nullptr, &img.memory),
                 "vkAllocateMemory(deband)", error))
      return false;
    if (!CheckVk(vkBindImageMemory(device, img.image, img.memory, 0),
                 "vkBindImageMemory(deband)", error))
      return false;

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = img.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = format;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return CheckVk(vkCreateImageView(device, &viewInfo, nullptr, &img.view),
                   "vkCreateImageView(deband)", error);
  }

  bool CreateOutputSlot(OutputSlot& slot, std::string& error)
  {
    AHardwareBuffer_Desc desc{};
    desc.width = outputWidth;
    desc.height = outputHeight;
    desc.layers = 1;
    desc.format = useYuv420
                      ? AHARDWAREBUFFER_FORMAT_Y8Cb8Cr8_420
                      : (use10BitOutput ? AHARDWAREBUFFER_FORMAT_R10G10B10A2_UNORM
                                        : AHARDWAREBUFFER_FORMAT_R8G8B8X8_UNORM);
    desc.usage = outputAhbUsage;
    if (AHardwareBuffer_allocate(&desc, &slot.buffer) != 0)
    {
      error = "AHardwareBuffer_allocate for Vulkan output failed";
      return false;
    }
    VkAndroidHardwareBufferPropertiesANDROID properties{};
    VkAndroidHardwareBufferFormatPropertiesANDROID format{};
    if (!QueryAhb(slot.buffer, properties, format, error))
      return false;
    if (useYuv420 && format.format != VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM)
    {
      error = "Experimental YUV output requires the three-plane 8-bit 420 format";
      return false;
    }
    const VkFormat expectedRgbFmt =
        use10BitOutput ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    if (!useYuv420 && (format.format != expectedRgbFmt ||
        (format.formatFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) == 0 ||
        (format.formatFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0))
    {
      error = "Vulkan output AHardwareBuffer is not storage and sampled capable";
      return false;
    }
    if (!ImportImage(slot.buffer, properties, format, outputImageUsage, slot.image, slot.memory,
                     error, useYuv420))
      return false;
    if (useYuv420)
    {
      VkImageViewUsageCreateInfo viewUsage{};
      viewUsage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
      viewUsage.usage = VK_IMAGE_USAGE_STORAGE_BIT;
      const VkImageAspectFlags aspects[] = {VK_IMAGE_ASPECT_PLANE_0_BIT,
                                            VK_IMAGE_ASPECT_PLANE_1_BIT,
                                            VK_IMAGE_ASPECT_PLANE_2_BIT};
      VkImageView* views[] = {&slot.view, &slot.extraViews[0], &slot.extraViews[1]};
      for (int i = 0; i < 3; ++i)
      {
        VkImageViewCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vi.pNext = &viewUsage;
        vi.image = slot.image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = VK_FORMAT_R8_UNORM;
        vi.subresourceRange = {aspects[i], 0, 1, 0, 1};
        if (!CheckVk(vkCreateImageView(device, &vi, nullptr, views[i]),
                     "vkCreateImageView(YUV output plane)", error))
          return false;
      }
      return true;
    }
    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = slot.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = use10BitOutput ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    viewInfo.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return CheckVk(vkCreateImageView(device, &viewInfo, nullptr, &slot.view),
                   "vkCreateImageView(output)", error);
  }

  bool CreateComputePipeline(const uint32_t* code,
                             size_t codeSize,
                             VkPipelineLayout layout,
                             VkShaderModule& outShader,
                             VkPipeline& outPipeline,
                             const char* label,
                             std::string& error)
  {
    VkShaderModuleCreateInfo moduleInfo{};
    moduleInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    moduleInfo.codeSize = codeSize;
    moduleInfo.pCode = code;
    if (!CheckVk(vkCreateShaderModule(device, &moduleInfo, nullptr, &outShader), label, error))
      return false;
    VkPipelineShaderStageCreateInfo computeStage{};
    computeStage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    computeStage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    computeStage.module = outShader;
    computeStage.pName = "main";
    VkComputePipelineCreateInfo computeInfo{};
    computeInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    computeInfo.stage = computeStage;
    computeInfo.layout = layout;
    return CheckVk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &computeInfo, nullptr,
                                            &outPipeline),
                   label, error);
  }

  bool EnsureUpscaledImage(std::string& error)
  {
    // Both profiles keep descriptors for this view across mode switches.
    if (highUpscaled.view != VK_NULL_HANDLE)
      return true;

    const VkFormat format =
        use10BitOutput ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R8G8B8A8_UNORM;
    constexpr VkImageUsageFlags usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (CreateInternalImage(outputWidth, outputHeight, format, usage, highUpscaled, error))
      return true;

    DestroyInternalImage(highUpscaled);
    return false;
  }

  bool EnsureHighProfileResources(std::string& error)
  {
    if (highProfileReady)
      return true;
    if (!useThinEdges)
    {
      error = "High profile requires packed deband and thin-edges support";
      return false;
    }

    if (!CreateComputePipeline(kMediaCodecHighDeringYSpirv, sizeof(kMediaCodecHighDeringYSpirv),
                               thinPipelineLayout, highDeringShader, highDeringPipeline,
                               "high_dering(r16f)", error) ||
        !CreateComputePipeline(kMediaCodecHighEnhanceYSpirv, sizeof(kMediaCodecHighEnhanceYSpirv),
                               thinPipelineLayout, highEnhanceShader, highEnhancePipeline,
                               "high_enhance(r16f)", error) ||
        !CreateComputePipeline(kMediaCodecHighUpRefineSpirv, sizeof(kMediaCodecHighUpRefineSpirv),
                               thinPipelineLayout, highUpRefShader, highUpRefPipeline,
                               "high_upref(rgba8)", error))
      return false;

    if (!CreateComputePipeline(kMediaCodecHighDeblockFusedSpirv,
                               sizeof(kMediaCodecHighDeblockFusedSpirv), thinPipelineLayout,
                               cnnShaders[0], cnnPipelines[0], "high_deblock_fused_1pass", error))
      return false;

    if (!CreateComputePipeline(kMediaCodecExtraHighDeblockFusedSpirv,
                               sizeof(kMediaCodecExtraHighDeblockFusedSpirv), thinPipelineLayout,
                               cnnShaders[1], cnnPipelines[1], "extrahigh_deblock_fused_1pass", error))
      return false;

    VkDescriptorSetAllocateInfo thinSetInfo{};
    thinSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    thinSetInfo.descriptorPool = descriptorPool;
    thinSetInfo.descriptorSetCount = 1;
    thinSetInfo.pSetLayouts = &debandSetLayout;
    for (auto& slot : frames)
    {
      if (!CheckVk(vkAllocateDescriptorSets(device, &thinSetInfo, &slot.highDeringYSet),
                   "vkAllocateDescriptorSets(high_dering)", error) ||
          !CheckVk(vkAllocateDescriptorSets(device, &thinSetInfo, &slot.highUpRefSet),
                   "vkAllocateDescriptorSets(high_upref)", error) ||
          !CheckVk(vkAllocateDescriptorSets(device, &thinSetInfo, &slot.cnnSet),
                   "vkAllocateDescriptorSets(cnn)", error))
        return false;
    }

    constexpr VkImageUsageFlags debandUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!CreateInternalImage(width, height, VK_FORMAT_R16_SFLOAT, debandUsage, highDeringY,
                             error) ||
        !EnsureUpscaledImage(error))
      return false;

    highProfileReady = true;
    __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                        "High profile Vulkan resources initialized (distilled_cnn_fused_1pass)");
    return true;
  }

  bool EnsureExtraHighUpRefResources(std::string& error)
  {
    if (extraHighUpRefReady)
      return true;
    if (!highProfileReady)
      return false;

    VkPushConstantRange upRefPushRange{};
    upRefPushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    upRefPushRange.offset = 0;
    upRefPushRange.size = sizeof(ThinPushConstants);
    VkPipelineLayoutCreateInfo pass1LayoutInfo{};
    pass1LayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pass1LayoutInfo.setLayoutCount = 1;
    pass1LayoutInfo.pSetLayouts = &descriptorLayout;
    pass1LayoutInfo.pushConstantRangeCount = 1;
    pass1LayoutInfo.pPushConstantRanges = &upRefPushRange;
    if (!CheckVk(vkCreatePipelineLayout(device, &pass1LayoutInfo, nullptr, &highUpRefPass1Layout),
                 "vkCreatePipelineLayout(extrahigh_upref1)", error) ||
        !CreateComputePipeline(kMediaCodecHighUpRefinePass0Spirv,
                               sizeof(kMediaCodecHighUpRefinePass0Spirv), thinPipelineLayout,
                               highUpRefPass0Shader, highUpRefPass0Pipeline,
                               "extrahigh_upref_pass0(r8)", error) ||
        !CreateComputePipeline(kMediaCodecHighUpRefinePass1Spirv,
                               sizeof(kMediaCodecHighUpRefinePass1Spirv), highUpRefPass1Layout,
                               highUpRefPass1Shader, highUpRefPass1Pipeline,
                               "extrahigh_upref_pass1(r8+rgba8)", error))
      return false;

    VkDescriptorSetAllocateInfo pass0SetInfo{};
    pass0SetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    pass0SetInfo.descriptorPool = descriptorPool;
    pass0SetInfo.descriptorSetCount = 1;
    pass0SetInfo.pSetLayouts = &debandSetLayout;
    VkDescriptorSetAllocateInfo pass1SetInfo{};
    pass1SetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    pass1SetInfo.descriptorPool = descriptorPool;
    pass1SetInfo.descriptorSetCount = 1;
    pass1SetInfo.pSetLayouts = &descriptorLayout;
    for (auto& slot : frames)
    {
      if (!CheckVk(vkAllocateDescriptorSets(device, &pass0SetInfo, &slot.highUpRefPass0Set),
                   "vkAllocateDescriptorSets(extrahigh_upref0)", error) ||
          !CheckVk(vkAllocateDescriptorSets(device, &pass1SetInfo, &slot.highUpRefPass1Set),
                   "vkAllocateDescriptorSets(extrahigh_upref1)", error))
        return false;
    }

    constexpr VkImageUsageFlags debandUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!CreateInternalImage(outputWidth, outputHeight, VK_FORMAT_R8_UNORM, debandUsage,
                             highUpscaled2, error))
      return false;

    extraHighUpRefReady = true;
    __android_log_print(
        ANDROID_LOG_INFO, "KodiVulkanVideo",
        "Extra High 2-pass 4K UpRefine resources initialized (R8_UNORM Pass0 + pure-SMEM Pass1)");
    return true;
  }

  bool EnsureLiveSrResources(std::string& error)
  {
    if (liveSrReady)
      return true;
    if (!useDeband)
      return false;

    VkPushConstantRange liveSrPushRange{};
    liveSrPushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    liveSrPushRange.offset = 0;
    liveSrPushRange.size = sizeof(ThinPushConstants);
    VkPipelineLayoutCreateInfo liveSrLayoutInfo{};
    liveSrLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    liveSrLayoutInfo.setLayoutCount = 1;
    liveSrLayoutInfo.pSetLayouts = &descriptorLayout;
    liveSrLayoutInfo.pushConstantRangeCount = 1;
    liveSrLayoutInfo.pPushConstantRanges = &liveSrPushRange;
    if (!CheckVk(vkCreatePipelineLayout(device, &liveSrLayoutInfo, nullptr, &liveSrPipelineLayout),
                 "vkCreatePipelineLayout(live_sr)", error) ||
        !CreateComputePipeline(kMediaCodecLiveSR2xFastSpirv, sizeof(kMediaCodecLiveSR2xFastSpirv),
                               liveSrPipelineLayout, liveSrFastShader, liveSrFastPipeline,
                               "live_sr2x_1x8x4x4_fast", error) ||
        !CreateComputePipeline(kMediaCodecLiveSR2xSpirv, sizeof(kMediaCodecLiveSR2xSpirv),
                               liveSrPipelineLayout, liveSrShader, liveSrPipeline,
                               "live_sr2x_1x12x8x4_scr", error))
      return false;

    if (!EnsureUpscaledImage(error))
      return false;

    VkDescriptorSetAllocateInfo srSetInfo{};
    srSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    srSetInfo.descriptorPool = descriptorPool;
    srSetInfo.descriptorSetCount = 1;
    srSetInfo.pSetLayouts = &descriptorLayout;
    for (auto& slot : frames)
    {
      if (!CheckVk(vkAllocateDescriptorSets(device, &srSetInfo, &slot.liveSrSet),
                   "vkAllocateDescriptorSets(live_sr)", error))
        return false;
    }

    liveSrReady = true;
    __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                        "Live-Action 2x SR CNN resources initialized (1x8x4x4 + 1x12x8x4+SCR)");
    return true;
  }

  bool EnsureClassifyResources(std::string& error)
  {
    if (classifyReady)
      return true;

    VkDescriptorSetLayoutBinding cBindings[3]{};
    cBindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                    nullptr};
    cBindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                    nullptr};
    cBindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo cLayoutInfo{};
    cLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    cLayoutInfo.bindingCount = 3;
    cLayoutInfo.pBindings = cBindings;
    if (!CheckVk(vkCreateDescriptorSetLayout(device, &cLayoutInfo, nullptr, &classifySetLayout),
                 "vkCreateDescriptorSetLayout(classify)", error))
      return false;

    VkPushConstantRange cPush{};
    cPush.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    cPush.offset = 0;
    cPush.size = sizeof(ThinPushConstants);
    VkPipelineLayoutCreateInfo cPipeLayout{};
    cPipeLayout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    cPipeLayout.setLayoutCount = 1;
    cPipeLayout.pSetLayouts = &classifySetLayout;
    cPipeLayout.pushConstantRangeCount = 1;
    cPipeLayout.pPushConstantRanges = &cPush;
    if (!CheckVk(vkCreatePipelineLayout(device, &cPipeLayout, nullptr, &classifyPipelineLayout),
                 "vkCreatePipelineLayout(classify)", error) ||
        !CreateComputePipeline(kMediaCodecContentClassifySpirv,
                               sizeof(kMediaCodecContentClassifySpirv), classifyPipelineLayout,
                               classifyShader, classifyPipeline, "content_classify", error))
      return false;

    VkDescriptorSetAllocateInfo cSetInfo{};
    cSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    cSetInfo.descriptorPool = descriptorPool;
    cSetInfo.descriptorSetCount = 1;
    cSetInfo.pSetLayouts = &classifySetLayout;
    for (auto& slot : frames)
    {
      VkBufferCreateInfo bufInfo{};
      bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
      bufInfo.size = 64;
      bufInfo.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
      if (!CheckVk(vkCreateBuffer(device, &bufInfo, nullptr, &slot.classifyBuf),
                   "vkCreateBuffer(classify)", error))
        return false;

      VkMemoryRequirements req{};
      vkGetBufferMemoryRequirements(device, slot.classifyBuf, &req);
      VkPhysicalDeviceMemoryProperties memProps{};
      vkGetPhysicalDeviceMemoryProperties(physical, &memProps);
      constexpr VkMemoryPropertyFlags wanted =
          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
      uint32_t memType = UINT32_MAX;
      for (uint32_t idx = 0; idx < memProps.memoryTypeCount; ++idx)
      {
        if ((req.memoryTypeBits & (1u << idx)) != 0 &&
            (memProps.memoryTypes[idx].propertyFlags & wanted) == wanted)
        {
          memType = idx;
          break;
        }
      }
      if (memType == UINT32_MAX)
      {
        error = "No HOST_VISIBLE|HOST_COHERENT memory type for content classifier";
        return false;
      }
      VkMemoryAllocateInfo allocInfo{};
      allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
      allocInfo.allocationSize = req.size;
      allocInfo.memoryTypeIndex = memType;
      if (!CheckVk(vkAllocateMemory(device, &allocInfo, nullptr, &slot.classifyMem),
                   "vkAllocateMemory(classify)", error) ||
          !CheckVk(vkBindBufferMemory(device, slot.classifyBuf, slot.classifyMem, 0),
                   "vkBindBufferMemory(classify)", error) ||
          !CheckVk(vkMapMemory(device, slot.classifyMem, 0, 64, 0,
                               reinterpret_cast<void**>(&slot.classifyMapped)),
                   "vkMapMemory(classify)", error) ||
          !CheckVk(vkAllocateDescriptorSets(device, &cSetInfo, &slot.classifySet),
                   "vkAllocateDescriptorSets(classify)", error))
        return false;
      std::memset(slot.classifyMapped, 0, 64);
    }

    classifyReady = true;
    __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                        "Zero-stall GPU Anime/Live-Action dynamic classifier initialized");
    return true;
  }

  bool CreatePipeline(std::string& error)
  {
    VkPhysicalDeviceImageFormatInfo2 imageQuery{};
    imageQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2;
    VkPhysicalDeviceExternalImageFormatInfo externalQuery{};
    externalQuery.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO;
    externalQuery.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
    imageQuery.pNext = &externalQuery;
    imageQuery.format = useYuv420
                            ? VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM
                            : (use10BitOutput ? VK_FORMAT_A2B10G10R10_UNORM_PACK32
                                              : VK_FORMAT_R8G8B8A8_UNORM);
    imageQuery.type = VK_IMAGE_TYPE_2D;
    imageQuery.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageQuery.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (useYuv420)
      imageQuery.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT | VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
    VkExternalImageFormatProperties externalProperties{};
    externalProperties.sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES;
    VkAndroidHardwareBufferUsageANDROID ahbUsage{};
    ahbUsage.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_USAGE_ANDROID;
    VkImageFormatProperties2 imageProperties{};
    imageProperties.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2;
    imageProperties.pNext = &externalProperties;
    externalProperties.pNext = &ahbUsage;
    const auto getImageFormatProperties2 =
        reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
            vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceImageFormatProperties2"));
    if (!getImageFormatProperties2)
    {
      error = "Vulkan 1.1 vkGetPhysicalDeviceImageFormatProperties2 is unavailable";
      return false;
    }
    if (!CheckVk(getImageFormatProperties2(physical, &imageQuery, &imageProperties),
                 "vkGetPhysicalDeviceImageFormatProperties2(output)", error))
      return false;
    if ((externalProperties.externalMemoryProperties.externalMemoryFeatures &
         VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) == 0)
    {
      error = "RGBA8 storage output is not AHardwareBuffer-importable";
      return false;
    }
    outputImageUsage = imageQuery.usage;
    outputAhbUsage = ahbUsage.androidHardwareBufferUsage;
    char overlayProp[PROP_VALUE_MAX]{};
    __system_property_get("debug.koditegra.vulkan_overlay", overlayProp);
    if (std::strcmp(overlayProp, "0") != 0)
      outputAhbUsage |= AHARDWAREBUFFER_USAGE_COMPOSER_OVERLAY;

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_NEAREST;
    samplerInfo.minFilter = VK_FILTER_NEAREST;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.maxLod = 0.0f;
    if (!CheckVk(vkCreateSampler(device, &samplerInfo, nullptr, &sampler), "vkCreateSampler", error))
      return false;

    VkDescriptorSetLayoutBinding bindings[5]{};
    bindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                   VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                   VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[3] = {3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    bindings[4] = {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = useYuv420 ? 5 : 3;
    layoutInfo.pBindings = bindings;
    if (!CheckVk(vkCreateDescriptorSetLayout(device, &layoutInfo, nullptr, &descriptorLayout),
                 "vkCreateDescriptorSetLayout", error))
      return false;
    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(PushConstants);

    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorLayout;
    if (usePushConstants)
    {
      pipelineLayoutInfo.pushConstantRangeCount = 1;
      pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;
    }
    if (!CheckVk(vkCreatePipelineLayout(device, &pipelineLayoutInfo, nullptr, &pipelineLayout),
                 "vkCreatePipelineLayout", error))
      return false;
    VkShaderModuleCreateInfo shaderInfo{};
    shaderInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    shaderInfo.codeSize = sizeof(kMediaCodecYuvToRgbaSpirv);
    shaderInfo.pCode = kMediaCodecYuvToRgbaSpirv;
    char probeMode[PROP_VALUE_MAX]{};
    __system_property_get("debug.koditegra.gpu_probe", probeMode);
    if (std::strcmp(probeMode, "write") == 0 || std::strcmp(probeMode, "write4k") == 0)
    {
      shaderInfo.codeSize = sizeof(kMediaCodecGpuProbeWriteSpirv);
      shaderInfo.pCode = kMediaCodecGpuProbeWriteSpirv;
      __android_log_print(ANDROID_LOG_WARN, "KodiVulkanVideo",
                          "GPU diagnostic write-only shader enabled; video output is invalid");
    }
#if defined(KODITEGRA_JINC_AR_PROBE)
    else if (std::strcmp(probeMode, "chroma") == 0)
    {
      shaderInfo.codeSize = sizeof(kMadvrChromaSpirv);
      shaderInfo.pCode = kMadvrChromaSpirv;
      __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo", "Experimental madVR chroma to RGB enabled");
    }
#endif
    else if (useYuv420)
    {
      shaderInfo.codeSize = sizeof(kMediaCodecJincYuv420Spirv);
      shaderInfo.pCode = kMediaCodecJincYuv420Spirv;
      __android_log_print(ANDROID_LOG_WARN, "KodiVulkanVideo",
                          "Experimental YUV420 Jinc enabled; output dataspace is not validated");
    }
    else if (use4kClean)
    {
      shaderInfo.codeSize = sizeof(kMediaCodec4kCleanSpirv);
      shaderInfo.pCode = kMediaCodec4kCleanSpirv;
      __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                          "Native 4K light deblock + mosquito dering shader enabled (10-bit RGB10A2)");
    }
    else if (useFusedJinc)
    {
#if defined(KODITEGRA_JINC_AR_PROBE)
      if (std::strcmp(probeMode, "jincar") == 0 || std::strcmp(probeMode, "jincarhalf") == 0)
      {
        const bool half = std::strcmp(probeMode, "jincarhalf") == 0;
        shaderInfo.codeSize = half ? sizeof(kJincLumaArHalfSpirv) : sizeof(kJincLumaArSpirv);
        shaderInfo.pCode = half ? kJincLumaArHalfSpirv : kJincLumaArSpirv;
        __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo", "Experimental Jinc luma anti-ringing strength=%s", half ? "half" : "full");
      }
      else
#endif
      {
        if (scaleFactor == 3)
        {
          shaderInfo.codeSize = sizeof(kMediaCodecJincFused3xSpirv);
          shaderInfo.pCode = kMediaCodecJincFused3xSpirv;
        }
        else
        {
          shaderInfo.codeSize = sizeof(kMediaCodecJincFusedSpirv);
          shaderInfo.pCode = kMediaCodecJincFusedSpirv;
        }
        __android_log_print(
            ANDROID_LOG_INFO, "KodiVulkanVideo",
            "Fused %ux YUV-to-RGB Jinc shader enabled (ar=%.2f sharp=%.2f dither=%.5f deband=%s)",
            scaleFactor, static_cast<double>(arStrength), static_cast<double>(sharpStrength),
            static_cast<double>(ditherScale), useDeband ? "on" : "off");
      }
    }
    if (!CheckVk(vkCreateShaderModule(device, &shaderInfo, nullptr, &shader),
                 "vkCreateShaderModule", error))
      return false;
    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    stage.module = shader;
    stage.pName = "main";
    VkComputePipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage = stage;
    pipelineInfo.layout = pipelineLayout;
    if (!CheckVk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr,
                                          &pipeline),
                 "vkCreateComputePipelines", error))
      return false;
    if (switchableNative &&
        !CreateComputePipeline(kMediaCodecYuvToRgbaSpirv, sizeof(kMediaCodecYuvToRgbaSpirv),
                               pipelineLayout, nativeShader, nativePipeline, "native_rgb", error))
      return false;

    if (useDeband)
    {
      VkFormatProperties r16Props{};
      VkFormatProperties rg16Props{};
      vkGetPhysicalDeviceFormatProperties(physical, VK_FORMAT_R16_SFLOAT, &r16Props);
      vkGetPhysicalDeviceFormatProperties(physical, VK_FORMAT_R16G16_SFLOAT, &rg16Props);
      constexpr VkFormatFeatureFlags requiredDebandFeatures =
          VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
      usePackedDebandFormats =
          hasStorageImageExtendedFormats &&
          (r16Props.optimalTilingFeatures & requiredDebandFeatures) == requiredDebandFeatures &&
          (rg16Props.optimalTilingFeatures & requiredDebandFeatures) == requiredDebandFeatures;

      VkDescriptorSetLayoutBinding debandBindings[2]{};
      debandBindings[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
      debandBindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                           VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
      VkDescriptorSetLayoutCreateInfo debandLayoutInfo{};
      debandLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
      debandLayoutInfo.bindingCount = 2;
      debandLayoutInfo.pBindings = debandBindings;
      if (!CheckVk(vkCreateDescriptorSetLayout(device, &debandLayoutInfo, nullptr, &debandSetLayout),
                   "vkCreateDescriptorSetLayout(deband)", error))
        return false;

      VkPushConstantRange debandPushRange{};
      debandPushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
      debandPushRange.offset = 0;
      debandPushRange.size = sizeof(DebandPushConstants);
      VkPipelineLayoutCreateInfo debandPipelineLayoutInfo{};
      debandPipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
      debandPipelineLayoutInfo.setLayoutCount = 1;
      debandPipelineLayoutInfo.pSetLayouts = &debandSetLayout;
      debandPipelineLayoutInfo.pushConstantRangeCount = 1;
      debandPipelineLayoutInfo.pPushConstantRanges = &debandPushRange;
      if (!CheckVk(vkCreatePipelineLayout(device, &debandPipelineLayoutInfo, nullptr,
                                          &debandPipelineLayout),
                   "vkCreatePipelineLayout(deband)", error))
        return false;

      const auto createDebandCompute = [&](const uint32_t* code, size_t codeSize,
                                           VkPipelineLayout layout, VkShaderModule& outShader,
                                           VkPipeline& outPipeline, const char* label)
      {
        return CreateComputePipeline(code, codeSize, layout, outShader, outPipeline, label, error);
      };

      if (usePackedDebandFormats)
      {
        if (!createDebandCompute(kMediaCodecYuvDebandYSpirv, sizeof(kMediaCodecYuvDebandYSpirv),
                                 debandPipelineLayout, debandYShader, debandYPipeline,
                                 "deband(r16f)") ||
            !createDebandCompute(kMediaCodecYuvDebandUVSpirv, sizeof(kMediaCodecYuvDebandUVSpirv),
                                 debandPipelineLayout, debandUVShader, debandUVPipeline,
                                 "deband(rg16f)"))
          return false;
      }
      else
      {
        if (!createDebandCompute(kMediaCodecYuvDebandSpirv, sizeof(kMediaCodecYuvDebandSpirv),
                                 debandPipelineLayout, debandShader, debandPipeline,
                                 "deband(rgba16f)"))
          return false;
      }

      useThinEdges = useThinEdges && usePackedDebandFormats;
      useHighProfile = useHighProfile && useThinEdges;
      if (useThinEdges)
      {
        VkPushConstantRange thinPushRange{};
        thinPushRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        thinPushRange.offset = 0;
        thinPushRange.size = sizeof(ThinPushConstants);
        VkPipelineLayoutCreateInfo thinPipelineLayoutInfo{};
        thinPipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        thinPipelineLayoutInfo.setLayoutCount = 1;
        thinPipelineLayoutInfo.pSetLayouts = &debandSetLayout;
        thinPipelineLayoutInfo.pushConstantRangeCount = 1;
        thinPipelineLayoutInfo.pPushConstantRanges = &thinPushRange;
        if (!CheckVk(vkCreatePipelineLayout(device, &thinPipelineLayoutInfo, nullptr,
                                            &thinPipelineLayout),
                     "vkCreatePipelineLayout(thin)", error) ||
            !createDebandCompute(kMediaCodecYuvThinEdgesSpirv, sizeof(kMediaCodecYuvThinEdgesSpirv),
                                 thinPipelineLayout, thinShader, thinPipeline, "thin(r16f)"))
          return false;
      }

      __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                          "Pre-upscale Y/UV deband enabled (deband_fmt=%s thin=%s high=%s)",
                          usePackedDebandFormats ? "r16f/rg16f" : "rgba16f",
                          useThinEdges ? "on" : "off",
                          useHighProfile ? "on(distilled_cnn_fused_2pass)" : "dynamic");
    }
    else
    {
      useThinEdges = false;
      useHighProfile = false;
    }

    VkDescriptorPoolSize poolSizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         kInFlight * ((useDeband ? 8u : 4u) + (useThinEdges ? 18u : 0u))},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         kInFlight * ((useYuv420 ? 3u : 2u) + (useDeband ? 3u : 0u) + (useThinEdges ? 14u : 0u))},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, kInFlight}};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = kInFlight * ((useDeband ? 5u : 2u) + (useThinEdges ? 10u : 0u));
    poolInfo.poolSizeCount = 3;
    poolInfo.pPoolSizes = poolSizes;
    if (!CheckVk(vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool),
                 "vkCreateDescriptorPool", error))
      return false;
    VkDescriptorSetAllocateInfo setInfo{};
    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    setInfo.descriptorPool = descriptorPool;
    setInfo.descriptorSetCount = 1;
    setInfo.pSetLayouts = &descriptorLayout;
    for (auto& slot : frames)
    {
      if (!CheckVk(vkAllocateDescriptorSets(device, &setInfo, &slot.descriptorSet),
                   "vkAllocateDescriptorSets", error))
        return false;
      if (useDeband)
      {
        VkDescriptorSetLayout debandLayouts[2] = {debandSetLayout, debandSetLayout};
        VkDescriptorSet debandSets[2]{};
        VkDescriptorSetAllocateInfo debandSetInfo{};
        debandSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        debandSetInfo.descriptorPool = descriptorPool;
        debandSetInfo.descriptorSetCount = 2;
        debandSetInfo.pSetLayouts = debandLayouts;
        if (!CheckVk(vkAllocateDescriptorSets(device, &debandSetInfo, debandSets),
                     "vkAllocateDescriptorSets(deband)", error))
          return false;
        slot.debandYSet = debandSets[0];
        slot.debandUVSet = debandSets[1];
      }
      if (useThinEdges)
      {
        VkDescriptorSetAllocateInfo thinSetInfo{};
        thinSetInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        thinSetInfo.descriptorPool = descriptorPool;
        thinSetInfo.descriptorSetCount = 1;
        thinSetInfo.pSetLayouts = &debandSetLayout;
        if (!CheckVk(vkAllocateDescriptorSets(device, &thinSetInfo, &slot.thinYSet),
                     "vkAllocateDescriptorSets(thin)", error))
          return false;
      }
    }

    VkCommandPoolCreateInfo commandPoolInfo{};
    commandPoolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    commandPoolInfo.queueFamilyIndex = queueFamily;
    commandPoolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    if (!CheckVk(vkCreateCommandPool(device, &commandPoolInfo, nullptr, &commandPool),
                 "vkCreateCommandPool", error))
      return false;
    VkCommandBuffer cmdBufs[kInFlight]{};
    VkCommandBufferAllocateInfo commandInfo{};
    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandInfo.commandPool = commandPool;
    commandInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandInfo.commandBufferCount = kInFlight;
    if (!CheckVk(vkAllocateCommandBuffers(device, &commandInfo, cmdBufs),
                 "vkAllocateCommandBuffers", error))
      return false;
    VkFenceCreateInfo fenceInfo{};
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkExportSemaphoreCreateInfo exportSemInfo{};
    exportSemInfo.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
    exportSemInfo.handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
    VkSemaphoreCreateInfo semInfo{};
    semInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semInfo.pNext = &exportSemInfo;
    for (uint32_t i = 0; i < kInFlight; ++i)
    {
      frames[i].cmd = cmdBufs[i];
      if (!CheckVk(vkCreateFence(device, &fenceInfo, nullptr, &frames[i].fence), "vkCreateFence",
                   error))
        return false;
      if (hasExternalSemaphoreFd &&
          vkCreateSemaphore(device, &semInfo, nullptr, &frames[i].exportSem) != VK_SUCCESS)
      {
        hasExternalSemaphoreFd = false;
      }
    }
    __android_log_print(ANDROID_LOG_INFO, "KodiVulkanVideo",
                        "Vulkan async sync_fd submit: %s (inFlight=%u)",
                        hasExternalSemaphoreFd ? "enabled" : "disabled(sync)", kInFlight);
    return true;
  }

  void DestroySwSlot(FrameSlot& slot)
  {
    if (device != VK_NULL_HANDLE && slot.swStagingMapped && slot.swStagingMem != VK_NULL_HANDLE)
      vkUnmapMemory(device, slot.swStagingMem);
    slot.swStagingMapped = nullptr;
    if (device != VK_NULL_HANDLE && slot.swStagingBuf != VK_NULL_HANDLE)
      vkDestroyBuffer(device, slot.swStagingBuf, nullptr);
    slot.swStagingBuf = VK_NULL_HANDLE;
    if (device != VK_NULL_HANDLE && slot.swStagingMem != VK_NULL_HANDLE)
      vkFreeMemory(device, slot.swStagingMem, nullptr);
    slot.swStagingMem = VK_NULL_HANDLE;
    slot.swStagingSize = 0;
    if (slot.lastY == slot.swY.view)
      slot.lastY = VK_NULL_HANDLE;
    if (slot.lastUv == slot.swUV.view)
      slot.lastUv = VK_NULL_HANDLE;
    DestroyInternalImage(slot.swY);
    DestroyInternalImage(slot.swUV);
  }

  bool EnsureSwInputResources(FrameSlot& slot, bool is10Bit, bool is422, std::string& error)
  {
    const uint32_t bpp = is10Bit ? 2u : 1u;
    const uint32_t uvH = is422 ? height : (height / 2);
    const VkDeviceSize yBytes = static_cast<VkDeviceSize>(width) * height * bpp;
    const VkDeviceSize uvBytes = static_cast<VkDeviceSize>(width / 2) * uvH * 2u * bpp;
    const VkDeviceSize totalBytes = yBytes + uvBytes;
    if (slot.swStagingBuf != VK_NULL_HANDLE && slot.swIs10Bit == is10Bit &&
        slot.swIs422 == is422 && slot.swStagingSize == totalBytes &&
        slot.swY.view != VK_NULL_HANDLE && slot.swUV.view != VK_NULL_HANDLE)
      return true;

    DestroySwSlot(slot);
    slot.swIs10Bit = is10Bit;
    slot.swIs422 = is422;

    VkBufferCreateInfo bufInfo{};
    bufInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufInfo.size = totalBytes;
    bufInfo.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    bufInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (!CheckVk(vkCreateBuffer(device, &bufInfo, nullptr, &slot.swStagingBuf),
                 "vkCreateBuffer(swStaging)", error))
      return false;

    VkMemoryRequirements memReqs{};
    vkGetBufferMemoryRequirements(device, slot.swStagingBuf, &memReqs);
    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(physical, &memProps);
    uint32_t memType = memProps.memoryTypeCount;
    for (uint32_t i = 0; i < memProps.memoryTypeCount; ++i)
    {
      const VkMemoryPropertyFlags flags = memProps.memoryTypes[i].propertyFlags;
      if ((memReqs.memoryTypeBits & (1u << i)) != 0 &&
          (flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
              (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
      {
        memType = i;
        break;
      }
    }
    if (memType == memProps.memoryTypeCount)
    {
      DestroySwSlot(slot);
      error = "No HOST_VISIBLE|HOST_COHERENT memory type for SW staging buffer";
      return false;
    }
    VkMemoryAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocInfo.allocationSize = memReqs.size;
    allocInfo.memoryTypeIndex = memType;
    if (!CheckVk(vkAllocateMemory(device, &allocInfo, nullptr, &slot.swStagingMem),
                 "vkAllocateMemory(swStaging)", error) ||
        !CheckVk(vkBindBufferMemory(device, slot.swStagingBuf, slot.swStagingMem, 0),
                 "vkBindBufferMemory(swStaging)", error) ||
        !CheckVk(vkMapMemory(device, slot.swStagingMem, 0, totalBytes, 0,
                             reinterpret_cast<void**>(&slot.swStagingMapped)),
                 "vkMapMemory(swStaging)", error))
    {
      DestroySwSlot(slot);
      return false;
    }
    slot.swStagingSize = totalBytes;

    const VkImageUsageFlags swUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkFormat yFmt = is10Bit ? VK_FORMAT_R16_UNORM : VK_FORMAT_R8_UNORM;
    const VkFormat uvFmt = is10Bit ? VK_FORMAT_R16G16_UNORM : VK_FORMAT_R8G8_UNORM;
    if (!CreateInternalImage(width, height, yFmt, swUsage, slot.swY, error) ||
        !CreateInternalImage(width / 2, uvH, uvFmt, swUsage, slot.swUV, error))
    {
      DestroySwSlot(slot);
      return false;
    }
    return true;
  }

  static void PackSwYuv420ToStaging(const CMediaCodecVulkanProcessor::SwYuv420Frame& sw,
                                    uint8_t* dst,
                                    uint32_t w,
                                    uint32_t h)
  {
    const uint32_t uvW = w / 2;
    const uint32_t uvH = sw.is422 ? h : (h / 2);
    if (!sw.is10Bit)
    {
      uint8_t* dstY = dst;
      if (sw.yStride == static_cast<int>(w))
      {
        std::memcpy(dstY, sw.y, static_cast<size_t>(w) * h);
      }
      else
      {
        for (uint32_t y = 0; y < h; ++y)
          std::memcpy(dstY + static_cast<size_t>(y) * w, sw.y + static_cast<size_t>(y) * sw.yStride,
                      w);
      }
      uint8_t* dstUV = dst + static_cast<size_t>(w) * h;
      for (uint32_t y = 0; y < uvH; ++y)
      {
        const uint8_t* uRow = sw.u + static_cast<size_t>(y) * sw.uStride;
        const uint8_t* vRow = sw.v + static_cast<size_t>(y) * sw.vStride;
        uint8_t* outRow = dstUV + static_cast<size_t>(y) * uvW * 2u;
        uint32_t x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (; x + 16u <= uvW; x += 16u)
        {
          uint8x16x2_t uv;
          uv.val[0] = vld1q_u8(uRow + x);
          uv.val[1] = vld1q_u8(vRow + x);
          vst2q_u8(outRow + x * 2u, uv);
        }
#endif
        for (; x < uvW; ++x)
        {
          outRow[x * 2u] = uRow[x];
          outRow[x * 2u + 1u] = vRow[x];
        }
      }
    }
    else
    {
      uint16_t* dstY = reinterpret_cast<uint16_t*>(dst);
      for (uint32_t y = 0; y < h; ++y)
      {
        const uint16_t* yRow =
            reinterpret_cast<const uint16_t*>(sw.y + static_cast<size_t>(y) * sw.yStride);
        uint16_t* outRow = dstY + static_cast<size_t>(y) * w;
        uint32_t x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (; x + 8u <= w; x += 8u)
        {
          uint16x8_t v = vld1q_u16(yRow + x);
          vst1q_u16(outRow + x, vshlq_n_u16(v, 6));
        }
#endif
        for (; x < w; ++x)
          outRow[x] = static_cast<uint16_t>(yRow[x] << 6);
      }
      uint16_t* dstUV = reinterpret_cast<uint16_t*>(dst + static_cast<size_t>(w) * h * 2u);
      for (uint32_t y = 0; y < uvH; ++y)
      {
        const uint16_t* uRow =
            reinterpret_cast<const uint16_t*>(sw.u + static_cast<size_t>(y) * sw.uStride);
        const uint16_t* vRow =
            reinterpret_cast<const uint16_t*>(sw.v + static_cast<size_t>(y) * sw.vStride);
        uint16_t* outRow = dstUV + static_cast<size_t>(y) * uvW * 2u;
        uint32_t x = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (; x + 8u <= uvW; x += 8u)
        {
          uint16x8x2_t uv;
          uv.val[0] = vshlq_n_u16(vld1q_u16(uRow + x), 6);
          uv.val[1] = vshlq_n_u16(vld1q_u16(vRow + x), 6);
          vst2q_u16(outRow + x * 2u, uv);
        }
#endif
        for (; x < uvW; ++x)
        {
          outRow[x * 2u] = static_cast<uint16_t>(uRow[x] << 6);
          outRow[x * 2u + 1u] = static_cast<uint16_t>(vRow[x] << 6);
        }
      }
    }
  }

  CMediaCodecVulkanProcessor::ProcessResult Process(
      AImage* input,
      OutputSlot& output,
      const CMediaCodecVulkanProcessor::ColorParams& currentColors,
      int requestedTier,
      bool fullFallback,
      int buffers,
      int requestedContentMode,
      float budgetMs,
      float measuredBudgetMs,
      float headroomMs,
      float displayLatencyMs,
      float presentOverheadMs,
      bool osdVisible,
      int* outWriteFenceFd,
      std::string& error,
      int64_t traceFrameId,
      const CMediaCodecVulkanProcessor::SwYuv420Frame* swInput = nullptr)
  {
    if (outWriteFenceFd)
      *outWriteFenceFd = -1;
    if (!swInput && !inputReader)
    {
      error = "An ImageReader owner must be pinned for Vulkan processing";
      return CMediaCodecVulkanProcessor::ProcessResult::Failed;
    }
    if (poisoned)
    {
      error = "Vulkan processor is unavailable after a queue/fence failure";
      return CMediaCodecVulkanProcessor::ProcessResult::Failed;
    }

    frameDrainWaitMs = 0.0f;
    const auto frameCpuStart = std::chrono::steady_clock::now();
    FrameSlot& slot = frames[frameCursor];
    if (slot.inFlight && !DrainSlot(slot, std::chrono::seconds(1)))
    {
      poisoned = true;
      error = "Previous in-flight Vulkan frame exceeded the fence deadline";
      return CMediaCodecVulkanProcessor::ProcessResult::Failed;
    }
    const bool prevInFlight = frames[frameCursor ^ 1u].inFlight;
    const bool doAsync = hasExternalSemaphoreFd && getSemaphoreFdKHR != nullptr &&
                         slot.exportSem != VK_NULL_HANDLE && outWriteFenceFd != nullptr;
    if ((!doAsync || frames[frameCursor ^ 1u].outputSlot == &output) && prevInFlight &&
        !DrainSlot(frames[frameCursor ^ 1u], std::chrono::seconds(1)))
    {
      poisoned = true;
      error = "Previous in-flight Vulkan frame exceeded the fence deadline";
      return CMediaCodecVulkanProcessor::ProcessResult::Failed;
    }

    using FB = CMediaCodecVulkanProcessor::AdaptiveFallback;
    const float effectiveBudgetMs = (measuredBudgetMs > 1.0f) ? measuredBudgetMs : budgetMs;
    if (effectiveBudgetMs > 1.0f)
      frameBudgetMs = effectiveBudgetMs;
    (void)presentOverheadMs;
    latestHeadroomMs = headroomMs;
    // Smooth the VSync phase in RenderManager's lead. Drop stale samples across seeks.
    if (headroomMs <= -999.0f)
    {
      haveDisplayLead = false;
      headroomFastEmaMs = -1000.0f;
      headroomSlowEmaMs = -1000.0f;
    }
    else
    {
      headroomFastEmaMs = (headroomFastEmaMs <= -999.0f)
                              ? headroomMs
                              : (headroomFastEmaMs * 0.75f + headroomMs * 0.25f);
      headroomSlowEmaMs = (headroomSlowEmaMs <= -999.0f)
                              ? headroomMs
                              : (headroomSlowEmaMs * 0.95f + headroomMs * 0.05f);
      if (std::isfinite(displayLatencyMs) && std::abs(displayLatencyMs) <= 500.0f)
      {
        displayLeadMs = haveDisplayLead ? 0.85f * displayLeadMs + 0.15f * displayLatencyMs
                                        : displayLatencyMs;
        haveDisplayLead = true;
      }
    }
    if (prevOsdVisible && !osdVisible && adaptiveFallback != FB::None)
    {
      stageHoldBackoff[static_cast<int>(adaptiveFallback)] = 90;
      stageHoldFrames = std::max(stageHoldFrames, 60);
    }
    prevOsdVisible = osdVisible;
    latestOsdVisible = osdVisible;
    if (tracePinHigh && requestedTier >= 0)
      requestedTier = 1;
    allowFullFallback = fullFallback;
    lookAheadBuffers = std::clamp(buffers, 4, 15);
    if (requestedTier != lastRequestedTier || allowFullFallback != lastAllowFullFallback)
    {
      ++configEpoch;
      adaptiveFallback = FB::None;
      debtMs = 0.0f;
      stageHoldFrames = 0;
      probeActive = false;
      probeWarmupFrames = 0;
      probeFramesLeft = 0;
      probeOverruns = 0;
      probeOverrunDebtMs = 0.0f;
      normalMildAbortCount = 0;
      for (int i = 0; i < kFallbackStageCount; ++i)
      {
        stageGpuEmaMs[i] = 0.0f;
        stageHoldBackoff[i] = 90;
      }
    }
    lastRequestedTier = requestedTier;
    lastAllowFullFallback = allowFullFallback;

    const bool autoNativeFallback = switchableNative && !tracePinHigh && !highProfileOverride &&
                                    !use4kClean && !useNativePassthrough && useDeband &&
                                    (adaptiveFallback == FB::Native);
    const bool runNative = (switchableNative && requestedTier < 0) || autoNativeFallback;
    output.contentSize = {runNative ? width : outputWidth, runNative ? height : outputHeight};
    const bool runAutoClassify = !runNative && !use4kClean && !useNativePassthrough &&
                                 !highProfileOverride && requestedContentMode == 0;
    if (runAutoClassify && !classifyReady && !classifyFailed)
    {
      if (frames[frameCursor ^ 1u].inFlight &&
          !DrainSlot(frames[frameCursor ^ 1u], std::chrono::seconds(1)))
      {
        poisoned = true;
        error = "Previous in-flight Vulkan frame exceeded the fence deadline";
        return CMediaCodecVulkanProcessor::ProcessResult::Failed;
      }
      std::string cErr;
      if (!EnsureClassifyResources(cErr))
      {
        __android_log_print(ANDROID_LOG_WARN, "KodiVulkanVideo",
                            "Dynamic classifier init failed (%s); defaulting to Anime",
                            cErr.c_str());
        classifyFailed = true;
      }
    }

    int curEffectiveMode = 1; // 1 = Anime, 2 = Live-Action
    if (highProfileOverride)
      curEffectiveMode = useLiveHighProfile ? 2 : 1;
    else if (requestedContentMode == 2)
      curEffectiveMode = 2;
    else if (requestedContentMode == 1)
      curEffectiveMode = 1;
    else
      curEffectiveMode = classifyReady ? classifyActiveMode : 1;

    effectiveContentMode = curEffectiveMode;
#if defined(KODITEGRA_HAS_VIDEO_SETTINGS)
    AdvancedUpscalerActiveContentMode().store(curEffectiveMode, std::memory_order_relaxed);
#endif

    const bool runLive = (curEffectiveMode == 2);
    if (lastEffectiveContentMode != -1 && curEffectiveMode != lastEffectiveContentMode)
    {
      ++configEpoch;
      debtMs = 0.0f;
      stageHoldFrames = 0;
      probeActive = false;
      probeWarmupFrames = 0;
      probeFramesLeft = 0;
      probeOverruns = 0;
      probeOverrunDebtMs = 0.0f;
      normalMildAbortCount = 0;
      for (int i = 0; i < kFallbackStageCount; ++i)
      {
        stageGpuEmaMs[i] = 0.0f;
        stageHoldBackoff[i] = 90;
      }
    }
    if (requestedTier != lastRequestedTier)
      ++configEpoch;
    lastEffectiveContentMode = curEffectiveMode;
    if (runLive && adaptiveFallback == FB::Safe1Pass)
    {
      adaptiveFallback = allowFullFallback ? FB::StepHigh : FB::None;
      debtMs = 0.0f;
      stageHoldFrames = 0;
      probeActive = false;
      probeWarmupFrames = 0;
      probeFramesLeft = 0;
      probeOverruns = 0;
      probeOverrunDebtMs = 0.0f;
      normalMildAbortCount = 0;
    }

    const FB frameFallback = adaptiveFallback;
    const bool runBypass = !runNative && !highProfileOverride && !use4kClean &&
                           !useNativePassthrough && useDeband && (adaptiveFallback == FB::Bypass);
    const bool runDeband = useDeband && !runBypass && !runNative;
    const bool allowHigh = (adaptiveFallback != FB::StepNormal) && !runBypass;
    const bool allowExtraHigh = adaptiveFallback != FB::StepHigh;
    const bool runThin = !runLive && useThinEdges && runDeband;
    bool runHigh = runThin && allowHigh && (highProfileOverride ? useHighProfile : (requestedTier >= 1));
    bool runExtraHigh = runHigh && allowExtraHigh &&
                        (highProfileOverride ? useExtraHighProfile : (requestedTier >= 2));
    bool runLiveSr = (scaleFactor == 2) && runLive && runDeband && allowHigh &&
                     (highProfileOverride ? useLiveHighProfile : (requestedTier >= 1));
    bool runLiveExtra =
        runLiveSr && allowExtraHigh &&
        (highProfileOverride ? useLiveExtraHighProfile : (requestedTier >= 2));

    if (runLiveSr && !liveSrReady)
    {
      if (liveSrFailed)
      {
        runLiveSr = false;
        runLiveExtra = false;
      }
      else
      {
        if (frames[frameCursor ^ 1u].inFlight &&
            !DrainSlot(frames[frameCursor ^ 1u], std::chrono::seconds(1)))
        {
          poisoned = true;
          error = "Previous in-flight Vulkan frame exceeded the fence deadline";
          return CMediaCodecVulkanProcessor::ProcessResult::Failed;
        }
        std::string liveErr;
        if (!EnsureLiveSrResources(liveErr))
        {
          __android_log_print(ANDROID_LOG_WARN, "KodiVulkanVideo",
                              "Live SR init failed (%s); falling back to Live Normal",
                              liveErr.c_str());
          liveSrFailed = true;
          runLiveSr = false;
          runLiveExtra = false;
        }
      }
    }
    if (runHigh && !highProfileReady)
    {
      if (highProfileFailed)
      {
        runHigh = false;
        runExtraHigh = false;
      }
      else
      {
        // Ensure previous frame finished before allocating High descriptors/images.
        if (frames[frameCursor ^ 1u].inFlight &&
            !DrainSlot(frames[frameCursor ^ 1u], std::chrono::seconds(1)))
        {
          poisoned = true;
          error = "Previous in-flight Vulkan frame exceeded the fence deadline";
          return CMediaCodecVulkanProcessor::ProcessResult::Failed;
        }
        std::string highError;
        if (!EnsureHighProfileResources(highError))
        {
          __android_log_print(ANDROID_LOG_WARN, "KodiVulkanVideo",
                              "High profile init failed (%s); falling back to Normal",
                              highError.c_str());
          highProfileFailed = true;
          runHigh = false;
          runExtraHigh = false;
        }
      }
    }
    bool runExtraHigh2Pass =
        runExtraHigh && (highProfileOverride || adaptiveFallback == FB::None);
    if (runExtraHigh2Pass && !extraHighUpRefReady)
    {
      if (extraHighUpRefFailed)
      {
        runExtraHigh2Pass = false;
      }
      else
      {
        if (frames[frameCursor ^ 1u].inFlight &&
            !DrainSlot(frames[frameCursor ^ 1u], std::chrono::seconds(1)))
        {
          poisoned = true;
          error = "Previous in-flight Vulkan frame exceeded the fence deadline";
          return CMediaCodecVulkanProcessor::ProcessResult::Failed;
        }
        std::string extraError;
        if (!EnsureExtraHighUpRefResources(extraError))
        {
          __android_log_print(ANDROID_LOG_WARN, "KodiVulkanVideo",
                              "Extra High 2-pass UpRefine init failed (%s); using 1-pass",
                              extraError.c_str());
          extraHighUpRefFailed = true;
          runExtraHigh2Pass = false;
        }
      }
    }
    const auto importStart = std::chrono::steady_clock::now();
    VkImage inputAhbImage = VK_NULL_HANDLE;
    VkImageView yView = VK_NULL_HANDLE;
    VkImageView uvView = VK_NULL_HANDLE;
    if (swInput)
    {
      if (!swInput->y || !swInput->u || !swInput->v || swInput->yStride <= 0 ||
          swInput->uStride <= 0 || swInput->vStride <= 0)
      {
        error = "Invalid SW YUV420 input frame";
        return CMediaCodecVulkanProcessor::ProcessResult::Failed;
      }
      if (!EnsureSwInputResources(slot, swInput->is10Bit, swInput->is422, error))
        return CMediaCodecVulkanProcessor::ProcessResult::Failed;
      PackSwYuv420ToStaging(*swInput, slot.swStagingMapped, width, height);
      yView = slot.swY.view;
      uvView = slot.swUV.view;
    }
    else
    {
      int32_t imageWidth = 0;
      int32_t imageHeight = 0;
      AImageCropRect crop{};
      if (!input || AImage_getWidth(input, &imageWidth) != AMEDIA_OK ||
          AImage_getHeight(input, &imageHeight) != AMEDIA_OK ||
          AImage_getCropRect(input, &crop) != AMEDIA_OK ||
          imageWidth != static_cast<int32_t>(width) ||
          imageHeight != static_cast<int32_t>(height) || crop.left != 0 || crop.top != 0 ||
          crop.right != imageWidth || crop.bottom != imageHeight)
      {
        error = "Input AImage dimensions/crop do not match the configured video frame";
        return CMediaCodecVulkanProcessor::ProcessResult::Failed;
      }

      AHardwareBuffer* inputBuffer = nullptr;
      if (AImage_getHardwareBuffer(input, &inputBuffer) != AMEDIA_OK || !inputBuffer)
      {
        error = "AImage_getHardwareBuffer failed";
        return CMediaCodecVulkanProcessor::ProcessResult::Failed;
      }
      auto found = std::find_if(inputCache.begin(), inputCache.end(),
                                [inputBuffer](const auto& entry) { return entry.buffer == inputBuffer; });
      if (found == inputCache.end())
      {
        ++inputCacheMisses;
        VkAndroidHardwareBufferPropertiesANDROID inputProperties{};
        VkAndroidHardwareBufferFormatPropertiesANDROID inputFormat{};
        if (!QueryAhb(inputBuffer, inputProperties, inputFormat, error))
          return CMediaCodecVulkanProcessor::ProcessResult::Failed;
        const bool isNv12 = inputFormat.format == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        const bool isP010 =
            inputFormat.format == VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16;
        const bool isP016 = inputFormat.format == VK_FORMAT_G16_B16R16_2PLANE_420_UNORM;
        if ((!isNv12 && !isP010 && !isP016) ||
            (inputFormat.formatFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) == 0)
        {
          error = "Input AImage is not a sampled two-plane 4:2:0 (8-bit or 10-bit) AHardwareBuffer";
          return CMediaCodecVulkanProcessor::ProcessResult::Failed;
        }
        InputCacheEntry entry{};
        AHardwareBuffer_acquire(inputBuffer);
        entry.buffer = inputBuffer;
        if (!ImportImage(inputBuffer, inputProperties, inputFormat, VK_IMAGE_USAGE_SAMPLED_BIT,
                         entry.imported.image, entry.imported.memory, error))
        {
          DestroyInput(entry);
          return CMediaCodecVulkanProcessor::ProcessResult::Failed;
        }
        VkImageViewCreateInfo viewInfo{};
        viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        viewInfo.image = entry.imported.image;
        viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
        viewInfo.format = isNv12 ? VK_FORMAT_R8_UNORM
                                 : (isP010 ? VK_FORMAT_R10X6_UNORM_PACK16 : VK_FORMAT_R16_UNORM);
        viewInfo.subresourceRange = {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 1, 0, 1};
        bool viewsOk = vkCreateImageView(device, &viewInfo, nullptr, &entry.yView) == VK_SUCCESS;
        if (!viewsOk && isP010)
        {
          viewInfo.format = VK_FORMAT_R16_UNORM;
          viewsOk = CheckVk(vkCreateImageView(device, &viewInfo, nullptr, &entry.yView),
                            "vkCreateImageView(Y16)", error);
        }
        else if (!viewsOk)
        {
          error = "vkCreateImageView(Y) failed";
        }
        if (viewsOk)
        {
          viewInfo.format = isNv12 ? VK_FORMAT_R8G8_UNORM
                                   : (isP010 ? VK_FORMAT_R10X6G10X6_UNORM_2PACK16
                                             : VK_FORMAT_R16G16_UNORM);
          viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_PLANE_1_BIT;
          viewsOk = vkCreateImageView(device, &viewInfo, nullptr, &entry.uvView) == VK_SUCCESS;
          if (!viewsOk && isP010)
          {
            viewInfo.format = VK_FORMAT_R16G16_UNORM;
            viewsOk = CheckVk(vkCreateImageView(device, &viewInfo, nullptr, &entry.uvView),
                              "vkCreateImageView(UV16)", error);
          }
          else if (!viewsOk)
          {
            error = "vkCreateImageView(UV) failed";
          }
        }
        if (!viewsOk)
        {
          DestroyInput(entry);
          return CMediaCodecVulkanProcessor::ProcessResult::Failed;
        }
        // Under kInFlight=2 async submission, the other frame slot may still be
        // sampling an entry in inputCache; drain it before evicting the oldest entry.
        if (inputCache.size() == 16)
        {
          if (frames[frameCursor ^ 1u].inFlight &&
              !DrainSlot(frames[frameCursor ^ 1u], std::chrono::seconds(1)))
          {
            DestroyInput(entry);
            poisoned = true;
            error = "Previous in-flight Vulkan frame exceeded the fence deadline during cache eviction";
            return CMediaCodecVulkanProcessor::ProcessResult::Failed;
          }
          const VkImageView evictedY = inputCache.front().yView;
          const VkImageView evictedUv = inputCache.front().uvView;
          for (auto& fs : frames)
          {
            if (fs.lastY == evictedY)
              fs.lastY = VK_NULL_HANDLE;
            if (fs.lastUv == evictedUv)
              fs.lastUv = VK_NULL_HANDLE;
          }
          DestroyInput(inputCache.front());
          inputCache.erase(inputCache.begin());
        }
        inputCache.push_back(entry);
        found = std::prev(inputCache.end());
      }
      else
        ++inputCacheHits;
      inputAhbImage = found->imported.image;
      yView = found->yView;
      uvView = found->uvView;
    }
    bool ok = true;

    const bool collectTiming = timingFrame++ >= 120;
    if (collectTiming && importWallNs.size() < 2048)
      importWallNs.push_back(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now() - importStart).count()));

    VkDescriptorImageInfo imageInfos[5]{};
    imageInfos[0] = {sampler, runThin ? thinY.view : (runDeband ? debandY.view : yView),
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    imageInfos[1] = {sampler, runDeband ? debandUV.view : uvView,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    imageInfos[2] = {VK_NULL_HANDLE, (runHigh || runLiveSr) ? highUpscaled.view : output.view,
                     VK_IMAGE_LAYOUT_GENERAL};
    imageInfos[3] = {VK_NULL_HANDLE, output.extraViews[0], VK_IMAGE_LAYOUT_GENERAL};
    imageInfos[4] = {VK_NULL_HANDLE, output.extraViews[1], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo debandInfos[4]{};
    debandInfos[0] = {sampler, runHigh ? thinY.view : yView,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    debandInfos[1] = {VK_NULL_HANDLE, debandY.view, VK_IMAGE_LAYOUT_GENERAL};
    debandInfos[2] = {sampler, uvView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    debandInfos[3] = {VK_NULL_HANDLE, debandUV.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo cnnFusedInfos[2] = {
        {sampler, yView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, thinY.view, VK_IMAGE_LAYOUT_GENERAL}};
    VkDescriptorImageInfo highDeringInfos[2]{};
    highDeringInfos[0] = {sampler, debandY.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    highDeringInfos[1] = {VK_NULL_HANDLE, highDeringY.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo thinInfos[2]{};
    thinInfos[0] = {sampler, runHigh ? highDeringY.view : debandY.view,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    thinInfos[1] = {VK_NULL_HANDLE, thinY.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo highUpRefInfos[2]{};
    highUpRefInfos[0] = {sampler, highUpscaled.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    highUpRefInfos[1] = {VK_NULL_HANDLE, output.view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo highUpRefPass0Out = {VK_NULL_HANDLE, highUpscaled2.view,
                                               VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo highUpRefPass1In = {sampler, highUpscaled2.view,
                                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo liveSrInfos[3] = {
        {sampler, debandY.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler, highUpscaled.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {VK_NULL_HANDLE, output.view, VK_IMAGE_LAYOUT_GENERAL}};
    VkDescriptorImageInfo classifyInfos[2] = {
        {sampler, yView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
        {sampler, uvView, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    VkDescriptorBufferInfo classifyBufInfo{slot.classifyBuf, 0, 64};
    VkWriteDescriptorSet writes[48]{};
    uint32_t writeCount = 0;
    auto addWrite = [&](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                        const VkDescriptorImageInfo* info) {
      writes[writeCount].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[writeCount].dstSet = set;
      writes[writeCount].dstBinding = binding;
      writes[writeCount].descriptorCount = 1;
      writes[writeCount].descriptorType = type;
      writes[writeCount].pImageInfo = info;
      ++writeCount;
    };

    VkCommandBuffer commandBuffer = slot.cmd;
    VkFence fence = slot.fence;
    VkQueryPool timingQuery = slot.query;
    VkDescriptorSet descriptorSet = slot.descriptorSet;
    VkDescriptorSet debandYSet = slot.debandYSet;
    VkDescriptorSet debandUVSet = slot.debandUVSet;
    VkDescriptorSet thinYSet = slot.thinYSet;
    VkDescriptorSet highDeringYSet = slot.highDeringYSet;
    VkDescriptorSet highUpRefSet = slot.highUpRefSet;
    VkDescriptorSet highUpRefPass0Set = slot.highUpRefPass0Set;
    VkDescriptorSet highUpRefPass1Set = slot.highUpRefPass1Set;
    VkDescriptorSet cnnSet = slot.cnnSet;
    VkDescriptorSet liveSrSet = slot.liveSrSet;
    VkDescriptorSet classifySet = slot.classifySet;

    const bool modeChanged = !slot.staticWritten || (runDeband != slot.lastRunDeband) ||
                             (runHigh != slot.lastRunHigh) || (runLive != slot.lastRunLive) ||
                             (runLiveSr != slot.lastRunLiveSr);
    const bool extraModeChanged = !slot.staticWritten || (runExtraHigh2Pass != slot.lastRunExtraHigh);
    const bool yChanged = !slot.staticWritten || modeChanged || (yView != slot.lastY);
    const bool uvChanged = !slot.staticWritten || modeChanged || (uvView != slot.lastUv);
    const bool outChanged =
        !slot.staticWritten || modeChanged || extraModeChanged || (output.view != slot.lastOut);

    if (!slot.staticWritten)
    {
      if (useDeband)
      {
        addWrite(descriptorSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imageInfos[0]);
        addWrite(descriptorSet, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imageInfos[1]);
        addWrite(debandYSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &debandInfos[1]);
        addWrite(debandUVSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &debandInfos[3]);
      }
      if (useThinEdges)
        addWrite(thinYSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &thinInfos[1]);
    }
    if (runHigh && !slot.highWritten)
    {
      addWrite(highDeringYSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &highDeringInfos[0]);
      addWrite(highDeringYSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &highDeringInfos[1]);
      addWrite(highUpRefSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &highUpRefInfos[0]);
      addWrite(cnnSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &cnnFusedInfos[1]);
      slot.highWritten = true;
    }
    if (runExtraHigh2Pass && !slot.extraHighWritten)
    {
      addWrite(highUpRefPass0Set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &highUpRefInfos[0]);
      addWrite(highUpRefPass0Set, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &highUpRefPass0Out);
      addWrite(highUpRefPass1Set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &highUpRefPass1In);
      addWrite(highUpRefPass1Set, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &highUpRefInfos[0]);
      slot.extraHighWritten = true;
    }
    if (runLiveSr && !slot.liveSrWritten)
    {
      addWrite(liveSrSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &liveSrInfos[0]);
      addWrite(liveSrSet, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &liveSrInfos[1]);
      slot.liveSrWritten = true;
    }
    if (runAutoClassify && classifyReady)
    {
      if (!slot.classifyWritten)
      {
        writes[writeCount].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[writeCount].dstSet = classifySet;
        writes[writeCount].dstBinding = 2;
        writes[writeCount].descriptorCount = 1;
        writes[writeCount].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[writeCount].pBufferInfo = &classifyBufInfo;
        ++writeCount;
        slot.classifyWritten = true;
      }
      addWrite(classifySet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &classifyInfos[0]);
      addWrite(classifySet, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &classifyInfos[1]);
    }

    if (runDeband)
    {
      if (modeChanged)
      {
        addWrite(descriptorSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imageInfos[0]);
        addWrite(descriptorSet, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imageInfos[1]);
      }
      if (runHigh)
      {
        if (yChanged)
          addWrite(cnnSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cnnFusedInfos[0]);
        if (modeChanged)
        {
          addWrite(debandYSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &debandInfos[0]);
          addWrite(thinYSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &thinInfos[0]);
          addWrite(descriptorSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imageInfos[2]);
        }
        if (outChanged)
        {
          if (runExtraHigh2Pass)
            addWrite(highUpRefPass1Set, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &highUpRefInfos[1]);
          else
            addWrite(highUpRefSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &highUpRefInfos[1]);
        }
      }
      else
      {
        if (yChanged)
          addWrite(debandYSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &debandInfos[0]);
        if (runThin && modeChanged)
          addWrite(thinYSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &thinInfos[0]);
        if (runLiveSr && modeChanged)
          addWrite(descriptorSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imageInfos[2]);
        if (outChanged)
        {
          if (runLiveSr)
            addWrite(liveSrSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &liveSrInfos[2]);
          else
            addWrite(descriptorSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imageInfos[2]);
        }
      }
      if (uvChanged)
        addWrite(debandUVSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &debandInfos[2]);
    }
    else
    {
      if (yChanged)
        addWrite(descriptorSet, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imageInfos[0]);
      if (uvChanged)
        addWrite(descriptorSet, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &imageInfos[1]);
      if (outChanged)
      {
        const uint32_t outCount = useYuv420 ? 5u : 3u;
        for (uint32_t i = 2; i < outCount; ++i)
          addWrite(descriptorSet, i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &imageInfos[i]);
      }
    }

    if (writeCount > 0)
      vkUpdateDescriptorSets(device, writeCount, writes, 0, nullptr);
    slot.staticWritten = true;
    slot.lastRunDeband = runDeband;
    slot.lastRunNative = runNative;
    slot.lastOsdVisible = latestOsdVisible;
    slot.lastRunHigh = runHigh;
    slot.lastRunExtraHigh = runExtraHigh2Pass;
    slot.lastRunLive = runLive;
    slot.lastRunLiveSr = runLiveSr;
    slot.lastY = yView;
    slot.lastUv = uvView;
    slot.lastOut = output.view;

    ok = CheckVk(vkResetFences(device, 1, &fence), "vkResetFences", error) &&
         CheckVk(vkResetCommandBuffer(commandBuffer, 0), "vkResetCommandBuffer", error);
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (ok)
      ok = CheckVk(vkBeginCommandBuffer(commandBuffer, &beginInfo), "vkBeginCommandBuffer", error);
    if (ok)
    {
      if (timingQuery != VK_NULL_HANDLE)
      {
        vkCmdResetQueryPool(commandBuffer, timingQuery, 0, 2);
        vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, timingQuery, 0);
      }
      if (swInput)
      {
        VkImageMemoryBarrier prep[2]{};
        for (uint32_t i = 0; i < 2; ++i)
        {
          prep[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          prep[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          prep[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          prep[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          prep[i].srcAccessMask = 0;
          prep[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
          prep[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
          prep[i].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        }
        prep[0].image = slot.swY.image;
        prep[1].image = slot.swUV.image;
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, prep);

        const uint32_t bpp = swInput->is10Bit ? 2u : 1u;
        const VkDeviceSize yBytes = static_cast<VkDeviceSize>(width) * height * bpp;
        VkBufferImageCopy yCopy{};
        yCopy.bufferOffset = 0;
        yCopy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        yCopy.imageExtent = {width, height, 1};
        vkCmdCopyBufferToImage(commandBuffer, slot.swStagingBuf, slot.swY.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &yCopy);

        VkBufferImageCopy uvCopy{};
        uvCopy.bufferOffset = yBytes;
        uvCopy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        uvCopy.imageExtent = {width / 2, swInput->is422 ? height : (height / 2), 1};
        vkCmdCopyBufferToImage(commandBuffer, slot.swStagingBuf, slot.swUV.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &uvCopy);

        VkImageMemoryBarrier swReady[2]{};
        for (uint32_t i = 0; i < 2; ++i)
        {
          swReady[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          swReady[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          swReady[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          swReady[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          swReady[i].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
          swReady[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          swReady[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
          swReady[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        swReady[0].image = slot.swY.image;
        swReady[1].image = slot.swUV.image;
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                             swReady);
      }
      VkImageMemoryBarrier barriers[4]{};
      uint32_t barrierCount = 0;
      if (!swInput)
      {
        barriers[barrierCount].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        barriers[barrierCount].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barriers[barrierCount].srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        barriers[barrierCount].dstQueueFamilyIndex = queueFamily;
        barriers[barrierCount].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        barriers[barrierCount].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        barriers[barrierCount].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barriers[barrierCount].image = inputAhbImage;
        ++barrierCount;
      }
      barriers[barrierCount].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
      barriers[barrierCount].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      barriers[barrierCount].srcQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
      barriers[barrierCount].dstQueueFamilyIndex = queueFamily;
      barriers[barrierCount].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
      barriers[barrierCount].oldLayout =
          output.initialized ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
      barriers[barrierCount].newLayout = VK_IMAGE_LAYOUT_GENERAL;
      barriers[barrierCount].image = output.image;
      ++barrierCount;
      if (runDeband)
      {
        for (uint32_t i = 0; i < 2; ++i)
        {
          auto& b = barriers[barrierCount++];
          b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          b.srcAccessMask =
              prevInFlight ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : 0;
          b.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
          b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
          b.image = (i == 0) ? debandY.image : debandUV.image;
        }
      }
      vkCmdPipelineBarrier(
          commandBuffer,
          prevInFlight ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, barrierCount, barriers);
      if (runAutoClassify && classifyReady)
      {
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, classifyPipeline);
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                classifyPipelineLayout, 0, 1, &classifySet, 0, nullptr);
        ThinPushConstants clPc{static_cast<int32_t>(width), static_cast<int32_t>(height), 0.0f,
                               0.0f};
        vkCmdPushConstants(commandBuffer, classifyPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(ThinPushConstants), &clPc);
        vkCmdDispatch(commandBuffer, 1, 1, 1);
        slot.classifyDispatched = true;
      }
      if (runDeband)
      {
        if (runHigh)
        {
          // Single-pass FUSED 3-layer distilled 1->4->4->1 CNN Deblock (32x32 -> 26x26): yView -> thinY
          auto barrierOne = [&](VkImage img, VkImageLayout oldL, VkImageLayout newL,
                                VkAccessFlags srcA, VkAccessFlags dstA) {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.srcAccessMask = srcA;
            b.dstAccessMask = dstA;
            b.oldLayout = oldL;
            b.newLayout = newL;
            b.image = img;
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &b);
          };
          ThinPushConstants cpc{static_cast<int32_t>(width), static_cast<int32_t>(height), 1.0f,
                                0.0f};
          barrierOne(thinY.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     prevInFlight ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT) : 0,
                     VK_ACCESS_SHADER_WRITE_BIT);
          vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                            (runExtraHigh && cnnPipelines[1] != VK_NULL_HANDLE) ? cnnPipelines[1]
                                                                                 : cnnPipelines[0]);
          vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, thinPipelineLayout,
                                  0, 1, &cnnSet, 0, nullptr);
          vkCmdPushConstants(commandBuffer, thinPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(ThinPushConstants), &cpc);
          vkCmdDispatch(commandBuffer, (width + 25) / 26, (height + 25) / 26, 1);

          // Transition thinY -> SHADER_READ_ONLY so DebandY reads deblocked Y
          barrierOne(thinY.image, VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_ACCESS_SHADER_READ_BIT);
        }
        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                          usePackedDebandFormats ? debandYPipeline : debandPipeline);
        const uint32_t frameIdx = debandFrameIndex++;
        DebandPushConstants dpc{};
        dpc.frameIndex = frameIdx;
        dpc.avgThr = runLive ? (255.0f / 1.2f) : (255.0f / 1.8f);
        dpc.maxThr = runLive ? (255.0f / 2.0f) : (255.0f / 3.5f);
        dpc.midThr = runLive ? (255.0f / 1.2f) : (255.0f / 1.8f);
        dpc.strength = 1.0f;

        dpc.width = static_cast<int32_t>(width);
        dpc.height = static_cast<int32_t>(height);
        dpc.maxRadius = 15;
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                debandPipelineLayout, 0, 1, &debandYSet, 0, nullptr);
        vkCmdPushConstants(commandBuffer, debandPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(DebandPushConstants), &dpc);
        const uint32_t debandYGroupsX =
            usePackedDebandFormats ? ((width + 1) / 2 + 15) / 16 : (width + 15) / 16;
        vkCmdDispatch(commandBuffer, debandYGroupsX, (height + 15) / 16, 1);

        if (usePackedDebandFormats)
          vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, debandUVPipeline);
        const uint32_t uvW = width / 2;
        const uint32_t uvH = height / 2;
        dpc.width = static_cast<int32_t>(uvW);
        dpc.height = static_cast<int32_t>(uvH);
        dpc.maxRadius = 8;
        if (runHigh)
          dpc.frameIndex |= 0x80000000u;
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                debandPipelineLayout, 0, 1, &debandUVSet, 0, nullptr);
        vkCmdPushConstants(commandBuffer, debandPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(DebandPushConstants), &dpc);
        vkCmdDispatch(commandBuffer, (uvW + 15) / 16, (uvH + 15) / 16, 1);

        VkImageMemoryBarrier debandBarriers[3]{};
        for (uint32_t i = 0; i < 2; ++i)
        {
          debandBarriers[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          debandBarriers[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          debandBarriers[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          debandBarriers[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          debandBarriers[i].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          debandBarriers[i].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          debandBarriers[i].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
          debandBarriers[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        debandBarriers[0].image = debandY.image;
        debandBarriers[1].image = debandUV.image;
        uint32_t debandBarrierCount = 2;
        if (runThin || runLiveSr)
        {
          debandBarriers[2].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          debandBarriers[2].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          debandBarriers[2].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          debandBarriers[2].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          debandBarriers[2].srcAccessMask = 0;
          debandBarriers[2].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          debandBarriers[2].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
          debandBarriers[2].newLayout = VK_IMAGE_LAYOUT_GENERAL;
          debandBarriers[2].image = runLiveSr ? highUpscaled.image : thinY.image;
          debandBarrierCount = 3;
        }
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                             debandBarrierCount, debandBarriers);

        if (runThin)
        {
          if (runHigh)
          {
            // Transition highDeringY -> GENERAL, run 5x5 Halo Dering, transition -> SHADER_READ_ONLY
            VkImageMemoryBarrier deringInit{};
            deringInit.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            deringInit.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            deringInit.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            deringInit.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            deringInit.srcAccessMask = 0;
            deringInit.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            deringInit.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            deringInit.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            deringInit.image = highDeringY.image;
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &deringInit);

            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, highDeringPipeline);
            ThinPushConstants drpc{static_cast<int32_t>(width), static_cast<int32_t>(height), 1.0f,
                                   0.0f};
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    thinPipelineLayout, 0, 1, &highDeringYSet, 0, nullptr);
            vkCmdPushConstants(commandBuffer, thinPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(ThinPushConstants), &drpc);
            vkCmdDispatch(commandBuffer, (width + 25) / 26, (height + 9) / 10, 1);

            VkImageMemoryBarrier deringRead{};
            deringRead.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            deringRead.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            deringRead.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            deringRead.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            deringRead.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            deringRead.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            deringRead.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            deringRead.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            deringRead.image = highDeringY.image;
            vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                                 &deringRead);

            // Run High Enhance (8x8 Deblock + Adaptive+AB + aWarpSharp Thin) -> thinY
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, highEnhancePipeline);
            ThinPushConstants epc{static_cast<int32_t>(width), static_cast<int32_t>(height), 0.50f,
                                  0.50f};
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    thinPipelineLayout, 0, 1, &thinYSet, 0, nullptr);
            vkCmdPushConstants(commandBuffer, thinPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(ThinPushConstants), &epc);
            vkCmdDispatch(commandBuffer, (width + 29) / 30, (height + 13) / 14, 1);
          }
          else
          {
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, thinPipeline);
            ThinPushConstants tpc{};
            tpc.width = static_cast<int32_t>(width);
            tpc.height = static_cast<int32_t>(height);
            tpc.strength = 0.18f;
            tpc.edgeLimit = 0.35f;
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    thinPipelineLayout, 0, 1, &thinYSet, 0, nullptr);
            vkCmdPushConstants(commandBuffer, thinPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                               sizeof(ThinPushConstants), &tpc);
            vkCmdDispatch(commandBuffer, (width + 29) / 30, (height + 13) / 14, 1);
          }

          VkImageMemoryBarrier thinBarriers[2]{};
          thinBarriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          thinBarriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          thinBarriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          thinBarriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          thinBarriers[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          thinBarriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          thinBarriers[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
          thinBarriers[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          thinBarriers[0].image = thinY.image;
          uint32_t thinBarrierCount = 1;
          if (runHigh)
          {
            thinBarriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            thinBarriers[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            thinBarriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            thinBarriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            thinBarriers[1].srcAccessMask = 0;
            thinBarriers[1].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            thinBarriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            thinBarriers[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            thinBarriers[1].image = highUpscaled.image;
            thinBarrierCount = 2;
          }
          vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr,
                               thinBarrierCount, thinBarriers);
        }
      }
      vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                        runNative ? nativePipeline : pipeline);
      vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipelineLayout, 0, 1,
                              &descriptorSet, 0, nullptr);
      if (usePushConstants)
      {
        PushConstants pc{};
        pc.srcW = static_cast<int32_t>(width);
        pc.srcH = static_cast<int32_t>(height);
        pc.uvW = static_cast<int32_t>(width / 2);
        pc.uvH = static_cast<int32_t>((swInput && swInput->is422) ? height : (height / 2));
        pc.dstW = static_cast<int32_t>(output.contentSize.width);
        pc.dstH = static_cast<int32_t>(output.contentSize.height);
        pc.yOffset = currentColors.fullRange ? 0.0f : (16.0f / 255.0f);
        pc.yScale = currentColors.fullRange ? 1.0f : (255.0f / 219.0f);
        pc.uvScale = currentColors.fullRange ? 1.0f : (255.0f / 224.0f);
        pc.rV = currentColors.bt2020 ? 1.4746f : (currentColors.bt601 ? 1.402f : 1.5748f);
        pc.gU = currentColors.bt2020 ? -0.164553f : (currentColors.bt601 ? -0.344136f : -0.187324f);
        pc.gV = currentColors.bt2020 ? -0.571353f : (currentColors.bt601 ? -0.714136f : -0.468124f);
        pc.bU = currentColors.bt2020 ? 1.8814f : (currentColors.bt601 ? 1.772f : 1.8556f);
        if (runNative)
          pc.ditherScale = 1.0f / 1023.0f;
        else if (use4kClean)
        {
          pc.arStrength = currentColors.isHdr ? 0.45f : 0.55f;
          pc.sharpStrength = currentColors.isHdr ? 0.35f : 0.45f;
          pc.ditherScale = 1.0f / 1023.0f;
        }
        else
        {
          pc.arStrength = runBypass ? 0.0f : arStrength;
          pc.sharpStrength =
              (runBypass || runHigh || runLiveSr) ? 0.0f : (runLive ? 0.14f : sharpStrength);
          pc.ditherScale = ditherScale;
        }
        vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(PushConstants), &pc);
      }
      if (runNative)
        vkCmdDispatch(commandBuffer, (width + 15) / 16, (height + 15) / 16, 1);
      else if (use4kClean)
        vkCmdDispatch(commandBuffer, (outputWidth + 27) / 28, (outputHeight + 11) / 12, 1);
      else if (useFusedJinc && scaleFactor == 3)
        vkCmdDispatch(commandBuffer, (outputWidth + 23) / 24, (outputHeight + 23) / 24, 1);
      else if (useFusedJinc || useYuv420)
        vkCmdDispatch(commandBuffer, (outputWidth + 31) / 32, (outputHeight + 31) / 32, 1);
      else
        vkCmdDispatch(commandBuffer, (outputWidth + 15) / 16, (outputHeight + 15) / 16, 1);
      if (runLiveSr)
      {
        VkImageMemoryBarrier srBarrier{};
        srBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        srBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        srBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        srBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        srBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        srBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        srBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        srBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        srBarrier.image = highUpscaled.image;
        vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &srBarrier);

        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                          runLiveExtra ? liveSrPipeline : liveSrFastPipeline);
        ThinPushConstants lpc{static_cast<int32_t>(width), static_cast<int32_t>(height), 1.0f,
                              0.0f};
        vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, liveSrPipelineLayout,
                                0, 1, &liveSrSet, 0, nullptr);
        vkCmdPushConstants(commandBuffer, liveSrPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                           sizeof(ThinPushConstants), &lpc);
        const uint32_t tileStep = runLiveExtra ? 18u : 26u;
        vkCmdDispatch(commandBuffer, (width + tileStep - 1u) / tileStep,
                      (height + tileStep - 1u) / tileStep, 1);
      }
      else if (runHigh)
      {
        if (runExtraHigh2Pass)
        {
          VkImageMemoryBarrier upRefBarriers[2]{};
          upRefBarriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          upRefBarriers[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          upRefBarriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          upRefBarriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          upRefBarriers[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          upRefBarriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          upRefBarriers[0].oldLayout = VK_IMAGE_LAYOUT_GENERAL;
          upRefBarriers[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          upRefBarriers[0].image = highUpscaled.image;
          upRefBarriers[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          upRefBarriers[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          upRefBarriers[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          upRefBarriers[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          upRefBarriers[1].srcAccessMask = 0;
          upRefBarriers[1].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          upRefBarriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
          upRefBarriers[1].newLayout = VK_IMAGE_LAYOUT_GENERAL;
          upRefBarriers[1].image = highUpscaled2.image;
          vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                               upRefBarriers);

          vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, highUpRefPass0Pipeline);
          // Pass 0: Y-only R8_UNORM coarse-to-fine ±2.95px tangent AA + ramp shaping
          ThinPushConstants upc0{static_cast<int32_t>(outputWidth),
                                 static_cast<int32_t>(outputHeight), 1.5f, 0.0f};
          vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, thinPipelineLayout,
                                  0, 1, &highUpRefPass0Set, 0, nullptr);
          vkCmdPushConstants(commandBuffer, thinPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(ThinPushConstants), &upc0);
          vkCmdDispatch(commandBuffer, (outputWidth + 27) / 28, (outputHeight + 11) / 12, 1);

          VkImageMemoryBarrier pass1Barrier{};
          pass1Barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          pass1Barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          pass1Barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          pass1Barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          pass1Barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          pass1Barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          pass1Barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
          pass1Barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          pass1Barrier.image = highUpscaled2.image;
          vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                               &pass1Barrier);

          // Pass 1: R8_UNORM Y + original RGBA8 chroma, pure-SMEM ±1.95px AA + steepen + SCR + Detail
          vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, highUpRefPass1Pipeline);
          ThinPushConstants upc1{static_cast<int32_t>(outputWidth),
                                 static_cast<int32_t>(outputHeight), 1.5f, 1.0f};
          vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE,
                                  highUpRefPass1Layout, 0, 1, &highUpRefPass1Set, 0, nullptr);
          vkCmdPushConstants(commandBuffer, highUpRefPass1Layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(ThinPushConstants), &upc1);
          vkCmdDispatch(commandBuffer, (outputWidth + 27) / 28, (outputHeight + 11) / 12, 1);
        }
        else
        {
          VkImageMemoryBarrier upRefBarrier{};
          upRefBarrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
          upRefBarrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
          upRefBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          upRefBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
          upRefBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
          upRefBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
          upRefBarrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
          upRefBarrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
          upRefBarrier.image = highUpscaled.image;
          vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                               &upRefBarrier);

          vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, highUpRefPipeline);
          ThinPushConstants upc{static_cast<int32_t>(outputWidth),
                                static_cast<int32_t>(outputHeight), 1.5f, 1.0f};
          vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, thinPipelineLayout,
                                  0, 1, &highUpRefSet, 0, nullptr);
          vkCmdPushConstants(commandBuffer, thinPipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                             sizeof(ThinPushConstants), &upc);
          vkCmdDispatch(commandBuffer, (outputWidth + 27) / 28, (outputHeight + 11) / 12, 1);
        }
      }
      VkImageMemoryBarrier release[2]{};
      uint32_t releaseCount = 0;
      if (!swInput)
      {
        auto& b = release[releaseCount++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcQueueFamilyIndex = queueFamily;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        b.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.image = inputAhbImage;
      }
      {
        auto& b = release[releaseCount++];
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcQueueFamilyIndex = queueFamily;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
        b.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.image = output.image;
      }
      vkCmdPipelineBarrier(commandBuffer, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                           VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr,
                           releaseCount, release);
      if (timingQuery != VK_NULL_HANDLE)
        vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, timingQuery, 1);
      ok = CheckVk(vkEndCommandBuffer(commandBuffer), "vkEndCommandBuffer", error);
    }
    if (ok)
    {
      VkSubmitInfo submit{};
      submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
      submit.commandBufferCount = 1;
      submit.pCommandBuffers = &commandBuffer;
      if (doAsync)
      {
        submit.signalSemaphoreCount = 1;
        submit.pSignalSemaphores = &slot.exportSem;
      }
      ok = CheckVk(vkQueueSubmit(queue, 1, &submit, fence), "vkQueueSubmit", error);
    }
    slot.traceFrameId = ok ? traceFrameId : 0;
    slot.traceFallback = static_cast<int>(frameFallback);
    slot.configEpoch = configEpoch;
    if (slot.traceFrameId)
      KODI::VIDEO::VULKAN_TRACE::Counter("Kodi Vulkan submitted frame", slot.traceFrameId);
    auto recordSubmitOverhead = [&]() {
      const float totalCpuMs =
          std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - frameCpuStart)
              .count();
      const float cpuSubmitMs = std::max(0.0f, totalCpuMs - frameDrainWaitMs);
      if (cpuSubmitMs > 0.0f && cpuSubmitMs < 15.0f)
        emaOverheadMs = emaOverheadMs * 0.85f + (cpuSubmitMs + 0.8f) * 0.15f;
    };
    if (ok && doAsync)
    {
      VkSemaphoreGetFdInfoKHR fdInfo{};
      fdInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
      fdInfo.semaphore = slot.exportSem;
      fdInfo.handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
      int exportedFd = -1;
      if (getSemaphoreFdKHR(device, &fdInfo, &exportedFd) == VK_SUCCESS && exportedFd >= 0)
      {
        *outWriteFenceFd = exportedFd;
        slot.input = input;
        slot.outputSlot = &output;
        slot.collectTiming = collectTiming;
        slot.inFlight = true;
        frameCursor ^= 1u;
        output.initialized = true;
        recordSubmitOverhead();
        return CMediaCodecVulkanProcessor::ProcessResult::CompleteAsync;
      }
      // Disable further async export: slot.exportSem was already signaled by vkQueueSubmit
      // and must not be signaled again without being consumed.
      hasExternalSemaphoreFd = false;
    }
    if (ok)
    {
      recordSubmitOverhead();
      const VkResult waitResult = vkWaitForFences(device, 1, &fence, VK_TRUE, 1'000'000'000ull);
      if (waitResult == VK_TIMEOUT)
      {
        poisoned = true;
        slot.input = input;
        slot.inFlight = true;
        error = "Vulkan processing exceeded the fence deadline; input retained for drain";
        return CMediaCodecVulkanProcessor::ProcessResult::InputRetained;
      }
      if (waitResult != VK_SUCCESS)
      {
        error = "vkWaitForFences failed: " + std::to_string(waitResult);
        poisoned = true;
        slot.input = input;
        slot.inFlight = true;
        return CMediaCodecVulkanProcessor::ProcessResult::InputRetained;
      }
      slot.collectTiming = collectTiming;
      CollectSlotTiming(slot);
    }

    if (ok)
      output.initialized = true;
    return ok ? CMediaCodecVulkanProcessor::ProcessResult::Complete
              : CMediaCodecVulkanProcessor::ProcessResult::Failed;
  }
};

struct CMediaCodecVulkanProcessor::SessionRegistry
{
  std::mutex mutex;
  std::unique_ptr<Impl> retired;
  bool active{false};
};

CMediaCodecVulkanProcessor::SessionRegistry& CMediaCodecVulkanProcessor::GetSessionRegistry()
{
  // Process-lifetime owner: a faulted Vulkan submission can retain an AImage,
  // its ImageReader, and imported Vk resources. Do not run their destructors
  // during static teardown while the device may still be using them.
  static auto* registry = new SessionRegistry();
  return *registry;
}

bool CMediaCodecVulkanProcessor::HasActiveSession()
{
  auto& registry = GetSessionRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  return registry.active;
}

CMediaCodecVulkanProcessor::CMediaCodecVulkanProcessor() : m_impl(std::make_unique<Impl>())
{
}

CMediaCodecVulkanProcessor::~CMediaCodecVulkanProcessor()
{
  if (!Reset(std::chrono::milliseconds(500)))
  {
    auto& registry = GetSessionRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    // Initialize serializes this experiment to one active/retired session, so
    // this bounded quarantine has capacity for exactly one faulted session.
    if (m_impl && m_sessionClaimed && !registry.retired)
    {
      registry.retired = std::move(m_impl);
      registry.active = false;
      m_sessionClaimed = false;
      __android_log_print(ANDROID_LOG_ERROR, "KodiVulkanVideo",
                          "Quarantined one faulted Vulkan session; new sessions blocked until drain");
    }
    else
    {
      // This is an invariant violation; freeing the pending resources is unsafe.
      __android_log_print(ANDROID_LOG_FATAL, "KodiVulkanVideo",
                          "Vulkan quarantine capacity invariant violated");
      std::terminate();
    }
  }
}

bool CMediaCodecVulkanProcessor::Initialize(uint32_t width,
                                           uint32_t height,
                                           size_t outputSlotCount,
                                           std::string& error,
                                           bool nativePassthrough,
                                           bool switchableNative)
{
  if (!Reset())
  {
    error = "Previous Vulkan session still has a pending input frame";
    return false;
  }

  auto& registry = GetSessionRegistry();
  {
    std::lock_guard<std::mutex> lock(registry.mutex);
    if (registry.retired && registry.retired->DrainPending(std::chrono::milliseconds::zero()) &&
        registry.retired->Reset(std::chrono::milliseconds::zero()))
      registry.retired.reset();
    if (registry.active || registry.retired)
    {
      error = "A Vulkan video session is active or quarantined; refusing another session";
      return false;
    }
    registry.active = true;
    m_sessionClaimed = true;
  }

  if (width == 0 || height == 0 || (width & 1u) != 0 || (height & 1u) != 0 || outputSlotCount < 4 ||
      outputSlotCount > std::numeric_limits<uint32_t>::max())
  {
    error = "Vulkan processor requires valid dimensions and a 4-or-more-slot output pool";
    Reset();
    return false;
  }
  m_impl->width = width;
  m_impl->height = height;
  char probeMode[PROP_VALUE_MAX]{};
  __system_property_get("debug.koditegra.gpu_probe", probeMode);
  char pinHigh[PROP_VALUE_MAX]{};
  __system_property_get("debug.koditegra.trace_pin_high", pinHigh);
  m_impl->tracePinHigh = std::strcmp(pinHigh, "1") == 0;
  bool isLegacyJincAr = false;
#if defined(KODITEGRA_JINC_AR_PROBE)
  if (std::strcmp(probeMode, "chroma") == 0 && (width != 1920 || height != 1080))
  {
    error = "Experimental chroma shader requires exactly 1920x1080 input";
    Reset();
    return false;
  }
  isLegacyJincAr =
      std::strcmp(probeMode, "jincar") == 0 || std::strcmp(probeMode, "jincarhalf") == 0;
  if (isLegacyJincAr && (width != 1920 || height != 1080))
  {
    error = "Experimental Jinc AR probe shader requires exactly 1920x1080 input";
    Reset();
    return false;
  }
#endif
  m_impl->useYuv420 = std::strcmp(probeMode, "yuv420") == 0;
  if (m_impl->useYuv420)
  {
#if !defined(KODITEGRA_YUV420_PROBE)
    error = "Experimental YUV420 output is only built for the standalone direct-layer probe";
    Reset();
    return false;
#else
    char directProbe[PROP_VALUE_MAX]{};
    __system_property_get("debug.koditegra.surface_probe", directProbe);
    if (std::strcmp(directProbe, "1") != 0)
    {
      error = "Experimental YUV420 output is restricted to the direct-layer probe";
      Reset();
      return false;
    }
    if (width != 1920 || height != 1080)
    {
      error = "Experimental YUV420 output requires exactly 1920x1080 input";
      Reset();
      return false;
    }
#endif
  }

  const bool is4kNative = (width > 1920 || height > 1080);
  m_impl->switchableNative = switchableNative && probeMode[0] == '\0';
  if (nativePassthrough && !m_impl->switchableNative)
  {
    if (width == 0 || height == 0 || width > 4096 || height > 2160 || (width & 1u) != 0 ||
        (height & 1u) != 0)
    {
      error = "Native Vulkan passthrough requires even non-zero dimensions up to 4096x2160";
      Reset();
      return false;
    }
    m_impl->useNativePassthrough = true;
    m_impl->use4kClean = false;
    m_impl->use10BitOutput = true;
    m_impl->useFusedJinc = false;
    m_impl->usePushConstants = true;
    m_impl->useDeband = false;
    m_impl->useThinEdges = false;
    m_impl->highProfileOverride = false;
    m_impl->useHighProfile = false;
    m_impl->useExtraHighProfile = false;
    m_impl->useLiveHighProfile = false;
    m_impl->useLiveExtraHighProfile = false;
    m_impl->ditherScale = 1.0f / 1023.0f;
    m_impl->scaleFactor = 1u;
    m_impl->outputWidth = width;
    m_impl->outputHeight = height;
  }
  else if (is4kNative)
  {
    if (width > 4096 || height > 2160 || (width & 1u) != 0 || (height & 1u) != 0)
    {
      error = "Native 4K Vulkan clean requires even dimensions up to 4096x2160";
      Reset();
      return false;
    }
    m_impl->use4kClean = true;
    m_impl->use10BitOutput = true;
    m_impl->useFusedJinc = false;
    m_impl->usePushConstants = true;
    m_impl->useDeband = false;
    m_impl->useThinEdges = false;
    m_impl->highProfileOverride = false;
    m_impl->useHighProfile = false;
    m_impl->useExtraHighProfile = false;
    m_impl->useLiveHighProfile = false;
    m_impl->useLiveExtraHighProfile = false;
    m_impl->scaleFactor = 1u;
    m_impl->outputWidth = width;
    m_impl->outputHeight = height;
  }
  else
  {
    const bool isNoDeband = std::strcmp(probeMode, "nodeband") == 0;
    const bool isNoThin = std::strcmp(probeMode, "nothin") == 0;
    const bool isLiveExtraHigh = std::strcmp(probeMode, "liveextrahigh") == 0;
    const bool isLiveHigh = std::strcmp(probeMode, "livehigh") == 0 || isLiveExtraHigh;
    const bool isExtraHigh = std::strcmp(probeMode, "extrahigh") == 0;
    const bool isHigh = std::strcmp(probeMode, "high") == 0 || isExtraHigh;
    const bool isDefaultOrSharp = probeMode[0] == '\0' ||
                                  std::strcmp(probeMode, "uvsepsharp") == 0 || isNoDeband ||
                                  isNoThin || isHigh || isLiveHigh;
    const bool isSoftAr = std::strcmp(probeMode, "uvsepsoftar") == 0;
    const bool isJincOnly = std::strcmp(probeMode, "jinc") == 0;
    const bool isFusedPush = isDefaultOrSharp || isSoftAr || isJincOnly;

    m_impl->useFusedJinc = isFusedPush || isLegacyJincAr;
    m_impl->usePushConstants = isFusedPush;
    m_impl->use10BitOutput = m_impl->useFusedJinc && m_impl->usePushConstants && !m_impl->useYuv420;
    m_impl->useDeband =
        m_impl->useFusedJinc && m_impl->usePushConstants && !isNoDeband && !isJincOnly;
    m_impl->useThinEdges = m_impl->useDeband && !isNoThin && !isLiveHigh;
    m_impl->highProfileOverride = probeMode[0] != '\0';
    m_impl->useHighProfile = m_impl->useThinEdges && isHigh;
    m_impl->useExtraHighProfile = m_impl->useThinEdges && isExtraHigh;
    m_impl->useLiveHighProfile = m_impl->useDeband && isLiveHigh;
    m_impl->useLiveExtraHighProfile = m_impl->useDeband && isLiveExtraHigh;
    const float defaultDither = m_impl->use10BitOutput ? (1.0f / 1023.0f) : (1.0f / 255.0f);
    if (isSoftAr || isHigh || isLiveHigh)
    {
      m_impl->arStrength = 0.85f;
      m_impl->sharpStrength = 0.0f;
      m_impl->ditherScale = defaultDither;
    }
    else if (isJincOnly)
    {
      m_impl->arStrength = 0.0f;
      m_impl->sharpStrength = 0.0f;
      m_impl->ditherScale = 0.0f;
    }
    else
    {
      m_impl->arStrength = 0.85f;
      m_impl->sharpStrength = 0.28f;
      m_impl->ditherScale = defaultDither;
    }

    const bool output4k =
        m_impl->useFusedJinc || m_impl->useYuv420 || std::strcmp(probeMode, "write4k") == 0;
    if (output4k && (width == 0 || height == 0 || width > 1920 || height > 1080 ||
                     (width & 1u) != 0 || (height & 1u) != 0))
    {
      error = "Upscaled Vulkan output requires even non-zero input dimensions up to 1920x1080";
      Reset();
      return false;
    }
    const bool use3x = m_impl->useFusedJinc && m_impl->usePushConstants && !m_impl->useYuv420 &&
                       width <= 1280 && height <= 720;
    m_impl->scaleFactor = use3x ? 3u : (output4k ? 2u : 1u);
    m_impl->outputWidth = width * m_impl->scaleFactor;
    m_impl->outputHeight = height * m_impl->scaleFactor;
  }
  if (m_impl->switchableNative)
    SetQualityTier(nativePassthrough ? -1 : 0);
  if (!m_impl->CreateDevice(error) || !m_impl->CreatePipeline(error))
  {
    Reset(std::chrono::seconds(1));
    return false;
  }
  if (m_impl->useDeband)
  {
    constexpr VkImageUsageFlags debandUsage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkFormat yFormat =
        m_impl->usePackedDebandFormats ? VK_FORMAT_R16_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkFormat uvFormat =
        m_impl->usePackedDebandFormats ? VK_FORMAT_R16G16_SFLOAT : VK_FORMAT_R16G16B16A16_SFLOAT;
    if (!m_impl->CreateInternalImage(width, height, yFormat, debandUsage, m_impl->debandY, error) ||
        !m_impl->CreateInternalImage(width / 2, height / 2, uvFormat, debandUsage, m_impl->debandUV,
                                     error) ||
        (m_impl->useThinEdges &&
         !m_impl->CreateInternalImage(width, height, VK_FORMAT_R16_SFLOAT, debandUsage,
                                      m_impl->thinY, error)) ||
        (m_impl->useHighProfile && !m_impl->EnsureHighProfileResources(error)))
    {
      Reset(std::chrono::seconds(1));
      return false;
    }
  }
  m_impl->outputs.resize(outputSlotCount);
  for (auto& output : m_impl->outputs)
  {
    if (!m_impl->CreateOutputSlot(output, error))
    {
      Reset();
      return false;
    }
  }
  if (m_impl->switchableNative && m_impl->useDeband)
  {
    // Prepare both content paths before the first frame can be queued.
    auto prepare = [&](auto ensure, bool& failed, const char* name) {
      std::string reason;
      failed = !(m_impl.get()->*ensure)(reason);
      if (failed)
        __android_log_print(ANDROID_LOG_WARN, "KodiVulkanVideo",
                            "Could not prepare %s for preset switching: %s", name, reason.c_str());
    };
    prepare(&Impl::EnsureClassifyResources, m_impl->classifyFailed, "classifier");
    if (m_impl->scaleFactor == 2)
      prepare(&Impl::EnsureLiveSrResources, m_impl->liveSrFailed, "Live SR");
    if (m_impl->useThinEdges)
    {
      prepare(&Impl::EnsureHighProfileResources, m_impl->highProfileFailed, "Anime High");
      if (m_impl->highProfileReady)
        prepare(&Impl::EnsureExtraHighUpRefResources, m_impl->extraHighUpRefFailed,
                "Anime Extra High");
    }
  }
  __android_log_print(
      ANDROID_LOG_INFO, "KodiVulkanVideo",
      "Vulkan output pool: input=%ux%u output=%ux%u slots=%zu mode=%s deband=%s deband_fmt=%s thin=%s",
      width, height, m_impl->outputWidth, m_impl->outputHeight, outputSlotCount,
      probeMode[0] ? probeMode : "uvsepsharp", m_impl->useDeband ? "on" : "off",
      m_impl->useDeband ? (m_impl->usePackedDebandFormats ? "r16f/rg16f" : "rgba16f") : "none",
      m_impl->useThinEdges ? "on" : "off");
  return true;
}

void CMediaCodecVulkanProcessor::SetColorParams(const ColorParams& params)
{
  std::lock_guard<std::mutex> lock(m_colorMutex);
  m_colorParams = params;
}

void CMediaCodecVulkanProcessor::SetHighProfile(bool enabled)
{
  SetQualityTier(enabled ? 1 : 0);
}

void CMediaCodecVulkanProcessor::SetQualityTier(int tier)
{
  m_requestedQualityTier.store(tier, std::memory_order_relaxed);
}

void CMediaCodecVulkanProcessor::SetAutoFallbackEnabled(bool enabled)
{
  m_autoFallbackEnabled.store(enabled, std::memory_order_relaxed);
}

void CMediaCodecVulkanProcessor::SetLookAheadBuffers(int buffers)
{
  m_lookAheadBuffers.store(std::clamp(buffers, 4, 15), std::memory_order_relaxed);
}

void CMediaCodecVulkanProcessor::SetFrameBudgetMs(float budgetMs)
{
  if (budgetMs > 1.0f)
    m_frameBudgetMs.store(budgetMs, std::memory_order_relaxed);
}

void CMediaCodecVulkanProcessor::SetMeasuredFrameBudgetMs(float budgetMs)
{
  m_measuredFrameBudgetMs.store(budgetMs > 1.0f ? budgetMs : 0.0f, std::memory_order_relaxed);
}

float CMediaCodecVulkanProcessor::GetFrameBudgetMs() const
{
  const float measured = m_measuredFrameBudgetMs.load(std::memory_order_relaxed);
  return measured > 1.0f ? measured : m_frameBudgetMs.load(std::memory_order_relaxed);
}

void CMediaCodecVulkanProcessor::SetHeadroomMs(float headroomMs, float displayLatencyMs)
{
  m_headroomMs.store(headroomMs, std::memory_order_relaxed);
  m_displayLatencyMs.store(displayLatencyMs, std::memory_order_relaxed);
}

float CMediaCodecVulkanProcessor::GetHeadroomMs() const
{
  return m_headroomMs.load(std::memory_order_relaxed);
}

void CMediaCodecVulkanProcessor::SetPresentOverheadMs(float overheadMs)
{
  m_presentOverheadMs.store(overheadMs, std::memory_order_relaxed);
}

void CMediaCodecVulkanProcessor::SetOsdVisible(bool visible)
{
  m_osdVisible.store(visible, std::memory_order_relaxed);
}

bool CMediaCodecVulkanProcessor::IsOsdVisible() const
{
  return m_osdVisible.load(std::memory_order_relaxed);
}

void CMediaCodecVulkanProcessor::SetContentMode(int mode)
{
  m_requestedContentMode.store(mode, std::memory_order_relaxed);
}

int CMediaCodecVulkanProcessor::GetEffectiveContentMode() const
{
  return m_effectiveContentMode.load(std::memory_order_relaxed);
}

float CMediaCodecVulkanProcessor::GetLastGpuTimeMs() const
{
  return m_emaGpuMs.load(std::memory_order_relaxed);
}

float CMediaCodecVulkanProcessor::GetLastRawGpuTimeMs() const
{
  return m_lastRawGpuMs.load(std::memory_order_relaxed);
}

CMediaCodecVulkanProcessor::AdaptiveFallback CMediaCodecVulkanProcessor::GetLastTimingStage() const
{
  return static_cast<AdaptiveFallback>(m_lastTimingStage.load(std::memory_order_relaxed));
}

float CMediaCodecVulkanProcessor::GetDebtMs() const
{
  return m_debtMs.load(std::memory_order_relaxed);
}

CMediaCodecVulkanProcessor::AdaptiveFallback CMediaCodecVulkanProcessor::GetAdaptiveFallback() const
{
  return static_cast<AdaptiveFallback>(m_adaptiveFallback.load(std::memory_order_relaxed));
}

bool CMediaCodecVulkanProcessor::IsAutoSafe1PassActive() const
{
  return GetAdaptiveFallback() == AdaptiveFallback::Safe1Pass;
}

std::string CMediaCodecVulkanProcessor::FormatUpscalerLabel(bool isAutoPreset,
                                                            const char* effectiveName,
                                                            int qualityTier,
                                                            int effectiveContentMode,
                                                            AdaptiveFallback fallback)
{
  const bool isMovie = (effectiveContentMode == 2);
  const char* contentName = isMovie ? "Live-Action" : "Anime";
  std::string label;
  if (isAutoPreset)
    label += "Auto: ";
  if (fallback == AdaptiveFallback::Native)
  {
    label += std::string(effectiveName) + " -> Native";
  }
  else if (fallback == AdaptiveFallback::Bypass)
  {
    label += std::string(effectiveName) + " -> Bypass";
  }
  else
  {
    if (fallback == AdaptiveFallback::StepNormal)
      label += std::string(effectiveName) + " -> Normal";
    else if (fallback == AdaptiveFallback::StepHigh)
      label += std::string(effectiveName) + " -> High";
    else if (fallback == AdaptiveFallback::Safe1Pass)
      label += "Extra High (2-pass -> 1-pass)";
    else if (qualityTier == 2 && !isMovie)
      label += "Extra High (2-pass)";
    else
      label += effectiveName;
    label += std::string(" / ") + contentName;
  }
  return label;
}

void CMediaCodecVulkanProcessor::SetInputReader(std::shared_ptr<CMediaCodecImageReader> reader)
{
  if (m_impl && !m_impl->HasPendingInput())
    m_impl->inputReader = std::move(reader);
}

CMediaCodecVulkanProcessor::ProcessResult CMediaCodecVulkanProcessor::Process(
    AImage* input, size_t outputSlot, std::string& error, int* outWriteFenceFd, int64_t traceFrameId)
{
  if (!m_impl || outputSlot >= m_impl->outputs.size())
  {
    error = "Vulkan output slot index is invalid";
    return ProcessResult::Failed;
  }
  ColorParams currentColors{};
  {
    std::lock_guard<std::mutex> lock(m_colorMutex);
    currentColors = m_colorParams;
  }
  const auto res = m_impl->Process(input, m_impl->outputs[outputSlot], currentColors,
                                   m_requestedQualityTier.load(std::memory_order_relaxed),
                                   m_autoFallbackEnabled.load(std::memory_order_relaxed),
                                   m_lookAheadBuffers.load(std::memory_order_relaxed),
                                   m_requestedContentMode.load(std::memory_order_relaxed),
                                   m_frameBudgetMs.load(std::memory_order_relaxed),
                                   m_measuredFrameBudgetMs.load(std::memory_order_relaxed),
                                   m_headroomMs.load(std::memory_order_relaxed),
                                   m_displayLatencyMs.load(std::memory_order_relaxed),
                                   m_presentOverheadMs.load(std::memory_order_relaxed),
                                   m_osdVisible.load(std::memory_order_relaxed),
                                   outWriteFenceFd, error, traceFrameId);
  m_effectiveContentMode.store(m_impl->effectiveContentMode, std::memory_order_relaxed);
  m_emaGpuMs.store(m_impl->emaGpuMs, std::memory_order_relaxed);
  m_lastRawGpuMs.store(m_impl->lastRawGpuMs, std::memory_order_relaxed);
  m_lastTimingStage.store(m_impl->lastTimingStage, std::memory_order_relaxed);
  m_debtMs.store(m_impl->debtMs, std::memory_order_relaxed);
  m_adaptiveFallback.store(static_cast<int>(m_impl->adaptiveFallback), std::memory_order_relaxed);
  return res;
}

CMediaCodecVulkanProcessor::ProcessResult CMediaCodecVulkanProcessor::ProcessSwYuv420(
    const SwYuv420Frame& input,
    size_t outputSlot,
    std::string& error,
    int* outWriteFenceFd,
    int64_t traceFrameId)
{
  if (!m_impl || outputSlot >= m_impl->outputs.size())
  {
    error = "Vulkan output slot index is invalid";
    return ProcessResult::Failed;
  }
  ColorParams currentColors{};
  {
    std::lock_guard<std::mutex> lock(m_colorMutex);
    currentColors = m_colorParams;
  }
  const auto res = m_impl->Process(nullptr, m_impl->outputs[outputSlot], currentColors,
                                   m_requestedQualityTier.load(std::memory_order_relaxed),
                                   m_autoFallbackEnabled.load(std::memory_order_relaxed),
                                   m_lookAheadBuffers.load(std::memory_order_relaxed),
                                   m_requestedContentMode.load(std::memory_order_relaxed),
                                   m_frameBudgetMs.load(std::memory_order_relaxed),
                                   m_measuredFrameBudgetMs.load(std::memory_order_relaxed),
                                   m_headroomMs.load(std::memory_order_relaxed),
                                   m_displayLatencyMs.load(std::memory_order_relaxed),
                                   m_presentOverheadMs.load(std::memory_order_relaxed),
                                   m_osdVisible.load(std::memory_order_relaxed),
                                   outWriteFenceFd, error, traceFrameId, &input);
  m_effectiveContentMode.store(m_impl->effectiveContentMode, std::memory_order_relaxed);
  m_emaGpuMs.store(m_impl->emaGpuMs, std::memory_order_relaxed);
  m_lastRawGpuMs.store(m_impl->lastRawGpuMs, std::memory_order_relaxed);
  m_lastTimingStage.store(m_impl->lastTimingStage, std::memory_order_relaxed);
  m_debtMs.store(m_impl->debtMs, std::memory_order_relaxed);
  m_adaptiveFallback.store(static_cast<int>(m_impl->adaptiveFallback), std::memory_order_relaxed);
  return res;
}

bool CMediaCodecVulkanProcessor::DrainPending(std::chrono::milliseconds timeout)
{
  return m_impl && m_impl->DrainPending(timeout);
}

bool CMediaCodecVulkanProcessor::HasPendingInput() const
{
  return m_impl && m_impl->HasPendingInput();
}

void CMediaCodecVulkanProcessor::LogTimings() const
{
  if (m_impl)
    m_impl->LogTimings();
}

AHardwareBuffer* CMediaCodecVulkanProcessor::GetOutputBuffer(size_t outputSlot) const
{
  if (!m_impl || outputSlot >= m_impl->outputs.size())
    return nullptr;
  return m_impl->outputs[outputSlot].buffer;
}

CMediaCodecVulkanProcessor::OutputSize CMediaCodecVulkanProcessor::GetOutputSize(
    size_t outputSlot) const
{
  return m_impl && outputSlot < m_impl->outputs.size() ? m_impl->outputs[outputSlot].contentSize
                                                     : OutputSize{};
}

bool CMediaCodecVulkanProcessor::Reset(std::chrono::milliseconds timeout)
{
  const bool reset = !m_impl || m_impl->Reset(timeout);
  if (reset && m_sessionClaimed)
  {
    auto& registry = GetSessionRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.active = false;
    m_sessionClaimed = false;
  }
  return reset;
}
