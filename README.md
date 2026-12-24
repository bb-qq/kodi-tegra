<h1 align="center">Kodi Tegra</h1>

<p align="center">
  <strong>Natural 4K upscaling, cleaner 10-bit output, and broader format support on NVIDIA SHIELD TV.</strong>
</p>

<p align="center">
  An open-source Kodi fork built for the 64-bit NVIDIA SHIELD TV (2015 / 2017 / 2019 Pro).
</p>

<p align="center">
  <a href="#getting-started"><img alt="Target: NVIDIA SHIELD TV" src="https://img.shields.io/badge/target-NVIDIA%20SHIELD%20TV-76B900?style=flat-square"></a>
  <a href="#real-time-4k-upscaling"><img alt="Video: 10-bit Vulkan 4K Video" src="https://img.shields.io/badge/video-10--bit%20Vulkan%204K-AC162C?style=flat-square"></a>
  <a href="LICENSE.md"><img alt="License: GPL-2.0-or-later" src="https://img.shields.io/badge/license-GPL--2.0--or--later-blue?style=flat-square"></a>
</p>

- **Natural, artifact-conscious 4K upscaling in 10-bit** for 720p and 1080p video, with dedicated **Anime** and **Live-Action** processing that switches automatically during playback.
- **Built for home theater fidelity.** Outputs 10-bit video directly to SHIELD TV's hardware display layer to prevent dark-scene banding, preserves HDR10/HLG metadata and lossless HDMI audio passthrough, leaves Dolby Vision untouched on SHIELD TV's native path, and mutes system audio briefly during HDMI refresh-rate switches to avoid pop noise.
- **Broader modern format support** on SHIELD TV: suitable 10-bit VP9 and 8-bit H.264 4:2:2 up to **4K 30 fps**, 10-bit AV1 up to **4K 24 fps**, and 10-bit H.264 4:2:2 up to **1080p 60 fps** — routed directly into the same 10-bit pipeline without hidden 8-bit downconversion.

## Real-time 4K upscaling

![The same rooftop crop with standard scaling on the left and Live Action Extra High on the right](docs/resources/kodi-tegra-upscaling.webp)

*Left: standard GPU scaling. Right: Kodi Tegra's **Live Action Extra High** shader preset (both rendered from the same 1080p 24 fps frame of [Sintel](https://durian.blender.org/download/) © Blender Foundation, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/), using the Windows shader build for side-by-side capture).*

**[Interactive 4K upscaling comparisons (Live Action & Anime)](https://bb-qq.github.io/kodi-tegra/)**

### How it differs from SHIELD TV's built-in AI Upscaling

NVIDIA's built-in AI Upscaling (2019 models only) uses a neural network that can look punchy at a glance, but home theater enthusiasts often disable it because it tends to add bright edge halos, make skin and fine textures look overly digital, and sharpen film grain or compression noise instead of cleaning it up — while treating anime and live action the same way.

Kodi Tegra takes a different approach closer in spirit to classic home-theater video renderers:

- **Signal-processing-based, not AI hallucination.** Rather than guessing synthetic detail, deterministic multi-pass Vulkan shaders clean up banding, compression noise, and ringing *before* refining edges, keeping film grain and natural texture intact.
- **Separate Anime and Live-Action pipelines.** **Auto** content mode analyzes the picture in real time and switches cleanly between line-art refinement for animation and natural detail reconstruction for film and live action.
- **Direct 10-bit output.** Frames are sent in 10-bit directly to SHIELD TV's hardware overlay (bypassing Android's compositor) to keep sky gradients and dark shadows smooth.
- **Works on every 64-bit SHIELD TV.** 2015, 2017, and 2019 Pro models all get the exact same upscaling quality.

### Frame-rate-aware quality presets

Because slower frame rates allow more processing time per frame (16.7 ms at 60 fps, 33.3 ms at 30 fps, 41.7 ms at 24 fps), **Auto** quality automatically chooses the best preset for each video:

- **Normal (60 fps)**: Fast 4K upscaling with debanding and subtle detail enhancement.
- **High (30 fps)**: Stronger compression cleanup, halo reduction, and dedicated anime line refinement or live-action super-resolution.
- **Extra High (24 fps)**: Full multi-pass edge and detail refinement for films and 24p anime, with an automatic safety step-down if a demanding scene spikes GPU load.
- **Native**: Outputs 10-bit video at its original resolution without upscaling — ideal if you prefer your TV's or SHIELD's own hardware scaler, or want minimal GPU load.

Native 4K sources (UHD Blu-ray HDR10, HLG broadcasts, and 4K SDR) receive light, grain-safe deblocking and mosquito-noise reduction while preserving HDR10/HLG metadata. Dolby Vision streams automatically bypass the Vulkan path and use SHIELD TV's native decoder.

Pressing **`O`** (Player Process Info) during playback shows the active preset, detected content mode, and live GPU frame time.

## Play more modern formats smoothly

SHIELD TV lacks hardware decoding for AV1, 10-bit VP9 (Profile 2 / YouTube HDR), and H.264 4:2:2. Kodi Tegra compiles Kodi, FFmpeg, and dav1d specifically for SHIELD TV's Cortex-A57 CPU, eliminates hidden 8-bit CPU format conversions on 10-bit and 4:2:2 video, and tunes multi-threading for 4K VP9 and AV1.

- **4K 10-bit VP9**: Plays suitable files up to **4K 30 fps** using wavefront slice threading.
- **4K 10-bit AV1**: Plays suitable files up to **4K 24 fps**. Above 1080p, dav1d skips visually minor post-filters on non-reference frames and chroma CDEF while keeping luma and reference frames intact.
- **H.264 4:2:2 & Hi10P**: Suitable 4:2:2 sources play at up to **4K 30 fps** in 8-bit and **1080p 60 fps** in 10-bit (use **20 fps** as a guideline for 4K 10-bit 4:2:2). Hi10P (10-bit 4:2:0) is also supported.

Software-decoded 720p/1080p 4:2:0 video uses the same 4K Vulkan upscaling presets as hardware-decoded video, while 4K software-decoded video (in Auto mode) and 4:2:2 sources automatically use the lightweight **Native** 10-bit output path to preserve chroma fidelity and keep CPU/GPU headroom high.

### Measured on NVIDIA SHIELD TV (2015, Tegra X1)

| Workload | Measured Performance |
| --- | --- |
| 1080p → 4K GPU upscaling (`Normal` / `High` / `Extra High`) | **12.3 ms** / **19.1–25.6 ms** / **34.3–35.7 ms** *(frame budgets: 16.7 / 33.3 / 41.7 ms)* |
| 1080p AV1 software decode (8-bit / 10-bit) | **129.7 fps** / **99.8 fps** |
| 4K 10-bit AV1 software decode (8.5 Mbps / 16 Mbps) | **29.0 fps** / **26.1 fps** *(27.4 / 24.7 fps under playback load)* |
| 4K 10-bit VP9 Profile 2 software decode (14.7 Mbps) | **30.2 fps** |
| 4K 8-bit H.264 4:2:2 software decode (12.0 Mbps) | **33.7 fps** |
| 1080p 10-bit H.264 4:2:2 software decode | **72.9 fps** |

*Real-world playback performance varies with source bitrate and encoding complexity.*

## Recommended settings (HDMI 2.0 / 18 Gbps)

For accurate 10-bit color, HDR, lossless audio passthrough, and 24p playback on a 4K TV:

- **SHIELD TV Display Settings** ([SHIELD TV Pro User Guide](https://www.nvidia.com/en-us/shield/support/shield-tv-pro/))
  - Display mode: **`4K 59.940 Hz YUV 422 12-bit Rec.2020 (Dolby Vision & HDR10 Ready)`**
  - **Match content color space**: `ON`
  - **AI Upscaling** *(2019 Pro)*: `Basic` (avoids double processing when using `Native` mode or non-4K output)
- **Kodi Settings**
  - **Adjust display refresh rate**: `On start/stop`
  - **Whitelist**: Enable **4K modes only** (`23.976`, `24`, `29.97`, `59.94`, `60 Hz`) so Kodi matches the source frame rate while keeping 4K output for the upscaler
  - **Advanced upscaler**: `ON` (`Auto` preset and `Auto` content mode recommended)

Kodi Tegra keeps 4K desktop resolution intact when waking from standby and briefly mutes system audio during HDMI refresh-rate switches to suppress AVR/TV pop noise.

## Getting started

Kodi Tegra uses its own Android package ID (`com.github.bb_qq.kodi_tegra`), so it can be installed alongside the official Kodi app.

### Install the APK

Download the **Android ARM64 (`arm64-v8a`) APK** from your chosen Kodi Tegra release. See the [installation guide](docs/KODI-TEGRA-INSTALL.md) for SMB, USB file transfer, and ADB over the network or USB.

### Build from source

Follow the [Android build guide](docs/README.Android.md) for `arm64-v8a` with Android API 26 or newer. Pass `-DKODI_ENABLE_MEDIACODEC_VULKAN_EXPERIMENT=ON` and `-DAPP_PACKAGE=com.github.bb_qq.kodi_tegra` to CMake.

### SHIELD TV (2019, tube model)

The 2019 tube model is currently unsupported. It requires a 32-bit Android app (`armeabi-v7a`), whereas Kodi Tegra is built for `arm64-v8a`.

## Upstream and license

Kodi Tegra is based on [Kodi](https://github.com/xbmc/xbmc). See [LICENSE.md](LICENSE.md) for licensing details.
