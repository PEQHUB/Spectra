# Third-party notices

RADSER2's own code is under the MIT licence in `LICENSE`. The components and
portions below keep their own licences and notices; the licence texts are in
`LICENSES/`, and the mod's jar carries this file and those texts.

The renderer DLL (`renderer_runtime.dll`, inside the mod's jar) also holds
NVIDIA object code: the RTX Path Tracing SDK's path tracer and SHaRC, compiled
into its shaders, and NGX from the DLSS SDK, linked into it. Those parts are
under the NVIDIA RTX SDKs License (`LICENSES/NVIDIA-RTX-SDKs.txt`), not the
MIT licence: they may be used only as part of Spectra, and may not be reverse
engineered, decompiled or disassembled, or distributed on their own. The
source files derived from the RTX Path Tracing SDK, under `native/shaders/rtxpt/`
and `native/src/rtxpt/`, carry NVIDIA's notice ("This software contains source
code provided by NVIDIA Corporation.") and stay under NVIDIA's licence.
Spectra is not sponsored or endorsed by NVIDIA.

## Vendored components

Each vendored file keeps its original notice.

| Component | Location | Licence | Copyright |
|---|---|---|---|
| mimalloc 3.5.3 | `native/third_party/mimalloc/` | MIT | 2018-2025 Microsoft Corporation, Daan Leijen; file headers: 2018-2026 Microsoft Research, Daan Leijen |
| Vulkan Memory Allocator | `native/third_party/vma/` | MIT | 2017-2026 Advanced Micro Devices, Inc. |
| nlohmann/json 3.12.0 | `native/third_party/nlohmann/json.hpp` | MIT | 2013-2025 Niels Lohmann |
| stb_image, stb_image_write | `native/third_party/stb/` | MIT or public domain (Unlicense), at your choice | 2017 Sean Barrett |
| PsychoV31 with RenoDX's colour and math libraries, and the experimental PsychoV32 (`tonemap/psychov/test32*.hlsl`, derived from ShortFuse's test31 under its MIT licence) | `native/third_party/psychov31/` | MIT | 2025 Carlos Lopez Jr.; file headers: 2026 Carlos Lopez, modifications 2026 Musa Haji |
| Prague sky model, reference implementation (built into the native tests only) | `native/third_party/pragueskymodel/` | Apache-2.0 | 2022 Charles University |
| OpenRR 0.1.2's C interface, `opennr_rr_api.h`, unchanged, with its `LICENSE` | `native/third_party/openrr/` | MIT | 2026 OpenNR |
| Fabric API 0.169.3: five of its modules (fabric-api-base 2.1.2, fabric-lifecycle-events-v1 4.1.15, fabric-key-mapping-api-v1 2.1.4, fabric-resource-loader-v1 3.1.8, fabric-screen-api-v1 6.0.8), each jar with its `LICENSE` | nested in the mod's jar, `META-INF/jars/` | Apache-2.0 | 2016-2026 FabricMC |
| Gradle wrapper | `gradlew`, `gradlew.bat`, `gradle/wrapper/` | Apache-2.0 | 2015-2021 the original authors |

`json.hpp` credits code by others that nlohmann/json includes:
- the UTF-8 decoder, Copyright 2008-2009 Björn Hoehrmann, under MIT;
- Grisu2, Copyright 2009 Florian Loitsch, under MIT;
- Hedley, Copyright 2016-2021 Evan Nemerson, under MIT as `json.hpp` marks
  it;
- `integer_sequence` from Google Abseil, Copyright 2018 The Abseil Authors,
  under Apache-2.0.

PsychoV31 is RenoDX's LMS tone mapper by Carlos Lopez, with modifications by
Musa Haji. Its `color/dtucs.hlsl` is darktable UCS 22, Copyright 2022 Aurélien
Pierre / darktable project
(https://eng.aurelienpierre.com/2022/02/color-saturation-control-for-the-21th-century/).
That file is under the MIT licence with two addenda:
- any reuse names the author, the project and that URL;
- any user interface that offers the colour space calls it "darktable UCS".

RADSER2 offers it in no user interface.

## Compiled into the renderer DLL from NVIDIA's and Khronos' SDKs

None of these is in this repository but the files that adapt them; the build
reads each SDK by path (`tools/fetch-rtxpt.ps1` fetches the RTX Path Tracing
SDK at its pinned commit into `.tmp/sdk`, which is never committed).

| Component | In the DLL | Licence | Copyright |
|---|---|---|---|
| RTX Path Tracing SDK (RTXPT) 1.9.0, commit 303b408a: its path tracer, which the bridge files under `native/shaders/rtxpt/` and `native/src/rtxpt/` adapt | compiled into the shaders' SPIR-V | NVIDIA RTX SDKs License | NVIDIA Corporation |
| SHaRC, commit 4e21b585 (RTXPT's pin): the spatial hash radiance cache's shader code | compiled into the shaders' SPIR-V | NVIDIA RTX SDKs License | NVIDIA Corporation |
| NGX from the DLSS SDK 310.9.16 (`nvsdk_ngx_s.lib`) | linked | NVIDIA RTX SDKs License | NVIDIA Corporation |
| NVRHI, commit 6b96fb03, and Donut, commit e50042f4 (RTXPT's pins): NVRHI's Vulkan interface, and Donut's mip-map shader, `native/shaders/rtxpt/mipmapgen_cs.hlsl` | compiled | MIT, `LICENSES/MIT-NVIDIA-Donut-NVRHI.txt` | 2014-2021 NVIDIA Corporation |
| Streamline 2.14.16: its headers | compiled | MIT, `LICENSES/MIT-NVIDIA-Streamline.txt` | 2023 NVIDIA Corporation |
| Vulkan headers, Vulkan SDK 1.4.350.0 | compiled | Apache-2.0 | 2015-2026 The Khronos Group Inc. |

Spectra uses NVIDIA DLSS Ray Reconstruction and NVIDIA's RTX Path Tracing SDK;
the DLSS SDK's terms ask that its use be credited where the application has an
about box or credits.

## Portions of RADSER2's own files

| Source | Files | Licence |
|---|---|---|
| pbrt-v4, Copyright 1998-2020 Matt Pharr, Wenzel Jakob and Greg Humphreys | `native/shaders/world_rt_emitters.glsl`, `native/src/scene/emitter_manifest.cpp` | Apache-2.0 |
| Prague sky model, reference implementation, Copyright 2022 Charles University | `native/src/sky/prague_sky.cpp`, `native/shaders/world_rt_sky.glsl` | Apache-2.0 |

Each of these files has a header naming the source and saying what was
changed. Each translated part is marked where it appears.

## Methods from publications

RADSER2 implements these from the papers. None of their source files is
included.
- The pcg3d hash in `native/shaders/output_modes.hlsl`: Mark Jarzynski and
  Marc Olano, "Hash Functions for GPU Rendering", JCGT 9(3), 2020.
- The CIE 1931 colour-matching fits in `native/src/material/cie_colour.cpp`:
  Chris Wyman, Peter-Pike Sloan and Peter Shirley, "Simple Analytic
  Approximations to the CIE XYZ Color Matching Functions", JCGT 2(2), 2013.

## Designs credited, no code included

The auto exposure (`native/src/frame/world_rt_exposure.h`) follows the design
of the auto exposure in ComfyFluffy's Caustica. PEQHUB wrote its 1:5 adaptation
law and its exposure bounds. RADSER2's implementation was written from a
functional specification and contains no Caustica code.

## Test fixtures

The reference generators use local Minecraft game files to produce the test
fixtures described by the provenance files. The generated Minecraft geometry
and fluid data are excluded from the repository and from the mod JAR.

## Supplied by the user, not included

The **NVIDIA DLSS SDK** (NGX, DLSS Ray Reconstruction) is under the NVIDIA RTX
SDKs License.
- It is not in this repository. The build finds it by path; without it, Ray
  Reconstruction is left out.
- A binary built with it contains NVIDIA object code. NVIDIA's terms apply to
  those parts, and the binary is distributed under terms at least as
  protective (licence §2(c)).
- NVIDIA's DLLs, such as `nvngx_dlssd.dll`, are never redistributed. When
  it is missing, the mod offers to download it from NVIDIA's own repository
  (github.com/NVIDIA/DLSS) before Minecraft starts, in a window that names
  each file, its size and its source; the user may start without it, or copy
  one they choose.

**NVIDIA Streamline** (DLSS Frame Generation, Reflex, PC Latency stats).
- Its headers are under the MIT licence (copyright NVIDIA Corporation). The
  build reads them by path; nothing of Streamline is linked or included in
  this repository.
- Its DLLs are NVIDIA's: `nvngx_dlssg.dll` under the NVIDIA RTX SDKs License,
  the Reflex libraries under NVIDIA's SDK licence agreement. The renderer loads
  `sl.interposer.dll` at run time from the SDK's directory, or from
  `<game>/renderer`, after checking NVIDIA's signature; they are never
  redistributed. When they are missing, the mod offers to download them from NVIDIA's
  Streamline release (github.com/NVIDIA-RTX/Streamline) in the same window,
  or copies them from the user's own SDK.

**OpenRR** (`OpenNrRrRuntime.dll` and its kernels) is under the MIT licence,
copyright 2026 OpenNR. The development build can run NVIDIA's Ray Reconstruction network on GPUs
NVIDIA's driver does not serve (AMD Radeon RX 9000), with weights it reads
from the user's own `nvngx_dlssd.dll`.
- Only its C interface is in this repository (above). Its DLL and kernels are
  not in this repository or in the mod's jar.
- When the development startup check finds such a GPU and OpenRR is missing, the mod
  downloads OpenRR 0.1.2's release zip from github.com/OpenNeuralRendering/
  OpenRR in the same window, beside NVIDIA's DLL. It checks the zip's SHA-256
  and puts the DLL and kernels in `<game>/renderer`.
- OpenRR reads only NVIDIA's 310.9.1 release of `nvngx_dlssd.dll`. On such a
  GPU the window therefore also fetches that DLL from NVIDIA's repository in
  place of another build in `<game>/renderer`.

The **Prague sky model's dataset** (`PragueSkyModelGround.dat`) states no
licence.
- It is not in this repository. The user supplies it through
  `RADSER2_PRAGUE_DATASET` or in `<game>/renderer`, or the build finds it
  under the checkout's `.tmp/sdk/prague/data/`. When it is missing, the mod
  downloads it from the authors' link in the same window, or copies one the
  user chooses. Without it, the overworld's sky keeps only the natural night
  sky.
