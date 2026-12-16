cmake_minimum_required(VERSION 3.24)

project(renderer_native LANGUAGES CXX)

if(POLICY CMP0177)
    cmake_policy(SET CMP0177 NEW)
endif()

set(CMAKE_CXX_STANDARD 23)
# The C++ runtime is linked into the renderer DLL (/MT), so a player's PC
# needs no Visual C++ Redistributable. NGX's library is the matching
# nvsdk_ngx_s.lib (cmake/dlss.cmake).
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    option(NATIVE_RENDERER_MSVC_MP "Enable MSVC multi-processor compilation for native C++ targets." ON)
    if(NATIVE_RENDERER_MSVC_MP)
        add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/MP>)
    endif()
endif()

if(NOT WIN32)
    message(FATAL_ERROR "Native Renderer foundation native renderer is Windows-only for now.")
endif()

if(NOT DEFINED NATIVE_RENDERER_MOD_DIR OR "${NATIVE_RENDERER_MOD_DIR}" STREQUAL "")
    set(NATIVE_RENDERER_MOD_DIR "${CMAKE_CURRENT_LIST_DIR}/../mod")
endif()

find_package(JNI REQUIRED)
find_package(Vulkan REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/cmake/rtxpt.cmake")

find_program(GLSLC_EXECUTABLE
    NAMES glslc
    HINTS
        "$ENV{VULKAN_SDK}/Bin"
        "C:/VulkanSDK/1.4.341.1/Bin"
)
if(NOT GLSLC_EXECUTABLE)
    message(FATAL_ERROR "glslc was not found. Install the Vulkan SDK or set VULKAN_SDK.")
endif()
find_program(DXC_EXECUTABLE
    NAMES dxc
    HINTS "$ENV{VULKAN_SDK}/Bin" "C:/VulkanSDK/1.4.350.0/Bin"
    REQUIRED
)
find_program(SPIRV_VAL_EXECUTABLE
    NAMES spirv-val
    HINTS
        "$ENV{VULKAN_SDK}/Bin"
        "C:/VulkanSDK/1.4.341.1/Bin"
        "C:/VulkanSDK/1.4.350.0/Bin"
)
if(NOT SPIRV_VAL_EXECUTABLE)
    message(FATAL_ERROR "spirv-val was not found. Install the Vulkan SDK or set VULKAN_SDK.")
endif()

# Dev builds that time each pixel's work (src/diag/gpu_cost.h): the path
# tracer's passes and the clouds' over the view read the SM's clock where a
# pixel's work starts and ends, and the device enables VK_KHR_shader_clock. A
# build tree of its own (cmake -DRADSER2_GPU_COST=ON -B native/build-cost),
# never a player's DLL.
option(RADSER2_GPU_COST "Per-pixel GPU cost heatmaps (dev builds only)" OFF)
if(RADSER2_GPU_COST)
    set(RADSER2_GPU_COST_SHADER_FLAGS -DRADSER2_GPU_COST=1)
else()
    set(RADSER2_GPU_COST_SHADER_FLAGS "")
endif()

set(NATIVE_RENDERER_SHADER_DIR "${CMAKE_CURRENT_LIST_DIR}/shaders")
# Every shader include: each ray tracing and compute shader depends on all of
# them, so an include it gains needs no list kept by hand.
file(GLOB NATIVE_RENDERER_SHADER_INCLUDES CONFIGURE_DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/*.glsl")
set(NATIVE_RENDERER_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${NATIVE_RENDERER_GENERATED_DIR}")

set(NATIVE_RENDERER_SHADER_OUTPUTS
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.particle_light.rgen.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_noise.rgen.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_shadow.rgen.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_env.rgen.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.overlay.rgen.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.sky_constants.rgen.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_shadow_glass.rcall.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_exposure_meter.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_exposure_resolve.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_present.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_reference.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_burst.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_bolt.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_sky_tables.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_sky_cube.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_cloud_march.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_frame_generation.comp.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.vs.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.ps.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.hdr.ps.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.present.ps.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.hudless.ps.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.hdr_hudless.ps.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.present_frame_generation.ps.spv"
    "${CMAKE_CURRENT_BINARY_DIR}/shaders/weather_depth.ps.spv"
)

# The clouds' noise pass: world_rt.rgen's CLOUD_NOISE variant.
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_noise.rgen.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -DCLOUD_NOISE=1
            -I "${NATIVE_RENDERER_SHADER_DIR}"
            "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen"
            -o "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_noise.rgen.spv"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_noise.rgen.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen" ${NATIVE_RENDERER_SHADER_INCLUDES}
    VERBATIM
)
# The clouds' shadow pass: world_rt.rgen's CLOUD_SHADOW variant.
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_shadow.rgen.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -DCLOUD_SHADOW=1
            -I "${NATIVE_RENDERER_SHADER_DIR}"
            "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen"
            -o "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_shadow.rgen.spv"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_shadow.rgen.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen" ${NATIVE_RENDERER_SHADER_INCLUDES}
    VERBATIM
)
# The sky's map for the paths' later rays: world_rt.rgen's CLOUD_ENV variant.
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_env.rgen.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -DCLOUD_ENV=1
            -I "${NATIVE_RENDERER_SHADER_DIR}"
            "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen"
            -o "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_env.rgen.spv"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_env.rgen.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen" ${NATIVE_RENDERER_SHADER_INCLUDES}
    VERBATIM
)
# What the camera sees before the paths' first hits: world_rt.rgen's OVERLAY
# variant.
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.overlay.rgen.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -DOVERLAY=1 ${RADSER2_GPU_COST_SHADER_FLAGS}
            -I "${NATIVE_RENDERER_SHADER_DIR}"
            "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen"
            -o "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.overlay.rgen.spv"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.overlay.rgen.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen" ${NATIVE_RENDERER_SHADER_INCLUDES}
    VERBATIM
)
# The frame's sky constants: world_rt.rgen's SKY_CONSTANTS variant.
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.sky_constants.rgen.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -DSKY_CONSTANTS=1
            -I "${NATIVE_RENDERER_SHADER_DIR}"
            "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen"
            -o "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.sky_constants.rgen.spv"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.sky_constants.rgen.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen" ${NATIVE_RENDERER_SHADER_INCLUDES}
    VERBATIM
)
# The particle light pass: world_rt.rgen's PARTICLE_LIGHT variant.
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.particle_light.rgen.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 -DPARTICLE_LIGHT=1
            -I "${NATIVE_RENDERER_SHADER_DIR}"
            "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen"
            -o "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.particle_light.rgen.spv"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.particle_light.rgen.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/world_rt.rgen" ${NATIVE_RENDERER_SHADER_INCLUDES}
    VERBATIM
)
# A shadow segment that crosses glass, traced again with the glass
# evaluated, as a callable: the raygen's traversal loops stay small and make
# no call while their queries live (world_rt_shadow_glass.glsl).
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_shadow_glass.rcall.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3
            -I "${NATIVE_RENDERER_SHADER_DIR}"
            "${NATIVE_RENDERER_SHADER_DIR}/world_rt_shadow_glass.rcall"
            -o "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_shadow_glass.rcall.spv"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3
            "${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_shadow_glass.rcall.spv"
    DEPENDS
        "${NATIVE_RENDERER_SHADER_DIR}/world_rt_shadow_glass.rcall"
        ${NATIVE_RENDERER_SHADER_INCLUDES}
    VERBATIM
)
foreach(PRESENT_PASS_SHADER world_rt_exposure_meter world_rt_exposure_resolve world_rt_present world_rt_reference world_rt_burst world_rt_bolt world_rt_sky_tables world_rt_sky_cube world_rt_cloud_march world_rt_frame_generation)
    add_custom_command(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/${PRESENT_PASS_SHADER}.comp.spv"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${GLSLC_EXECUTABLE}" --target-env=vulkan1.3 ${RADSER2_GPU_COST_SHADER_FLAGS}
                -I "${NATIVE_RENDERER_SHADER_DIR}"
                "${NATIVE_RENDERER_SHADER_DIR}/${PRESENT_PASS_SHADER}.comp"
                -o "${CMAKE_CURRENT_BINARY_DIR}/shaders/${PRESENT_PASS_SHADER}.comp.spv"
        COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3
                "${CMAKE_CURRENT_BINARY_DIR}/shaders/${PRESENT_PASS_SHADER}.comp.spv"
        DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/${PRESENT_PASS_SHADER}.comp"
                ${NATIVE_RENDERER_SHADER_INCLUDES}
        VERBATIM
    )
endforeach()

file(GLOB_RECURSE PSYCHOV31_INCLUDES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_LIST_DIR}/third_party/psychov31/*.hlsl"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/psychov31/*.hlsli")
list(APPEND PSYCHOV31_INCLUDES "${NATIVE_RENDERER_SHADER_DIR}/psychov32.hlsli")
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.vs.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -enable-16bit-types -O3
            -T vs_6_6 -E FullscreenVS -I "${CMAKE_CURRENT_LIST_DIR}/third_party/psychov31"
            -Fo "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.vs.spv" "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.vs.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl" ${PSYCHOV31_INCLUDES}
    VERBATIM
)
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.ps.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -enable-16bit-types -O3
            -T ps_6_6 -E CompositePS -I "${CMAKE_CURRENT_LIST_DIR}/third_party/psychov31"
            -Fo "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.ps.spv" "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.ps.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl" ${PSYCHOV31_INCLUDES}
    VERBATIM
)

add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.hdr.ps.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -enable-16bit-types -O3
            -T ps_6_6 -E CompositeHdrPS -I "${CMAKE_CURRENT_LIST_DIR}/third_party/psychov31"
            -Fo "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.hdr.ps.spv" "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.hdr.ps.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl" ${PSYCHOV31_INCLUDES}
    VERBATIM
)

# The traced depth for vanilla's weather over the composite (renderer_runtime.cpp).
add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/weather_depth.ps.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -O3
            -T ps_6_6 -E WeatherDepthPS
            -Fo "${CMAKE_CURRENT_BINARY_DIR}/shaders/weather_depth.ps.spv" "${NATIVE_RENDERER_SHADER_DIR}/weather_depth.hlsl"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${CMAKE_CURRENT_BINARY_DIR}/shaders/weather_depth.ps.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/weather_depth.hlsl"
    VERBATIM
)

# DLSS Frame Generation's HUD-less copy and UI alpha (present/dxgi_presenter.cpp).
foreach(OUTPUT_ENTRY hudless:CompositeHudlessPS hdr_hudless:CompositeHdrHudlessPS
        present_frame_generation:PresentFrameGenerationPS)
    string(REPLACE ":" ";" OUTPUT_ENTRY_PARTS "${OUTPUT_ENTRY}")
    list(GET OUTPUT_ENTRY_PARTS 0 OUTPUT_ENTRY_NAME)
    list(GET OUTPUT_ENTRY_PARTS 1 OUTPUT_ENTRY_POINT)
    add_custom_command(
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.${OUTPUT_ENTRY_NAME}.ps.spv"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
        COMMAND "${DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -enable-16bit-types -O3
                -T ps_6_6 -E ${OUTPUT_ENTRY_POINT} -I "${CMAKE_CURRENT_LIST_DIR}/third_party/psychov31"
                -Fo "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.${OUTPUT_ENTRY_NAME}.ps.spv"
                "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl"
        COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3
                "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.${OUTPUT_ENTRY_NAME}.ps.spv"
        DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl" ${PSYCHOV31_INCLUDES}
        VERBATIM
    )
endforeach()

add_custom_command(
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.present.ps.spv"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -enable-16bit-types -O3
            -T ps_6_6 -E PresentPS -I "${CMAKE_CURRENT_LIST_DIR}/third_party/psychov31"
            -Fo "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.present.ps.spv" "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.present.ps.spv"
    DEPENDS "${NATIVE_RENDERER_SHADER_DIR}/output_modes.hlsl" ${PSYCHOV31_INCLUDES}
    VERBATIM
)

add_custom_command(
    OUTPUT "${NATIVE_RENDERER_GENERATED_DIR}/world_rt_spv.hpp"
    COMMAND "${CMAKE_COMMAND}"
            "-DRGEN_PARTICLE_LIGHT_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.particle_light.rgen.spv"
            "-DRGEN_CLOUD_NOISE_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_noise.rgen.spv"
            "-DRGEN_CLOUD_SHADOW_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_shadow.rgen.spv"
            "-DRGEN_CLOUD_ENV_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.cloud_env.rgen.spv"
            "-DRGEN_OVERLAY_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.overlay.rgen.spv"
            "-DRGEN_SKY_CONSTANTS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt.sky_constants.rgen.spv"
            "-DRCALL_SHADOW_GLASS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_shadow_glass.rcall.spv"
            "-DEXPOSURE_METER_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_exposure_meter.comp.spv"
            "-DEXPOSURE_RESOLVE_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_exposure_resolve.comp.spv"
            "-DPRESENT_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_present.comp.spv"
            "-DREFERENCE_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_reference.comp.spv"
            "-DBURST_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_burst.comp.spv"
            "-DBOLT_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_bolt.comp.spv"
            "-DSKY_TABLES_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_sky_tables.comp.spv"
            "-DSKY_CUBE_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_sky_cube.comp.spv"
            "-DCLOUD_MARCH_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_cloud_march.comp.spv"
            "-DFRAME_GENERATION_COMP_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/world_rt_frame_generation.comp.spv"
            "-DOUTPUT_VS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.vs.spv"
            "-DOUTPUT_PS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.ps.spv"
            "-DOUTPUT_HDR_PS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.hdr.ps.spv"
            "-DOUTPUT_PRESENT_PS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.present.ps.spv"
            "-DWEATHER_DEPTH_PS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/weather_depth.ps.spv"
            "-DOUTPUT_HUDLESS_PS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.hudless.ps.spv"
            "-DOUTPUT_HDR_HUDLESS_PS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.hdr_hudless.ps.spv"
            "-DOUTPUT_PRESENT_FRAME_GENERATION_PS_SPV=${CMAKE_CURRENT_BINARY_DIR}/shaders/output_modes.present_frame_generation.ps.spv"
            "-DOUTPUT_HEADER=${NATIVE_RENDERER_GENERATED_DIR}/world_rt_spv.hpp"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/embed_spv.cmake"
    DEPENDS ${NATIVE_RENDERER_SHADER_OUTPUTS}
            "${CMAKE_CURRENT_LIST_DIR}/cmake/embed_spv.cmake"
            "${CMAKE_CURRENT_LIST_DIR}/cmake/spv_text.cmake"
    VERBATIM
)

# RTXPT's path tracer over Minecraft's scene (shaders/rtxpt): a library per
# mode, each with its ray generation, miss, closest-hit and any-hit shaders,
# compiled with the flags of RTXPT's Vulkan build (Rtxpt/SampleCommon/
# ShaderCompilerUtils.cpp) and the global macros its sample gives its path
# tracer by default (Sample::GetPTPipelineGlobalMacros,
# LightsBaker::SetGlobalShaderMacros): NEE-AT with 3 local and 2 global
# candidates and one full sample, full MIS, fast nested dielectrics, fp32
# low-precision types. One departs: NEE takes the environment's radiance
# where its sample points, not its quad's mean
# (NEE_AT_SAMPLE_BAKED_ENVIRONMENT), which smears whatever varies within a
# quad, a horizon or the sun's disc and its shadows: up to 1.7% off on the
# offline suite's diffuse rows. The game's libraries, as RTXPT's sample makes
# its variants (AdvancedSample.cpp, CreateRTPipelines;
# Sharc/SharcIntegration.cpp, CreatePipelines), all with Russian roulette
# but SHaRC's training, which forbids it:
# - reference mode, whose raygen writes the frame's output itself
#   (RTXPT_SKIP_STANDARD_OUTPUTS);
# - the real-time passes that build and fill the denoising layers, the fill
#   reading SHaRC's cache (RTXPT_SHARC_CONSUME) and tracing the share of
#   pixels its frame's constants give in the pattern of the sample's
#   real-time default (AdaptiveSampling::GetFillPassMacros; SampleUI.h:
#   Owen-scrambled Sobol points in blocks of 8x8 pixels);
# - and SHaRC's training between them: reference mode that writes no output
#   and feeds NEE-AT nothing back, a path a block of 4x4 pixels
#   (SharcSettings::DownScaleFactor), with the shared full sample of NEE and
#   firefly filter, as SharcSettings has them.
# The fill and SHaRC's training trace the rays of their paths' later vertices
# as hit objects and reorder them by what they hit and the path's state
# (shaders/rtxpt/minecraft_reorder.hlsli), where RADSER2_RTXPT_REORDER; OFF
# builds them with TraceRay, so one tree stages both DLLs for an A/B
# (cmake -DRADSER2_RTXPT_REORDER=OFF native/build, then the build's targets).
option(RADSER2_RTXPT_REORDER "Shader execution reordering for the fill's and SHaRC training's rays" ON)
if(RADSER2_RTXPT_REORDER)
    set(RTXPT_REORDER_DXC_FLAGS -D RTXPT_REORDER_HITS=1)
else()
    set(RTXPT_REORDER_DXC_FLAGS "")
endif()
set(RTXPT_MINECRAFT_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt/MinecraftPathTracer.spv")
set(RTXPT_MINECRAFT_BUILD_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt/MinecraftPathTracerBuild.spv")
set(RTXPT_MINECRAFT_FILL_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt/MinecraftPathTracerFill.spv")
set(RTXPT_MINECRAFT_FILL_SLIM_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt/MinecraftPathTracerFillSlim.spv")
set(RTXPT_MINECRAFT_SHARC_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt/MinecraftPathTracerSharc.spv")
set(RTXPT_RELIEF_INTERSECTION_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt/MinecraftReliefIntersection.spv")
set(RTXPT_RELIEF_INTERSECTION_COLUMNS_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt/MinecraftReliefIntersectionColumns.spv")
file(GLOB_RECURSE RTXPT_SHADER_INCLUDES CONFIGURE_DEPENDS
    "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders/*.h"
    "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders/*.hlsli"
    "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/include/donut/shaders/*.h"
    "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/include/donut/shaders/*.hlsli")
file(GLOB RTXPT_MINECRAFT_BRIDGE_SOURCES CONFIGURE_DEPENDS
    "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/*.h"
    "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/*.hlsli"
    "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/*.hlsl")
# The macros the libraries and the bridge's own passes over their bindings
# share.
set(RTXPT_PATH_TRACER_MACROS
    -D RTXPT_SHADER_DEBUG=0 -D ActiveBSDF=StandardBSDF
    -D RTXPT_LP_TYPES_USE_16BIT_PRECISION=0
    -D ENABLE_DEBUG_SURFACE_VIZ=0 -D ENABLE_DEBUG_LINES_VIZ=0
    -D USE_NVAPI_HIT_OBJECT_EXTENSION=0 -D USE_NVAPI_REORDER_THREADS=0
    -D USE_DX_HIT_OBJECT_EXTENSION=0 -D USE_DX_MAYBE_REORDER_THREADS=0
    -D PT_USE_RESTIR_DI=0 -D PT_USE_RESTIR_GI=0
    -D RTXPT_USE_APPROXIMATE_MIS=0 -D RTXPT_NEE_FULL_SAMPLE_COUNT=1
    -D RTXPT_NEE_LOCAL_CANDIDATE_SAMPLE_COUNT=3 -D RTXPT_NEE_GLOBAL_CANDIDATE_SAMPLE_COUNT=2
    -D RTXPT_NEE_TOTAL_CANDIDATE_SAMPLE_COUNT=5
    -D RTXPT_DISABLE_SER_TERMINATION_HINT=0 -D RTXPT_DISCARD_NON_NEE_LIGHTING=0 -D RTXPT_DISCARD_NEE_LIGHTING=0
    -D RTXPT_FIREFLY_FILTER=1 -D RTXPT_ACTIVE_DENOISING_LAYER_COUNT=3 -D RTXPT_NESTED_DIELECTRICS_QUALITY=1
    -D RTXPT_ENABLE_LOW_DISCREPANCY_SAMPLER_FOR_BSDF=1
    -D NEE_AT_SAMPLE_BAKED_ENVIRONMENT=0 -D RTXPT_LIGHTING_ENABLE_BSDF_FEEDBACK=1 -D NEEAT_QUALITY_PRESET=0)
# Every flag but the library's mode: PATH_TRACER_MODE, PT_NEE_ENABLED,
# RTXPT_SKIP_STANDARD_OUTPUTS, PT_ENABLE_RUSSIAN_ROULETTE and SHaRC's.
# DXC's legalization numbers every inlined copy's ids before its last pass
# compacts them, and the carved blocks' march (minecraft_relief_trace.hlsli),
# inlined at each of a library's ray queries, takes the fill's past the
# default limit of 0x3FFFFF on the way to a module of 0.18 M; spirv-val holds
# the module it writes to that limit.
set(RTXPT_PATH_TRACER_DXC_FLAGS
    -O3 -enable-16bit-types -T lib_6_6 -enable-payload-qualifiers -fspv-max-id 16777215 ${RTXPT_PATH_TRACER_MACROS}
    -I "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders" -I "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/include"
    -I "${RADSER2_RTXPT_SDK_ROOT}/External" -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    -D TARGET_VULKAN -D SPIRV -spirv -fspv-target-env=vulkan1.2
    -fspv-extension=SPV_EXT_descriptor_indexing -fspv-extension=KHR
    -fvk-s-shift 128 0 -fvk-t-shift 0 0 -fvk-b-shift 256 0 -fvk-u-shift 384 0
    ${RADSER2_GPU_COST_SHADER_FLAGS})
function(rtxpt_path_tracer_spv OUTPUT)
    get_filename_component(OUTPUT_DIR "${OUTPUT}" DIRECTORY)
    add_custom_command(
        OUTPUT "${OUTPUT}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${OUTPUT_DIR}"
        COMMAND "${DXC_EXECUTABLE}" ${RTXPT_PATH_TRACER_DXC_FLAGS} ${ARGN}
                -Fo "${OUTPUT}" "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/rtxpt_minecraft.hlsl"
        COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.2 "${OUTPUT}"
        DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES} ${RTXPT_SHADER_INCLUDES}
        VERBATIM
    )
endfunction()
rtxpt_path_tracer_spv("${RTXPT_MINECRAFT_SPV}"
    -D PATH_TRACER_MODE=PT_REFERENCE -D PT_NEE_ENABLED=1 -D RTXPT_SKIP_STANDARD_OUTPUTS=1
    -D PT_ENABLE_RUSSIAN_ROULETTE=1)
rtxpt_path_tracer_spv("${RTXPT_MINECRAFT_BUILD_SPV}"
    -D PATH_TRACER_MODE=PT_DENOISING_LAYERS_BUILD -D PT_NEE_ENABLED=1 -D RTXPT_SKIP_STANDARD_OUTPUTS=0
    -D PT_ENABLE_RUSSIAN_ROULETTE=1)
rtxpt_path_tracer_spv("${RTXPT_MINECRAFT_FILL_SPV}"
    -D PATH_TRACER_MODE=PT_DENOISING_LAYERS_FILL -D PT_NEE_ENABLED=1 -D RTXPT_SKIP_STANDARD_OUTPUTS=0
    -D PT_ENABLE_RUSSIAN_ROULETTE=1 -D RTXPT_SHARC_CONSUME=1
    -D RTXPT_SUB_SAMPLING_PATTERN=3 -D RTXPT_SUB_SAMPLING_BLOCK_SIZE=8 ${RTXPT_REORDER_DXC_FLAGS})
rtxpt_path_tracer_spv("${RTXPT_MINECRAFT_FILL_SLIM_SPV}"
    -D PATH_TRACER_MODE=PT_DENOISING_LAYERS_FILL -D PT_NEE_ENABLED=1 -D RTXPT_SKIP_STANDARD_OUTPUTS=0
    -D PT_ENABLE_RUSSIAN_ROULETTE=1 -D RTXPT_SHARC_CONSUME=1 -D MINECRAFT_DYNAMIC_LIGHTS=0
    -D RTXPT_SUB_SAMPLING_PATTERN=3 -D RTXPT_SUB_SAMPLING_BLOCK_SIZE=8 ${RTXPT_REORDER_DXC_FLAGS})
rtxpt_path_tracer_spv("${RTXPT_MINECRAFT_SHARC_SPV}"
    -D PATH_TRACER_MODE=PT_REFERENCE -D PT_NEE_ENABLED=1 -D RTXPT_SKIP_STANDARD_OUTPUTS=1
    -D PT_ENABLE_RUSSIAN_ROULETTE=0 -D RTXPT_SHARC_TRAIN=1 -D RTXPT_SKIP_NEEAT_FEEDBACK=1
    -D RTXPT_SUB_SAMPLING_SCALE_X=4 -D RTXPT_SUB_SAMPLING_SCALE_Y=4 ${RTXPT_REORDER_DXC_FLAGS})
set(RTXPT_RELIEF_INTERSECTION_DXC_FLAGS
    -O3 -enable-16bit-types -T lib_6_6 -enable-payload-qualifiers ${RTXPT_PATH_TRACER_MACROS}
    -I "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders" -I "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/include"
    -I "${RADSER2_RTXPT_SDK_ROOT}/External" -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    -D TARGET_VULKAN -D SPIRV -spirv -fspv-target-env=vulkan1.3
    -fspv-extension=SPV_EXT_descriptor_indexing -fspv-extension=KHR
    -fvk-s-shift 128 0 -fvk-t-shift 0 0 -fvk-b-shift 256 0 -fvk-u-shift 384 0
    ${RADSER2_GPU_COST_SHADER_FLAGS})
get_filename_component(RTXPT_RELIEF_INTERSECTION_DIR "${RTXPT_RELIEF_INTERSECTION_SPV}" DIRECTORY)
add_custom_command(
    OUTPUT "${RTXPT_RELIEF_INTERSECTION_SPV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${RTXPT_RELIEF_INTERSECTION_DIR}"
    COMMAND "${DXC_EXECUTABLE}" ${RTXPT_RELIEF_INTERSECTION_DXC_FLAGS}
            -D PATH_TRACER_MODE=PT_REFERENCE -D PT_NEE_ENABLED=1 -D RTXPT_SKIP_STANDARD_OUTPUTS=1
            -D PT_ENABLE_RUSSIAN_ROULETTE=1 -D RELIEF_ALLOW_SMOOTH=1
            -Fo "${RTXPT_RELIEF_INTERSECTION_SPV}" "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_relief_intersection.hlsl"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${RTXPT_RELIEF_INTERSECTION_SPV}"
    DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES} ${RTXPT_SHADER_INCLUDES}
    VERBATIM
)
add_custom_command(
    OUTPUT "${RTXPT_RELIEF_INTERSECTION_COLUMNS_SPV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${RTXPT_RELIEF_INTERSECTION_DIR}"
    COMMAND "${DXC_EXECUTABLE}" ${RTXPT_RELIEF_INTERSECTION_DXC_FLAGS}
            -D PATH_TRACER_MODE=PT_REFERENCE -D PT_NEE_ENABLED=1 -D RTXPT_SKIP_STANDARD_OUTPUTS=1
            -D PT_ENABLE_RUSSIAN_ROULETTE=1 -D RELIEF_ALLOW_SMOOTH=0
            -Fo "${RTXPT_RELIEF_INTERSECTION_COLUMNS_SPV}" "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_relief_intersection.hlsl"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${RTXPT_RELIEF_INTERSECTION_COLUMNS_SPV}"
    DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES} ${RTXPT_SHADER_INCLUDES}
    VERBATIM
)

# RTXPT's compute passes (src/rtxpt): one SPIR-V module per entry point, named
# after it, compiled as RTXPT's ComputePipelineBaker compiles them at run time
# (Rtxpt/SampleCommon/ShaderCompilerUtils.cpp) with the macros its bakers give
# them, and embedded in rtxpt_spv.hpp.
set(RTXPT_COMPUTE_SPV_DIR "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt")
set(RTXPT_COMPUTE_DXC_FLAGS
    -O3 -enable-16bit-types -T cs_6_6 -D RTXPT_SHADER_DEBUG=0
    -I "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders" -I "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/include"
    -I "${RADSER2_RTXPT_SDK_ROOT}/External"
    -D TARGET_VULKAN -D SPIRV -spirv -fspv-target-env=vulkan1.2
    -fspv-extension=SPV_EXT_descriptor_indexing -fspv-extension=KHR
    -fvk-s-shift 128 0 -fvk-t-shift 0 0 -fvk-b-shift 256 0 -fvk-u-shift 384 0)
set(RTXPT_COMPUTE_SPV_NAMES "")
set(RTXPT_COMPUTE_SPVS "")
function(rtxpt_compute_spv NAME SOURCE ENTRY)
    cmake_parse_arguments(PARSE_ARGV 3 ARG "" "" "FLAGS;DEPENDS")
    set(OUTPUT "${RTXPT_COMPUTE_SPV_DIR}/${NAME}.spv")
    add_custom_command(
        OUTPUT "${OUTPUT}"
        COMMAND "${CMAKE_COMMAND}" -E make_directory "${RTXPT_COMPUTE_SPV_DIR}"
        COMMAND "${DXC_EXECUTABLE}" ${RTXPT_COMPUTE_DXC_FLAGS} -E ${ENTRY} ${ARG_FLAGS} -Fo "${OUTPUT}" "${SOURCE}"
        COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.2 "${OUTPUT}"
        DEPENDS "${SOURCE}" ${RTXPT_SHADER_INCLUDES} ${ARG_DEPENDS}
        VERBATIM
    )
    set(RTXPT_COMPUTE_SPV_NAMES ${RTXPT_COMPUTE_SPV_NAMES} ${NAME} PARENT_SCOPE)
    set(RTXPT_COMPUTE_SPVS ${RTXPT_COMPUTE_SPVS} "${OUTPUT}" PARENT_SCOPE)
endfunction()
# NEE-AT's baker (src/rtxpt/lights_baker.h): RTXPT's own passes.
foreach(ENTRY
        EnvLightsBackupPast EnvLightsSubdivideBase EnvLightsSubdivideBoost
        EnvLightsFillLookupMap EnvLightsMapPastToCurrent ClearFeedbackHistory
        ProcessFeedbackHistoryP1a ProcessFeedbackHistoryP1b ProcessFeedbackHistoryP2 ProcessFeedbackHistoryP3
        ProcessFeedbackHistoryPreFilterA ProcessFeedbackHistoryPreFilterB
        ProcessClusters ComputeProxyCounts CreateProxyJobs ExecuteProxyJobs)
    rtxpt_compute_spv(${ENTRY} "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders/Libraries/LightsBaker/LightsBaker.hlsl" ${ENTRY}
        FLAGS -D NEEAT_QUALITY_PRESET=0)
endforeach()
# Its proxies' baseline offsets over a wide group, in place of its
# ComputeProxyBaselineOffsets' 32 threads (shaders/rtxpt/minecraft_proxy_offsets.hlsl).
rtxpt_compute_spv(ScanProxyBaselineOffsets "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_proxy_offsets.hlsl"
    ScanProxyBaselineOffsets FLAGS -D NEEAT_QUALITY_PRESET=0)
# Its feedback history pass P0 with each wave's counts added once a light,
# in place of an atomic a pixel (shaders/rtxpt/minecraft_feedback_p0.hlsl).
rtxpt_compute_spv(ProcessFeedbackHistoryP0Matched "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_feedback_p0.hlsl"
    ProcessFeedbackHistoryP0Matched FLAGS -D NEEAT_QUALITY_PRESET=0)
# Its light weights a light a thread, in place of its ComputeWeights' 32 in a
# row (shaders/rtxpt/minecraft_weights.hlsl).
rtxpt_compute_spv(ComputeWeightsWide "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_weights.hlsl"
    ComputeWeightsWide FLAGS -D NEEAT_QUALITY_PRESET=0)
# Minecraft's emitters as its triangle lights, in place of its
# BakeEmissiveTriangles (shaders/rtxpt/minecraft_emitters.hlsl).
rtxpt_compute_spv(BakeMinecraftEmitters "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_emitters.hlsl" BakeMinecraftEmitters
    FLAGS -D NEEAT_QUALITY_PRESET=0 -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
# The environment map's importance map and the mip chain of it, by Donut's
# pass with its stores bounded (shaders/rtxpt/mipmapgen_cs.hlsl;
# src/rtxpt/env_map_importance.h). Their storage images take the formats of
# the textures bound, R32F and RGBA16F, which a float4 image's inferred
# Rgba32f would not match.
rtxpt_compute_spv(BuildMIPDescentImportanceMapCS
    "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Lighting/Distant/EnvMapImportanceSamplingBaker.hlsl" BuildMIPDescentImportanceMapCS
    FLAGS -fspv-use-unknown-image-format)
rtxpt_compute_spv(MipMapGenColor "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/mipmapgen_cs.hlsl" main
    FLAGS -D MODE=0 -fspv-use-unknown-image-format -fspv-entrypoint-name=MipMapGenColor)
# The DLSS-RR guides of the real-time passes and the filter of their
# specular hit distances before them, over the path tracer's own bindings
# (shaders/rtxpt/minecraft_denoising_guides.hlsl), as RTXPT compiles its
# guides baker: outside the path tracer's passes.
rtxpt_compute_spv(MinecraftDLSSRRGuides "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_denoising_guides.hlsl"
    PrepareDLSSRRGuides
    FLAGS ${RTXPT_PATH_TRACER_MACROS} -D PATH_TRACER_MODE=PT_REFERENCE -D NON_PATH_TRACING_PASS=1
          -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
rtxpt_compute_spv(MinecraftDenoiseSpecHitT "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_denoising_guides.hlsl"
    DenoiseSpecHitT
    FLAGS ${RTXPT_PATH_TRACER_MACROS} -D PATH_TRACER_MODE=PT_REFERENCE -D NON_PATH_TRACING_PASS=1
          -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
# The particle sheets the camera sees, in DLSS-RR's transparency layer after
# the guides, over the path tracer's bindings
# (shaders/rtxpt/minecraft_particle_sheets.hlsl).
rtxpt_compute_spv(MinecraftRain "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_particle_sheets.hlsl"
    ProjectRain
    FLAGS ${RTXPT_PATH_TRACER_MACROS} -D PATH_TRACER_MODE=PT_REFERENCE -D NON_PATH_TRACING_PASS=1
          -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
rtxpt_compute_spv(MinecraftParticleSheets "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_particle_sheets.hlsl"
    DrawParticleSheets
    FLAGS ${RTXPT_PATH_TRACER_MACROS} -D PATH_TRACER_MODE=PT_REFERENCE -D NON_PATH_TRACING_PASS=1
          -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
# SHaRC's resolve of its cache after its training, and its rescale when the
# pre-exposure moves, over the bridge's bindings
# (shaders/rtxpt/minecraft_sharc_resolve.hlsl).
rtxpt_compute_spv(MinecraftSharcResolve "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_sharc_resolve.hlsl" SharcResolve
    FLAGS -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
rtxpt_compute_spv(MinecraftSharcRescale "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_sharc_resolve.hlsl" SharcRescale
    FLAGS -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
# The map of the water around the camera, which the frame's rays read for
# its waves and its media: its survey, its pyramid and its fetch, its
# media's passes along x and z, and the water past its window; and the light
# the water scatters toward the camera under it at Ultra: the body's light,
# the froxels and their sums, over the path tracer's bindings
# (shaders/rtxpt/minecraft_water.hlsl).
foreach(ENTRY SurveyWaterMap BuildWaterMediaAlongX BuildWaterMediaAlongZ
        MeasureWaterPastWindow MeasureWaterSun ScatterWaterLight GatherWaterLight)
    rtxpt_compute_spv(Minecraft${ENTRY} "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_water.hlsl" ${ENTRY}
        FLAGS ${RTXPT_PATH_TRACER_MACROS} -D PATH_TRACER_MODE=PT_REFERENCE -D NON_PATH_TRACING_PASS=1
              -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
        DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
endforeach()
# The water's waves for the frame, made before the water's surface over push
# constants, and a storage image for the texels: the cascades' spectra, their
# inverse FFTs and the texels of the field's image's first level
# (shaders/rtxpt/minecraft_water_waves.hlsl, src/rtxpt/water_wave_field.h).
foreach(ENTRY WaterWavesSpectrum WaterWavesRows WaterWavesColumns WaterWavesTexels WaterWavesMips1To5 WaterWavesMips6To9)
    rtxpt_compute_spv(Minecraft${ENTRY} "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_water_waves.hlsl" ${ENTRY}
        FLAGS -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
        DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
endforeach()
# The water's surface about the camera, made before the TLAS over push
# constants alone: the mesh rays meet
# (shaders/rtxpt/minecraft_water_surface.hlsl, src/rtxpt/water_surface.h).
foreach(ENTRY WaterSurfaceColumns WaterSurfaceVertices)
    rtxpt_compute_spv(Minecraft${ENTRY} "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_water_surface.hlsl" ${ENTRY}
        FLAGS -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
        DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
endforeach()
# The relief of a section's block faces carved into geometry, made before the
# TLAS over push constants and the texture store's set: which faces it carves
# and how, their shells and the shells' boxes, and the section's own positions
# without them (shaders/rtxpt/minecraft_relief_surface.hlsl,
# src/rtxpt/relief_surface.h).
foreach(ENTRY ReliefPopulateHalo ReliefClassifyBlocks ReliefEmitShells ReliefFlatCopy)
    rtxpt_compute_spv(Minecraft${ENTRY} "${NATIVE_RENDERER_SHADER_DIR}/rtxpt/minecraft_relief_surface.hlsl" ${ENTRY}
        FLAGS -I "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
        DEPENDS ${RTXPT_MINECRAFT_BRIDGE_SOURCES})
endforeach()
# And the path tracer's libraries, which the renderer traces the frame with
# (src/rtxpt/rtxpt_frame.h).
list(APPEND RTXPT_COMPUTE_SPV_NAMES
    MinecraftPathTracer MinecraftPathTracerBuild MinecraftPathTracerFill MinecraftPathTracerFillSlim
    MinecraftPathTracerSharc MinecraftReliefIntersection MinecraftReliefIntersectionColumns)
list(APPEND RTXPT_COMPUTE_SPVS "${RTXPT_MINECRAFT_SPV}" "${RTXPT_MINECRAFT_BUILD_SPV}" "${RTXPT_MINECRAFT_FILL_SPV}"
    "${RTXPT_MINECRAFT_FILL_SLIM_SPV}" "${RTXPT_MINECRAFT_SHARC_SPV}" "${RTXPT_RELIEF_INTERSECTION_SPV}"
    "${RTXPT_RELIEF_INTERSECTION_COLUMNS_SPV}")
string(REPLACE ";" "," RTXPT_COMPUTE_SPV_NAME_LIST "${RTXPT_COMPUTE_SPV_NAMES}")
add_custom_command(
    OUTPUT "${NATIVE_RENDERER_GENERATED_DIR}/rtxpt_spv.hpp"
    COMMAND "${CMAKE_COMMAND}"
            "-DSPV_DIR=${RTXPT_COMPUTE_SPV_DIR}"
            "-DSPV_NAMES=${RTXPT_COMPUTE_SPV_NAME_LIST}"
            "-DOUTPUT_HEADER=${NATIVE_RENDERER_GENERATED_DIR}/rtxpt_spv.hpp"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/embed_rtxpt_spv.cmake"
    DEPENDS ${RTXPT_COMPUTE_SPVS}
            "${CMAKE_CURRENT_LIST_DIR}/cmake/embed_rtxpt_spv.cmake"
            "${CMAKE_CURRENT_LIST_DIR}/cmake/spv_text.cmake"
    VERBATIM
)
add_custom_target(rtxpt_shaders DEPENDS "${NATIVE_RENDERER_GENERATED_DIR}/rtxpt_spv.hpp")

# The CUDA kernels Spectra runs in place of DLSS Frame Generation's, built for
# SM 12.0 and kept as the cubins whose output was compared byte for byte with
# NVIDIA's (kernels/dlssg; tools/dlssg-kernels.py rebuilds them).
set(DLSSG_KERNELS_DIR "${CMAKE_CURRENT_LIST_DIR}/kernels/dlssg")
set(DLSSG_CUBINS
    "${DLSSG_KERNELS_DIR}/blend.cubin"
    "${DLSSG_KERNELS_DIR}/pull.cubin"
    "${DLSSG_KERNELS_DIR}/interm_scatter.cubin"
    "${DLSSG_KERNELS_DIR}/push_fine.cubin"
    "${DLSSG_KERNELS_DIR}/network.cubin")
add_custom_command(
    OUTPUT "${NATIVE_RENDERER_GENERATED_DIR}/dlssg_cubins.hpp"
    COMMAND "${CMAKE_COMMAND}"
            "-DBLEND_CUBIN=${DLSSG_KERNELS_DIR}/blend.cubin"
            "-DPULL_CUBIN=${DLSSG_KERNELS_DIR}/pull.cubin"
            "-DINTERM_SCATTER_CUBIN=${DLSSG_KERNELS_DIR}/interm_scatter.cubin"
            "-DPUSH_FINE_CUBIN=${DLSSG_KERNELS_DIR}/push_fine.cubin"
            "-DNETWORK_CUBIN=${DLSSG_KERNELS_DIR}/network.cubin"
            "-DOUTPUT_HEADER=${NATIVE_RENDERER_GENERATED_DIR}/dlssg_cubins.hpp"
            -P "${CMAKE_CURRENT_LIST_DIR}/cmake/embed_cubins.cmake"
    DEPENDS ${DLSSG_CUBINS}
            "${CMAKE_CURRENT_LIST_DIR}/cmake/embed_cubins.cmake"
            "${CMAKE_CURRENT_LIST_DIR}/cmake/spv_text.cmake"
    VERBATIM
)

add_custom_target(renderer_shaders DEPENDS
    "${NATIVE_RENDERER_GENERATED_DIR}/world_rt_spv.hpp"
    "${NATIVE_RENDERER_GENERATED_DIR}/dlssg_cubins.hpp"
    "${RTXPT_MINECRAFT_SPV}")

# Product sources are explicit. A recursive glob hides ownership mistakes and
# can silently pull a new executable or fixture into the renderer DLL. The
# manifest is checked against the domain directories by the source hygiene gate.
include("${CMAKE_CURRENT_LIST_DIR}/cmake/renderer_sources.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/cmake/mimalloc.cmake")

add_library(renderer_runtime SHARED
    src/renderer_runtime.cpp
    src/native_allocator.cpp
    ${NATIVE_RENDERER_DOMAIN_SOURCES}
)
add_dependencies(renderer_runtime renderer_shaders rtxpt_shaders)
if(MSVC)
    set_source_files_properties(src/native_allocator.cpp PROPERTIES COMPILE_OPTIONS /Zc:__cplusplus)
endif()

target_include_directories(renderer_runtime PRIVATE
    ${JNI_INCLUDE_DIRS}
    "${NATIVE_RENDERER_GENERATED_DIR}"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/stb"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
    "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
)
# RTXPT's constant buffer layout (SampleConstantBuffer.h), its bakers' shared
# headers and Donut's math types they are written in (src/rtxpt).
target_include_directories(renderer_runtime SYSTEM PRIVATE
    "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt"
    "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders"
    "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/include"
)
# d3d12 and dxgi: DXGI flip-model presentation (src/present/dxgi_presenter.cpp).
# bcrypt: CNG's SHA-256 of DLSS Frame Generation's kernel modules
# (src/present/dlssg_kernels.cpp).
# renderer_mimalloc: the DLL's operator new and delete (src/native_allocator.cpp).
# nvrhi and nvrhi_vk: RTXPT's GPU interface (cmake/rtxpt.cmake, src/rtxpt).
# nvrhi_vk is linked alone: its public VK_USE_PLATFORM_WIN32_KHR would bring
# <windows.h> and its near and far macros into every renderer source.
# version.lib: a DLL's release from its version resource (src/ngx/dlss_rr.cpp,
# dll_version), for NVIDIA's feature DLL and Streamline's interposer.
target_link_libraries(renderer_runtime PRIVATE Vulkan::Vulkan d3d12 dxgi bcrypt version renderer_mimalloc
    nvrhi $<LINK_ONLY:nvrhi_vk>)
# The one source that holds Vulkan-Hpp's dispatcher for NVRHI must lay it out
# as NVRHI's back end does, which compiles with the Win32 platform.
set_source_files_properties(src/rtxpt/rtxpt_device.cpp PROPERTIES COMPILE_DEFINITIONS VK_USE_PLATFORM_WIN32_KHR)
target_compile_features(renderer_runtime PRIVATE cxx_std_23)
target_compile_definitions(renderer_runtime PRIVATE
    WIN32_LEAN_AND_MEAN
    NOMINMAX
)
# The per-pixel GPU cost capture exists in dev builds alone (RADSER2_GPU_COST).
if(RADSER2_GPU_COST)
    target_sources(renderer_runtime PRIVATE src/diag/gpu_cost.cpp)
    target_compile_definitions(renderer_runtime PRIVATE RADSER2_GPU_COST=1)
endif()

if(MSVC)
    target_compile_options(renderer_runtime PRIVATE /utf-8 /W4 /permissive-)
    target_link_options(renderer_runtime PRIVATE $<$<CONFIG:Release>:/DEBUG>)
endif()

set_target_properties(renderer_runtime PROPERTIES
    OUTPUT_NAME "renderer_runtime"
    CXX_VISIBILITY_PRESET default
    VISIBILITY_INLINES_HIDDEN OFF
)
option(RADSER2_EMBED_DEV_SDK_PATHS "Embed local developer SDK fallback paths into the DLL" ON)
# A release build (tools/build.ps1 -Release) embeds no path of the machine
# that built it: no SDK fallback, and only the PDB's file name.
if(NOT RADSER2_EMBED_DEV_SDK_PATHS)
    # The player build supports NGX on NVIDIA only. Keep OpenRR in the development client.
    set_property(SOURCE src/seam/shared_device_jni.cpp src/ngx/openrr.cpp APPEND PROPERTY COMPILE_DEFINITIONS SPECTRA_PLAYER_BUILD=1)
endif()
if(MSVC AND NOT RADSER2_EMBED_DEV_SDK_PATHS)
    target_link_options(renderer_runtime PRIVATE "/PDBALTPATH:%_PDB%")
endif()
# Where `cmake --install` puts the DLL: the mod's resources for the
# development client, or a release build's own folder (tools/build.ps1
# -Release), which the release jar takes it from.
set(RADSER2_INSTALL_DIR "${NATIVE_RENDERER_MOD_DIR}/src/main/resources"
    CACHE PATH "Where cmake --install puts renderer_runtime.dll")
include("${CMAKE_CURRENT_LIST_DIR}/cmake/dlss.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/cmake/streamline.cmake")

# The Prague sky model's dataset (src/sky/prague_sky.h). It may not be
# redistributed, so the user puts it under .tmp/sdk/prague of the checkout;
# the environment's RADSER2_PRAGUE_DATASET overrides the path at run time.
set(_env_prague_dataset "$ENV{RADSER2_PRAGUE_DATASET}")
if(_env_prague_dataset)
    file(TO_CMAKE_PATH "${_env_prague_dataset}" _env_prague_dataset)
endif()
set(RADSER2_PRAGUE_DATASET "${_env_prague_dataset}"
    CACHE FILEPATH "The Prague sky model's dataset, PragueSkyModelGround.dat")
if(NOT RADSER2_PRAGUE_DATASET)
    set(_prague_dataset "${CMAKE_CURRENT_LIST_DIR}/../.tmp/sdk/prague/data/PragueSkyModelGround.dat")
    if(NOT EXISTS "${_prague_dataset}")
        # A worktree: the main checkout's .tmp.
        execute_process(
            COMMAND git rev-parse --path-format=absolute --git-common-dir
            WORKING_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}"
            OUTPUT_VARIABLE _git_common_dir
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(_git_common_dir)
            get_filename_component(_checkout "${_git_common_dir}" DIRECTORY)
            set(_prague_dataset "${_checkout}/.tmp/sdk/prague/data/PragueSkyModelGround.dat")
        endif()
    endif()
    if(EXISTS "${_prague_dataset}")
        get_filename_component(_prague_dataset "${_prague_dataset}" ABSOLUTE)
        set_property(CACHE RADSER2_PRAGUE_DATASET PROPERTY VALUE "${_prague_dataset}")
    endif()
endif()
if(RADSER2_PRAGUE_DATASET)
    file(TO_CMAKE_PATH "${RADSER2_PRAGUE_DATASET}" _prague_dataset_cmake)
    message(STATUS "Prague sky dataset: ${_prague_dataset_cmake}")
    if(RADSER2_EMBED_DEV_SDK_PATHS)
        set_source_files_properties(src/sky/prague_sky_gpu.cpp PROPERTIES
            COMPILE_DEFINITIONS "RADSER2_PRAGUE_DEFAULT_DATASET=\"${_prague_dataset_cmake}\"")
    endif()
else()
    message(STATUS "Prague sky dataset: not found; the sky omits what it needs")
endif()

enable_testing()

# Tests whose code holds a texture store (a store without uploads loads
# textures on the CPU alone): its sources and what they need, and stb's
# writer for the packs the tests write (src/tests/texture_pack_fixture.h).
set(NATIVE_TEXTURE_STORE_SOURCES
    src/texture/texture_store.cpp
    src/texture/texture_heap.cpp
    src/texture/texture_loader.cpp
    src/texture/relief_from_normals.cpp
    src/texture/texture_mips.cpp
    src/texture/texture_animation.cpp
    src/asset/properties_file.cpp
    src/asset/ctm_rules.cpp
    src/asset/png_image.cpp
    src/asset/resource_pack_stack.cpp
    src/asset/resource_pack_zip.cpp
    src/device/gpu_runtime.cpp
    src/device/gpu_runtime_timing.cpp
    src/device/gpu_runtime_transfer.cpp
)
function(radser2_test_texture_store target)
    target_sources(${target} PRIVATE ${NATIVE_TEXTURE_STORE_SOURCES})
    target_include_directories(${target} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb")
    target_link_libraries(${target} PRIVATE Vulkan::Vulkan)
endfunction()

add_executable(native_packet_validation_tests
    src/tests/packet_validation_tests.cpp
    src/seam/entity_frame_packet.cpp
    src/seam/particle_frame_packet.cpp
    src/seam/packet_validate.cpp
)

target_include_directories(native_packet_validation_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_compile_features(native_packet_validation_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_packet_validation_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_packet_validation_tests COMMAND native_packet_validation_tests)

add_executable(native_scene_residency_proxy_batch_tests
    src/tests/scene_residency_proxy_batch_tests.cpp
    src/scene_async/scene_residency_proxy_batch.cpp
    src/scene_async/scene_residency_proxy_batch_commit.cpp
    src/scene_async/scene_residency_proxy_batch_prepare.cpp
    src/scene_async/scene_residency_proxy_batch_submit.cpp
    src/scene_async/scene_residency_gpu_pool.cpp
    src/scene/geometry_payload_hash.cpp
    src/scene/gpu_hit_data.cpp
    src/scene/section_geometry.cpp
    src/scene/section_key.cpp
    src/scene/section_opacity_micromap.cpp
    src/scene/section_proxy_resources.cpp
    src/scene/light_tree.cpp
    src/material/cie_colour.cpp
    src/device/command_context.cpp
    src/device/gpu_runtime.cpp
    src/device/gpu_runtime_timing.cpp
    src/device/gpu_runtime_transfer.cpp
)

target_include_directories(native_scene_residency_proxy_batch_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_link_libraries(native_scene_residency_proxy_batch_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_scene_residency_proxy_batch_tests PRIVATE cxx_std_23)
target_compile_definitions(native_scene_residency_proxy_batch_tests PRIVATE NATIVE_RENDERER_TESTING=1)

if(MSVC)
    target_compile_options(native_scene_residency_proxy_batch_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

radser2_test_texture_store(native_scene_residency_proxy_batch_tests)
add_test(NAME native_scene_residency_proxy_batch_tests COMMAND native_scene_residency_proxy_batch_tests)

add_executable(native_device_memory_budget_tests
    src/tests/device_memory_budget_tests.cpp
    src/device/memory_budget.cpp
)

target_include_directories(native_device_memory_budget_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_link_libraries(native_device_memory_budget_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_device_memory_budget_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_device_memory_budget_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_device_memory_budget_tests COMMAND native_device_memory_budget_tests)

add_executable(native_section_residency_coverage_tests
    src/tests/section_residency_coverage_tests.cpp
    src/scene/section_residency_coverage.cpp
)

target_include_directories(native_section_residency_coverage_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_link_libraries(native_section_residency_coverage_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_section_residency_coverage_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_section_residency_coverage_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_section_residency_coverage_tests COMMAND native_section_residency_coverage_tests)

add_executable(native_scene_residency_gpu_pool_tests
    src/tests/scene_residency_gpu_pool_tests.cpp
    src/scene_async/scene_residency_gpu_pool.cpp
    src/device/command_context.cpp
    src/device/gpu_runtime.cpp
    src/device/gpu_runtime_timing.cpp
    src/device/gpu_runtime_transfer.cpp
)

target_include_directories(native_scene_residency_gpu_pool_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_link_libraries(native_scene_residency_gpu_pool_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_scene_residency_gpu_pool_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_scene_residency_gpu_pool_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_scene_residency_gpu_pool_tests COMMAND native_scene_residency_gpu_pool_tests)

add_executable(native_section_geometry_tests
    src/tests/section_geometry_tests.cpp
    src/asset/model_geometry.cpp
    src/scene/section_geometry.cpp
)

target_include_directories(native_section_geometry_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_compile_features(native_section_geometry_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_section_geometry_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_section_geometry_tests COMMAND native_section_geometry_tests)

add_executable(native_section_proxy_resource_tests
    src/tests/section_proxy_resource_tests.cpp
    src/scene/geometry_payload_hash.cpp
    src/scene/gpu_hit_data.cpp
    src/scene/section_geometry.cpp
    src/scene/section_key.cpp
    src/scene/section_opacity_micromap.cpp
    src/scene/section_proxy_resources.cpp
    src/scene/light_tree.cpp
    src/material/cie_colour.cpp
    src/scene/section_store.cpp
)

target_include_directories(native_section_proxy_resource_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_link_libraries(native_section_proxy_resource_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_section_proxy_resource_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_section_proxy_resource_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

radser2_test_texture_store(native_section_proxy_resource_tests)
add_test(NAME native_section_proxy_resource_tests COMMAND native_section_proxy_resource_tests)

add_executable(native_section_proxy_lifecycle_tests
    src/tests/section_proxy_lifecycle_tests.cpp
    src/scene/section_admission_status.cpp
    src/scene/camera_basis.cpp
    src/scene/emitter_manifest.cpp
    src/scene/geometry_payload_hash.cpp
    src/scene/gpu_hit_data.cpp
    src/scene/scene.cpp
    src/scene/section_proxy_admission.cpp
    src/scene/section_proxy_index.cpp
    src/scene/section_proxy_lifecycle.cpp
    src/scene/section_proxy_publication.cpp
    src/scene/section_proxy_staging.cpp
    src/scene/section_proxy_store.cpp
    src/scene/section_opacity_micromap.cpp
    src/scene/section_proxy_resources.cpp
    src/scene/light_tree.cpp
    src/material/cie_colour.cpp
    src/scene/section_residency_coverage.cpp
    src/scene/section_geometry.cpp
    src/scene/section_key.cpp
    src/scene/section_store.cpp
    src/seam/packet_text.cpp
)

target_include_directories(native_section_proxy_lifecycle_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_link_libraries(native_section_proxy_lifecycle_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_section_proxy_lifecycle_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_section_proxy_lifecycle_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

radser2_test_texture_store(native_section_proxy_lifecycle_tests)
add_test(NAME native_section_proxy_lifecycle_tests COMMAND native_section_proxy_lifecycle_tests)

add_executable(native_committed_scene_generation_tests
    src/tests/committed_scene_generation_tests.cpp
    src/scene/committed_scene_generation.cpp
    src/scene/gpu_hit_data.cpp
)

target_include_directories(native_committed_scene_generation_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_link_libraries(native_committed_scene_generation_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_committed_scene_generation_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_committed_scene_generation_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_committed_scene_generation_tests COMMAND native_committed_scene_generation_tests)

add_executable(native_scene_frame_root_tests
    src/tests/scene_frame_root_tests.cpp
    src/scene/committed_scene_generation.cpp
    src/scene/scene_frame_descriptor_projection.cpp
    src/scene/scene_frame_root.cpp
)

target_include_directories(native_scene_frame_root_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_link_libraries(native_scene_frame_root_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_scene_frame_root_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_scene_frame_root_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_scene_frame_root_tests COMMAND native_scene_frame_root_tests)

add_executable(native_section_authority_tests
    src/tests/section_authority_tests.cpp
    src/scene/section_authority.cpp
)

target_include_directories(native_section_authority_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_compile_features(native_section_authority_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_section_authority_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_section_authority_tests COMMAND native_section_authority_tests)

add_executable(native_section_compile_journal_tests
    src/tests/section_compile_journal_tests.cpp
    src/scene_async/section_compile_journal.cpp
    src/scene_async/section_compile_journal_publication.cpp
    src/scene_async/section_compile_journal_claim.cpp
    src/scene_async/section_compile_journal_snapshot.cpp
)

target_include_directories(native_section_compile_journal_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_compile_features(native_section_compile_journal_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_section_compile_journal_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_section_compile_journal_tests COMMAND native_section_compile_journal_tests)

add_executable(native_section_compile_retry_tests
    src/tests/section_compile_retry_tests.cpp
    src/scene_async/section_compile_journal.cpp
    src/scene_async/section_compile_journal_publication.cpp
    src/scene_async/section_compile_journal_claim.cpp
    src/scene_async/section_compile_journal_snapshot.cpp
    src/scene_async/section_palette_ready_queue.cpp
    src/scene_async/section_palette_ready_queue_prune.cpp
    src/scene_async/section_palette_ready_queue_requeue.cpp
    src/scene_async/section_palette_ready_reservation.cpp
)
target_include_directories(native_section_compile_retry_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include")
target_compile_features(native_section_compile_retry_tests PRIVATE cxx_std_23)
if(MSVC)
    target_compile_options(native_section_compile_retry_tests PRIVATE /utf-8 /W4 /permissive-)
endif()
add_test(NAME native_section_compile_retry_tests COMMAND native_section_compile_retry_tests)
set_tests_properties(native_section_compile_retry_tests PROPERTIES TIMEOUT 10)

add_executable(native_section_ready_publication_tests
    src/tests/section_ready_publication_tests.cpp
    src/scene_async/section_compile_journal.cpp
    src/scene_async/section_compile_journal_publication.cpp
    src/scene_async/section_compile_journal_claim.cpp
    src/scene_async/section_compile_journal_snapshot.cpp
    src/scene_async/section_palette_ready_queue.cpp
    src/scene_async/section_palette_ready_queue_prune.cpp
    src/scene_async/section_palette_ready_queue_requeue.cpp
    src/scene_async/section_palette_ready_reservation.cpp
)
target_include_directories(native_section_ready_publication_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include")
target_compile_features(native_section_ready_publication_tests PRIVATE cxx_std_23)
if(MSVC)
    target_compile_options(native_section_ready_publication_tests PRIVATE /utf-8 /W4 /permissive-)
endif()
add_test(NAME native_section_ready_publication_tests COMMAND native_section_ready_publication_tests)
set_tests_properties(native_section_ready_publication_tests PROPERTIES TIMEOUT 10)

add_executable(native_scene_residency_worker_tests
    src/tests/scene_residency_worker_tests.cpp
    src/scene_async/scene_residency_worker.cpp
    src/diag/thread_cpu.cpp
)

target_include_directories(native_scene_residency_worker_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_link_libraries(native_scene_residency_worker_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_scene_residency_worker_tests PRIVATE cxx_std_23)
target_compile_definitions(native_scene_residency_worker_tests PRIVATE NATIVE_RENDERER_TESTING=1)

if(MSVC)
    target_compile_options(native_scene_residency_worker_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_scene_residency_worker_tests COMMAND native_scene_residency_worker_tests)

add_executable(native_section_palette_ready_queue_tests
    src/tests/section_palette_ready_queue_tests.cpp
    src/scene_async/section_palette_ready_queue.cpp
    src/scene_async/section_palette_ready_queue_prune.cpp
    src/scene_async/section_palette_ready_queue_requeue.cpp
    src/scene_async/section_palette_ready_reservation.cpp
)

target_include_directories(native_section_palette_ready_queue_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_compile_features(native_section_palette_ready_queue_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_section_palette_ready_queue_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_section_palette_ready_queue_tests COMMAND native_section_palette_ready_queue_tests)

add_executable(native_glare_plan_tests
    src/tests/glare_plan_tests.cpp
    src/frame/world_rt_glare.cpp
)

target_include_directories(native_glare_plan_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_compile_features(native_glare_plan_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_glare_plan_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_glare_plan_tests COMMAND native_glare_plan_tests)

# RTXPT's StandardBSDF on the GPU (src/tests/rtxpt_bsdf_tests.cpp): the probe
# compiled with the path tracer's own flags (Rtxpt/SampleCommon/
# ShaderCompilerUtils.cpp) and run through NVRHI on a device of the test's own.
set(RTXPT_BSDF_PROBE_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt_bsdf_probe.cs.spv")
file(GLOB_RECURSE RTXPT_PATH_TRACER_INCLUDES CONFIGURE_DEPENDS
    "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders/PathTracer/*.h"
    "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders/PathTracer/*.hlsli")
add_custom_command(
    OUTPUT "${RTXPT_BSDF_PROBE_SPV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders"
    COMMAND "${DXC_EXECUTABLE}" -O3 -enable-16bit-types -T cs_6_6 -E main
            -D RTXPT_SHADER_DEBUG=0 -D RTXPT_LP_TYPES_USE_16BIT_PRECISION=0 -D ActiveBSDF=StandardBSDF
            -I "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders" -I "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/include"
            -I "${RADSER2_RTXPT_SDK_ROOT}/External"
            -D TARGET_VULKAN -D SPIRV -spirv -fspv-target-env=vulkan1.2
            -fspv-extension=SPV_EXT_descriptor_indexing -fspv-extension=KHR
            -fvk-s-shift 128 0 -fvk-t-shift 0 0 -fvk-b-shift 256 0 -fvk-u-shift 384 0
            -Fo "${RTXPT_BSDF_PROBE_SPV}" "${CMAKE_CURRENT_LIST_DIR}/src/tests/rtxpt_bsdf_probe.hlsl"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.2 "${RTXPT_BSDF_PROBE_SPV}"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/src/tests/rtxpt_bsdf_probe.hlsl" ${RTXPT_PATH_TRACER_INCLUDES}
    VERBATIM
)
add_custom_target(native_rtxpt_bsdf_probe DEPENDS "${RTXPT_BSDF_PROBE_SPV}")

add_executable(native_rtxpt_bsdf_tests
    src/tests/rtxpt_bsdf_tests.cpp
    src/tests/rtxpt_test_device.cpp
    src/rtxpt/rtxpt_device.cpp
)
add_dependencies(native_rtxpt_bsdf_tests native_rtxpt_bsdf_probe)
target_include_directories(native_rtxpt_bsdf_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_link_libraries(native_rtxpt_bsdf_tests PRIVATE Vulkan::Vulkan nvrhi $<LINK_ONLY:nvrhi_vk>)
target_compile_features(native_rtxpt_bsdf_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_rtxpt_bsdf_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_rtxpt_bsdf_tests COMMAND native_rtxpt_bsdf_tests "${RTXPT_BSDF_PROBE_SPV}")
set_tests_properties(native_rtxpt_bsdf_tests PROPERTIES TIMEOUT 60)

# RTXPT's reference path tracer over the Minecraft bridge, offline
# (src/tests/rtxpt_path_tests.cpp): the game's library, and the game's
# library without next-event estimation, run through NVRHI on a device of
# the test's own over scenes the renderer's packers build, with NEE-AT's
# lights baked by RTXPT's passes.
set(RTXPT_MINECRAFT_BSDF_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/rtxpt_minecraft_bsdf.spv")
rtxpt_path_tracer_spv("${RTXPT_MINECRAFT_BSDF_SPV}"
    -D PATH_TRACER_MODE=PT_REFERENCE -D PT_NEE_ENABLED=0 -D RTXPT_SKIP_STANDARD_OUTPUTS=1
    -D PT_ENABLE_RUSSIAN_ROULETTE=1)
add_custom_target(native_rtxpt_minecraft_bsdf DEPENDS "${RTXPT_MINECRAFT_BSDF_SPV}")

add_executable(native_rtxpt_path_tests
    src/tests/rtxpt_path_tests.cpp
    src/tests/rtxpt_test_device.cpp
    src/rtxpt/env_map_importance.cpp
    src/rtxpt/lights_baker.cpp
    src/rtxpt/relief_surface.cpp
    src/rtxpt/rtxpt_compute.cpp
    src/rtxpt/rtxpt_device.cpp
    src/rtxpt/rtxpt_frame.cpp
    src/scene/gpu_hit_data.cpp
    src/device/gpu_allocator.cpp
    src/device/gpu_runtime.cpp
    src/device/gpu_runtime_timing.cpp
    src/device/gpu_runtime_transfer.cpp
    src/diag/thread_cpu.cpp
    src/frame/frame_retire_queue.cpp
    src/frame/world_rt_scene_selection.cpp
    src/frame/world_rt_tlas.cpp
    src/texture/texture_heap.cpp
    src/texture/texture_mips.cpp
)
add_dependencies(native_rtxpt_path_tests native_rtxpt_minecraft_bsdf renderer_shaders rtxpt_shaders)
target_include_directories(native_rtxpt_path_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
    "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    "${NATIVE_RENDERER_GENERATED_DIR}"
)
# RTXPT's constant buffer layout (SampleConstantBuffer.h), its bakers' shared
# headers and Donut's math types they are written in, as RTXPT's sample
# includes them.
target_include_directories(native_rtxpt_path_tests SYSTEM PRIVATE
    "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt"
    "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders"
    "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/include"
)
target_link_libraries(native_rtxpt_path_tests PRIVATE Vulkan::Vulkan nvrhi $<LINK_ONLY:nvrhi_vk>)
target_compile_features(native_rtxpt_path_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_rtxpt_path_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_rtxpt_path_tests
    COMMAND native_rtxpt_path_tests "${RTXPT_MINECRAFT_BSDF_SPV}" "${RTXPT_MINECRAFT_SPV}")
set_tests_properties(native_rtxpt_path_tests PROPERTIES TIMEOUT 120)

# The water's field of waves on a device of the test's own
# (src/tests/water_wave_field_tests.cpp, src/rtxpt/water_wave_field.h).
add_executable(native_water_wave_field_tests
    src/tests/water_wave_field_tests.cpp
    src/tests/rtxpt_test_device.cpp
    src/rtxpt/rtxpt_device.cpp
    src/rtxpt/water_wave_field.cpp
    src/frame/water_waves.cpp
    src/device/gpu_allocator.cpp
    src/device/gpu_runtime.cpp
    src/device/gpu_runtime_timing.cpp
    src/device/gpu_runtime_transfer.cpp
)
add_dependencies(native_water_wave_field_tests rtxpt_shaders)
target_include_directories(native_water_wave_field_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
    "${NATIVE_RENDERER_SHADER_DIR}/rtxpt"
    "${NATIVE_RENDERER_GENERATED_DIR}"
)
target_include_directories(native_water_wave_field_tests SYSTEM PRIVATE
    "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/include"
)
target_link_libraries(native_water_wave_field_tests PRIVATE Vulkan::Vulkan nvrhi $<LINK_ONLY:nvrhi_vk>)
target_compile_features(native_water_wave_field_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_water_wave_field_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_water_wave_field_tests COMMAND native_water_wave_field_tests)
set_tests_properties(native_water_wave_field_tests PROPERTIES TIMEOUT 60)

add_executable(native_frame_retire_queue_tests
    src/tests/frame_retire_queue_tests.cpp
    src/frame/frame_retire_queue.cpp
    src/diag/thread_cpu.cpp
)

target_include_directories(native_frame_retire_queue_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_link_libraries(native_frame_retire_queue_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_frame_retire_queue_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_frame_retire_queue_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_frame_retire_queue_tests COMMAND native_frame_retire_queue_tests)

add_executable(native_world_rt_frame_contract_tests
    src/tests/world_rt_frame_contract_tests.cpp
    src/device/gpu_runtime.cpp
    src/frame/world_rt_descriptor_backend.cpp
    src/frame/world_rt_clouds.cpp
    src/frame/world_rt_descriptor_cache.cpp
    src/frame/world_rt_frame_constants.cpp
    src/frame/world_rt_frame_graph.cpp
    src/frame/world_rt_frame_resource_pool.cpp
    src/frame/world_rt_frame_resources.cpp
    src/frame/world_rt_sky.cpp
    src/material/black_body_emitters.cpp
    src/material/cie_colour.cpp
    src/scene/camera_basis.cpp
    src/sky/celestial.cpp
    src/sky/prague_sky.cpp
    src/sky/solar_spectrum.cpp
)

target_include_directories(native_world_rt_frame_contract_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_link_libraries(native_world_rt_frame_contract_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_world_rt_frame_contract_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_world_rt_frame_contract_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_world_rt_frame_contract_tests COMMAND native_world_rt_frame_contract_tests)

# The Prague sky model's reference implementation (third_party/pragueskymodel),
# built only to check src/sky/prague_sky.cpp against it.
add_library(native_prague_sky_reference STATIC
    third_party/pragueskymodel/PragueSkyModel.cpp
)
target_compile_features(native_prague_sky_reference PRIVATE cxx_std_23)
target_compile_definitions(native_prague_sky_reference PRIVATE _CRT_SECURE_NO_WARNINGS)

if(MSVC)
    # C4267: the reference stores sizes in ints.
    target_compile_options(native_prague_sky_reference PRIVATE /utf-8 /W3 /wd4267)
endif()

add_executable(native_prague_sky_tests
    src/tests/prague_sky_tests.cpp
    src/sky/prague_sky.cpp
)

target_include_directories(native_prague_sky_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/pragueskymodel"
)
target_link_libraries(native_prague_sky_tests PRIVATE native_prague_sky_reference)
target_compile_features(native_prague_sky_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_prague_sky_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

# Without the dataset, which the user supplies, the test skips (77).
add_test(NAME native_prague_sky_tests COMMAND native_prague_sky_tests "${RADSER2_PRAGUE_DATASET}")
set_tests_properties(native_prague_sky_tests PROPERTIES SKIP_RETURN_CODE 77)

add_executable(native_chunk_publication_worker_tests
    src/tests/chunk_publication_worker_tests.cpp
    src/scene_async/chunk_publication_worker.cpp
    src/diag/thread_cpu.cpp
)

target_include_directories(native_chunk_publication_worker_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
)
target_compile_features(native_chunk_publication_worker_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_chunk_publication_worker_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_chunk_publication_worker_tests COMMAND native_chunk_publication_worker_tests)

set(NATIVE_WORLD_RT_FRAME_RESIDENCY_SUPPORT_SOURCES
    src/frame/world_rt_scene_selection.cpp
    src/scene/camera_basis.cpp
    src/diag/thread_cpu.cpp
    src/scene/geometry_payload_hash.cpp
    src/scene/gpu_hit_data.cpp
    src/scene/section_geometry.cpp
    src/scene/section_store.cpp
)

add_library(native_world_rt_frame_residency_test_support OBJECT
    ${NATIVE_WORLD_RT_FRAME_RESIDENCY_SUPPORT_SOURCES}
)
target_include_directories(native_world_rt_frame_residency_test_support PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_link_libraries(native_world_rt_frame_residency_test_support PRIVATE Vulkan::Vulkan)
target_compile_features(native_world_rt_frame_residency_test_support PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_world_rt_frame_residency_test_support PRIVATE /utf-8 /W4 /permissive-)
endif()

function(add_native_world_rt_frame_residency_test target source)
    add_executable(${target}
        ${source}
        $<TARGET_OBJECTS:native_world_rt_frame_residency_test_support>
    )

    target_include_directories(${target} PRIVATE
        "${CMAKE_CURRENT_LIST_DIR}/src"
        "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    )
    target_link_libraries(${target} PRIVATE Vulkan::Vulkan)
    target_compile_features(${target} PRIVATE cxx_std_23)

    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8 /W4 /permissive-)
    endif()

    add_test(NAME ${target} COMMAND ${target})
endfunction()

add_native_world_rt_frame_residency_test(
    native_gpu_hit_data_pack_tests
    src/tests/gpu_hit_data_pack_tests.cpp
)
add_executable(native_emitter_manifest_tests
    src/tests/emitter_manifest_tests.cpp
    src/scene/emitter_manifest.cpp
)

target_include_directories(native_emitter_manifest_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_link_libraries(native_emitter_manifest_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_emitter_manifest_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_emitter_manifest_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_emitter_manifest_tests COMMAND native_emitter_manifest_tests)

add_native_world_rt_frame_residency_test(
    native_world_rt_scene_selection_tests
    src/tests/world_rt_scene_selection_tests.cpp
)
# Asset pipeline (native/src/asset): resource-pack PNG reader + round-trip test.
add_executable(native_asset_png_tests
    src/tests/asset_png_tests.cpp
    src/asset/png_image.cpp
)

target_include_directories(native_asset_png_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/stb"
)
target_compile_features(native_asset_png_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_asset_png_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_asset_png_tests COMMAND native_asset_png_tests)

include("${CMAKE_CURRENT_LIST_DIR}/cmake/asset_block_model_tests.cmake")

# Asset pipeline (native/src/asset): blockstates/<block>.json variant/multipart select.
add_executable(native_asset_block_state_definition_tests
    src/tests/asset_block_state_definition_tests.cpp
    src/asset/block_state_definition.cpp
)

target_include_directories(native_asset_block_state_definition_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
)
target_compile_features(native_asset_block_state_definition_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_asset_block_state_definition_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_asset_block_state_definition_tests COMMAND native_asset_block_state_definition_tests)

# Asset pipeline (native/src/asset): resource-pack stack (model/blockstates/texture loader).
add_executable(native_asset_resource_pack_stack_tests
    src/tests/asset_resource_pack_stack_tests.cpp
    src/asset/png_image.cpp
    src/asset/resource_pack_stack.cpp
    src/asset/resource_pack_zip.cpp
)

target_include_directories(native_asset_resource_pack_stack_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/stb"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_compile_features(native_asset_resource_pack_stack_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_asset_resource_pack_stack_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

radser2_test_texture_store(native_asset_resource_pack_stack_tests)
add_test(NAME native_asset_resource_pack_stack_tests COMMAND native_asset_resource_pack_stack_tests)

# The lightning's channel and flicker (native/src/frame/world_rt_lightning.h).
add_executable(native_world_rt_lightning_tests
    src/tests/world_rt_lightning_tests.cpp
    src/frame/world_rt_lightning.cpp
)
target_include_directories(native_world_rt_lightning_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include")
target_compile_features(native_world_rt_lightning_tests PRIVATE cxx_std_23)
if(MSVC)
    target_compile_options(native_world_rt_lightning_tests PRIVATE /utf-8 /W4 /permissive-)
endif()
add_test(NAME native_world_rt_lightning_tests COMMAND native_world_rt_lightning_tests)

# The water's waves (native/src/frame/water_waves.h).
add_executable(native_water_waves_tests
    src/tests/water_waves_tests.cpp
    src/frame/water_waves.cpp
)
target_include_directories(native_water_waves_tests PRIVATE "${CMAKE_CURRENT_LIST_DIR}/src")
target_compile_features(native_water_waves_tests PRIVATE cxx_std_23)
if(MSVC)
    target_compile_options(native_water_waves_tests PRIVATE /utf-8 /W4 /permissive-)
endif()
add_test(NAME native_water_waves_tests COMMAND native_water_waves_tests)

# Texture store: .mcmeta animation and mip chains (native/src/texture).
add_executable(native_texture_store_tests
    src/tests/texture_store_tests.cpp
    src/texture/texture_animation.cpp
    src/texture/texture_mips.cpp
    src/texture/texture_loader.cpp
    src/texture/relief_from_normals.cpp
    src/asset/properties_file.cpp
    src/asset/png_image.cpp
    src/asset/resource_pack_stack.cpp
    src/asset/resource_pack_zip.cpp
)
target_include_directories(native_texture_store_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/third_party/stb"
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
)
target_compile_features(native_texture_store_tests PRIVATE cxx_std_23)
if(MSVC)
    target_compile_options(native_texture_store_tests PRIVATE /utf-8 /W4 /permissive-)
endif()
add_test(NAME native_texture_store_tests COMMAND native_texture_store_tests)


include("${CMAKE_CURRENT_LIST_DIR}/cmake/asset_model_geometry_tests.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/cmake/shared_device_tests.cmake")

# Terrain seam (native/src/seam, scene, mesh): LevelChunkSection decoding,
# the block store's neighbour rule and native biome tints.
add_executable(native_terrain_seam_tests
    src/tests/terrain_seam_tests.cpp
    src/seam/chunk_section_decoder.cpp
    src/scene/region_chunk_decoder.cpp
    src/scene/terrain_store.cpp
    src/scene_async/region_column_reader.cpp
    src/diag/thread_cpu.cpp
    src/asset/png_image.cpp
    src/mesh/biome_climate.cpp
    src/mesh/biome_tint_blend.cpp
)

target_include_directories(native_terrain_seam_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/stb"
)
target_compile_features(native_terrain_seam_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_terrain_seam_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_terrain_seam_tests COMMAND native_terrain_seam_tests)

# Asset-pipeline seam (native/src/seam): R2BlockStateRegistry decoder.
add_executable(native_block_state_registry_decoder_tests
    src/tests/block_state_registry_decoder_tests.cpp
    src/seam/block_state_registry_decoder.cpp
)

target_include_directories(native_block_state_registry_decoder_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_compile_features(native_block_state_registry_decoder_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_block_state_registry_decoder_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_block_state_registry_decoder_tests COMMAND native_block_state_registry_decoder_tests)

# Asset-pipeline seam (native/src/seam): R2SourceManifest decoder.
add_executable(native_source_manifest_decoder_tests
    src/tests/source_manifest_decoder_tests.cpp
    src/seam/source_manifest_decoder.cpp
)

target_include_directories(native_source_manifest_decoder_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
)
target_compile_features(native_source_manifest_decoder_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_source_manifest_decoder_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_source_manifest_decoder_tests COMMAND native_source_manifest_decoder_tests)

# Native mesher (native/src/mesh): decoded section -> world quads (joins seam + asset).
add_executable(native_section_mesher_tests
    src/tests/section_mesher_tests.cpp
    src/mesh/block_render_resolver.cpp
    src/mesh/section_biome_tint.cpp
    src/mesh/section_mesher.cpp
    src/material/black_body_emitters.cpp
    src/material/cie_colour.cpp
    src/mesh/section_fluid_mesher.cpp
    src/asset/model_geometry.cpp
    src/asset/block_model.cpp
    src/asset/block_state_definition.cpp
    src/seam/block_state_registry_decoder.cpp
)

target_include_directories(native_section_mesher_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
)
target_compile_features(native_section_mesher_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_section_mesher_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

radser2_test_texture_store(native_section_mesher_tests)
add_test(NAME native_section_mesher_tests COMMAND native_section_mesher_tests)

# Fluid surface mesher (native/src/mesh): water/lava block-state + level -> vanilla-style
# surface quads (corner-height averaging), independent of the seam decoder.
add_executable(native_section_fluid_mesher_tests
    src/tests/section_fluid_mesher_tests.cpp
    src/mesh/section_fluid_mesher.cpp
)

target_include_directories(native_section_fluid_mesher_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
)
target_compile_features(native_section_fluid_mesher_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_section_fluid_mesher_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_section_fluid_mesher_tests COMMAND native_section_fluid_mesher_tests)

add_executable(native_block_render_resolver_tests
    src/tests/block_render_resolver_tests.cpp
    src/mesh/block_render_resolver.cpp
    src/mesh/section_biome_tint.cpp
    src/mesh/section_mesher.cpp
    src/material/black_body_emitters.cpp
    src/material/cie_colour.cpp
    src/mesh/section_fluid_mesher.cpp
    src/asset/model_geometry.cpp
    src/asset/block_model.cpp
    src/asset/block_state_definition.cpp
    src/seam/block_state_registry_decoder.cpp
)

target_include_directories(native_block_render_resolver_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
)
target_compile_features(native_block_render_resolver_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_block_render_resolver_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

radser2_test_texture_store(native_block_render_resolver_tests)
add_test(NAME native_block_render_resolver_tests COMMAND native_block_render_resolver_tests)

# Palette section admission bridge (native/src/mesh): DecodedSection -> NativeSectionAdmission
# via the native mesher.
add_executable(native_palette_section_admission_tests
    src/tests/palette_section_admission_tests.cpp
    src/mesh/palette_section_admission.cpp
    src/mesh/palette_section_surface_preflight.cpp
    src/mesh/section_biome_tint.cpp
    src/mesh/section_mesher.cpp
    src/material/black_body_emitters.cpp
    src/material/cie_colour.cpp
    src/mesh/section_fluid_mesher.cpp
    src/mesh/block_render_resolver.cpp
    src/asset/model_geometry.cpp
    src/asset/block_model.cpp
    src/asset/block_state_definition.cpp
    src/asset/png_image.cpp
    src/asset/resource_pack_stack.cpp
    src/asset/resource_pack_zip.cpp
    src/seam/block_state_registry_decoder.cpp
    src/seam/packet_text.cpp
    src/scene/baked_section_geometry.cpp
    src/scene/emitter_manifest.cpp
    src/scene/section_geometry.cpp
    src/scene/geometry_payload_hash.cpp
    src/scene/section_admission_status.cpp
)

target_include_directories(native_palette_section_admission_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/stb"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
)
target_link_libraries(native_palette_section_admission_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_palette_section_admission_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_palette_section_admission_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

radser2_test_texture_store(native_palette_section_admission_tests)
add_test(NAME native_palette_section_admission_tests COMMAND native_palette_section_admission_tests)

# Strangler-fig graft (native/src/scene): BakedQuad[] -> CompiledSectionGeometryPayload
# so the new asset path reuses the existing GPU/BLAS/trace machinery.
add_executable(native_baked_section_geometry_tests
    src/tests/baked_section_geometry_tests.cpp
    src/asset/png_image.cpp
    src/asset/resource_pack_stack.cpp
    src/asset/resource_pack_zip.cpp
    src/scene/baked_section_geometry.cpp
    src/scene/emitter_manifest.cpp
    src/scene/section_geometry.cpp
    src/scene/geometry_payload_hash.cpp
)

target_include_directories(native_baked_section_geometry_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/../contracts/include"
    "${CMAKE_CURRENT_LIST_DIR}/third_party"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/stb"
)
target_link_libraries(native_baked_section_geometry_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_baked_section_geometry_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_baked_section_geometry_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

radser2_test_texture_store(native_baked_section_geometry_tests)
add_test(NAME native_baked_section_geometry_tests COMMAND native_baked_section_geometry_tests)

install(TARGETS renderer_runtime
    RUNTIME DESTINATION "${RADSER2_INSTALL_DIR}"
)

get_target_property(GPU_REVISION_TEST_SOURCES native_section_proxy_lifecycle_tests SOURCES)
list(FILTER GPU_REVISION_TEST_SOURCES EXCLUDE REGEX "section_proxy_lifecycle_tests.cpp$")
add_executable(native_section_gpu_revision_publication_tests
    src/tests/section_gpu_revision_publication_tests.cpp
    src/scene_async/section_compile_journal.cpp
    src/scene_async/section_compile_journal_claim.cpp
    src/scene_async/section_compile_journal_snapshot.cpp
    src/scene_async/section_compile_journal_publication.cpp
    src/scene_async/section_revision_publication.cpp
    src/scene_async/section_authority_transactions.cpp
    src/scene/committed_scene_generation.cpp
    ${GPU_REVISION_TEST_SOURCES}
)
target_include_directories(native_section_gpu_revision_publication_tests PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src" "${CMAKE_CURRENT_LIST_DIR}/../contracts/include")
target_link_libraries(native_section_gpu_revision_publication_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_section_gpu_revision_publication_tests PRIVATE cxx_std_23)
if(MSVC)
    target_compile_options(native_section_gpu_revision_publication_tests PRIVATE /utf-8 /W4 /permissive-)
endif()
radser2_test_texture_store(native_section_gpu_revision_publication_tests)
add_test(NAME native_section_gpu_revision_publication_tests COMMAND native_section_gpu_revision_publication_tests)
set_tests_properties(native_section_gpu_revision_publication_tests PROPERTIES TIMEOUT 10)

get_target_property(STATIC_INTENT_TEST_SOURCES native_palette_section_admission_tests SOURCES)
list(FILTER STATIC_INTENT_TEST_SOURCES EXCLUDE REGEX "palette_section_admission_tests.cpp$")
add_executable(native_section_static_render_intent_tests
    src/tests/section_static_render_intent_tests.cpp ${STATIC_INTENT_TEST_SOURCES})
target_include_directories(native_section_static_render_intent_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/../contracts/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb" "${CMAKE_CURRENT_SOURCE_DIR}/third_party")
target_link_libraries(native_section_static_render_intent_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_section_static_render_intent_tests PRIVATE cxx_std_23)
if(MSVC)
    target_compile_options(native_section_static_render_intent_tests PRIVATE /utf-8 /W4 /permissive-)
endif()
radser2_test_texture_store(native_section_static_render_intent_tests)
add_test(NAME native_section_static_render_intent_tests COMMAND native_section_static_render_intent_tests)

target_compile_definitions(native_block_render_resolver_tests PRIVATE
    RADSER2_FLUID_REFERENCE_PATH="${CMAKE_CURRENT_SOURCE_DIR}/src/tests/fixtures/minecraft-fluid.bin")

# relief_bench (src/bench/relief_bench.cpp): what carving block faces into
# texel columns costs a frame, standalone on a generated world. Not built by
# default: cmake --build build --config Release --target relief_bench
set(RELIEF_BENCH_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/bench/relief_bench.spv")
set(RELIEF_BENCH_INTERSECTION_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/bench/relief_bench_intersection.spv")
set(RELIEF_BENCH_SECONDARY_SPV "${CMAKE_CURRENT_BINARY_DIR}/shaders/bench/relief_bench_secondary.spv")
add_custom_command(
    OUTPUT "${RELIEF_BENCH_SPV}" "${RELIEF_BENCH_INTERSECTION_SPV}" "${RELIEF_BENCH_SECONDARY_SPV}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/shaders/bench"
    COMMAND "${DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -O3 -T lib_6_6
            -Fo "${RELIEF_BENCH_SPV}" "${CMAKE_CURRENT_LIST_DIR}/shaders/bench/relief_bench.hlsl"
    COMMAND "${DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -O3 -T lib_6_6 -D RELIEF_BENCH_INTERSECTION
            -Fo "${RELIEF_BENCH_INTERSECTION_SPV}" "${CMAKE_CURRENT_LIST_DIR}/shaders/bench/relief_bench.hlsl"
    COMMAND "${DXC_EXECUTABLE}" -spirv -fspv-target-env=vulkan1.3 -HV 2021 -O3 -T lib_6_6 -D RELIEF_BENCH_INTERSECTION
            -D RELIEF_BENCH_SECONDARY
            -Fo "${RELIEF_BENCH_SECONDARY_SPV}" "${CMAKE_CURRENT_LIST_DIR}/shaders/bench/relief_bench.hlsl"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${RELIEF_BENCH_SPV}"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${RELIEF_BENCH_INTERSECTION_SPV}"
    COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.3 "${RELIEF_BENCH_SECONDARY_SPV}"
    DEPENDS "${CMAKE_CURRENT_LIST_DIR}/shaders/bench/relief_bench.hlsl"
    VERBATIM
)
add_custom_target(relief_bench_shaders DEPENDS "${RELIEF_BENCH_SPV}" "${RELIEF_BENCH_INTERSECTION_SPV}"
                  "${RELIEF_BENCH_SECONDARY_SPV}")
add_executable(relief_bench EXCLUDE_FROM_ALL
    src/bench/relief_bench.cpp
    src/asset/png_image.cpp
)
add_dependencies(relief_bench relief_bench_shaders)
target_include_directories(relief_bench PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src"
    "${CMAKE_CURRENT_LIST_DIR}/third_party/stb")
target_compile_definitions(relief_bench PRIVATE
    RELIEF_BENCH_SPV="${RELIEF_BENCH_SPV}"
    RELIEF_BENCH_INTERSECTION_SPV="${RELIEF_BENCH_INTERSECTION_SPV}"
    RELIEF_BENCH_SECONDARY_SPV="${RELIEF_BENCH_SECONDARY_SPV}"
    RELIEF_BENCH_ROOT="${CMAKE_CURRENT_LIST_DIR}/.."
    RELIEF_BENCH_VIEWER="${CMAKE_CURRENT_LIST_DIR}/src/bench/relief_bench_viewer.html")
target_link_libraries(relief_bench PRIVATE Vulkan::Vulkan)
if(MSVC)
    target_compile_options(relief_bench PRIVATE /utf-8 /W4 /permissive-)
endif()
