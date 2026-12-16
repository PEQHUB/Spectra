# RTX Path Tracing v1.9 (github.com/NVIDIA-RTX/RTXPT), the renderer's light
# transport core (GOAL.md, "Active goal"). Found by path, never copied into or
# committed to the repository: tools/fetch-rtxpt.ps1 puts it in the main
# checkout's .tmp/sdk/rtxpt with the submodules it pins. RADSER2_RTXPT_SDK_DIR
# defaults to the environment variable of that name, else <repo>/.tmp/sdk/rtxpt,
# else, in a worktree, the main checkout's (cmake/sdk_dir.cmake). Required.
include("${CMAKE_CURRENT_LIST_DIR}/sdk_dir.cmake")
radser2_sdk_dir(RADSER2_RTXPT_SDK_DIR RADSER2_RTXPT_SDK_DIR rtxpt Rtxpt/Shaders/PathTracer/PathTracer.hlsli
    "RTXPT checkout holding Rtxpt/ and External/ (tools/fetch-rtxpt.ps1)")
if(NOT EXISTS "${RADSER2_RTXPT_SDK_ROOT}/Rtxpt/Shaders/PathTracer/PathTracer.hlsli"
        OR NOT EXISTS "${RADSER2_RTXPT_SDK_ROOT}/External/Donut/nvrhi/CMakeLists.txt")
    message(FATAL_ERROR "RTXPT not found at ${RADSER2_RTXPT_SDK_ROOT}: run tools/fetch-rtxpt.ps1")
endif()
message(STATUS "RTXPT: ${RADSER2_RTXPT_SDK_ROOT}")

# NVRHI from RTXPT's pin, as static libraries with the Vulkan back end alone.
# Its Vulkan headers are the Vulkan SDK's (find_package(Vulkan), which the
# renderer already requires), so the configure fetches nothing.
set(NVRHI_WITH_VULKAN ON CACHE BOOL "" FORCE)
set(NVRHI_WITH_DX11 OFF CACHE BOOL "" FORCE)
set(NVRHI_WITH_DX12 OFF CACHE BOOL "" FORCE)
set(NVRHI_WITH_NVAPI OFF CACHE BOOL "" FORCE)
set(NVRHI_WITH_AFTERMATH OFF CACHE BOOL "" FORCE)
set(NVRHI_WITH_RTXMU OFF CACHE BOOL "" FORCE)
set(NVRHI_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(NVRHI_INSTALL OFF CACHE BOOL "" FORCE)
set(NVRHI_FETCH_VULKAN_HEADERS OFF CACHE BOOL "" FORCE)
add_subdirectory("${RADSER2_RTXPT_SDK_ROOT}/External/Donut/nvrhi" "${CMAKE_CURRENT_BINARY_DIR}/nvrhi" EXCLUDE_FROM_ALL)
