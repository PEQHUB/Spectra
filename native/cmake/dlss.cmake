# DLSS Ray Reconstruction SDK (GOAL.md G4 "SDKs"): found by path, never copied
# into or committed to the repository. RADSER2_DLSS_SDK_DIR defaults to the
# environment variable of that name, else <repo>/.tmp/sdk/dlss, else, in a
# worktree, the main checkout's .tmp/sdk/dlss (cmake/sdk_dir.cmake). Without
# the SDK the NGX module (src/ngx/dlss_rr.cpp) builds its absent path and
# reports Ray Reconstruction as omitted: sdk-absent-at-build.
include("${CMAKE_CURRENT_LIST_DIR}/sdk_dir.cmake")
radser2_sdk_dir(RADSER2_DLSS_SDK_DIR RADSER2_DLSS_SDK_DIR dlss include/nvsdk_ngx_vk.h
    "DLSS SDK root holding include/ and lib/Windows_x86_64/")

# PG §5.1.1: nvsdk_ngx_s.lib is the NGX library for the static CRT (/MT),
# which the renderer DLL uses. The SDK's GitHub release (v310.9.16) has it.
set(RADSER2_NGX_LIBRARY "${RADSER2_DLSS_SDK_ROOT}/lib/Windows_x86_64/x64/nvsdk_ngx_s.lib")
if(EXISTS "${RADSER2_DLSS_SDK_ROOT}/include/nvsdk_ngx_vk.h" AND EXISTS "${RADSER2_NGX_LIBRARY}")
    message(STATUS "DLSS SDK: ${RADSER2_DLSS_SDK_ROOT}")
    target_include_directories(renderer_runtime SYSTEM PRIVATE "${RADSER2_DLSS_SDK_ROOT}/include")
    target_link_libraries(renderer_runtime PRIVATE "${RADSER2_NGX_LIBRARY}")
    # The directory NGX searches for nvngx_dlssd.dll (RR §2.1) when
    # RADSER2_NGX_DLL_DIR does not name another one at run time.
    target_compile_definitions(renderer_runtime PRIVATE RADSER2_DLSS_SDK=1)
    if(RADSER2_EMBED_DEV_SDK_PATHS)
        target_compile_definitions(renderer_runtime PRIVATE
            "RADSER2_NGX_DEFAULT_DLL_DIR=\"${RADSER2_DLSS_SDK_ROOT}/lib/Windows_x86_64/rel\"")
    endif()
else()
    message(STATUS "DLSS SDK not found at ${RADSER2_DLSS_SDK_ROOT}: Ray Reconstruction is omitted (sdk-absent-at-build)")
endif()
