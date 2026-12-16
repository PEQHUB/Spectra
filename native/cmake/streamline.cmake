# NVIDIA Streamline SDK (DLSS Frame Generation, Reflex, PC Latency): found by
# path, never copied into or committed to the repository. The headers are MIT;
# the binaries (sl.*.dll, nvngx_dlssg.dll) are NVIDIA's and stay where the SDK
# puts them. RADSER2_STREAMLINE_SDK_DIR defaults to the environment variable of
# that name, else <repo>/.tmp/sdk/streamline-<release>, else, in a worktree,
# the main checkout's (cmake/sdk_dir.cmake). Without the SDK, or with another
# release, the presenter builds its absent path and reports Streamline as
# omitted: sdk-absent-at-build.
#
# The release, 2.14.16 (10-16), the latest: players download its DLLs
# (RuntimeFiles, streamline-sdk-v<release>.zip), and its DLSS-G 310.9.16 has
# every module present/dlssg_kernels.cpp replaces (2.14.1's 310.9.1 lacks one).
set(RADSER2_STREAMLINE_RELEASE 2.14.16)
include("${CMAKE_CURRENT_LIST_DIR}/sdk_dir.cmake")

# The release an SDK's sl_version.h names; empty without one.
function(radser2_streamline_release root out)
    set(release "")
    if(EXISTS "${root}/include/sl_version.h")
        file(STRINGS "${root}/include/sl_version.h" lines REGEX "^#define SL_VERSION_(MAJOR|MINOR|PATCH) ")
        if(lines MATCHES "SL_VERSION_MAJOR ([0-9]+).*SL_VERSION_MINOR ([0-9]+).*SL_VERSION_PATCH ([0-9]+)")
            set(release "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}.${CMAKE_MATCH_3}")
        endif()
    endif()
    set(${out} "${release}" PARENT_SCOPE)
endfunction()

radser2_sdk_dir(RADSER2_STREAMLINE_SDK_DIR RADSER2_STREAMLINE_SDK_DIR "streamline-${RADSER2_STREAMLINE_RELEASE}"
    include/sl.h "Streamline SDK root holding include/ and bin/x64/")
radser2_streamline_release("${RADSER2_STREAMLINE_SDK_ROOT}" found_release)
if(NOT found_release STREQUAL RADSER2_STREAMLINE_RELEASE)
    # A build directory configured with another release takes the default.
    unset(RADSER2_STREAMLINE_SDK_DIR CACHE)
    radser2_sdk_dir(RADSER2_STREAMLINE_SDK_DIR RADSER2_STREAMLINE_SDK_DIR "streamline-${RADSER2_STREAMLINE_RELEASE}"
        include/sl.h "Streamline SDK root holding include/ and bin/x64/")
    radser2_streamline_release("${RADSER2_STREAMLINE_SDK_ROOT}" found_release)
endif()

if(found_release STREQUAL RADSER2_STREAMLINE_RELEASE
    AND EXISTS "${RADSER2_STREAMLINE_SDK_ROOT}/include/sl_dlss_g.h")
    message(STATUS "Streamline SDK ${found_release}: ${RADSER2_STREAMLINE_SDK_ROOT}")
    target_include_directories(renderer_runtime SYSTEM PRIVATE "${RADSER2_STREAMLINE_SDK_ROOT}/include")
    # ProgrammingGuideManualHooking.md §1.1: sl.interposer.dll is loaded at run
    # time, never linked; sl_security.h checks its signature with WinVerifyTrust
    # and the CryptoAPI (ProgrammingGuide.md §2.1.1).
    target_link_libraries(renderer_runtime PRIVATE wintrust crypt32)
    # The directory holding sl.interposer.dll and its plugins when
    # RADSER2_STREAMLINE_DLL_DIR does not name another one at run time.
    target_compile_definitions(renderer_runtime PRIVATE RADSER2_STREAMLINE_SDK=1)
    if(RADSER2_EMBED_DEV_SDK_PATHS)
        target_compile_definitions(renderer_runtime PRIVATE
            "RADSER2_STREAMLINE_DEFAULT_DLL_DIR=\"${RADSER2_STREAMLINE_SDK_ROOT}/bin/x64\"")
    endif()
else()
    message(STATUS "Streamline SDK ${RADSER2_STREAMLINE_RELEASE} not found at ${RADSER2_STREAMLINE_SDK_ROOT}"
        " (found: '${found_release}'): frame generation and Reflex are omitted (sdk-absent-at-build)")
endif()
