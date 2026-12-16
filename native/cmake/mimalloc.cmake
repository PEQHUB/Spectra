# mimalloc (MIT, third_party/mimalloc, MIMALLOC_PINNED_TAG.txt), linked
# statically into the renderer DLL only. Built the way upstream's CMake builds
# its static library with MSVC: the single translation unit src/static.c,
# compiled as C++ for the C++ atomics, with upstream's release defaults.
set(NATIVE_RENDERER_MIMALLOC_DIR "${CMAKE_CURRENT_LIST_DIR}/../third_party/mimalloc")

add_library(renderer_mimalloc STATIC "${NATIVE_RENDERER_MIMALLOC_DIR}/src/static.c")
set_source_files_properties("${NATIVE_RENDERER_MIMALLOC_DIR}/src/static.c" PROPERTIES LANGUAGE CXX)
set_target_properties(renderer_mimalloc PROPERTIES CXX_STANDARD 17)
target_include_directories(renderer_mimalloc PUBLIC "${NATIVE_RENDERER_MIMALLOC_DIR}/include")
target_compile_definitions(renderer_mimalloc PRIVATE
    MI_STATIC_LIB
    $<$<NOT:$<CONFIG:Debug>>:MI_BUILD_RELEASE>
)
if(MSVC)
    target_compile_options(renderer_mimalloc PRIVATE /Zc:__cplusplus)
endif()
target_link_libraries(renderer_mimalloc PRIVATE psapi shell32 user32 advapi32 bcrypt)
