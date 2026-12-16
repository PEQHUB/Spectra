# Shared VkDevice create-info merge (native/src/device/shared_device.*).
add_executable(native_shared_device_tests
    src/tests/shared_device_tests.cpp
    src/device/shared_device.cpp
)

target_include_directories(native_shared_device_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_link_libraries(native_shared_device_tests PRIVATE Vulkan::Vulkan)
target_compile_features(native_shared_device_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_shared_device_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_shared_device_tests COMMAND native_shared_device_tests)
