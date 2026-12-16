# Asset pipeline (native/src/asset): block-model parent-merge + #ref resolver.
add_executable(native_asset_block_model_tests
    src/tests/asset_block_model_tests.cpp
    src/asset/block_model.cpp
)

target_include_directories(native_asset_block_model_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/third_party"
)
target_compile_features(native_asset_block_model_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_asset_block_model_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_asset_block_model_tests COMMAND native_asset_block_model_tests)
set_tests_properties(native_asset_block_model_tests PROPERTIES TIMEOUT 10)

