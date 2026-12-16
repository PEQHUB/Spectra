# Asset pipeline (native/src/asset): element faces -> world quads (geometry bake).
add_executable(native_asset_model_geometry_tests
    src/tests/asset_model_geometry_tests.cpp
    src/asset/model_geometry.cpp
)

target_include_directories(native_asset_model_geometry_tests PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_compile_features(native_asset_model_geometry_tests PRIVATE cxx_std_23)

if(MSVC)
    target_compile_options(native_asset_model_geometry_tests PRIVATE /utf-8 /W4 /permissive-)
endif()

add_test(NAME native_asset_model_geometry_tests COMMAND native_asset_model_geometry_tests
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/fixtures/minecraft-face-uv.bin"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/tests/fixtures/minecraft-model-application.bin")

