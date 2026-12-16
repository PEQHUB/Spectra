# renderer_embed_spv(INPUT_PATH SYMBOL_NAME OUT_VAR [ALIGNMENT]): the C++ text
# of a SPIR-V file, or of another binary, a byte array aligned to ALIGNMENT
# bytes (4, a SPIR-V word, by default) and its size, for the generated headers
# (cmake/embed_spv.cmake, cmake/embed_rtxpt_spv.cmake, cmake/embed_cubins.cmake).
# One regular expression writes the bytes and one breaks the lines, 16 bytes
# each (CMake's expressions have no counted repeat): a loop over the bytes
# takes seconds a shader.
function(renderer_embed_spv INPUT_PATH SYMBOL_NAME OUT_VAR)
    set(ALIGNMENT 4)
    if(ARGC GREATER 3)
        set(ALIGNMENT "${ARGV3}")
    endif()
    file(READ "${INPUT_PATH}" HEX_CONTENT HEX)
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1, " BYTES "${HEX_CONTENT}")
    string(REPEAT "0x[0-9a-f][0-9a-f], " 16 LINE)
    string(REGEX REPLACE "(${LINE})" "\\1\n    " BYTES "${BYTES}")
    set(TEXT "alignas(${ALIGNMENT}) inline constexpr std::uint8_t ${SYMBOL_NAME}[] = {\n    ${BYTES}\n};\n")
    string(APPEND TEXT "inline constexpr std::size_t ${SYMBOL_NAME}_size = sizeof(${SYMBOL_NAME});\n\n")
    set(${OUT_VAR} "${TEXT}" PARENT_SCOPE)
endfunction()
