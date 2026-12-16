# The C++ header of RTXPT's compute passes (src/rtxpt): each SPIR-V module in
# SPV_DIR named in SPV_NAMES (comma separated) as an aligned byte array of
# that name, in namespace rtxpt_shaders, written to OUTPUT_HEADER.
include("${CMAKE_CURRENT_LIST_DIR}/spv_text.cmake")

string(REPLACE "," ";" NAMES "${SPV_NAMES}")
set(TEXT "")
foreach(NAME IN LISTS NAMES)
    renderer_embed_spv("${SPV_DIR}/${NAME}.spv" "${NAME}" MODULE_TEXT)
    string(APPEND TEXT "${MODULE_TEXT}")
endforeach()

file(WRITE "${OUTPUT_HEADER}"
    "#pragma once\n#include <cstddef>\n#include <cstdint>\n\nnamespace rtxpt_shaders {\n\n${TEXT}} // namespace rtxpt_shaders\n")
