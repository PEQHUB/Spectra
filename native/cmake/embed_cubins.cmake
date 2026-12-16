# The CUDA kernels Spectra runs in place of DLSS Frame Generation's
# (kernels/dlssg, src/present/dlssg_kernels.cpp): each cubin a byte array in
# dlssg_cubins.hpp, aligned as the heap copies the lab loaded them from were.
include("${CMAKE_CURRENT_LIST_DIR}/spv_text.cmake")

renderer_embed_spv("${BLEND_CUBIN}" "dlssg_blend_cubin" BLEND_TEXT 16)
renderer_embed_spv("${PULL_CUBIN}" "dlssg_pull_cubin" PULL_TEXT 16)
renderer_embed_spv("${INTERM_SCATTER_CUBIN}" "dlssg_interm_scatter_cubin" INTERM_SCATTER_TEXT 16)
renderer_embed_spv("${PUSH_FINE_CUBIN}" "dlssg_push_fine_cubin" PUSH_FINE_TEXT 16)
renderer_embed_spv("${NETWORK_CUBIN}" "dlssg_network_cubin" NETWORK_TEXT 16)

file(WRITE "${OUTPUT_HEADER}" "#pragma once\n#include <cstddef>\n#include <cstdint>\n\nnamespace renderer_kernels {\n\n${BLEND_TEXT}${PULL_TEXT}${INTERM_SCATTER_TEXT}${PUSH_FINE_TEXT}${NETWORK_TEXT}} // namespace renderer_kernels\n")
