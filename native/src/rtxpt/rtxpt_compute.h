#pragma once

#include <nvrhi/nvrhi.h>

#include <cstddef>
#include <cstdint>

namespace renderer::rtxpt {

// One of RTXPT's compute passes, made from its module in rtxpt_spv.hpp in
// place of the sample's ComputePipelineBaker, which compiles them at run
// time: the module's entry point over the binding layouts given.
struct ComputePass {
    nvrhi::ShaderHandle shader;
    nvrhi::ComputePipelineHandle pipeline;
};

// The pipeline is null when NVRHI cannot make it; NVRHI's callback says why.
ComputePass make_compute_pass(
    nvrhi::IDevice& device,
    const std::uint8_t* spirv,
    std::size_t size,
    const char* entry_point,
    const nvrhi::BindingLayoutVector& layouts);

// The pass over `bindings`, dispatched as ComputeShaderVariant::Dispatch
// does.
void dispatch(
    nvrhi::ICommandList& commands,
    const ComputePass& pass,
    const nvrhi::BindingSetVector& bindings,
    std::uint32_t groups_x,
    std::uint32_t groups_y = 1,
    std::uint32_t groups_z = 1);

}  // namespace renderer::rtxpt

// The pass of the module the build named after its entry point; `layouts`
// may be a braced list.
#define RTXPT_COMPUTE_PASS(device, entry_point, layouts) \
    ::renderer::rtxpt::make_compute_pass(                 \
        (device), ::rtxpt_shaders::entry_point, ::rtxpt_shaders::entry_point##_size, #entry_point, layouts)
