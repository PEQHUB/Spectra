#include "rtxpt/rtxpt_compute.h"

namespace renderer::rtxpt {

ComputePass make_compute_pass(
    nvrhi::IDevice& device,
    const std::uint8_t* spirv,
    const std::size_t size,
    const char* entry_point,
    const nvrhi::BindingLayoutVector& layouts) {
    ComputePass pass;
    nvrhi::ShaderDesc shader_desc;
    shader_desc.shaderType = nvrhi::ShaderType::Compute;
    shader_desc.debugName = entry_point;
    shader_desc.entryName = entry_point;
    pass.shader = device.createShader(shader_desc, spirv, size);
    if (!pass.shader) {
        return pass;
    }
    nvrhi::ComputePipelineDesc pipeline_desc;
    pipeline_desc.CS = pass.shader;
    pipeline_desc.bindingLayouts = layouts;
    pass.pipeline = device.createComputePipeline(pipeline_desc);
    return pass;
}

void dispatch(
    nvrhi::ICommandList& commands,
    const ComputePass& pass,
    const nvrhi::BindingSetVector& bindings,
    const std::uint32_t groups_x,
    const std::uint32_t groups_y,
    const std::uint32_t groups_z) {
    nvrhi::ComputeState state;
    state.pipeline = pass.pipeline;
    state.bindings = bindings;
    commands.setComputeState(state);
    commands.dispatch(groups_x, groups_y, groups_z);
}

}  // namespace renderer::rtxpt
