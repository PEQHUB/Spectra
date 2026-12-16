// Shader execution reordering for the paths' rays (VK_EXT_ray_tracing_
// invocation_reorder) through a hit object. RTXPT's PathTracerSample.hlsl
// on DirectX (SERUtils.hlsli: NVAPI's NvHitObject, DX's dx::HitObject)
// traces a ray query, makes the hit object from it, handles a miss inline
// and reorders the hits alone; here the hit object traces, and its hit or
// miss shader runs after the reorder. Our DXC (1.9.0.5347) lowers
// neither to SPIR-V: dx::HitObject needs shader model 6.9 and its SPIR-V
// lowering answers "TraceRay intrinsic function unimplemented", and it has no
// vk::HitObject. The three instructions the paths need are written here in
// DXC's inline SPIR-V instead, as glslang writes the GLSL trace's
// (hitObjectTraceRayEXT, reorderThreadEXT, hitObjectExecuteShaderEXT); the
// opcodes are SPIR-V's own (spirv.h, SPV_EXT_shader_invocation_reorder).
// The including file declares SceneBVH, PathPayload and PathState before it.

#ifndef MINECRAFT_REORDER_HLSLI
#define MINECRAFT_REORDER_HLSLI

namespace Reorder
{
    // OpTypeHitObjectEXT: an opaque type, which lives in the Private storage
    // class as the GLSL trace's hitObjectEXT does.
    typedef vk::SpirvOpaqueType<5313> HitObject;
    static HitObject g_hit;

    // OpHitObjectTraceRayEXT: the traversal alone, with its any-hit shaders.
    // The hit or miss shader waits for HitObjectExecuteShader.
    [[vk::ext_capability(5388)]]
    [[vk::ext_extension("SPV_EXT_shader_invocation_reorder")]]
    [[vk::ext_instruction(5316)]]
    void HitObjectTraceRay([[vk::ext_reference]] HitObject hit, RaytracingAccelerationStructure scene, uint rayFlags,
        uint cullMask, uint sbtOffset, uint sbtStride, uint missIndex, float3 origin, float tMin, float3 direction,
        float tMax, [[vk::ext_reference]] PathPayload payload);

    // OpReorderThreadWithHitObjectEXT: the device regroups the invocations by
    // their hit objects' shaders, then by the low `bits` bits of `hint`.
    [[vk::ext_capability(5388)]]
    [[vk::ext_extension("SPV_EXT_shader_invocation_reorder")]]
    [[vk::ext_instruction(5315)]]
    void ReorderThreadWithHitObject([[vk::ext_reference]] HitObject hit, uint hint, uint bits);

    // OpHitObjectExecuteShaderEXT: the hit object's closest-hit or miss
    // shader, on the payload.
    [[vk::ext_capability(5388)]]
    [[vk::ext_extension("SPV_EXT_shader_invocation_reorder")]]
    [[vk::ext_instruction(5319)]]
    void HitObjectExecuteShader([[vk::ext_reference]] HitObject hit, [[vk::ext_reference]] PathPayload payload);

#if RTXPT_SHARC_CONSUME
    // OpHitObjectIsHitEXT, and OpHitObjectGetRayTMaxEXT: a hit's distance
    // along its ray, as RayTmaxKHR is in its closest-hit shader.
    [[vk::ext_capability(5388)]]
    [[vk::ext_extension("SPV_EXT_shader_invocation_reorder")]]
    [[vk::ext_instruction(5351)]]
    bool HitObjectIsHit([[vk::ext_reference]] HitObject hit);

    [[vk::ext_capability(5388)]]
    [[vk::ext_extension("SPV_EXT_shader_invocation_reorder")]]
    [[vk::ext_instruction(5333)]]
    float HitObjectGetRayTMax([[vk::ext_reference]] HitObject hit);

    // Whether the fill's hit shader may end the path at the hit object's hit
    // with the radiance cache's answer (PathTracer::SharcQueryHit; the hit
    // shader then skips the scatter and every light sample but the camera's
    // lights'): SharcQueryHit's gates before its lookup, the hit farther than
    // its voxel's diagonal and the path's cone there wider than the voxel's
    // share TerminateThreshold gives, asked of a hit before its shader runs.
    // The cone is the path's grown by the hit's distance as the hit shader
    // grows it (PathTracer::UpdatePathTravelled), in RayCone's fp16; the
    // voxel is the hash grid's at the hit's point along the ray, the
    // surface's position (shadingData.posW) to rounding. SharcQueryHit keeps
    // its own gates, so the hit shader compiles as before. A miss reads no
    // cache. The hit shader alone knows whether the surface has a lobe the
    // cache answers for and whether the lookup finds a resolved voxel: where
    // those fail, the guess costs the reorder its grouping and the image
    // nothing.
    bool CacheMayAnswer(RayCone rayCone, const RayDesc ray)
    {
        const float rayTCurrent = HitObjectGetRayTMax(g_hit);
        const float coneWidth = rayCone.propagateDistance(rayTCurrent).getWidth();
        const SharcParameters sharcParameters = GetSharcParameters(g_Const.ptConsts.sharc);
        const uint gridLevel = HashGridGetLevel(ray.Origin + ray.Direction * rayTCurrent, sharcParameters.hashGridParameters);
        const float voxelSize = HashGridGetVoxelSize(gridLevel, sharcParameters.hashGridParameters);
        return HitObjectIsHit(g_hit) & (rayTCurrent > voxelSize * sqrt(3.0f))
            & (coneWidth > voxelSize * g_Const.ptConsts.sharc.TerminateThreshold);
    }
#endif

    // The path's next segment: TraceRay's trace, regrouped before its hit
    // shader runs where the path has scattered (PathFlags::enableThreadReorder,
    // set where the first scatter is made): the first ray of the fill and of
    // SHaRC's training is the camera's, which is coherent already, and the
    // later rays leave their surfaces scattered. A hit is the triangle hit
    // group's or a carved block's (rtxpt_minecraft.hlsl, NextHit), so the hit
    // alone tells the device apart those two and the misses. The device
    // groups by the hit object's shader first and the coherence hint second,
    // and may honour only the hint's high bits
    // (Khronos, "Boosting Ray Tracing Performance with Shader Execution
    // Reordering", 2025), so the hint names what the shaders after the hit
    // branch on, the most telling highest: whether the path ends at the hit
    // (the hit shader then skips its light samples and the scatter), as
    // RTXPT's does, by its bounces or its roulette or, in the fill, by the
    // radiance cache's answer (CacheMayAnswer), then whether the path is
    // under water, whose light samples take HandleNEEInWater.
    // RTXPT_DISABLE_SER_TERMINATION_HINT drops the hint.
    //
    // The payload is in the ray payload storage class
    // (StorageClassRayPayloadKHR), where the hit and miss shaders find it: DXC
    // makes such a variable only for its own TraceRay. It is local to this
    // function because DXC zeroes a global static at the start of every entry
    // point, and the any-hit shader may not use that storage class. `mask` is
    // the instances the ray meets (rtxpt_minecraft.hlsl, NextHit).
    void TraceSegment(inout PathState path, const RayDesc ray, const uint mask)
    {
        [[vk::ext_storage_class(5338)]] static PathPayload payload;
        payload = PathPayload::pack(path);
        HitObjectTraceRay(g_hit, SceneBVH, RAY_FLAG_NONE, mask, 0, 0, 0, ray.Origin, ray.TMin, ray.Direction, ray.TMax, payload);
        if (path.hasFlag(PathFlags::enableThreadReorder))
        {
            uint hint = 0;
            uint hintBits = 0;
#if !RTXPT_DISABLE_SER_TERMINATION_HINT
            hint = path.isTerminatingAtNextBounce() ? 1u : 0u;
#if RTXPT_SHARC_CONSUME
            hint |= CacheMayAnswer(path.rayCone, ray) ? 1u : 0u;
#endif
            hint = (hint << 1u) | (PathTracer::PathInWater(path) ? 1u : 0u);
            hintBits = 2;
#endif
            ReorderThreadWithHitObject(g_hit, hint, hintBits);
        }
        HitObjectExecuteShader(g_hit, payload);
        path = PathPayload::unpack(payload);
    }
}

#endif // MINECRAFT_REORDER_HLSLI
