/*
* Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
*
* NVIDIA CORPORATION and its licensors retain all intellectual property
* and proprietary rights in and to this software, related documentation
* and any modifications thereto.  Any use, reproduction, disclosure or
* distribution of this software and related documentation without an express
* license agreement from NVIDIA CORPORATION is strictly prohibited.
*
* This software contains source code provided by NVIDIA Corporation.
* Modified for RADSER2: the Minecraft bridge.
*/

// The resources RTXPT's path tracer reads through the Minecraft bridge
// (native/src/rtxpt). RTXPT's own declarations are used as they are, so
// the host binds them by RTXPT's registers: its constants (g_Const), its
// environment map and light sampler (Bindings/LightingBindings.hlsli) and
// samplers (Bindings/SamplerBindings.hlsli). Minecraft's scene replaces
// Donut's (Bindings/SceneBindings.hlsli): the TLAS, the section table, the
// texture store's set and the bridge's own constants.

#ifndef MINECRAFT_BINDINGS_HLSLI
#define MINECRAFT_BINDINGS_HLSLI

#include "PathTracer/Config.h"
#include "PathTracer/PathTracerTypes.hlsli"
#include "SampleConstantBuffer.h"
#include "Bindings/LightingBindings.hlsli"
#include "Bindings/SamplerBindings.hlsli"
#include "PathTracer/PathTracerDebug.hlsli"
#include "PathTracer/DenoisingLayers.hlsli"

#include "minecraft_constants.h"
#include "minecraft_scene.hlsli"

ConstantBuffer<SampleConstants>                     g_Const                 : register(b0);
VK_PUSH_CONSTANT ConstantBuffer<SampleMiniConstants> g_MiniConst            : register(b1);
ConstantBuffer<MinecraftConstants>                  g_Minecraft             : register(b2);

RaytracingAccelerationStructure                     SceneBVH                : register(t0);
StructuredBuffer<SectionHitEntry>                   t_SectionTable          : register(t1);
// Per section table row, NEE-AT's light index of its first emitter's first
// triangle, or NEEAT_INVALID_LIGHT_INDEX (minecraft_emitters.hlsl).
Buffer<uint>                                        t_EmitterLightBases     : register(t2);

// The frame's radiance in cd/m^2: in reference mode the mean of the samples
// since the view last changed, which it also keeps for the next sample; in
// real time the radiance DLSS-RR denoises.
RWTexture2D<float4>                                 u_OutputColor           : register(u0);
RWTexture2D<float4>                                 u_Accumulation          : register(u1);
// What the frame's paths counted, a uint each (minecraft_constants.h), for
// the host to read back.
RWByteAddressBuffer                                 u_MinecraftCounters     : register(u2);

// The real-time guides for DLSS-RR (ngx/dlss_rr.h, RrEvaluateInputs) at
// RTXPT's registers (Bindings/ShaderResourceBindings.hlsli), in the frame's
// images (frame/world_rt_frame_resources.cpp): the motion in render pixels,
// current + motion = previous, in RG32F where RTXPT keeps RGBA16F; the depth
// along the camera's forward axis in R32F, where RTXPT keeps clip space's;
// the albedos in RGBA16F, where RTXPT keeps R11G11B10F, the diffuse alpha
// carrying the emitter mark; the normal and roughness in RGBA16F; the
// reflections' motion in RG32F, where RTXPT keeps RG16F. The albedos and the
// normal declare their formats: DXC gives a float4 image Rgba32f, which a
// store to another view's leaves undefined.
// And the real-time passes' own, R32F as RTXPT's: the specular hit distance
// the fill measures, and the scratch its filter goes through.
RWTexture2D<float2>                                 u_MotionVectors         : register(u5);
RWTexture2D<float>                                  u_Depth                 : register(u6);
RWTexture2D<float>                                  u_SpecularHitT          : register(u7);
RWTexture2D<float>                                  u_ScratchFloat1         : register(u8);
[[vk::image_format("rgba16f")]] RWTexture2D<float4> u_RRDiffuseAlbedo       : register(u70);
[[vk::image_format("rgba16f")]] RWTexture2D<float4> u_RRSpecAlbedo          : register(u71);
[[vk::image_format("rgba16f")]] RWTexture2D<float4> u_RRNormalsAndRoughness : register(u72);
RWTexture2D<float2>                                 u_RRSpecMotionVectors   : register(u73);

// What PathTracer::WorkingContext carries in every mode: the denoising
// layers the real-time passes build and fill (PathTracer/
// DenoisingLayers.hlsli), per pixel its layers' stable branch IDs and its
// first hit's length, the layers, and the stable radiance, in fp32 where
// RTXPT keeps it in fp16; and the debug context, whose feedback is written
// only at its pick pixel.
RWTexture2DArray<uint>                              u_DenoisingLayersHeader : register(u40);
RWStructuredBuffer<DenoisingLayer>                  u_DenoisingLayersBuffer : register(u42);
RWTexture2D<float4>                                 u_StableRadiance        : register(u44);
RWStructuredBuffer<DebugFeedbackStruct>             u_FeedbackBuffer        : register(u51);
RWStructuredBuffer<DebugLineStruct>                 u_DebugLinesBuffer      : register(u52);
RWStructuredBuffer<DeltaTreeVizPathVertex>          u_DebugDeltaPathTree    : register(u53);
RWStructuredBuffer<PathPayload>                     u_DeltaPathSearchStack  : register(u54);

// The texture store's set as the GLSL integrator binds it
// (texture/texture_heap.h, world_rt_textures.glsl): its immutable samplers,
// filtered with mip maps and anisotropy as Minecraft samples blocks, the
// nearest texel of the nearest level for code-valued maps and cut-outs, and
// filtered repeating; then its pages, by page slot. And RTXPT's light
// profile textures (Lighting/LightShaping.hlsli), which no Minecraft light
// has and nothing reads.
static const uint kTextureSamplerFiltered = 0;
static const uint kTextureSamplerNearest = 1;
static const uint kTextureSamplerRepeat = 2;
[[vk::binding(0, 1)]] SamplerState                   s_TextureSamplers[3]    : register(s0, space1);
[[vk::binding(1, 1)]] Texture2DArray<float4>         t_TexturePages[]        : register(t0, space1);
[[vk::binding(2, 1)]] Texture2D                      t_BindlessTextures[]    : register(t0, space2);

// The carved blocks rays meet (rtxpt/relief_surface.h), which read the
// section table and the texture store's pages above.
#include "minecraft_relief_trace.hlsli"

#endif // MINECRAFT_BINDINGS_HLSLI
