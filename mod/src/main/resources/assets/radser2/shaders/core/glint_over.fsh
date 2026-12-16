#version 330
#extension GL_ARB_separate_shader_objects : require

// core/entity.fsh's glint term alone, for core/entity.vsh: what it adds to a colour, faded as its
// fog fades that colour's glint. The colour is the trace's.

#include <minecraft:globals.glsl>
#include <minecraft:fog.glsl>

uniform sampler2D Sampler0;
uniform sampler2D GlintSampler;

layout(location = 0) in float sphericalVertexDistance;
layout(location = 1) in float cylindricalVertexDistance;
layout(location = 6) in vec2 texCoord0;
layout(location = 7) in vec2 texCoordGlint;

layout(location = 0) out vec4 fragColor;

void main() {
    if (texture(Sampler0, texCoord0).a < ALPHA_CUTOUT) {
        discard;
    }
    vec4 glintColor = GlintAlpha * texture(GlintSampler, texCoordGlint);
    float fogValue = total_fog_value(sphericalVertexDistance, cylindricalVertexDistance, FogEnvironmentalStart, FogEnvironmentalEnd, FogRenderDistanceStart, FogRenderDistanceEnd);
    fragColor = vec4(glintColor.rgb * glintColor.rgb * (1.0 - fogValue * FogColor.a), 1.0);
}
