// The colours emitters give their light off in, shared by the surface fetch
// (world_rt.rchit, through world_rt_material.glsl) and the light buffer's
// build (world_rt_lights.comp). The including shader defines
// emitterGroupColour (world_rt_camera_history.glsl) before it.

vec3 rgbFromPacked(int packed) {
    return vec3(
        float((packed >> 16) & 255),
        float((packed >> 8) & 255),
        float(packed & 255)) / 255.0;
}

// The luminance of linear Rec.709: the Y row of its RGB to XYZ matrix (SMPTE
// RP 177-1993, as native/src/material/cie_colour.cpp builds it).
const vec3 kLuminance = vec3(0.2126, 0.7152, 0.0722);

