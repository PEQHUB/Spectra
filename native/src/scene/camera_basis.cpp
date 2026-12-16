#include "camera_basis.h"

#include <algorithm>
#include <cmath>

namespace renderer::scene {
namespace {

struct Vec3 {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
};

float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 normalize(Vec3 value, Vec3 fallback) {
    const float length = std::sqrt(dot(value, value));
    if (length <= 0.00001f) {
        return fallback;
    }
    return Vec3{value.x / length, value.y / length, value.z / length};
}

}  // namespace

CameraAxes camera_axes_from_view(const float view[16]) {
    CameraAxes axes;
    for (int axis = 0; axis < 3; ++axis) {
        axes.right[axis] = view[axis * 4];
        axes.up[axis] = view[axis * 4 + 1];
        axes.forward[axis] = -view[axis * 4 + 2];
    }
    return axes;
}

void fill_camera_basis(
    const CameraBasisInput& camera,
    float origin[4],
    float right_out[4],
    float up_out[4],
    float forward_out[4]) {
    origin[0] = camera.position[0];
    origin[1] = camera.position[1];
    origin[2] = camera.position[2];
    origin[3] = std::max(camera.aspect_ratio, 0.01f);
    const float* axes_right = camera.axes.right;
    const float* axes_up = camera.axes.up;
    const float* axes_forward = camera.axes.forward;
    const Vec3 forward = normalize(Vec3{axes_forward[0], axes_forward[1], axes_forward[2]}, Vec3{0.0f, 0.0f, 1.0f});
    const Vec3 right = normalize(Vec3{axes_right[0], axes_right[1], axes_right[2]}, Vec3{-1.0f, 0.0f, 0.0f});
    const Vec3 up = normalize(Vec3{axes_up[0], axes_up[1], axes_up[2]}, Vec3{0.0f, 1.0f, 0.0f});
    right_out[0] = right.x;
    right_out[1] = right.y;
    right_out[2] = right.z;
    up_out[0] = up.x;
    up_out[1] = up.y;
    up_out[2] = up.z;
    forward_out[0] = forward.x;
    forward_out[1] = forward.y;
    forward_out[2] = forward.z;
    // Vanilla's FOV reaches 165 degrees (110 times Camera's modifier of 1.5).
    forward_out[3] = std::clamp(camera.fov_degrees, 1.0f, 170.0f);
}

}  // namespace renderer::scene
