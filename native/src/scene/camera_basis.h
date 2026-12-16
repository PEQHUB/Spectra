#ifndef NATIVE_RENDERER_SCENE_CAMERA_BASIS_H
#define NATIVE_RENDERER_SCENE_CAMERA_BASIS_H

namespace renderer::scene {

// Where a camera's axes point in the world; by default as a Minecraft camera's
// at no yaw or pitch.
struct CameraAxes {
    float right[3]{-1.0f, 0.0f, 0.0f};
    float up[3]{0.0f, 1.0f, 0.0f};
    float forward[3]{0.0f, 0.0f, 1.0f};
};

// A world to view rotation, columns first, its view looking down -z.
CameraAxes camera_axes_from_view(const float view[16]);

struct CameraBasisInput {
    float position[3]{};
    CameraAxes axes{};
    float fov_degrees = 70.0f;
    float aspect_ratio = 16.0f / 9.0f;
};

void fill_camera_basis(
    const CameraBasisInput& camera,
    float origin[4],
    float right_out[4],
    float up_out[4],
    float forward_out[4]);

}  // namespace renderer::scene

#endif  // NATIVE_RENDERER_SCENE_CAMERA_BASIS_H
