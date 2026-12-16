#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

// A texture's animation as Minecraft 26.4 plays it: the "animation" section
// of its .png.mcmeta (AnimationMetadataSection) cut into frames
// (SpriteContents.createAnimatedTexture) and stepped once per client tick
// (SpriteContents.AnimationState.tick).

namespace renderer::texture {

struct TextureAnimationFrame {
    // The frame's place in the image, counted across rows of frames.
    std::uint32_t index = 0;
    // Client ticks it shows for, at least 1.
    std::uint32_t time = 1;
};

struct TextureAnimation {
    std::uint32_t frame_width = 0;
    std::uint32_t frame_height = 0;
    // Frames per row of the image (its width over frame_width).
    std::uint32_t columns = 1;
    // Frames the image holds (columns times rows); frames[i].index is below.
    std::uint32_t image_frames = 1;
    std::vector<TextureAnimationFrame> frames;
    bool interpolate = false;
    // The sum of the frames' times: the ticks the animation takes.
    std::uint64_t period = 1;
};

// What an animation shows a number of client ticks after it started.
struct TextureAnimationState {
    // Image frames (TextureAnimationFrame::index): the frame shown, and the
    // one after it in the sequence.
    std::uint32_t frame = 0;
    std::uint32_t next = 0;
    // How far the shown frame is towards the next one, subFrame / time,
    // which an interpolated animation blends by; 0 when not interpolated.
    float blend = 0.0f;
};

// The image's animation, or nullopt when the .mcmeta (`mcmeta`, empty for
// none) has no animation section and the image is one frame. A malformed
// section, or frames that do not tile the image, read as nullopt too, with
// `malformed` set: Minecraft shows the missing texture for those, RADSER2
// shows the image's first frame-sized cell.
std::optional<TextureAnimation> parse_texture_animation(
    std::string_view mcmeta,
    std::uint32_t image_width,
    std::uint32_t image_height,
    bool* malformed = nullptr);

TextureAnimationState texture_animation_state(const TextureAnimation& animation, std::uint64_t ticks);

}  // namespace renderer::texture
