#include "texture_animation.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "nlohmann/json.hpp"

namespace renderer::texture {
namespace {

std::optional<std::uint32_t> positive_int(const nlohmann::json& value) {
    if (!value.is_number_integer()) {
        return std::nullopt;
    }
    const std::int64_t number = value.get<std::int64_t>();
    if (number < 1 || number > 0x7fffffff) {
        return std::nullopt;
    }
    return static_cast<std::uint32_t>(number);
}

}  // namespace

std::optional<TextureAnimation> parse_texture_animation(
    const std::string_view mcmeta,
    const std::uint32_t image_width,
    const std::uint32_t image_height,
    bool* const malformed) {
    if (malformed != nullptr) {
        *malformed = false;
    }
    if (mcmeta.empty() || image_width == 0 || image_height == 0) {
        return std::nullopt;
    }
    const auto fail = [&]() -> std::optional<TextureAnimation> {
        if (malformed != nullptr) {
            *malformed = true;
        }
        return std::nullopt;
    };
    // Packs ship comments after the JSON; Minecraft's lenient reader skips
    // them, and so does this.
    const nlohmann::json root = nlohmann::json::parse(mcmeta.begin(), mcmeta.end(), nullptr, false, true);
    if (root.is_discarded() || !root.is_object()) {
        return fail();
    }
    const auto section_it = root.find("animation");
    if (section_it == root.end()) {
        return std::nullopt;
    }
    const nlohmann::json& section = *section_it;
    if (!section.is_object()) {
        return fail();
    }

    // AnimationMetadataSection's codec: optional frames, width and height,
    // frametime (positive, default 1), interpolate (default false).
    std::uint32_t default_time = 1;
    if (const auto it = section.find("frametime"); it != section.end()) {
        const std::optional<std::uint32_t> time = positive_int(*it);
        if (!time) {
            return fail();
        }
        default_time = *time;
    }
    std::optional<std::uint32_t> width;
    std::optional<std::uint32_t> height;
    if (const auto it = section.find("width"); it != section.end()) {
        width = positive_int(*it);
        if (!width) {
            return fail();
        }
    }
    if (const auto it = section.find("height"); it != section.end()) {
        height = positive_int(*it);
        if (!height) {
            return fail();
        }
    }
    TextureAnimation animation;
    if (const auto it = section.find("interpolate"); it != section.end()) {
        if (!it->is_boolean()) {
            return fail();
        }
        animation.interpolate = it->get<bool>();
    }

    // AnimationMetadataSection.calculateFrameSize: a missing dimension is the
    // image's; with neither, square frames of the shorter side.
    if (width && height) {
        animation.frame_width = *width;
        animation.frame_height = *height;
    } else if (width) {
        animation.frame_width = *width;
        animation.frame_height = image_height;
    } else if (height) {
        animation.frame_width = image_width;
        animation.frame_height = *height;
    } else {
        animation.frame_width = animation.frame_height = std::min(image_width, image_height);
    }
    // SpriteContents: the frames must tile the image exactly.
    if (image_width % animation.frame_width != 0 || image_height % animation.frame_height != 0) {
        return fail();
    }
    animation.columns = image_width / animation.frame_width;
    animation.image_frames = animation.columns * (image_height / animation.frame_height);

    // createAnimatedTexture: listed frames (an index, or {index, time}) that
    // the image holds, else every frame in order at the default time.
    if (const auto it = section.find("frames"); it != section.end()) {
        if (!it->is_array()) {
            return fail();
        }
        for (const nlohmann::json& entry : *it) {
            TextureAnimationFrame frame{0, default_time};
            if (entry.is_number_integer()) {
                const std::int64_t index = entry.get<std::int64_t>();
                if (index < 0 || index > 0x7fffffff) {
                    return fail();
                }
                frame.index = static_cast<std::uint32_t>(index);
            } else if (entry.is_object()) {
                const auto index_it = entry.find("index");
                if (index_it == entry.end() || !index_it->is_number_integer()
                    || index_it->get<std::int64_t>() < 0 || index_it->get<std::int64_t>() > 0x7fffffff) {
                    return fail();
                }
                frame.index = static_cast<std::uint32_t>(index_it->get<std::int64_t>());
                if (const auto time_it = entry.find("time"); time_it != entry.end()) {
                    const std::optional<std::uint32_t> time = positive_int(*time_it);
                    if (!time) {
                        return fail();
                    }
                    frame.time = *time;
                }
            } else {
                return fail();
            }
            // Minecraft drops frames outside the image with a warning.
            if (frame.index < animation.image_frames) {
                animation.frames.push_back(frame);
            }
        }
    } else {
        for (std::uint32_t index = 0; index < animation.image_frames; ++index) {
            animation.frames.push_back(TextureAnimationFrame{index, default_time});
        }
    }
    if (animation.frames.empty()) {
        return fail();
    }
    animation.period = 0;
    for (const TextureAnimationFrame& frame : animation.frames) {
        animation.period += frame.time;
    }
    return animation;
}

TextureAnimationState texture_animation_state(const TextureAnimation& animation, const std::uint64_t ticks) {
    TextureAnimationState state;
    if (animation.frames.empty() || animation.period == 0) {
        return state;
    }
    // AnimationState.tick: subFrame counts ticks into the shown frame, which
    // gives way to the next once subFrame reaches its time; both start at 0.
    std::uint64_t remaining = ticks % animation.period;
    std::size_t shown = 0;
    while (remaining >= animation.frames[shown].time) {
        remaining -= animation.frames[shown].time;
        ++shown;
    }
    const std::size_t following = (shown + 1) % animation.frames.size();
    state.frame = animation.frames[shown].index;
    state.next = animation.frames[following].index;
    // AnimationState.drawToAtlas: subFrame / time, sent as an integer
    // count of thousandths.
    if (animation.interpolate) {
        const float progress = static_cast<float>(remaining) / static_cast<float>(animation.frames[shown].time);
        state.blend = static_cast<float>(static_cast<int>(progress * 1000.0f)) / 1000.0f;
    }
    return state;
}

}  // namespace renderer::texture
