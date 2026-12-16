// The lightning (frame/world_rt_lightning.h): a channel from the cloud to the
// strike, the same from the same seed, whose neighbouring pieces turn about 16
// degrees at every scale (Hill 1968); its branches above the ground and within
// the cap; later flashes dimmer and along the first's channel; its lights
// holding the whole main channel's light; and its lines on screen carrying
// each piece's light, in tiles that list every piece where it shows.

#include "frame/world_rt_lightning.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numbers>
#include <vector>

namespace {

using renderer::frame::WorldRtBoltShape;

void require(const bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

double piece_length(const renderer::frame::WorldRtBoltSegment& s) {
    return std::hypot(s.b[0] - s.a[0], s.b[1] - s.a[1], s.b[2] - s.a[2]);
}

// The mean angle (degrees) between neighbouring chords `stride` pieces long
// along the main channel.
double mean_turn(const WorldRtBoltShape& shape, const std::size_t stride) {
    std::vector<std::array<double, 3>> chords;
    for (std::size_t i = 0; i + stride <= shape.main_count; i += stride) {
        const auto& from = shape.segments[i];
        const auto& to = shape.segments[i + stride - 1];
        std::array<double, 3> d{to.b[0] - from.a[0], to.b[1] - from.a[1], to.b[2] - from.a[2]};
        const double n = std::hypot(d[0], d[1], d[2]);
        chords.push_back({d[0] / n, d[1] / n, d[2] / n});
    }
    double total = 0.0;
    for (std::size_t i = 1; i < chords.size(); ++i) {
        const auto& a = chords[i - 1];
        const auto& b = chords[i];
        total += std::acos(std::clamp(a[0] * b[0] + a[1] * b[1] + a[2] * b[2], -1.0, 1.0));
    }
    return total / static_cast<double>(chords.size() - 1) * 180.0 / std::numbers::pi;
}

void test_shape() {
    const float strike[3]{4227.0f, 63.0f, 1041.0f};
    double turns[3]{};
    constexpr int kSeeds = 40;
    for (int seed = 0; seed < kSeeds; ++seed) {
        const WorldRtBoltShape shape =
            renderer::frame::make_world_rt_bolt_shape(0x1234567ull * (seed + 1), strike, 1063.0f);
        require(shape.main_count > 200 && shape.segments.size() <= renderer::frame::kBoltMaxSegments,
            "channel's piece count");
        require(std::fabs(shape.segments[0].a[1] - 1063.0f) < 0.01f, "the channel starts at the cloud base");
        const auto& last = shape.segments[shape.main_count - 1];
        require(std::fabs(last.b[0] - strike[0]) < 0.01f && std::fabs(last.b[1] - strike[1]) < 0.01f
                && std::fabs(last.b[2] - strike[2]) < 0.01f,
            "the channel ends at the strike");
        for (std::size_t i = 1; i < shape.main_count; ++i) {
            require(std::fabs(shape.segments[i].a[0] - shape.segments[i - 1].b[0]) < 0.001f
                    && std::fabs(shape.segments[i].a[1] - shape.segments[i - 1].b[1]) < 0.001f,
                "the main channel is one line");
        }
        for (const auto& s : shape.segments) {
            require(s.a[1] >= strike[1] - 0.01f && s.b[1] >= strike[1] - 0.01f, "nothing below the ground");
            require(s.intensity > 0.0f && s.intensity <= 1.0f, "pieces' light");
            require(piece_length(s) < 8.0, "pieces stay short");
        }
        require(shape.segments.size() > shape.main_count, "branches");
        turns[0] += mean_turn(shape, 1);
        turns[1] += mean_turn(shape, 4);
        turns[2] += mean_turn(shape, 16);
        const WorldRtBoltShape again =
            renderer::frame::make_world_rt_bolt_shape(0x1234567ull * (seed + 1), strike, 1063.0f);
        require(again.segments.size() == shape.segments.size()
                && std::equal(again.segments.begin(), again.segments.end(), shape.segments.begin(),
                    [](const auto& a, const auto& b) { return a.b[0] == b.b[0] && a.b[2] == b.b[2]; }),
            "the same shape from the same seed");
    }
    for (double& turn : turns) {
        turn /= kSeeds;
    }
    std::printf("mean turn at 1, 4, 16 pieces: %.1f %.1f %.1f degrees\n", turns[0], turns[1], turns[2]);
    require(std::fabs(turns[0] - 16.0) < 2.0 && std::fabs(turns[1] - 16.0) < 2.5 && std::fabs(turns[2] - 16.0) < 3.0,
        "neighbouring pieces turn about 16 degrees at every scale");
}

void test_heights() {
    const float strike[3]{0.0f, 80.0f, 0.0f};
    const auto low = renderer::frame::make_world_rt_bolt_shape(7, strike, 100.0f);
    require(std::fabs(low.segments[0].a[1] - (80.0f + renderer::frame::kBoltMinHeight)) < 0.01f,
        "a low cloud still gives vanilla's height");
    const auto high = renderer::frame::make_world_rt_bolt_shape(7, strike, 9000.0f);
    require(std::fabs(high.segments[0].a[1] - (80.0f + renderer::frame::kBoltMaxHeight)) < 0.01f,
        "a high cloud caps the channel");
}

R2WeatherBolt packet_bolt(const float x, const std::uint32_t seed, const float brightness, const float hidden) {
    R2WeatherBolt bolt{};
    bolt.position[0] = x;
    bolt.position[1] = 64.0f;
    bolt.seedLow = seed;
    bolt.brightness = brightness;
    bolt.hiddenFlashes = hidden;
    return bolt;
}

void test_flicker() {
    renderer::frame::WorldRtLightning lightning;
    const auto step = [&](const float brightness, const std::uint32_t seed) {
        const R2WeatherBolt bolt = packet_bolt(10.0f, seed, brightness, 0.0f);
        return lightning.update(std::span<const R2WeatherBolt>(&bolt, 1), 700.0f)[0];
    };
    auto strike = step(1.0f, 11);
    require(strike.brightness == 1.0f && strike.first && !strike.steady, "the first flash");
    const auto first_shape = strike.shape->segments[strike.shape->main_count / 2].b[0];
    strike = step(1.0f, 11);
    require(strike.brightness == 1.0f && strike.first, "the first flash holds");
    strike = step(0.0f, 11);
    require(strike.brightness == 0.0f, "dark between flashes");
    // Vanilla draws a new seed for each later flash; the channel stays.
    strike = step(1.0f, 99);
    require(strike.brightness == renderer::frame::kBoltLaterStroke && !strike.first, "a later flash is dimmer");
    require(strike.shape->segments[strike.shape->main_count / 2].b[0] == first_shape,
        "a later flash follows the first's channel");
    require(lightning.update({}, 700.0f).empty(), "no strikes");
    strike = step(1.0f, 11);
    require(strike.first, "a strike gone and back is a new one");

    const R2WeatherBolt two[2]{packet_bolt(10.0f, 11, 1.0f, 0.0f), packet_bolt(40.0f, 12, 1.0f, 1.0f)};
    const auto both = lightning.update(two, 700.0f);
    require(both.size() == 2 && both[0].shape != both[1].shape && both[1].steady, "two strikes, one hidden");
}

void test_lights() {
    const float strike[3]{0.0f, 64.0f, 0.0f};
    const auto shape = renderer::frame::make_world_rt_bolt_shape(3, strike, 900.0f);
    constexpr float kPerMetre = 1000.0f;
    const auto lights = renderer::frame::world_rt_bolt_lights(shape, kPerMetre);
    double length = 0.0;
    for (std::size_t i = 0; i < shape.main_count; ++i) {
        length += piece_length(shape.segments[i]);
    }
    double total = 0.0;
    float below = 64.0f;
    for (const auto& light : lights) {
        total += light.intensity;
        if (light.intensity > 0.0f) {
            require(light.position[1] > below, "the lights rise");
            below = light.position[1];
        }
    }
    require(std::fabs(total - length * kPerMetre) < 1.0e-3 * length * kPerMetre,
        "the lights hold the main channel's light");
    require(lights[0].intensity > 0.0f && lights[0].position[1] < 64.0f + 12.0f, "a light near the ground");
}

// A straight channel 100 m tall 50 m ahead, and one branch off it.
WorldRtBoltShape pole() {
    WorldRtBoltShape shape;
    for (int i = 0; i < 20; ++i) {
        renderer::frame::WorldRtBoltSegment s;
        s.a[1] = 100.0f - 5.0f * static_cast<float>(i);
        s.b[1] = s.a[1] - 5.0f;
        s.a[2] = s.b[2] = 50.0f;
        shape.segments.push_back(s);
    }
    shape.main_count = shape.segments.size();
    renderer::frame::WorldRtBoltSegment branch;
    branch.a[1] = branch.b[1] = 40.0f;
    branch.b[0] = 10.0f;
    branch.a[2] = branch.b[2] = 50.0f;
    branch.intensity = 0.2f;
    shape.segments.push_back(branch);
    return shape;
}

renderer::frame::WorldRtBoltView ahead(const std::uint32_t width, const std::uint32_t height) {
    renderer::frame::WorldRtBoltView view;
    view.origin[1] = 20.0f;
    view.tan_half_fov_y = 0.7f;
    view.aspect = static_cast<float>(width) / static_cast<float>(height);
    view.width = width;
    view.height = height;
    return view;
}

// Whether every pixel within `piece`'s three sigma lies in a tile listing it.
bool covered(const renderer::frame::WorldRtBoltDraw& draw, const renderer::frame::WorldRtBoltView& view,
    const std::uint32_t index) {
    const auto& piece = draw.segments[index];
    const double dx = piece.ends[2] - piece.ends[0];
    const double dy = piece.ends[3] - piece.ends[1];
    const double size = std::hypot(dx, dy);
    const double nx = size > 0.0 ? -dy / size : 1.0;
    const double ny = size > 0.0 ? dx / size : 0.0;
    for (int i = 0; i <= 32; ++i) {
        for (const double off : {-2.99, -1.5, 0.0, 1.5, 2.99}) {
            const double x = piece.ends[0] + dx * i / 32.0 + nx * off * piece.sigma;
            const double y = piece.ends[1] + dy * i / 32.0 + ny * off * piece.sigma;
            if (x < 0.0 || y < 0.0 || x >= view.width || y >= view.height) {
                continue;
            }
            const auto tx = static_cast<std::uint32_t>(x) / renderer::frame::kBoltTileSize;
            const auto ty = static_cast<std::uint32_t>(y) / renderer::frame::kBoltTileSize;
            bool listed = false;
            for (const auto& tile : draw.tiles) {
                if (tile.x == tx && tile.y == ty) {
                    for (std::uint32_t k = 0; k < tile.count; ++k) {
                        listed = listed || draw.indices[tile.first + k] == index;
                    }
                }
            }
            if (!listed) {
                return false;
            }
        }
    }
    return true;
}

void test_draw() {
    const WorldRtBoltShape shape = pole();
    const auto view = ahead(640, 360);
    constexpr float kPerMetre = 12000.0f;
    renderer::frame::WorldRtBoltStrike strike{&shape, 1.0f, true, false};
    renderer::frame::WorldRtBoltDraw draw;
    renderer::frame::world_rt_bolt_draw(view, {&strike, 1}, kPerMetre, draw);
    // The topmost pieces lie above the view, and the top 15% fades out.
    require(draw.dropped == 0 && draw.segments.size() > 10 && !draw.tiles.empty(), "the channel is drawn");
    const double pixel = 2.0 * view.tan_half_fov_y / view.height;
    for (std::uint32_t i = 0; i < draw.segments.size(); ++i) {
        const auto& s = draw.segments[i];
        require(covered(draw, view, i), "a tile lists each piece where it shows");
        require(std::fabs(s.depths[0] - 50.0f) < 0.01f && std::fabs(s.depths[1] - 50.0f) < 0.01f, "view depths");
        if (std::fabs(s.ends[0] - s.ends[2]) > 0.001f) {
            continue;
        }
        require(std::fabs(s.ends[0] - 320.0f) < 0.01f, "the channel stands in the middle");
        // The height from the row, and the light the line carries there.
        const double middle = 0.5 * (s.ends[1] + s.ends[3]);
        const double height = 20.0 + (1.0 - middle / (0.5 * view.height)) * view.tan_half_fov_y * 50.0;
        const double fade = std::clamp((1.0 - height / 100.0) / 0.15, 0.0, 1.0);
        const double line = s.luminance * s.sigma * std::sqrt(2.0 * std::numbers::pi) * pixel
            * std::hypot(50.0, height - 20.0);
        require(std::fabs(line - kPerMetre * fade) < 1.0e-3 * kPerMetre, "each line carries its piece's light");
    }
    const std::size_t all = draw.segments.size();
    const float branch_light = draw.segments.back().luminance;

    strike.first = false;
    strike.brightness = renderer::frame::kBoltLaterStroke;
    renderer::frame::world_rt_bolt_draw(view, {&strike, 1}, kPerMetre, draw);
    require(draw.segments.size() == all - 1, "a later flash lights no branch");

    strike.brightness = 0.0f;
    renderer::frame::world_rt_bolt_draw(view, {&strike, 1}, kPerMetre, draw);
    require(draw.segments.empty() && draw.tiles.empty(), "nothing between flashes");

    strike.steady = true;
    renderer::frame::world_rt_bolt_draw(view, {&strike, 1}, kPerMetre, draw);
    require(draw.segments.size() == all
            && std::fabs(draw.segments.back().luminance - renderer::frame::kBoltSteadyShare * branch_light)
                < 1.0e-3f * branch_light,
        "Hide Lightning Flashes leaves the channel standing dim");

    strike = {&shape, 1.0f, true, false};
    auto back = view;
    back.forward[2] = -1.0f;
    back.right[0] = -1.0f;
    renderer::frame::world_rt_bolt_draw(back, {&strike, 1}, kPerMetre, draw);
    require(draw.segments.empty(), "nothing behind the camera");

    // A real strike 150 m off, and one whose channel passes 2 m from the
    // camera, at 4K: within the caps.
    const float at[3]{0.0f, 0.0f, 150.0f};
    const auto real = renderer::frame::make_world_rt_bolt_shape(11, at, 700.0f);
    const renderer::frame::WorldRtBoltStrike flash{&real, 1.0f, true, false};
    std::size_t level = 0;
    while (level + 1 < real.main_count && real.segments[level].b[1] > 20.0f) {
        ++level;
    }
    for (const float away : {150.0f, 2.0f}) {
        auto full = ahead(3840, 2160);
        if (away < 150.0f) {
            full.origin[0] = real.segments[level].b[0];
            full.origin[1] = real.segments[level].b[1];
            full.origin[2] = real.segments[level].b[2] - away;
        }
        renderer::frame::world_rt_bolt_draw(full, {&flash, 1}, kPerMetre, draw);
        std::printf("4K strike %.0f m off: %zu pieces, %zu tiles, %zu indices, %u left out\n", away,
            draw.segments.size(), draw.tiles.size(), draw.indices.size(), draw.dropped);
        require(draw.dropped == 0 && !draw.segments.empty(), "a strike fits the caps");
        for (std::uint32_t i = 0; i < draw.segments.size(); i += 37) {
            require(covered(draw, full, i), "a tile lists each real piece where it shows");
        }
    }
}

void test_emission() {
    renderer::frame::WorldRtLightning lightning;
    std::array<R2WeatherBolt, R2_WEATHER_MAX_BOLTS> bolts{};
    for (std::uint32_t i = 0; i < bolts.size(); ++i) {
        bolts[i] = packet_bolt(100.0f * static_cast<float>(i), 5 + i, 1.0f, 0.0f);
    }
    bolts[1].brightness = 0.0f;
    const auto strikes = lightning.update(bolts, 700.0f);
    static renderer::frame::WorldRtBoltEmission emission;
    constexpr float kPerMetre = 1000.0f;
    renderer::frame::world_rt_bolt_emission(strikes, kPerMetre, emission);
    require(emission.point_count == 3 * (renderer::frame::kBoltChannelPieces + 1), "the lit channels' lines");
    double held = 0.0;
    std::vector<std::uint32_t> keys;
    for (std::uint32_t i = 0; i < emission.light_count; ++i) {
        held += emission.lights[i].intensity;
        keys.push_back(emission.lights[i].key);
        require(emission.lights[i].key >= 16, "keys clear the camera lights'");
    }
    std::sort(keys.begin(), keys.end());
    require(std::adjacent_find(keys.begin(), keys.end()) == keys.end(), "every light its own key");
    double wanted = 0.0;
    for (const std::size_t i : {0u, 2u, 3u}) {
        for (std::size_t k = 0; k < strikes[i].shape->main_count; ++k) {
            wanted += piece_length(strikes[i].shape->segments[k]) * kPerMetre;
        }
    }
    require(std::fabs(held - wanted) < 1.0e-3 * wanted, "the lights hold the lit channels' light");
    for (std::uint32_t line = 0; line < 3; ++line) {
        const std::uint32_t last = (line + 1) * (renderer::frame::kBoltChannelPieces + 1) - 1;
        require(emission.points[last][3] == 0.0f, "a line ends");
        require(std::fabs(emission.points[last][1] - 64.0f) < 0.01f, "at the ground");
        require(emission.points[last - 1][3] == kPerMetre, "the lowest piece shines in full");
    }
}

}  // namespace

int main() {
    test_shape();
    test_heights();
    test_flicker();
    test_lights();
    test_draw();
    test_emission();
    std::puts("world_rt_lightning_tests passed");
    return 0;
}
