#include "world_rt_clouds.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <string>

namespace renderer::frame {
namespace {

void check(const VkResult result, const char* where) {
    if (result == VK_SUCCESS) {
        return;
    }
    const std::string message = std::string(where) + " failed with VkResult "
        + std::to_string(static_cast<int>(result));
    if (result == VK_ERROR_DEVICE_LOST) {
        throw device::VulkanDeviceLostError(message);
    }
    throw std::runtime_error(message);
}

VkSampler create_sampler(
    device::GpuRuntimeContext& runtime,
    const VkSamplerAddressMode mode_u,
    const VkSamplerAddressMode mode_vw,
    const bool mipped = false) {
    VkSamplerCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.magFilter = VK_FILTER_LINEAR;
    info.minFilter = VK_FILTER_LINEAR;
    info.mipmapMode = mipped ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = mode_u;
    info.addressModeV = mode_vw;
    info.addressModeW = mode_vw;
    info.maxLod = mipped ? VK_LOD_CLAMP_NONE : 0.0f;
    VkSampler sampler = VK_NULL_HANDLE;
    check(vkCreateSampler(runtime.device, &info, nullptr, &sampler), "vkCreateSampler clouds");
    return sampler;
}

void create_high_noise_image(
    device::GpuRuntimeContext& runtime,
    device::ImageResource& image,
    VkImageView& base_view) {
    if (runtime.allocator == nullptr) {
        throw std::runtime_error("cloud high noise has no allocator");
    }
    VkImageCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = VK_FORMAT_R8G8B8A8_UNORM;
    info.extent = VkExtent3D{kWorldRtCloudHighNoiseSize, kWorldRtCloudHighNoiseSize, 1};
    info.mipLevels = kWorldRtCloudHighNoiseMips;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT
        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    image = runtime.allocator->create_image(info);
    VkImageViewCreateInfo view_info{};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = image.image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = VK_FORMAT_R8G8B8A8_UNORM;
    view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view_info.subresourceRange.baseMipLevel = 0;
    view_info.subresourceRange.levelCount = kWorldRtCloudHighNoiseMips;
    view_info.subresourceRange.layerCount = 1;
    check(vkCreateImageView(runtime.device, &view_info, nullptr, &image.view), "vkCreateImageView cloud high noise");
    view_info.subresourceRange.levelCount = 1;
    check(vkCreateImageView(runtime.device, &view_info, nullptr, &base_view), "vkCreateImageView cloud high noise base");
}

// Jendersie and d'Eon's fit to the Lorenz-Mie phase function of droplets of
// diameter d (um), valid from 5 um: Henyey-Greenstein's g, Draine's g and
// alpha, and Draine's weight.
void droplet_phase(const double d, float out[4]) {
    out[0] = static_cast<float>(std::exp(-0.0990567 / (d - 1.67154)));
    out[1] = static_cast<float>(std::exp(-2.20679 / (d + 3.91029) - 0.428934));
    out[2] = static_cast<float>(std::exp(3.62489 - 8.29288 / (d + 5.52825)));
    out[3] = static_cast<float>(std::exp(-0.599085 / (d - 0.641583) - 0.665888));
}

}  // namespace

void create_world_rt_clouds(
    device::GpuRuntimeContext& runtime,
    WorldRtClouds& clouds,
    std::uint64_t& next_generation) {
    destroy_world_rt_clouds(runtime, clouds);
    try {
        constexpr VkImageUsageFlags usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        clouds.noise = device::create_storage_volume(
            runtime, kWorldRtCloudNoiseSize, kWorldRtCloudNoiseSize, kWorldRtCloudNoiseSize,
            VK_FORMAT_R8G8B8A8_UNORM, usage);
        create_high_noise_image(runtime, clouds.high_noise, clouds.high_noise_base_view);
        // Each texel's optical depth twice, as log(1 + depth) and exp(-depth)
        // (world_rt_clouds.glsl, cloudSunShadow).
        clouds.shadow = device::create_storage_volume(
            runtime, kWorldRtCloudShadowSize, kWorldRtCloudShadowSlices, kWorldRtCloudShadowSize,
            VK_FORMAT_R16G16_SFLOAT, usage);
        // The far map on the left, the ground's to its right, from the top.
        clouds.far_shadow = device::create_storage_image(runtime,
            kWorldRtCloudFarShadowSize + kWorldRtCloudGroundShadowSize, kWorldRtCloudFarShadowSize,
            VK_FORMAT_R16G16B16A16_SFLOAT, usage);
        clouds.environment = device::create_storage_image(
            runtime, kWorldRtCloudEnvironmentWidth, kWorldRtCloudEnvironmentHeight,
            VK_FORMAT_R16G16B16A16_SFLOAT, usage);
        clouds.environment_height = device::create_storage_image(
            runtime, kWorldRtCloudEnvironmentWidth, kWorldRtCloudEnvironmentHeight,
            VK_FORMAT_R16G16_SFLOAT, usage);
        clouds.map = device::create_storage_image(
            runtime, kWorldRtCloudMapSize, kWorldRtCloudMapSize, VK_FORMAT_R16G16B16A16_SFLOAT, usage);
        constexpr std::uint32_t view_width = kWorldRtCloudViewWidth;
        constexpr std::uint32_t view_height = kWorldRtCloudViewHeight;
        clouds.view_samples = device::create_storage_image(
            runtime, view_width / 2, view_height / 2, VK_FORMAT_R16G16B16A16_SFLOAT, usage);
        clouds.view_sample_depths = device::create_storage_image(
            runtime, view_width / 2, view_height / 2, VK_FORMAT_R16G16_SFLOAT, usage);
        for (std::uint32_t state = 0; state < 2; ++state) {
            clouds.view_states[state] = device::create_storage_image(
                runtime, view_width, view_height, VK_FORMAT_R16G16B16A16_SFLOAT, usage);
            clouds.view_state_depths[state] = device::create_storage_image(
                runtime, view_width, view_height, VK_FORMAT_R16G16_SFLOAT, usage);
        }
        clouds.repeat_sampler =
            create_sampler(runtime, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT);
        clouds.clamp_sampler =
            create_sampler(runtime, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        clouds.environment_sampler =
            create_sampler(runtime, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE);
        clouds.high_noise_sampler =
            create_sampler(runtime, VK_SAMPLER_ADDRESS_MODE_REPEAT, VK_SAMPLER_ADDRESS_MODE_REPEAT, true);
        clouds.generation = ++next_generation;
        clouds.noise_made = false;
        clouds.noise_recorded = false;
        clouds.shadow_made = false;
        clouds.shadow_recorded = false;
    } catch (const device::VulkanDeviceLostError&) {
        clouds = {};
        throw;
    } catch (...) {
        destroy_world_rt_clouds(runtime, clouds);
        throw;
    }
}

void destroy_world_rt_clouds(device::GpuRuntimeContext& runtime, WorldRtClouds& clouds) {
    if (runtime.device != VK_NULL_HANDLE) {
        if (clouds.repeat_sampler != VK_NULL_HANDLE) {
            vkDestroySampler(runtime.device, clouds.repeat_sampler, nullptr);
        }
        if (clouds.clamp_sampler != VK_NULL_HANDLE) {
            vkDestroySampler(runtime.device, clouds.clamp_sampler, nullptr);
        }
        if (clouds.environment_sampler != VK_NULL_HANDLE) {
            vkDestroySampler(runtime.device, clouds.environment_sampler, nullptr);
        }
        if (clouds.high_noise_sampler != VK_NULL_HANDLE) {
            vkDestroySampler(runtime.device, clouds.high_noise_sampler, nullptr);
        }
        if (clouds.high_noise_base_view != VK_NULL_HANDLE) {
            vkDestroyImageView(runtime.device, clouds.high_noise_base_view, nullptr);
        }
    }
    device::destroy_image(runtime, clouds.noise);
    device::destroy_image(runtime, clouds.high_noise);
    device::destroy_image(runtime, clouds.shadow);
    device::destroy_image(runtime, clouds.far_shadow);
    device::destroy_image(runtime, clouds.environment);
    device::destroy_image(runtime, clouds.environment_height);
    device::destroy_image(runtime, clouds.map);
    device::destroy_image(runtime, clouds.view_samples);
    device::destroy_image(runtime, clouds.view_sample_depths);
    for (std::uint32_t state = 0; state < 2; ++state) {
        device::destroy_image(runtime, clouds.view_states[state]);
        device::destroy_image(runtime, clouds.view_state_depths[state]);
    }
    clouds = {};
}

void commit_world_rt_clouds(WorldRtClouds& clouds) noexcept {
    clouds.noise_made = clouds.noise_made || clouds.noise_recorded;
    clouds.noise_recorded = false;
    clouds.shadow_made = clouds.shadow_recorded;
    if (clouds.shadow_recorded) {
        clouds.shadow_data = clouds.shadow_recorded_data;
        std::copy(std::begin(clouds.shadow_recorded_body), std::end(clouds.shadow_recorded_body),
            std::begin(clouds.shadow_body));
        clouds.shadow_epoch = clouds.shadow_recorded_epoch;
        clouds.shadow_flash = clouds.shadow_recorded_flash;
    }
    clouds.shadow_recorded = false;
    clouds.view_laid_out = clouds.view_laid_out || clouds.view_recorded_width != 0;
    if (clouds.view_recorded_width != 0) {
        clouds.view_latest ^= 1u;
    }
    clouds.view_width = clouds.view_recorded_width;
    clouds.view_height = clouds.view_recorded_height;
    clouds.view_recorded_width = 0;
    clouds.view_recorded_height = 0;
}

void abort_world_rt_clouds(WorldRtClouds& clouds) noexcept {
    clouds.noise_recorded = false;
    clouds.shadow_recorded = false;
    clouds.view_recorded_width = 0;
    clouds.view_recorded_height = 0;
}

namespace {

// Whether b lies within a part in a thousand of a (and within 1e-3 of it
// near 0); a NaN never does.
bool near_value(const float a, const float b) noexcept {
    return std::abs(a - b) <= 1.0e-3f * std::max({1.0f, std::abs(a), std::abs(b)});
}

template <std::size_t N>
bool near_values(const float (&a)[N], const float (&b)[N]) noexcept {
    for (std::size_t i = 0; i < N; ++i) {
        if (!near_value(a[i], b[i])) {
            return false;
        }
    }
    return true;
}

}  // namespace

WorldRtCloudShadowParts plan_world_rt_cloud_shadow(WorldRtClouds& clouds, const bool with_clouds,
    const WorldRtCloudGpuData& data, const float (&body)[3], const std::uint64_t epoch, const float flash,
    const bool history) noexcept {
    WorldRtCloudShadowParts parts{};
    parts.environment = history ? 2u : 1u;
    if (!with_clouds) {
        clouds.shadow_recorded = false;
        return parts;
    }
    const WorldRtCloudGpuData& made = clouds.shadow_data;
    parts.cumulus = data.cumulus[0][2] > 0.0f || data.cumulus[1][2] > 0.0f;
    const bool had_cumulus = made.cumulus[0][2] > 0.0f || made.cumulus[1][2] > 0.0f;
    // The clock (s) and the wind's carry (m) a frame moves them by: the
    // clouds' clock runs at most some 0.2 s a frame, the wind tens of
    // centimetres; a jump of either is a change.
    const bool clock_runs = std::abs(data.map[3] - made.map[3]) < 2.0f;
    const bool wind_runs = std::abs(data.wind[0] - made.wind[0]) < 50.0f && std::abs(data.wind[1] - made.wind[1]) < 50.0f
        && std::abs(data.air[0] - made.air[0]) < 50.0f && std::abs(data.air[1] - made.air[1]) < 50.0f
        && std::abs(data.wind[2] - made.wind[2]) < 1.0e-3f
        && near_value(data.jet[0], made.jet[0]) && near_value(data.jet[1], made.jet[1])
        && std::abs(data.jet[2] - made.jet[2]) < 80.0f && std::abs(data.jet[3] - made.jet[3]) < 80.0f;
    const float turn = body[0] * clouds.shadow_body[0] + body[1] * clouds.shadow_body[1] + body[2] * clouds.shadow_body[2];
    // cos(0.1 degree).
    const bool body_holds = turn > 0.9999985f;
    const bool steady = clouds.shadow_made && epoch == clouds.shadow_epoch && clock_runs && wind_runs && body_holds
        && near_value(data.wind[3], made.wind[3]) && near_values(data.optics, made.optics)
        && near_values(data.optics2, made.optics2) && near_value(data.air[2], made.air[2])
        && near_value(data.air[3], made.air[3]) && near_values(data.cumulus[0], made.cumulus[0])
        && near_values(data.cumulus[1], made.cumulus[1]) && near_values(data.sheets[0], made.sheets[0])
        && near_values(data.sheets[1], made.sheets[1]) && near_values(data.sheets[2], made.sheets[2])
        && near_values(data.form, made.form) && near_values(data.days, made.days)
        && near_values(data.high, made.high) && near_values(data.sheet_style, made.sheet_style);
    const bool volume_holds = data.shadow[0] == made.shadow[0] && data.shadow[1] == made.shadow[1]
        && data.shadow[2] == made.shadow[2];
    const bool far_holds = data.far_shadow[0] == made.far_shadow[0] && data.far_shadow[1] == made.far_shadow[1]
        && data.far_shadow[2] == made.far_shadow[2];
    const bool map_holds = data.map[0] == made.map[0] && data.map[1] == made.map[1] && data.map[2] == made.map[2];
    parts.steady = steady;
    // Map freshness and reprojection are independent. A changing cloud
    // cover can require new shadow texels without moving the bank out of
    // the camera's history. Large edits and teleports invalidate both.
    parts.reset_view = !history || !clouds.shadow_made || epoch != clouds.shadow_epoch
        || !clock_runs || !wind_runs || !body_holds
        || std::abs(data.wind[3] - made.wind[3]) > 0.03f
        || std::abs(data.optics[0] - made.optics[0]) > 0.002f
        || !near_value(data.form[0], made.form[0]) || !near_value(data.form[1], made.form[1])
        || !near_value(data.form[2], made.form[2]) || flash != clouds.shadow_flash;
    for (int i = 0; i < 3; ++i) {
        const auto changed = [](const float* now, const float* old) {
            return std::abs(now[2] - old[2]) > 0.025f
                || (std::max(now[2], old[2]) > 0.0f && (std::abs(now[0] - old[0]) > 20.0f
                    || std::abs(now[1] - old[1]) > 30.0f || !near_value(now[3], old[3])));
        };
        if (changed(data.sheets[i], made.sheets[i])
            || (i < 2 && changed(data.cumulus[i], made.cumulus[i]))
            || std::abs(data.sheet_style[i] - made.sheet_style[i]) > 0.025f
            || std::abs(data.high[i] - made.high[i]) > 0.025f) parts.reset_view = true;
    }
    if (steady && map_holds && had_cumulus) {
        parts.map = kWorldRtCloudShadowParts;
    }
    if (steady && volume_holds) {
        parts.volume = kWorldRtCloudShadowParts;
    }
    if (steady && far_holds) {
        parts.far = kWorldRtCloudShadowParts;
    }
    if (steady && history) {
        parts.environment = kWorldRtCloudShadowParts;
    }
    // The sky's map holds the flash's light: columns of the frames before
    // would stand beside it in stripes.
    if (parts.reset_view || flash != 0.0f || (clouds.shadow_made && clouds.shadow_flash != 0.0f)) {
        parts.environment = 1u;
    }
    clouds.shadow_recorded_data = data;
    std::copy(std::begin(body), std::end(body), std::begin(clouds.shadow_recorded_body));
    clouds.shadow_recorded_epoch = epoch;
    clouds.shadow_recorded_flash = flash;
    clouds.shadow_recorded = true;
    return parts;
}

WorldRtCloudGpuData build_world_rt_clouds(const WorldRtCloudInput& input) noexcept {
    WorldRtCloudGpuData clouds{};
    // The part of the sky's map, clouds or not, and of the cloud map, the
    // shadow volume and the far map the frame remakes when it remakes parts
    // (kWorldRtCloudShadowParts).
    clouds.shadow[3] = static_cast<float>(input.frame_index % kWorldRtCloudShadowParts);
    clouds.far_shadow[3] = clouds.shadow[3];
    if (!input.overworld) {
        return clouds;
    }
    const WorldRtCloudWeather& weather = input.weather;
    const auto finite = [](const float value, const float low, const float high, const float fallback) {
        return std::isfinite(value) ? std::clamp(value, low, high) : fallback;
    };
    clouds.wind[0] = static_cast<float>(std::isfinite(weather.drift[0]) ? std::fmod(weather.drift[0], kWorldRtCloudDriftWrap) : 0.0);
    clouds.wind[1] = static_cast<float>(std::isfinite(weather.drift[1]) ? std::fmod(weather.drift[1], kWorldRtCloudDriftWrap) : 0.0);
    // The cirrus' turn of the noise's third axis, once every eight hours of
    // the clouds' clock.
    const double seconds = std::isfinite(weather.clock) ? std::max(weather.clock, 0.0) : 0.0;
    clouds.wind[2] = static_cast<float>(std::fmod(seconds / 28800.0, 1.0));
    clouds.wind[3] = finite(weather.cirrus, 0.0f, 1.0f, 0.1f);
    clouds.optics[0] = finite(weather.extinction, 0.0f, 1.0f, 0.1f);
    float phase[4];
    droplet_phase(15.0, phase);
    clouds.optics[1] = phase[0];
    clouds.optics[2] = phase[1];
    clouds.optics[3] = phase[2];
    clouds.optics2[0] = phase[3];
    // Koschmieder: a visibility V is where 2% contrast is left, 3.912 / V.
    const double visibility = std::isfinite(input.visibility_km) ? std::clamp(input.visibility_km, 1.0, 400.0) : 59.4;
    clouds.optics2[1] = static_cast<float>(3.912 / (visibility * 1000.0));
    clouds.optics2[2] = finite(weather.cirrus_altitude, 4000.0f, 16000.0f, 9000.0f);
    clouds.optics2[3] = 1.0f;
    // The shadow volume follows the camera a voxel at a time.
    const double voxel = static_cast<double>(kWorldRtCloudShadowExtent) / kWorldRtCloudShadowSize;
    const double half = 0.5 * static_cast<double>(kWorldRtCloudShadowExtent);
    clouds.shadow[0] = static_cast<float>(std::floor(input.camera_x / voxel) * voxel - half);
    clouds.shadow[1] = kWorldRtCloudShadowExtent;
    clouds.shadow[2] = static_cast<float>(std::floor(input.camera_z / voxel) * voxel - half);
    const double far_texel = static_cast<double>(kWorldRtCloudFarShadowExtent) / kWorldRtCloudFarShadowSize;
    const double far_half = 0.5 * static_cast<double>(kWorldRtCloudFarShadowExtent);
    clouds.far_shadow[0] = static_cast<float>(std::floor(input.camera_x / far_texel) * far_texel - far_half);
    clouds.far_shadow[1] = kWorldRtCloudFarShadowExtent;
    clouds.far_shadow[2] = static_cast<float>(std::floor(input.camera_z / far_texel) * far_texel - far_half);
    // The clouds: each day's cumulus and the sheets, and the heights they
    // span, which the march and the shadow passes keep to.
    float low = 1.0e9f;
    float high = -1.0e9f;
    const float size = finite(weather.size, 0.5f, 2.0f, 1.0f);
    const float puffiness = finite(weather.puffiness, 0.25f, 1.8f, 1.0f);
    clouds.form[0] = size;
    clouds.form[1] = puffiness;
    clouds.form[2] = finite(weather.wisps, 0.0f, 2.0f, 1.0f);
    clouds.form[3] = finite(weather.under_deck, 0.0f, 1.0f, 1.0f);
    clouds.days[0] = finite(weather.days[0], 0.0f, 1.0f, 0.0f);
    clouds.days[1] = finite(weather.days[1], 0.0f, 1.0f, 0.0f);
    // The towers lean downwind 0.15 m per metre of height, about 9 degrees,
    // as the wind's shear over the layer leans fair-weather cumulus.
    const float heading = std::isfinite(weather.heading) ? weather.heading : 0.0f;
    clouds.days[2] = 0.15f * std::cos(heading);
    clouds.days[3] = 0.15f * std::sin(heading);
    float lower_cover = 0.0f;
    for (int day = 0; day < 2; ++day) {
        const WorldRtCumulus& cumulus = weather.cumulus[day];
        const float cover = finite(cumulus.coverage, 0.0f, 1.0f, 0.0f);
        const float base = finite(cumulus.base, 0.0f, 12000.0f, 1200.0f);
        const float depth = finite(cumulus.depth, 50.0f, 12000.0f, 1000.0f);
        const float anvil = finite(cumulus.anvil, 0.0f, 1.0f, 0.0f);
        clouds.cumulus[day][0] = base;
        clouds.cumulus[day][1] = depth;
        clouds.cumulus[day][2] = cover;
        clouds.cumulus[day][3] = anvil;
        lower_cover = std::max(lower_cover, cover);
        // The swells top out at the layer's depth, and the bubbles stand up
        // to 225 m out of them at the weather's size and puffiness
        // (world_rt_clouds.glsl, kCloudBubbleReach).
        if (cover > 0.0f) {
            low = std::min(low, base);
            high = std::max(high, base + depth + 225.0f * size * puffiness);
        }
    }
    for (int s = 0; s < 3; ++s) {
        const WorldRtCloudSheet& sheet = weather.sheets[s];
        const float cover = finite(sheet.coverage, 0.0f, 1.0f, 0.0f);
        clouds.sheets[s][0] = finite(sheet.base, 0.0f, 12000.0f, 3000.0f);
        clouds.sheets[s][1] = finite(sheet.thickness, 0.0f, 12000.0f, 0.0f);
        clouds.sheets[s][2] = cover;
        clouds.sheets[s][3] = finite(sheet.cell * size, 50.0f, 30000.0f, 500.0f);
        clouds.sheet_style[s] = finite(sheet.style, 0.0f, 1.0f, 0.0f);
        if (cover > 0.0f && clouds.sheets[s][1] > 0.0f) {
            lower_cover = std::max(lower_cover, cover);
            // The rain's deck's base hangs below its height (scud / virga).
            const float drop = s == 2 ? kWorldRtCloudDeckDrop * 3.0f : 0.0f;
            low = std::min(low, std::max(clouds.sheets[s][0] - drop, 120.0f));
            high = std::max(high, clouds.sheets[s][0] + clouds.sheets[s][1]);
        }
    }
    clouds.sheet_style[3] = finite(weather.front_strength, 0.0f, 1.0f, 0.35f);
    clouds.high[0] = finite(weather.high[0], 0.0f, 1.0f, 0.75f);
    clouds.high[1] = finite(weather.high[1], 0.0f, 1.0f, 0.25f);
    clouds.high[2] = finite(weather.high[2], 0.0f, 1.0f, 0.0f);
    clouds.high[3] = lower_cover;
    // Upper-tropospheric jet stream veers ~18 degrees clockwise from the
    // boundary-layer cloud wind; project unwrapped air travel into the jet
    // frame and wrap seamlessly at kWorldRtCloudDriftWrap.
    const double jet_heading = static_cast<double>(heading) + 0.32;
    const double cos_jet = std::cos(jet_heading);
    const double sin_jet = std::sin(jet_heading);
    const double air_x_unwrapped = std::isfinite(input.air[0]) ? input.air[0] : 0.0;
    const double air_z_unwrapped = std::isfinite(input.air[1]) ? input.air[1] : 0.0;
    const auto wrap_positive = [](double v) {
        double r = std::fmod(v, kWorldRtCloudDriftWrap);
        if (r < 0.0) {
            r += kWorldRtCloudDriftWrap;
        }
        return static_cast<float>(r);
    };
    clouds.jet[0] = static_cast<float>(cos_jet);
    clouds.jet[1] = static_cast<float>(sin_jet);
    clouds.jet[2] = wrap_positive(1.5 * (air_x_unwrapped * cos_jet + air_z_unwrapped * sin_jet));
    clouds.jet[3] = wrap_positive(1.5 * (-air_x_unwrapped * sin_jet + air_z_unwrapped * cos_jet));
    clouds.air[0] = static_cast<float>(std::isfinite(input.air[0]) ? input.air[0] : 0.0);
    clouds.air[1] = static_cast<float>(std::isfinite(input.air[1]) ? input.air[1] : 0.0);
    clouds.air[2] = low < high ? low : 0.0f;
    clouds.air[3] = low < high ? high : 0.0f;
    // The ground's shadow map about where the camera's own ray toward the
    // body crosses the lowest base, the shaders' direction toward it
    // (cloudSunShadow) from the camera, or from sea level for a camera at or
    // over the base, a texel at a time; within the far map.
    double toward[3]{0.0, 1.0, 0.0};
    if (input.body_lights && std::isfinite(input.body[0]) && std::isfinite(input.body[1])
        && std::isfinite(input.body[2])) {
        const double y = std::max(static_cast<double>(input.body[1]), 1.0e-3);
        const double length = std::sqrt(input.body[0] * input.body[0] + y * y + input.body[2] * input.body[2]);
        toward[0] = input.body[0] / length;
        toward[1] = y / length;
        toward[2] = input.body[2] / length;
    }
    constexpr double kSeaLevel = 63.0;
    const double base_y = kSeaLevel + static_cast<double>(clouds.air[2]);
    const double from_y = std::isfinite(input.camera_y) && input.camera_y < base_y ? input.camera_y : kSeaLevel;
    const double rise = std::max(base_y - from_y, 0.0) / toward[1];
    const double ground_texel = static_cast<double>(kWorldRtCloudGroundShadowExtent) / kWorldRtCloudGroundShadowSize;
    const double ground_half = 0.5 * static_cast<double>(kWorldRtCloudGroundShadowExtent);
    const double reach = far_half - ground_half - far_texel;
    const double ground_x = input.camera_x + std::clamp(toward[0] * rise, -reach, reach);
    const double ground_z = input.camera_z + std::clamp(toward[2] * rise, -reach, reach);
    clouds.ground_shadow[0] = static_cast<float>(std::floor(ground_x / ground_texel) * ground_texel - ground_half);
    clouds.ground_shadow[1] = kWorldRtCloudGroundShadowExtent;
    clouds.ground_shadow[2] = static_cast<float>(std::floor(ground_z / ground_texel) * ground_texel - ground_half);
    // The cloud map about the camera in the air, a texel at a time, so that
    // its texels keep to the air as it moves.
    const double map_texel = static_cast<double>(kWorldRtCloudMapExtent) / kWorldRtCloudMapSize;
    const double map_half = 0.5 * static_cast<double>(kWorldRtCloudMapExtent);
    const double air_x = input.camera_x - (std::isfinite(input.air[0]) ? input.air[0] : 0.0);
    const double air_z = input.camera_z - (std::isfinite(input.air[1]) ? input.air[1] : 0.0);
    clouds.map[0] = static_cast<float>(std::floor(air_x / map_texel) * map_texel - map_half);
    clouds.map[1] = static_cast<float>(std::floor(air_z / map_texel) * map_texel - map_half);
    clouds.map[2] = kWorldRtCloudMapExtent;
    clouds.map[3] = static_cast<float>(std::fmod(seconds, 86400.0 * 30.0));
    return clouds;
}

}  // namespace renderer::frame
