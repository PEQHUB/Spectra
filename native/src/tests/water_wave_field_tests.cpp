// The water's field of waves on the GPU (rtxpt/water_wave_field.h,
// shaders/rtxpt/minecraft_water_waves.hlsl), against reference answers: the
// cascades' slopes have the mean square the host calibrates them to
// (Parseval: the sum of the spectrum's variances, frame/water_waves.h), within
// 8% for one draw of a random field, and no mean (no frequency at 0); their
// squares along the wind and across it sum to the slope's squared length (a
// turn keeps lengths); each level's texel is the mean of the four under it;
// the gusts' shares have a mean square of 1 within 10%.

#include "device/gpu_allocator.h"
#include "device/gpu_runtime.h"
#include "frame/water_waves.h"
#include "rtxpt/water_wave_field.h"
#include "tests/rtxpt_test_device.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>

namespace {

constexpr std::uint32_t kSize = renderer::frame::kWaterWaveSize;
constexpr std::uint32_t kLayers = renderer::frame::kWaterWaveCascades + 1;
constexpr std::uint32_t kGusts = renderer::frame::kWaterWaveCascades;

void require(const bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

float half_to_float(const std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u;
    const std::uint32_t exponent = (h >> 10) & 31u;
    const std::uint32_t mantissa = h & 1023u;
    float value = 0.0f;
    if (exponent == 0) {
        value = std::ldexp(static_cast<float>(mantissa), -24);
    } else if (exponent == 31) {
        value = mantissa == 0 ? INFINITY : NAN;
    } else {
        value = std::ldexp(static_cast<float>(mantissa + 1024u), static_cast<int>(exponent) - 25);
    }
    return sign != 0 ? -value : value;
}

// A texel's four half floats from a tightly packed copy of levels.
std::array<float, 4> texel(const std::uint8_t* data, const std::uint32_t side, const std::uint32_t layer,
    const std::uint32_t x, const std::uint32_t z) {
    std::array<std::uint16_t, 4> halves{};
    std::memcpy(halves.data(), data + ((std::size_t{layer} * side + z) * side + x) * 8, 8);
    return {half_to_float(halves[0]), half_to_float(halves[1]), half_to_float(halves[2]), half_to_float(halves[3])};
}

int run() {
    renderer::tests::RtxptTestDevice test_device;
    renderer::tests::create_rtxpt_test_device(test_device, "water_wave_field_tests", false);
    const VkDevice vk = test_device.device;
    renderer::device::GpuAllocatorCreateInfo allocator_info;
    allocator_info.instance = test_device.instance;
    allocator_info.physical_device = test_device.physical_device;
    allocator_info.device = vk;
    allocator_info.api_version = VK_API_VERSION_1_3;
    allocator_info.get_instance_proc_addr = &vkGetInstanceProcAddr;
    allocator_info.get_device_proc_addr = &vkGetDeviceProcAddr;
    const std::unique_ptr<renderer::device::GpuAllocator> allocator =
        renderer::device::create_gpu_allocator(allocator_info);
    std::recursive_mutex submit_mutex;
    renderer::device::GpuRuntimeContext runtime;
    runtime.physical_device = test_device.physical_device;
    runtime.device = vk;
    runtime.queue = test_device.queue;
    runtime.queue_family = test_device.queue_family;
    runtime.allocator = allocator.get();
    runtime.queue_submit_mutex = &submit_mutex;

    renderer::rtxpt::WaterWaveField field;
    std::string error;
    require(field.create(runtime, 1.0f, error), error.c_str());

    // A breeze over the water, the clock some way into its hour.
    const renderer::frame::WaterWaves waves = renderer::frame::make_water_waves(1234.5, 5.0f, 0.4f, 1.0f, 100.0, 100.0);
    double calibrated = 0.0;
    for (const renderer::frame::WaterWaveShape& shape : renderer::frame::kWaterWaveShapes) {
        calibrated += renderer::frame::water_wave_band_variance(shape, waves.wind);
    }
    calibrated *= static_cast<double>(waves.gain) * waves.gain;

    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.queueFamilyIndex = test_device.queue_family;
    VkCommandPool pool = VK_NULL_HANDLE;
    require(vkCreateCommandPool(vk, &pool_info, nullptr, &pool) == VK_SUCCESS, "vkCreateCommandPool");
    VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    require(vkAllocateCommandBuffers(vk, &allocate, &cmd) == VK_SUCCESS, "vkAllocateCommandBuffers");

    // All levels of the frame's layers, copied out.
    constexpr std::uint32_t kLevels = 10;
    std::array<VkDeviceSize, kLevels> offsets{};
    VkDeviceSize total_bytes = 0;
    for (std::uint32_t level = 0; level < kLevels; ++level) {
        offsets[level] = total_bytes;
        const std::uint32_t side = kSize >> level;
        total_bytes += VkDeviceSize{kLayers} * side * side * 8;
    }
    renderer::device::BufferResource readback = renderer::device::create_buffer(runtime, total_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    require(readback.mapped != nullptr, "the readback is mapped");

    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    require(vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS, "vkBeginCommandBuffer");
    const renderer::rtxpt::WaterWaveView view = field.record(runtime, cmd, waves, 1.0f / 60.0f);
    require(view.present && view.layer_before == view.layer, "the first frame's field is its own frame before");
    VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &memory, 0,
        nullptr, 0, nullptr);
    std::array<VkBufferImageCopy, kLevels> copies{};
    for (std::uint32_t level = 0; level < kLevels; ++level) {
        copies[level].bufferOffset = offsets[level];
        copies[level].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, view.layer, kLayers};
        copies[level].imageExtent = VkExtent3D{kSize >> level, kSize >> level, 1};
    }
    vkCmdCopyImageToBuffer(cmd, field.image(), VK_IMAGE_LAYOUT_GENERAL, readback.buffer, kLevels, copies.data());
    memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &memory, 0, nullptr, 0,
        nullptr);
    require(vkEndCommandBuffer(cmd) == VK_SUCCESS, "vkEndCommandBuffer");
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &cmd;
    require(vkQueueSubmit(test_device.queue, 1, &submit, VK_NULL_HANDLE) == VK_SUCCESS, "vkQueueSubmit");
    require(vkQueueWaitIdle(test_device.queue) == VK_SUCCESS, "vkQueueWaitIdle");

    const auto* level0 = static_cast<const std::uint8_t*>(readback.mapped);
    double mean_square = 0.0;
    for (std::uint32_t c = 0; c < renderer::frame::kWaterWaveCascades; ++c) {
        double sum[2]{};
        double squares = 0.0;
        double turned = 0.0;
        for (std::uint32_t z = 0; z < kSize; ++z) {
            for (std::uint32_t x = 0; x < kSize; ++x) {
                const std::array<float, 4> t = texel(level0, kSize, c, x, z);
                require(std::isfinite(t[0]) && std::isfinite(t[1]) && std::isfinite(t[2]) && std::isfinite(t[3]),
                    "every texel is finite");
                sum[0] += t[0];
                sum[1] += t[1];
                squares += static_cast<double>(t[0]) * t[0] + static_cast<double>(t[1]) * t[1];
                turned += static_cast<double>(t[2]) + t[3];
            }
        }
        const double texels = static_cast<double>(kSize) * kSize;
        std::printf("cascade %u: mean slope (%.2e, %.2e), mean square %.4e, along and across the wind %.4e\n", c,
            sum[0] / texels, sum[1] / texels, squares / texels, turned / texels);
        require(std::abs(sum[0] / texels) < 1.0e-3 && std::abs(sum[1] / texels) < 1.0e-3, "a cascade's slopes have no mean");
        require(std::abs(turned / squares - 1.0) < 0.01, "the squares along the wind and across it sum to the slope's");
        mean_square += squares / texels;
    }
    std::printf("slopes' mean square %.4e, calibrated %.4e\n", mean_square, calibrated);
    require(std::abs(mean_square / calibrated - 1.0) < 0.08, "the slopes' mean square is the calibrated variance");

    // Each level's texel (levels 1..9) is the mean of the four under it.
    double worst = 0.0;
    for (std::uint32_t level = 1; level < kLevels; ++level) {
        const auto* fine = level0 + offsets[level - 1];
        const auto* coarse_data = level0 + offsets[level];
        const std::uint32_t fine_side = kSize >> (level - 1);
        const std::uint32_t coarse_side = kSize >> level;
        const std::uint32_t step_x = coarse_side > 32 ? 5u : 1u;
        const std::uint32_t step_z = coarse_side > 32 ? 7u : 1u;
        for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
            for (std::uint32_t z = 0; z < coarse_side; z += step_z) {
                for (std::uint32_t x = 0; x < coarse_side; x += step_x) {
                    const std::array<float, 4> coarse = texel(coarse_data, coarse_side, layer, x, z);
                    for (std::uint32_t channel = 0; channel < 4; ++channel) {
                        double mean = 0.0;
                        for (std::uint32_t q = 0; q < 4; ++q) {
                            mean += 0.25 * texel(fine, fine_side, layer, 2 * x + (q & 1u), 2 * z + (q >> 1u))[channel];
                        }
                        worst = std::max(worst, std::abs(coarse[channel] - mean) / std::max(std::abs(mean), 0.01));
                    }
                }
            }
        }
    }
    std::printf("levels 1..9 against the mean of the four below: worst %.2e\n", worst);
    require(worst < 0.01, "each level's texel is the mean of the four under it");

    // The gusts' shares.
    double gusts[2]{};
    for (std::uint32_t z = 0; z < kSize; ++z) {
        for (std::uint32_t x = 0; x < kSize; ++x) {
            const std::array<float, 4> t = texel(level0, kSize, kGusts, x, z);
            require(t[0] > 0.5f && t[0] < 1.4f && t[1] > 0.5f && t[1] < 1.4f, "a gust's share lies in its range");
            gusts[0] += static_cast<double>(t[0]) * t[0];
            gusts[1] += static_cast<double>(t[1]) * t[1];
        }
    }
    const double texels = static_cast<double>(kSize) * kSize;
    std::printf("gusts' mean squares %.3f %.3f\n", gusts[0] / texels, gusts[1] / texels);
    require(std::abs(gusts[0] / texels - 1.0) < 0.1 && std::abs(gusts[1] / texels - 1.0) < 0.1,
        "the gusts' shares have a mean square of 1");

    renderer::device::destroy_buffer(runtime, readback);
    field.destroy(runtime);
    vkDestroyCommandPool(vk, pool, nullptr);
    return 0;
}

}  // namespace

int main() {
    try {
        return run();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "water_wave_field_tests failed: %s\n", error.what());
        return 1;
    }
}
