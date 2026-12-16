// DLSS-G's kernels through NVAPI; see dlssg_kernels.h.

#include "dlssg_kernels.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

#include <windows.h>
#include <bcrypt.h>

#include "../diag/engine_log.h"
#include "dlssg_cubins.hpp"

struct ID3D12Device;
struct ID3D12GraphicsCommandList;

namespace renderer::present::dlssg_kernels {
namespace {

// --- NVAPI's CuModule functions, as nvapi.h and nvapi_interface.h declare them.
// DLSS-G 310.9.16 looks up these, never LaunchCuKernelChainEx.

constexpr std::uint32_t kCreateCuModule = 0xad1a677du;
constexpr std::uint32_t kCreateCuFunction = 0xe2436e22u;
constexpr std::uint32_t kLaunchCuKernelChain = 0x24973538u;
constexpr std::uint32_t kDestroyCuModule = 0x41c65285u;
constexpr std::uint32_t kDestroyCuFunction = 0xdf295ea6u;

struct Dim3 {
    std::uint32_t x;
    std::uint32_t y;
    std::uint32_t z;
};

// NVAPI_CU_KERNEL_LAUNCH_PARAMS.
struct LaunchParams {
    void* function;
    Dim3 grid;
    Dim3 block;
    std::uint32_t shared_bytes;
    const void* params;
    std::uint32_t param_size;
};
static_assert(sizeof(LaunchParams) == 56);
static_assert(offsetof(LaunchParams, params) == 40 && offsetof(LaunchParams, param_size) == 48);

using QueryInterface = void*(__cdecl*)(std::uint32_t id);
using CreateModule = int(__cdecl*)(ID3D12Device*, const void* blob, std::uint32_t size, void** module);
using CreateFunction = int(__cdecl*)(ID3D12Device*, void* module, const char* name, void** function);
using Launch = int(__cdecl*)(ID3D12GraphicsCommandList*, const LaunchParams* kernels, std::uint32_t count);
using Destroy = int(__cdecl*)(ID3D12Device*, void* object);

using Sha256 = std::array<std::uint8_t, 32>;

// --- the stock kernels we replace

// Our kernels (kernels/dlssg), built for SM 12.0. Another GPU refuses them,
// and every kernel stays stock there.
struct Module {
    const char* name;
    std::span<const std::uint8_t> cubin;
};
enum : std::uint32_t { kBlend, kPull, kIntermScatter, kPushFine, kNetwork };
constexpr std::array kModules{
    Module{"blend", renderer_kernels::dlssg_blend_cubin},
    Module{"pull", renderer_kernels::dlssg_pull_cubin},
    Module{"interm_scatter", renderer_kernels::dlssg_interm_scatter_cubin},
    Module{"push_fine", renderer_kernels::dlssg_push_fine_cubin},
    Module{"network", renderer_kernels::dlssg_network_cubin},
};

consteval Sha256 sha256_of(std::string_view hex) {
    Sha256 digest{};
    const auto nibble = [](char c) {
        return static_cast<std::uint8_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    };
    for (std::size_t i = 0; i < digest.size(); ++i) {
        digest[i] = static_cast<std::uint8_t>(nibble(hex[2 * i]) << 4 | nibble(hex[2 * i + 1]));
    }
    return digest;
}

// A value of a launch's parameter block.
template <typename T>
T at(const LaunchParams& launch, std::size_t offset) noexcept {
    T value{};
    std::memcpy(&value, static_cast<const std::uint8_t*>(launch.params) + offset, sizeof(value));
    return value;
}

// A layer of DLSS-G's network: the channels its stock module was compiled
// for, the pixels a block of ours covers, ours' grid depth and block, and the
// stock launch's grid depth and block (0: any).
struct Layer {
    std::uint32_t in_channels = 0;
    std::uint32_t out_channels = 0;
    std::uint32_t tile_width = 0;
    std::uint32_t tile_height = 0;
    std::uint32_t depth = 0;
    Dim3 block{};
    std::uint32_t stock_depth = 0;
    Dim3 stock_block{};
};

struct Rule;
// Whether a stock launch is one ours computes byte for byte, and if so ours'
// launch shape for it, in ours: a copy of the stock launch with ours' function.
using Fit = bool (*)(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept;

// A stock kernel, by its module's SHA-256 and its name, and ours in its place,
// which reads the stock kernel's parameter block as it is.
struct Rule {
    Sha256 module;
    std::string_view function;
    std::uint32_t ours;  // in kModules
    std::string_view ours_function;
    Fit fit;
    Layer layer{};
};

// A launch with the parameter block and the one-dimensional block the stock
// kernel was compared with ours at, and no dynamic shared memory.
bool shaped(const LaunchParams& launch, std::uint32_t param_size, std::uint32_t threads) noexcept {
    return launch.params != nullptr && launch.param_size == param_size && launch.shared_bytes == 0
        && launch.block.x == threads && launch.block.y == 1 && launch.block.z == 1;
}

// The interpolation kernels, one launch each per generated frame. Ours were
// compared with stock at every byte of every output (12-15: outputs from
// 1920x1080 to 5120x2160, renders from a third of the output to all of it,
// SDR and HDR, 2x and 4x).

bool fit_blend(const Rule&, const LaunchParams& stock, LaunchParams&) noexcept {
    if (!shaped(stock, 248, 256)) return false;
    const auto downsampling = at<std::int32_t>(stock, 232);
    return downsampling == 1 || downsampling == 2 || downsampling == 4 || downsampling == 8 || downsampling == 16;
}

bool fit_pull(const Rule&, const LaunchParams& stock, LaunchParams&) noexcept {
    return shaped(stock, 152, 256) && at<std::int32_t>(stock, 148) > 0;
}

// Ours runs blocks of 256 threads where stock runs 324, on the same grid.
bool fit_interm_scatter(const Rule&, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!shaped(stock, 144, 324)) return false;
    ours.block = Dim3{256, 1, 1};
    return true;
}

// A block of ours covers 8x8 of stock's, from mip levels 10 to 13.
bool fit_push_fine(const Rule&, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!shaped(stock, 72, 256) || stock.grid.z != 1) return false;
    const auto level = at<std::int32_t>(stock, 56);
    if (level < 10 || level > 13) return false;
    ours.grid.x = (stock.grid.x + 7) / 8;
    ours.grid.y = (stock.grid.y + 7) / 8;
    return true;
}

// The network's layers: convolutions, pooling and upsampling over FP16 NHWC
// images, a module for each layer's channels. Ours were compared with stock at
// every byte of every output of every launch (12-15: outputs from 1920x1080 to
// 5120x2160, renders from a third of the output to all of it, SDR and HDR, 2x
// and 4x). The images' sizes follow the output, not the render. A block of
// ours covers a tile of the image a fit names.

// The largest width or height of a layer's image ours is launched at.
constexpr std::uint32_t kLargestSide = 4096;

bool side(std::uint32_t value) noexcept { return value != 0 && value <= kLargestSide; }

// A non-null address, a multiple of alignment.
bool aligned(std::uint64_t address, std::uint64_t alignment) noexcept {
    return address != 0 && address % alignment == 0;
}

// Whether the four 32-bit integers at offset are these: an image's or
// weights' shape.
bool shape(const LaunchParams& launch, std::size_t offset, const std::array<std::uint32_t, 4>& values) noexcept {
    for (std::size_t i = 0; i < values.size(); ++i) {
        if (at<std::uint32_t>(launch, offset + 4 * i) != values[i]) return false;
    }
    return true;
}

// A layer's launch as ours was compared at: a parameter block of at least
// bytes, and the stock grid depth and block.
bool layer_launch(const Rule& rule, const LaunchParams& stock, std::uint32_t bytes) noexcept {
    const Layer& layer = rule.layer;
    if (stock.params == nullptr || stock.param_size < bytes || stock.grid.x == 0 || stock.grid.y == 0
        || stock.grid.z == 0 || stock.block.x == 0 || stock.block.y == 0 || stock.block.z == 0) {
        return false;
    }
    if (layer.stock_depth != 0 && stock.grid.z != layer.stock_depth) return false;
    return layer.stock_block.x == 0
        || (stock.block.x == layer.stock_block.x && stock.block.y == layer.stock_block.y
            && stock.block.z == layer.stock_block.z);
}

// Ours over a width x height image, a block a tile.
bool tiles(const Rule& rule, std::uint32_t width, std::uint32_t height, LaunchParams& ours) noexcept {
    const Layer& layer = rule.layer;
    ours.grid = Dim3{(width + layer.tile_width - 1) / layer.tile_width,
        (height + layer.tile_height - 1) / layer.tile_height, layer.depth};
    ours.block = layer.block;
    ours.shared_bytes = 0;
    return true;
}

// k_conv_fp16_nhwc, 3x3: weights and biases +0, the input +8 (width +16,
// height +20) with a pixel of padding on every side (+24, +28), the output
// +32 (width +40, height +44).
bool fit_conv3x3(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!layer_launch(rule, stock, 48)) return false;
    const auto width = at<std::uint32_t>(stock, 16);
    const auto height = at<std::uint32_t>(stock, 20);
    return aligned(at<std::uint64_t>(stock, 0), 8) && aligned(at<std::uint64_t>(stock, 8), 16)
        && aligned(at<std::uint64_t>(stock, 32), 4) && side(width) && side(height)
        && at<std::uint32_t>(stock, 24) == width + 2 && at<std::uint32_t>(stock, 28) == height + 2
        && at<std::uint32_t>(stock, 40) == width && at<std::uint32_t>(stock, 44) == height
        && tiles(rule, width, height, ours);
}

// k_conv_fp16_nhwc, 1x1: weights and biases +0, the input +8 (width +16,
// height +20), the output +24 (width +32, height +36).
bool fit_conv1x1(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!layer_launch(rule, stock, 40)) return false;
    const auto width = at<std::uint32_t>(stock, 16);
    const auto height = at<std::uint32_t>(stock, 20);
    return aligned(at<std::uint64_t>(stock, 0), 8) && aligned(at<std::uint64_t>(stock, 8), 16)
        && aligned(at<std::uint64_t>(stock, 24), 4) && side(width) && side(height)
        && at<std::uint32_t>(stock, 32) == width && at<std::uint32_t>(stock, 36) == height
        && tiles(rule, width, height, ours);
}

// k_pooling, 2x2 max: the input +0 (width +16, height +20), the output +8
// (width +24, height +28), channels +32. Ours' block follows the output's
// rows.
bool fit_max_pool(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!layer_launch(rule, stock, 36)) return false;
    const auto in_width = at<std::uint32_t>(stock, 16);
    const auto in_height = at<std::uint32_t>(stock, 20);
    const auto width = at<std::uint32_t>(stock, 24);
    const auto height = at<std::uint32_t>(stock, 28);
    const auto channels = at<std::uint32_t>(stock, 32);
    if (!aligned(at<std::uint64_t>(stock, 0), 16) || !aligned(at<std::uint64_t>(stock, 8), 16) || in_width == 0
        || in_height == 0 || in_width > 8192 || in_height > 8192 || width == 0 || height == 0 || width > in_width
        || height > in_height || (width - 1) * 2 >= in_width || (height - 1) * 2 >= in_height || channels == 0
        || channels % 8 != 0 || channels > 2048) {
        return false;
    }
    const std::uint32_t row = width * (channels / 8);
    const std::uint32_t threads = row <= 512 ? 32 : height <= 72 ? 64 : 128;
    ours.grid = Dim3{(row + threads - 1) / threads, height, 1};
    ours.block = Dim3{threads, 1, 1};
    ours.shared_bytes = 0;
    return true;
}

// custom_block0_conv2_kernel, 3x3, 64 channels in and out: weights +0, biases
// +8, their shape +16, the input +32 and the residual +40, the input's shape
// +48, the output +64 and its shape +72, whether the residual is added +88.
bool fit_block0_conv2(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!layer_launch(rule, stock, 92)) return false;
    const auto height = at<std::uint32_t>(stock, 52);
    const auto width = at<std::uint32_t>(stock, 56);
    const auto residual = at<std::uint32_t>(stock, 88);
    return aligned(at<std::uint64_t>(stock, 0), 4) && aligned(at<std::uint64_t>(stock, 8), 4)
        && aligned(at<std::uint64_t>(stock, 32), 16) && aligned(at<std::uint64_t>(stock, 64), 4)
        && (residual == 0 || (residual == 1 && aligned(at<std::uint64_t>(stock, 40), 4)))
        && shape(stock, 16, {64, 3, 3, 64}) && shape(stock, 48, {1, height, width, 64})
        && shape(stock, 72, {1, height, width, 64}) && side(width) && side(height) && tiles(rule, width, height, ours);
}

// The 3x3 convolutions followed by a 2x2 average pool: weights +0, biases +8,
// their shape +16, the input +32 and its shape +40, the output +56 and its
// shape +64, half the input's width and height. A block of ours covers a tile
// of the input.
bool conv_avg_pool(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!layer_launch(rule, stock, 80)) return false;
    const auto height = at<std::uint32_t>(stock, 44);
    const auto width = at<std::uint32_t>(stock, 48);
    const std::uint32_t out = rule.layer.out_channels;
    return aligned(at<std::uint64_t>(stock, 0), 4) && aligned(at<std::uint64_t>(stock, 8), 4)
        && at<std::uint64_t>(stock, 32) != 0 && aligned(at<std::uint64_t>(stock, 56), 4)
        && at<std::uint32_t>(stock, 16) == out && at<std::uint32_t>(stock, 20) == 3 && at<std::uint32_t>(stock, 24) == 3
        && at<std::uint32_t>(stock, 40) == 1 && side(width) && side(height) && width % 2 == 0 && height % 2 == 0
        && shape(stock, 64, {1, height / 2, width / 2, out}) && tiles(rule, width, height, ours);
}

// custom_block0_convPre_kernel: up to 16 input channels, an even count,
// whatever the weights' shape says.
bool fit_conv_pre(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!conv_avg_pool(rule, stock, ours)) return false;
    const auto channels = at<std::uint32_t>(stock, 52);
    return channels != 0 && channels <= 16 && channels % 2 == 0 && at<std::uint64_t>(stock, 32) % 4 == 0;
}

// The layer's input channels, in the weights' shape too, and the input's
// alignment.
bool conv_avg_pool_from(const Rule& rule, const LaunchParams& stock, LaunchParams& ours,
    std::uint64_t alignment) noexcept {
    return conv_avg_pool(rule, stock, ours) && at<std::uint32_t>(stock, 28) == rule.layer.in_channels
        && at<std::uint32_t>(stock, 52) == rule.layer.in_channels && at<std::uint64_t>(stock, 32) % alignment == 0;
}

// custom_block1_conv0_kernel.
bool fit_block1_conv0(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    return conv_avg_pool_from(rule, stock, ours, 4);
}

// custom_block0_conv0_c8_kernel, custom_block0_conv1_kernel and
// custom_block1_conv1_kernel.
bool fit_conv_avg_pool(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    return conv_avg_pool_from(rule, stock, ours, 16);
}

// custom_block1_conv_bot1_hf_kernel, 3x3, 16 channels in and 8 out, over
// three branches: weights +0, biases +8, their shape +16, the inputs +32, +40,
// +48 and residuals +56, +64, +72, the inputs' shape +80, the output +96, and
// the branches' shapes +104, +120, +136 (4, 1 and 3 channels at twice the
// input's width and height).
bool fit_bot1_hf(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!layer_launch(rule, stock, 152)) return false;
    const auto height = at<std::uint32_t>(stock, 84);
    const auto width = at<std::uint32_t>(stock, 88);
    return aligned(at<std::uint64_t>(stock, 0), 4) && aligned(at<std::uint64_t>(stock, 8), 4)
        && aligned(at<std::uint64_t>(stock, 32), 16) && aligned(at<std::uint64_t>(stock, 40), 16)
        && aligned(at<std::uint64_t>(stock, 48), 16) && at<std::uint64_t>(stock, 56) != 0
        && at<std::uint64_t>(stock, 64) != 0 && at<std::uint64_t>(stock, 72) != 0
        && at<std::uint64_t>(stock, 96) != 0 && shape(stock, 16, {8, 3, 3, 16})
        && shape(stock, 80, {1, height, width, 16}) && side(width) && side(height)
        && shape(stock, 104, {1, 2 * height, 2 * width, 4}) && shape(stock, 120, {1, 2 * height, 2 * width, 1})
        && shape(stock, 136, {1, 2 * height, 2 * width, 3}) && tiles(rule, 2 * width, 2 * height, ours);
}

// custom_block1_conv_bot0_hf_kernel, 3x3, 32 channels in and 16 out, to three
// outputs: weights +0, biases +8, their shape +16, the input +32 and its shape
// +40, the outputs +56, +64, +72 and their shape +80, twice the input's width
// and height.
bool fit_bot0_hf(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!layer_launch(rule, stock, 96)) return false;
    const auto height = at<std::uint32_t>(stock, 44);
    const auto width = at<std::uint32_t>(stock, 48);
    return aligned(at<std::uint64_t>(stock, 0), 4) && aligned(at<std::uint64_t>(stock, 8), 4)
        && aligned(at<std::uint64_t>(stock, 32), 16) && aligned(at<std::uint64_t>(stock, 56), 4)
        && aligned(at<std::uint64_t>(stock, 64), 4) && aligned(at<std::uint64_t>(stock, 72), 4)
        && shape(stock, 16, {16, 3, 3, 32}) && shape(stock, 40, {1, height, width, 32}) && side(width)
        && side(height) && shape(stock, 80, {1, 2 * height, 2 * width, 16})
        && tiles(rule, 2 * width, 2 * height, ours);
}

// custom_upsample_hf_kernel, 2x, over three branches: the inputs +0, +24, +48
// and the outputs +72, +96, +120, each an address and its height +12, width
// +16 and channels +20 (1 to 4); every output the same size.
bool fit_upsample_hf(const Rule& rule, const LaunchParams& stock, LaunchParams& ours) noexcept {
    if (!layer_launch(rule, stock, 144)) return false;
    const auto height = at<std::uint32_t>(stock, 72 + 12);
    const auto width = at<std::uint32_t>(stock, 72 + 16);
    for (std::size_t branch = 0; branch < 3; ++branch) {
        const std::size_t in = 24 * branch;
        const std::size_t out = 72 + 24 * branch;
        const auto input = at<std::uint64_t>(stock, in);
        const auto output = at<std::uint64_t>(stock, out);
        const auto in_height = at<std::uint32_t>(stock, in + 12);
        const auto in_width = at<std::uint32_t>(stock, in + 16);
        const auto channels = at<std::uint32_t>(stock, in + 20);
        if (input == 0 || output == 0 || !side(in_width) || !side(in_height) || channels == 0 || channels > 4
            || at<std::uint32_t>(stock, out + 12) != 2 * in_height || at<std::uint32_t>(stock, out + 16) != 2 * in_width
            || at<std::uint32_t>(stock, out + 20) != channels || at<std::uint32_t>(stock, out + 12) != height
            || at<std::uint32_t>(stock, out + 16) != width || (channels == 4 && (input % 8 != 0 || output % 8 != 0))) {
            return false;
        }
    }
    return tiles(rule, width, height, ours);
}

// DLSS-G 310.9.16.0's modules (both its builds: the NGX model store's and
// Streamline 2.14.16's). The network's layers: their stock modules' channels,
// the tile of ours, ours' grid depth and block, the stock grid depth and block.
constexpr std::array kRules{
    Rule{sha256_of("2e68345fd666557df38901994810e11a14379877ec4d77e925556c8d890ef2c6"),
        "Kernel_BlendCandidatesFused", kBlend, "Kernel_BlendCandidatesFused", &fit_blend},
    Rule{sha256_of("f6583f425c155976c564dfef8e4cb744e47195e00bffd65e7539e8f6efac0930"), "Kernel_OutputPull", kPull,
        "Kernel_OutputPull", &fit_pull},
    Rule{sha256_of("fba7599cc9cdc1eed947ad5adb94436052e8c17ad7fd268c2590ab36a0c731e9"),
        "Kernel_EstimateIntermMvecsScatter", kIntermScatter, "Kernel_EstimateIntermMvecsScatter",
        &fit_interm_scatter},
    Rule{sha256_of("977a72f34f183d60e569b50fe87f5a8a1bce209db44d3c7fe5ffda94b8ed6380"), "Kernel_OutputPushFine",
        kPushFine, "Kernel_OutputPushFine", &fit_push_fine},
    Rule{sha256_of("c74961f6f71f4e7bac5b216cc704b10a0fdd6f0987352fdd315f371467ca7187"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_3x3_c74961f6f71f_v3", &fit_conv3x3, Layer{128, 128, 16, 2, 8, {32, 2, 1}, 1, {32, 2, 4}}},
    Rule{sha256_of("7f9c1f110e8ec9347aa968bc9019e5ffc8839057987a2e5676a0f64637c8df2d"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_3x3_7f9c1f110e8e_v1", &fit_conv3x3, Layer{48, 32, 16, 8, 1, {32, 4, 1}, 1, {32, 4, 1}}},
    Rule{sha256_of("6f2ffbe7faacde8119719d92dacde40f21ddd562878381b81654dad7a66775dd"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_3x3_6f2ffbe7faac_v2", &fit_conv3x3, Layer{128, 256, 16, 2, 16, {32, 2, 1}, 2, {32, 1, 8}}},
    Rule{sha256_of("e925f51165408fae4657d50247b10304802d46979b863712aeff844a217ade63"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_3x3_e925f5116540_v2", &fit_conv3x3, Layer{64, 128, 16, 2, 4, {32, 4, 1}, 1, {32, 1, 4}}},
    Rule{sha256_of("331853771cae4aa041038d8e9c74dcb1f8d0d38b4d5603e2e8d079ad1e44fd04"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_331853771cae", &fit_conv1x1, Layer{512, 256, 16, 1, 32, {32, 1, 1}, 16, {32, 1, 1}}},
    Rule{sha256_of("8e7abed27b7eae0dd274b2409a13d6dde98277d9e743f0e36a1042022a16ceda"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_8e7abed27b7e", &fit_conv1x1, Layer{256, 256, 16, 1, 16, {32, 1, 1}, 16, {32, 4, 1}}},
    Rule{sha256_of("939d5d9cf7012fb3ed3ce4e4792ccf5c6befec165ae7f7a0d3704cb1103c3030"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_939d5d9cf701", &fit_conv1x1, Layer{256, 128, 16, 1, 8, {32, 1, 1}, 8, {32, 4, 1}}},
    Rule{sha256_of("2f490857c6f7aa22f2435057706ec10b28b6b8d3081bd967ebe1d61550ac6419"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_2f490857c6f7", &fit_conv1x1, Layer{256, 512, 16, 1, 32, {32, 1, 1}, 32, {32, 4, 1}}},
    Rule{sha256_of("93f3bb1be638eaf8003ba04cc7977859dfb16ae7821801c3017e45546301ecbc"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_93f3bb1be638", &fit_conv1x1, Layer{128, 128, 16, 2, 8, {32, 2, 1}, 8, {32, 4, 1}}},
    Rule{sha256_of("53fdf8d5404c93f2fe64582f271192df3b24c2ef08d9564ffeb9d7990485db0e"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_53fdf8d5404c", &fit_conv1x1, Layer{128, 128, 16, 2, 4, {32, 2, 1}, 1, {32, 1, 4}}},
    Rule{sha256_of("7113dfaae4945541276b3e662cba366f9a3fd9666db7a338efa867cfd7f46e31"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_7113dfaae494", &fit_conv1x1, Layer{128, 64, 16, 2, 2, {32, 2, 1}, 2, {32, 1, 1}}},
    Rule{sha256_of("304d0c0e58958fa7eab6a82fd046ff689c51a986aff88a069f6f509c434a5b96"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_304d0c0e5895", &fit_conv1x1, Layer{32, 32, 16, 4, 1, {32, 4, 1}, 1, {32, 4, 1}}},
    Rule{sha256_of("8a3efc1e9166ed3ee4a54aea535910c0562b6753b2d0daae0402e1ed36ff19dc"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_8a3efc1e9166", &fit_conv1x1, Layer{64, 64, 16, 4, 2, {32, 4, 1}, 1, {32, 2, 2}}},
    Rule{sha256_of("11906664ac548c61262a12b0950bf135926cf269de2d7691d0edfbe4a95e63dd"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_11906664ac54", &fit_conv1x1, Layer{64, 32, 16, 4, 1, {32, 4, 1}, 1, {32, 4, 1}}},
    Rule{sha256_of("27486bcc1db8b04b0e18d72f33b06662da9c327eb15b41a09b3f909a3a52cad2"), "k_conv_fp16_nhwc", kNetwork,
        "cnn_1x1_27486bcc1db8", &fit_conv1x1, Layer{32, 16, 16, 4, 1, {32, 4, 1}, 1, {32, 4, 1}}},
    Rule{sha256_of("a29a3d7041cbe7e44707e74dddf7aff61871a2397d1c097ef913bd753a149977"), "k_pooling", kNetwork,
        "k_pooling_opt", &fit_max_pool, Layer{0, 0, 0, 0, 0, {0, 0, 0}, 1, {4, 4, 16}}},
    Rule{sha256_of("d2b6ef4d2533614364bffab475f98a32f3c2cacbe02e0fa5825588dc5dfa3b4d"),
        "custom_block0_conv2_kernel", kNetwork, "block0_conv2_single_v4", &fit_block0_conv2,
        Layer{64, 64, 15, 4, 4, {32, 8, 1}, 1, {32, 1, 8}}},
    Rule{sha256_of("a371abef8e41995064c25e171d0f2f9119a24ad4b671041be16c7b639a7c68a2"),
        "custom_block0_convPre_kernel", kNetwork, "block0_convPre_opt", &fit_conv_pre,
        Layer{16, 32, 16, 8, 1, {32, 4, 1}, 1, {32, 2, 4}}},
    Rule{sha256_of("5a33f08403b49bbabd4dfb04f476daaac8f9fa0964befc752dc4e7fd6d2471d6"),
        "custom_block1_conv0_kernel", kNetwork, "block1_conv0_opt", &fit_block1_conv0,
        Layer{18, 16, 16, 8, 1, {32, 4, 1}, 1, {32, 2, 2}}},
    Rule{sha256_of("8b0501ef1e90ee5c0621138406982cb06822de06de930184ce40f7f4d6e1709e"),
        "custom_block0_conv0_c8_kernel", kNetwork, "block0_conv0_c8_opt", &fit_conv_avg_pool,
        Layer{32, 32, 16, 4, 1, {32, 4, 1}, 1, {32, 2, 4}}},
    Rule{sha256_of("c36bedc4fe275c9891dbf35fc79f3377e71f91e7150a2d6b2ae7eb7f0d0548f7"),
        "custom_block0_conv1_kernel", kNetwork, "block0_conv1_opt", &fit_conv_avg_pool,
        Layer{32, 64, 8, 4, 1, {32, 8, 1}, 1, {32, 1, 8}}},
    Rule{sha256_of("28801f3c1c1ae5f4a98c852234a48b8f258ede6eec9e6c881f2cd18cdb804ef6"),
        "custom_block1_conv1_kernel", kNetwork, "block1_conv1_opt", &fit_conv_avg_pool,
        Layer{16, 32, 16, 4, 1, {32, 4, 1}, 1, {32, 2, 4}}},
    Rule{sha256_of("6f82303a09e3d7f5da446047e0b9667d8da04cfd96f6b48d38c460a95c55953a"),
        "custom_block1_conv_bot1_hf_kernel", kNetwork, "block1_conv_bot1_hf_opt", &fit_bot1_hf,
        Layer{16, 8, 16, 8, 3, {32, 8, 1}, 3, {32, 8, 1}}},
    Rule{sha256_of("0f80c161e89ca4354f932ea6c3f7a0d3206e0a4fff7530d1da0fe4b162102faa"),
        "custom_block1_conv_bot0_hf_kernel", kNetwork, "block1_conv_bot0_hf_opt", &fit_bot0_hf,
        Layer{32, 16, 16, 4, 1, {32, 6, 1}, 1, {32, 2, 6}}},
    Rule{sha256_of("1d19bfddd2affc5587ec19829259b070404e44c28a6f0c570a4b7769fd0dbba6"),
        "custom_upsample_hf_kernel", kNetwork, "custom_upsample_hf_opt", &fit_upsample_hf,
        Layer{0, 0, 16, 16, 3, {16, 16, 1}, 3, {16, 16, 1}}},
};

const Rule* rule_for(const Sha256& module, std::string_view function) noexcept {
    for (const Rule& rule : kRules) {
        if (rule.module == module && rule.function == function) return &rule;
    }
    return nullptr;
}

bool named_by_rule(const Sha256& module) noexcept {
    return std::ranges::any_of(kRules, [&](const Rule& rule) { return rule.module == module; });
}

// --- SHA-256 through Windows' CNG

bool sha256(const void* data, std::uint32_t size, Sha256& digest) noexcept {
    BCRYPT_ALG_HANDLE algorithm = nullptr;
    if (!BCRYPT_SUCCESS(BCryptOpenAlgorithmProvider(&algorithm, BCRYPT_SHA256_ALGORITHM, nullptr, 0))) {
        return false;
    }
    BCRYPT_HASH_HANDLE hash = nullptr;
    bool good = BCRYPT_SUCCESS(BCryptCreateHash(algorithm, &hash, nullptr, 0, nullptr, 0, 0))
        && BCRYPT_SUCCESS(BCryptHashData(hash, static_cast<PUCHAR>(const_cast<void*>(data)), size, 0))
        && BCRYPT_SUCCESS(BCryptFinishHash(hash, digest.data(), static_cast<ULONG>(digest.size()), 0));
    if (hash != nullptr) BCryptDestroyHash(hash);
    BCryptCloseAlgorithmProvider(algorithm, 0);
    return good;
}

void log_line(const std::string& line) noexcept {
    try {
        renderer::diag::engine_log_line(line);
    } catch (...) {
    }
}

// --- what the hook knows

// The real functions, set once each by the first lookup of its id.
std::atomic<QueryInterface> g_query{nullptr};
std::atomic<CreateModule> g_create_module{nullptr};
std::atomic<CreateFunction> g_create_function{nullptr};
std::atomic<Launch> g_launch{nullptr};
std::atomic<Destroy> g_destroy_module{nullptr};
std::atomic<Destroy> g_destroy_function{nullptr};

std::atomic<const char*> g_state{"off"};
std::atomic<std::uint64_t> g_modules{0};
std::atomic<std::uint64_t> g_known{0};
std::atomic<std::uint64_t> g_launches{0};
std::atomic<std::uint64_t> g_substituted{0};
std::atomic<std::uint64_t> g_kept{0};
std::atomic<std::uint32_t> g_longest{0};

// A device's copy of one of our modules.
struct Ours {
    void* module = nullptr;
    std::uint32_t functions = 0;  // made from it and not destroyed
    bool failed = false;          // the device refused it
};
using DeviceOurs = std::array<Ours, kModules.size()>;

// A stock function, and ours made on its device in its place.
struct Substitute {
    const Rule* rule;
    ID3D12Device* device;
    void* function;
};

// Launches share the lock; creation and destruction hold it alone. Slim
// reader/writer locks never throw.
SRWLOCK g_lock = SRWLOCK_INIT;
std::unordered_map<void*, Sha256> g_known_modules;  // stock modules a rule names
std::unordered_map<ID3D12Device*, DeviceOurs> g_ours;
std::unordered_map<void*, Substitute> g_substitutes;  // by the stock function
std::atomic<bool> g_any_substitute{false};
std::atomic<bool> g_boost{true};
std::atomic<bool> g_refused{false};
std::atomic<std::int32_t> g_alive{0};  // DLSS-G's modules, made and not destroyed

class Exclusive {
public:
    Exclusive() noexcept { AcquireSRWLockExclusive(&g_lock); }
    ~Exclusive() { ReleaseSRWLockExclusive(&g_lock); }
    Exclusive(const Exclusive&) = delete;
    Exclusive& operator=(const Exclusive&) = delete;
};

class Shared {
public:
    Shared() noexcept { AcquireSRWLockShared(&g_lock); }
    ~Shared() { ReleaseSRWLockShared(&g_lock); }
    Shared(const Shared&) = delete;
    Shared& operator=(const Shared&) = delete;
};

// Ours for rule on device, from the device's copy of its module, which the
// first one loads; null if the device refuses either. Under the exclusive lock.
void* make_ours(ID3D12Device* device, const Rule& rule) {
    const CreateModule create_module = g_create_module.load(std::memory_order_acquire);
    const CreateFunction create_function = g_create_function.load(std::memory_order_acquire);
    if (create_module == nullptr || create_function == nullptr) {
        return nullptr;
    }
    const Module& module = kModules[rule.ours];
    Ours& ours = g_ours[device][rule.ours];
    if (ours.failed) {
        return nullptr;
    }
    if (ours.module == nullptr) {
        const int status =
            create_module(device, module.cubin.data(), static_cast<std::uint32_t>(module.cubin.size()), &ours.module);
        if (status != 0 || ours.module == nullptr) {
            ours = Ours{.failed = true};
            g_refused.store(true, std::memory_order_relaxed);
            log_line(std::string("FG_KERNELS refused module=") + module.name + " status=" + std::to_string(status));
            return nullptr;
        }
        log_line(std::string("FG_KERNELS loaded module=") + module.name);
    }
    void* function = nullptr;
    const std::string name(rule.ours_function);
    const int status = create_function(device, ours.module, name.c_str(), &function);
    if (status != 0 || function == nullptr) {
        g_refused.store(true, std::memory_order_relaxed);
        log_line("FG_KERNELS refused function=" + name + " status=" + std::to_string(status));
        return nullptr;
    }
    ++ours.functions;
    return function;
}

// Destroys ours in substitute, and with the last one made from it the
// device's copy of its module. Under the exclusive lock.
void retire(const Substitute& substitute) noexcept {
    if (const Destroy destroy = g_destroy_function.load(std::memory_order_acquire); destroy != nullptr) {
        destroy(substitute.device, substitute.function);
    }
    const auto found = g_ours.find(substitute.device);
    if (found == g_ours.end()) return;
    Ours& ours = found->second[substitute.rule->ours];
    if (ours.functions == 0 || --ours.functions != 0) return;
    if (const Destroy destroy = g_destroy_module.load(std::memory_order_acquire);
        destroy != nullptr && ours.module != nullptr) {
        destroy(substitute.device, ours.module);
    }
    ours = Ours{};
}

// --- the wrappers DLSS-G gets in place of NVAPI's

int __cdecl create_module(ID3D12Device* device, const void* blob, std::uint32_t size, void** module) {
    const int status = g_create_module.load(std::memory_order_acquire)(device, blob, size, module);
    if (status != 0 || blob == nullptr || size == 0 || module == nullptr || *module == nullptr) {
        return status;
    }
    g_modules.fetch_add(1, std::memory_order_relaxed);
    g_alive.fetch_add(1, std::memory_order_relaxed);
    Sha256 digest{};
    if (!sha256(blob, size, digest) || !named_by_rule(digest)) {
        return status;
    }
    g_known.fetch_add(1, std::memory_order_relaxed);
    Exclusive lock;
    try {
        g_known_modules[*module] = digest;
    } catch (...) {
    }
    return status;
}

int __cdecl create_function(ID3D12Device* device, void* module, const char* name, void** function) {
    const int status = g_create_function.load(std::memory_order_acquire)(device, module, name, function);
    if (status != 0 || name == nullptr || function == nullptr || *function == nullptr) {
        return status;
    }
    Exclusive lock;
    try {
        const auto known = g_known_modules.find(module);
        if (known == g_known_modules.end() || g_substitutes.contains(*function)) {
            return status;
        }
        const Rule* rule = rule_for(known->second, name);
        void* ours = rule != nullptr ? make_ours(device, *rule) : nullptr;
        if (ours != nullptr) {
            g_substitutes.emplace(*function, Substitute{rule, device, ours});
            g_any_substitute.store(true, std::memory_order_relaxed);
        }
    } catch (...) {
    }
    return status;
}

// The longest chain whose launches can run ours; a longer one runs stock.
// DLSS-G 310.9.16 launches every kernel alone (12-15: 316857 launches, the
// longest chain 1).
constexpr std::uint32_t kLongestChain = 16;

int __cdecl launch(ID3D12GraphicsCommandList* list, const LaunchParams* kernels, std::uint32_t count) {
    const Launch real = g_launch.load(std::memory_order_acquire);
    g_launches.fetch_add(count, std::memory_order_relaxed);
    std::uint32_t longest = g_longest.load(std::memory_order_relaxed);
    while (count > longest && !g_longest.compare_exchange_weak(longest, count, std::memory_order_relaxed)) {
    }
    if (!g_any_substitute.load(std::memory_order_relaxed) || !g_boost.load(std::memory_order_relaxed)
        || kernels == nullptr || count == 0 || count > kLongestChain) {
        return real(list, kernels, count);
    }
    std::array<LaunchParams, kLongestChain> ours;
    std::uint32_t substituted = 0;
    std::uint32_t kept = 0;
    {
        Shared lock;
        for (std::uint32_t i = 0; i < count; ++i) {
            ours[i] = kernels[i];
            const auto found = g_substitutes.find(kernels[i].function);
            if (found == g_substitutes.end()) continue;
            const Rule& rule = *found->second.rule;
            LaunchParams fitted = kernels[i];
            fitted.function = found->second.function;
            if (rule.fit(rule, kernels[i], fitted)) {
                ours[i] = fitted;
                ++substituted;
            } else {
                ++kept;
            }
        }
    }
    g_substituted.fetch_add(substituted, std::memory_order_relaxed);
    g_kept.fetch_add(kept, std::memory_order_relaxed);
    return real(list, substituted != 0 ? ours.data() : kernels, count);
}

int __cdecl destroy_module(ID3D12Device* device, void* module) {
    {
        Exclusive lock;
        g_known_modules.erase(module);
    }
    const int status = g_destroy_module.load(std::memory_order_acquire)(device, module);
    if (status == 0 && module != nullptr) {
        g_alive.fetch_sub(1, std::memory_order_relaxed);
    }
    return status;
}

int __cdecl destroy_function(ID3D12Device* device, void* function) {
    {
        Exclusive lock;
        if (const auto found = g_substitutes.find(function); found != g_substitutes.end()) {
            retire(found->second);
            g_substitutes.erase(found);
        }
    }
    return g_destroy_function.load(std::memory_order_acquire)(device, function);
}

// Keeps the first real function for an id; returns our wrapper in its place.
template <typename T>
void* wrap(std::atomic<T>& real, void* found, T wrapper) noexcept {
    if (found == nullptr) return nullptr;
    T expected = nullptr;
    real.compare_exchange_strong(expected, reinterpret_cast<T>(found), std::memory_order_acq_rel);
    return reinterpret_cast<void*>(wrapper);
}

void* __cdecl query(std::uint32_t id) {
    void* found = g_query.load(std::memory_order_acquire)(id);
    switch (id) {
    case kCreateCuModule: return wrap(g_create_module, found, &create_module);
    case kCreateCuFunction: return wrap(g_create_function, found, &create_function);
    case kLaunchCuKernelChain: return wrap(g_launch, found, &launch);
    case kDestroyCuModule: return wrap(g_destroy_module, found, &destroy_module);
    case kDestroyCuFunction: return wrap(g_destroy_function, found, &destroy_function);
    default: return found;
    }
}

// --- an inline hook on nvapi_QueryInterface's first instructions

// One instruction we can move into the trampoline: its length, and where its
// rip-relative disp32 or rel32 sits (0 if it has none), which moves by the
// distance the instruction moves. Only what function prologues hold is known;
// anything else is 0 and leaves the hook out.
struct Movable {
    std::size_t length = 0;
    std::size_t relative_at = 0;
};

Movable movable(const std::uint8_t* code) noexcept {
    std::size_t i = 0;
    bool operand16 = false;
    if (code[i] == 0x66) {
        operand16 = true;
        ++i;
    }
    bool wide = false;
    if ((code[i] & 0xF0) == 0x40) {
        wide = (code[i] & 0x08) != 0;
        ++i;
    }
    const std::uint8_t op = code[i++];
    // A ModRM operand at i: the length through it; rip-relative records its disp32.
    std::size_t relative_at = 0;
    const auto operand = [&](std::size_t at) -> std::size_t {
        const std::uint8_t modrm = code[at++];
        const std::uint8_t mod = modrm >> 6;
        const std::uint8_t rm = modrm & 7;
        if (mod == 3) return at;
        if (rm == 4) {
            const std::uint8_t sib = code[at++];
            if (mod == 0 && (sib & 7) == 5) return at + 4;
        } else if (mod == 0 && rm == 5) {
            relative_at = at;
            return at + 4;
        }
        return at + (mod == 1 ? 1 : mod == 2 ? 4 : 0);
    };
    Movable out;
    if (op >= 0x50 && op <= 0x5F) {
        out.length = i;  // push/pop r64
    } else if (op == 0x01 || op == 0x03 || op == 0x29 || op == 0x2B || op == 0x31 || op == 0x33 || op == 0x39
               || op == 0x3B || op == 0x63 || op == 0x84 || op == 0x85 || op == 0x88 || op == 0x89 || op == 0x8A
               || op == 0x8B || op == 0x8D) {
        out.length = operand(i);
    } else if (op == 0x83 || op == 0xC1) {
        out.length = operand(i) + 1;
    } else if (op == 0x81 || op == 0xC7) {
        out.length = operand(i) + (operand16 ? 2 : 4);
    } else if (op == 0xFF && ((code[i] >> 3) & 7) != 3 && ((code[i] >> 3) & 7) != 5
               && ((code[i] >> 3) & 7) != 7) {
        out.length = operand(i);  // inc, dec, call, jmp, push through r/m
    } else if (op >= 0xB8 && op <= 0xBF) {
        out.length = i + (wide ? 8 : operand16 ? 2 : 4);
    } else if (op == 0x6A) {
        out.length = i + 1;
    } else if (op == 0x68) {
        out.length = i + 4;
    } else if (op == 0xE8 || op == 0xE9) {
        relative_at = i;  // call/jmp rel32
        out.length = i + 4;
    }
    out.relative_at = out.length != 0 ? relative_at : 0;
    return out;
}

// jmp qword [rip+0] followed by the address: 14 bytes, no register touched.
void write_jump(std::uint8_t* at, const void* to) noexcept {
    const std::uint8_t jump[6] = {0xFF, 0x25, 0, 0, 0, 0};
    std::memcpy(at, jump, sizeof(jump));
    const auto address = reinterpret_cast<std::uint64_t>(to);
    std::memcpy(at + 6, &address, sizeof(address));
}

// A page within rel32 reach of anchor, or null.
std::uint8_t* page_near(const void* anchor) noexcept {
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const std::uintptr_t granularity = info.dwAllocationGranularity;
    const auto base = reinterpret_cast<std::uintptr_t>(anchor) & ~(granularity - 1);
    constexpr std::uintptr_t kReach = 0x70000000;  // well inside +-2 GB
    for (std::uintptr_t offset = granularity; offset < kReach; offset += granularity) {
        for (const std::uintptr_t candidate : {base - offset, base + offset}) {
            if (candidate < granularity || candidate > base + kReach || candidate + kReach < base) continue;
            MEMORY_BASIC_INFORMATION region{};
            if (VirtualQuery(reinterpret_cast<void*>(candidate), &region, sizeof(region)) != sizeof(region)
                || region.State != MEM_FREE) {
                continue;
            }
            void* page = VirtualAlloc(reinterpret_cast<void*>(candidate), info.dwPageSize,
                MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
            if (page != nullptr) return static_cast<std::uint8_t*>(page);
        }
    }
    return nullptr;
}

// Sends target's callers to detour, after storing what calls the original in
// original (a caller may reach the detour as soon as the patch is written).
// Returns null on success, else why not. The page it builds is never freed:
// a caller may be in it.
const char* hook(void* target, const void* detour, std::atomic<QueryInterface>& original) noexcept {
    auto* code = static_cast<std::uint8_t*>(target);
    std::uint8_t* page = page_near(target);
    if (page == nullptr) {
        return "no_page";
    }
    // The page: a 14-byte jump to the detour at 0, which target's 5-byte jmp
    // reaches; the trampoline from 32: the moved instructions, then a jump back.
    std::uint8_t* trampoline = page + 32;
    constexpr std::size_t kPatch = 5;
    std::size_t moved = 0;
    while (moved < kPatch) {
        const Movable instruction = movable(code + moved);
        if (instruction.length == 0 || moved + instruction.length > 32) {
            VirtualFree(page, 0, MEM_RELEASE);
            return "prologue";
        }
        std::memcpy(trampoline + moved, code + moved, instruction.length);
        if (instruction.relative_at != 0) {
            std::int32_t relative = 0;
            std::memcpy(&relative, code + moved + instruction.relative_at, sizeof(relative));
            const std::int64_t rebased = static_cast<std::int64_t>(relative)
                + (reinterpret_cast<std::intptr_t>(code) - reinterpret_cast<std::intptr_t>(trampoline));
            if (rebased < INT32_MIN || rebased > INT32_MAX) {
                VirtualFree(page, 0, MEM_RELEASE);
                return "relative_reach";
            }
            const auto narrowed = static_cast<std::int32_t>(rebased);
            std::memcpy(trampoline + moved + instruction.relative_at, &narrowed, sizeof(narrowed));
        }
        moved += instruction.length;
    }
    write_jump(trampoline + moved, code + moved);
    write_jump(page, detour);
    DWORD previous = 0;
    if (!VirtualProtect(page, 4096, PAGE_EXECUTE_READ, &previous)
        || !VirtualProtect(code, moved, PAGE_EXECUTE_READWRITE, &previous)) {
        VirtualFree(page, 0, MEM_RELEASE);
        return "protect";
    }
    FlushInstructionCache(GetCurrentProcess(), page, 4096);
    original.store(reinterpret_cast<QueryInterface>(trampoline), std::memory_order_release);
    std::uint8_t patch[32];
    std::memset(patch, 0xCC, sizeof(patch));
    patch[0] = 0xE9;
    const auto jump = static_cast<std::int32_t>(
        reinterpret_cast<std::intptr_t>(page) - (reinterpret_cast<std::intptr_t>(code) + kPatch));
    std::memcpy(patch + 1, &jump, sizeof(jump));
    std::memcpy(code, patch, moved);
    VirtualProtect(code, moved, previous, &previous);
    FlushInstructionCache(GetCurrentProcess(), code, moved);
    return nullptr;
}

// "hooked", or why NVAPI is left as it is.
const char* hook_nvapi() noexcept {
    char value[8] = {};
    if (GetEnvironmentVariableA("RADSER2_DLSSG_KERNELS", value, sizeof(value)) > 0 && value[0] == '0') {
        return "disabled";
    }
    HMODULE nvapi = LoadLibraryExW(L"nvapi64.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (nvapi == nullptr) {
        return "no_nvapi";
    }
    void* target = reinterpret_cast<void*>(GetProcAddress(nvapi, "nvapi_QueryInterface"));
    if (target == nullptr) {
        return "no_query_interface";
    }
    const char* failure = hook(target, reinterpret_cast<const void*>(&query), g_query);
    return failure != nullptr ? failure : "hooked";
}

}  // namespace

void install() noexcept {
    static std::once_flag once;
    std::call_once(once, [] {
        g_state.store(hook_nvapi(), std::memory_order_release);
        log_line(std::string("FG_KERNELS state=") + state());
    });
}

void forget() noexcept {
    Exclusive lock;
    for (const auto& [stock, substitute] : g_substitutes) {
        if (const Destroy destroy = g_destroy_function.load(std::memory_order_acquire); destroy != nullptr) {
            destroy(substitute.device, substitute.function);
        }
    }
    for (const auto& [device, modules] : g_ours) {
        for (const Ours& ours : modules) {
            if (const Destroy destroy = g_destroy_module.load(std::memory_order_acquire);
                destroy != nullptr && ours.module != nullptr) {
                destroy(device, ours.module);
            }
        }
    }
    g_refused.store(false, std::memory_order_relaxed);
    g_any_substitute.store(false, std::memory_order_relaxed);
    g_alive.store(0, std::memory_order_relaxed);
    g_substitutes.clear();
    g_ours.clear();
    g_known_modules.clear();
}

void report() noexcept {
    // The counts since the last line; the counters themselves run on
    // (boost_counts).
    static std::uint32_t calls = 0;
    static std::array<std::uint64_t, 5> last{};
    const std::array<std::uint64_t, 5> now{g_modules.load(std::memory_order_relaxed),
        g_known.load(std::memory_order_relaxed), g_launches.load(std::memory_order_relaxed),
        g_substituted.load(std::memory_order_relaxed), g_kept.load(std::memory_order_relaxed)};
    if (++calls < 20 || now[2] == last[2]) {
        return;
    }
    calls = 0;
    log_line("FG_KERNELS_STATS modules=+" + std::to_string(now[0] - last[0]) + " known=+"
        + std::to_string(now[1] - last[1]) + " launches=+" + std::to_string(now[2] - last[2]) + " substituted=+"
        + std::to_string(now[3] - last[3]) + " kept=+" + std::to_string(now[4] - last[4])
        + " longest=" + std::to_string(g_longest.exchange(0, std::memory_order_relaxed)));
    last = now;
}

const char* state() noexcept { return g_state.load(std::memory_order_acquire); }

void boost(bool on) noexcept { g_boost.store(on, std::memory_order_relaxed); }

BoostCounts boost_counts() noexcept {
    const std::string_view hook = state();
    BoostCounts counts{.named = static_cast<std::uint32_t>(kRules.size()),
        .modules = static_cast<std::uint32_t>(std::max(g_alive.load(std::memory_order_relaxed), 0)),
        .refused = g_refused.load(std::memory_order_relaxed),
        .unhooked = hook != "off" && hook != "hooked",
        .launches = g_launches.load(std::memory_order_relaxed),
        .substituted = g_substituted.load(std::memory_order_relaxed),
        .kept = g_kept.load(std::memory_order_relaxed)};
    Shared lock;
    std::array<bool, kRules.size()> ready{};
    for (const auto& [stock, substitute] : g_substitutes) {
        ready[static_cast<std::size_t>(substitute.rule - kRules.data())] = true;
    }
    counts.ready = static_cast<std::uint32_t>(std::count(ready.begin(), ready.end(), true));
    return counts;
}

}  // namespace renderer::present::dlssg_kernels
