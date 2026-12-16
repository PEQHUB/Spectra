#pragma once

#include <cstdint>
#include <string>

#include <vulkan/vulkan.h>

#include "diag/status_json.h"
#include "ngx/dlss_rr.h"

// OpenRR (github.com/OpenNeuralRendering/OpenRR, MIT): NVIDIA's Ray
// Reconstruction network, read from nvngx_dlssd.dll 310.9.1 (preset F, that
// SDK's default model), run by kernels of its own on GPUs NGX does not serve:
// AMD Radeon RX 9000 cards. "API" cites its C interface
// (third_party/openrr/opennr_rr_api.h), whose Vulkan host backend (ABI 5)
// adds what the kernels need to the shared device's create info and records
// each frame into the frame's command buffer from the inputs NGX takes. The
// mod installs OpenNrRrRuntime.dll and its kernels beside this DLL before
// Minecraft starts (renderer.client.setup.RuntimeFiles); without them Ray
// Reconstruction is omitted on those GPUs, as it is without NGX. Nothing here
// throws.
namespace renderer::ngx::openrr {

// RADSER2_RR=openrr: OpenRR serves every GPU, NVIDIA's too, so it can be
// compared with NGX on an RTX card. Any thread.
bool forced() noexcept;

// Whether OpenRR, not NGX, serves a device of this PCI vendor: every vendor
// but NVIDIA, or every one when forced. False in a build without the DLSS
// SDK, which never installs nvngx_dlssd.dll for its weights. Any thread.
bool serves_vendor(std::uint32_t vendor_id) noexcept;

// For the startup check: "openrr-requires-rx-9000" when `physical_device`
// lacks what API PrepareVkDevice asks for first (FP8 cooperative matrices,
// explicit workgroup memory layouts), empty when it has them. Any thread.
std::string device_unsupported(VkPhysicalDevice physical_device);

// The startup check's device (seam/shared_device_jni.cpp), which
// files_missing and nvidia_probed answer for. Any thread.
void note_probed_vendor(std::uint32_t vendor_id) noexcept;
// OpenNrRrRuntime.dll or its kernels are not beside this DLL, and the probed
// device would use them.
bool files_missing() noexcept;
// The probed device is NVIDIA's, or none was probed.
bool nvidia_probed() noexcept;
// The probed device would run OpenRR. Any thread.
bool probed_runs_openrr() noexcept;
// For such a device: the nvngx_dlssd.dll beside this DLL, the one OpenRR
// reads its weights from unless RADSER2_NGX_DLL_DIR names another directory,
// is another build than NVIDIA's 310.9.1 release (by its version and size),
// the one build whose weights OpenRR knows. The mod replaces it. Any thread.
bool foreign_weights_dll() noexcept;

// API PrepareVkDevice, as the shared device is created: loads OpenRR and
// returns the create info to create the device with, or null when OpenRR
// does not run on `physical_device` (logged). OpenRR may change structures of
// `info`'s chain until finish_device puts them back. Minecraft's thread.
const VkDeviceCreateInfo* prepare_device(
    VkPhysicalDevice physical_device,
    const VkDeviceCreateInfo& info) noexcept;
// API FinishVkDevice, after every create prepare_device prepared: `device`
// is the created device, or null when that create failed. True when OpenRR
// has its queue on `device`.
bool finish_device(VkDevice device) noexcept;

// The render-thread part, under the renderer mutex like the rr_* calls of
// ngx/dlss_rr.h, which hand over to it on a device finish_device prepared.
// Quality is the applied "DLSS Ray Reconstruction" setting, 0 Off to 5 DLAA.
void init(
    VkInstance instance,
    std::uint32_t instance_api_version,
    VkPhysicalDevice physical_device,
    VkDevice device) noexcept;
// init took the device: OpenRR serves Ray Reconstruction. Any thread.
bool serving() noexcept;
void shutdown() noexcept;
void abandon() noexcept;
void begin_frame(
    std::uint64_t last_submitted,
    RrRetireEnqueue enqueue,
    bool setting_changed,
    std::int32_t quality) noexcept;
bool active(VkExtent2D output_extent, std::int32_t quality) noexcept;
VkExtent2D render_extent(VkExtent2D output_extent, std::int32_t quality) noexcept;
bool evaluate(VkCommandBuffer cmd, const RrEvaluateInputs& inputs, std::int32_t quality) noexcept;
RrFrameFacts frame_facts() noexcept;
// Fills every field of `counters` but quality and invalid_quality_requests.
void fill_counters(diag::DlssRrCounters& counters) noexcept;

}  // namespace renderer::ngx::openrr
