#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <vulkan/vulkan.h>

#include "frame_pacer.h"
#include "streamline.h"

namespace renderer::present {

// DXGI flip-model presentation (GOAL.md "Host composite", C7). NVIDIA composes
// windowed Vulkan presents, so the renderer presents Minecraft's frames
// through its own FLIP_DISCARD swapchain on Minecraft's window:
// - Minecraft's final fullscreen pass writes a ring of D3D12 textures imported into
//   Vulkan instead of a VkSwapchainKHR image;
// - a D3D12 direct queue waits for that pass, copies the ring image into the
//   current back buffer (back buffers cannot be shared) and presents.
// While it is active no VkSwapchainKHR exists on the window.
//
// Render thread only. Nothing here throws; failures are returned and the
// reason is kept for dxgi_report().

enum class DxgiPresentMode : std::uint32_t {
    Fifo = 0,       // Present(1, 0)
    Immediate = 1,  // Present(0, ALLOW_TEARING) when tearing is supported
    Mailbox = 2,    // Present(0, 0)
};

// The semaphore operations Minecraft's submit must add around the draw
// command buffer: wait for the D3D12 copy that last read the ring slot, and
// signal the value the D3D12 queue waits on before copying.
struct DxgiDrawSync {
    VkSemaphore wait = VK_NULL_HANDLE;
    std::uint64_t wait_value = 0;
    VkSemaphore signal = VK_NULL_HANDLE;
    std::uint64_t signal_value = 0;
};

// Counts since the previous dxgi_drain_stats() call.
struct DxgiPresentStats {
    // DXGI_FRAME_PRESENTATION_MODE from IDXGISwapChainMedia, -1 when the
    // swapchain does not report it.
    std::int32_t composition_mode = -1;
    std::uint64_t presents = 0;
    std::uint64_t skips = 0;
    std::uint64_t copy_samples = 0;
    std::uint64_t copy_ns_sum = 0;
    std::uint64_t copy_ns_max = 0;
    bool tearing = false;
    std::uint64_t latency_waits = 0;
    std::uint64_t latency_wait_ns_sum = 0;
    std::uint64_t latency_wait_ns_max = 0;
    std::uint64_t latency_timeouts = 0;
    std::uint64_t occluded = 0;
    // Streamline (streamline.h): frames generated and presented, the Reflex
    // sleep, the driver's latency reports, pings and flashes, failed calls.
    streamline::Counters streamline{};
    // The just-in-time pacer (frame_pacer.h): its sleeps and the trace's
    // queue waits and starts after an idle queue.
    pacer::Stats pacer{};
    // DLSS Frame Generation on the GPU, per present it generated from: from
    // the copy's end until Streamline released the queue after it.
    std::uint64_t frame_generation_samples = 0;
    std::uint64_t frame_generation_ns_sum = 0;
    std::uint64_t frame_generation_ns_max = 0;
};

// Creates the D3D12 device on the shared VkDevice's adapter, the swapchain on
// hwnd. configure completes the shared ring transaction. After failure, dxgi_stop() must
// succeed before vanilla can create a swapchain on the window.
bool dxgi_start(
    std::uint64_t hwnd,
    std::uint32_t queue_family,
    std::uint32_t width,
    std::uint32_t height,
    DxgiPresentMode mode);

// One drained mode/extent transaction; explicit swapchain format, imports and
// colour space. Minecraft switches main immediately afterwards, before drawing.
bool dxgi_configure(std::uint32_t width, std::uint32_t height, DxgiPresentMode mode, bool hdr, float peak_nits);
// Render-thread settings edit: constants only, no allocation or mode change.
void dxgi_set_peak(float peak) noexcept;
bool dxgi_needs_configure();
// {active HDR10, DXGI colour space, display MaxLuminance in nits, peak / 203,
// hardware composition flags or -1}.
void dxgi_output_info(double* values);
// Request the next presented slot, then poll its HDR10 DDS readback.
bool dxgi_request_capture();
int dxgi_write_capture(const wchar_t* path); // 0 pending, 1 written, -1 unavailable
int dxgi_read_capture(std::vector<std::uint8_t>& bytes); // 0 pending, 1 complete, -1 failed
// Bench: each present draw (PresentPS) on the GPU, its time and its begin
// and end on the GPU's clock, oldest first.
struct DxgiPresentDraw {
    std::uint64_t micros = 0;
    std::uint64_t begin_ns = 0;
    std::uint64_t end_ns = 0;
};
std::size_t dxgi_drain_present_draws(DxgiPresentDraw* values, std::size_t capacity);

// The top of Minecraft's loop, before it pumps its messages: the frame's
// Streamline token (streamline::open_frame). Render thread.
void dxgi_open_frame();
// After the frame's packets and ticks, before Minecraft polls input again:
// the just-in-time pacer's sleep while Reflex's low latency is asked for and
// no frames are generated (frame_pacer.h), else the frame-latency waitable
// while the swapchain owns one (not with frame generation, which paces
// itself); then Streamline's Reflex sleep and
// SIMULATION_START (streamline::begin_frame). Render thread.
void dxgi_begin_frame(pacer::Ticks ticks);
// Where Minecraft acquires its image: the frame-latency wait of a frame that
// did not begin through dxgi_begin_frame (one Minecraft renders outside its
// loop). False on timeout or when no waitable is available.
bool dxgi_wait_frame_latency();
// Minecraft's frame limit through Reflex's limiter (streamline.h); true when
// Reflex limits frames, so Minecraft's own limiter must not.
bool dxgi_limit_frame_rate(std::uint32_t fps);
// A PCL marker of the frame dxgi_open_frame opened.
void dxgi_mark(streamline::Marker marker);
// Whether frames may be generated from this frame: it shows the world with
// no screen open and no full-frame effect (Streamline
// ProgrammingGuideDLSS_G.md §6.4). Set after Minecraft's rendering, before
// dxgi_record_present.
void dxgi_set_gameplay(bool gameplay);

// DLSS Frame Generation (streamline.h).
// True while the swapchain was made for frame generation: the trace then
// keeps each ring image's depth and motion.
bool dxgi_frame_generation_wanted();
// The frame Minecraft composites this frame: its host ring image's depth and
// motion (GENERAL, readable by transfers after the composite's timeline
// wait), the region of them it traced, and its camera. Null when the frame
// has none, or shows a frame already shown.
struct DxgiFrameSource {
    VkImage depth = VK_NULL_HANDLE;
    VkImage motion = VK_NULL_HANDLE;
    VkExtent2D render{};
    streamline::Camera camera{};
};
void dxgi_set_frame_source(const DxgiFrameSource* source);
// The composite's second target: the world alone, in the main target's size
// and format, for the HUD-less input. Null handles when frame generation is
// not wanted; a size or format change reconfigures and then makes a new one.
// The composite that writes it completes with `composite_value` on its host
// timeline; `wait` waits for such a value, at most a timeout in ns, and the
// target is released only after the last one (reconfigure, stop).
struct DxgiHudlessTarget {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
};
using DxgiCompositeWait = bool (*)(std::uint64_t value, std::uint64_t timeout_ns) noexcept;
DxgiHudlessTarget dxgi_hudless_target(std::uint32_t width, std::uint32_t height, VkFormat format,
    DxgiCompositeWait wait, std::uint64_t composite_value);
// FG §12.0: Minecraft is about to change the window (fullscreen). True while
// frame generation still ran at the last present: it is turned off for the
// next presents, and the change waits a frame.
bool dxgi_defer_window_change();

// Records PresentPS from Minecraft's final image into the next ring slot. The
// source is in VK_IMAGE_LAYOUT_GENERAL and stored bottom-up, as vanilla's
// VulkanGpuSurface.blitFromTexture assumes.
bool dxgi_record_present(
    VkCommandBuffer command_buffer,
    VkImageView source,
    std::uint32_t source_width,
    std::uint32_t source_height,
    bool source_hdr,
    DxgiDrawSync& sync);

// Copies the last recorded draw into the back buffer and presents it, with
// RENDERSUBMIT_END and the PRESENT markers around it and, when its frame has
// them, DLSS Frame Generation's inputs tagged; returns the present's number
// (1, 2, ...). A frame that cannot be presented is skipped and counted, and
// returns 0.
std::uint64_t dxgi_present();
// Bench: entries of (present number, System.nanoTime() when its copy ended,
// the copy's begin and end and frame generation's end, 0 for a present that
// generated nothing, on the GPU's clock in nanoseconds), oldest first, at
// most capacity_entries; the count written.
std::size_t dxgi_drain_display_nanos(std::int64_t* values, std::size_t capacity_entries);
void dxgi_cancel_draw(bool enqueued); // retract unqueued work; otherwise retain until drained
// True once Vulkan finished every recorded draw, after waiting at most
// timeout_ns. The draws copy frame generation's depth and motion out of the
// renderer's ring images (dxgi_set_frame_source): the ring is released only
// after them. Writes the VkResult into *status when non-null.
bool dxgi_draws_done(std::uint64_t timeout_ns, VkResult* status = nullptr);

// Waits for both queues (bounded) and releases everything, the swapchain
// included, so a VkSwapchainKHR can be created on the window afterwards.
// False retains the failed presenter so the next call can retry the drains.
bool dxgi_stop();

bool dxgi_failed();

DxgiPresentStats dxgi_drain_stats();

// The start-up summary, or the reason of the last failure.
std::string dxgi_report();

}  // namespace renderer::present
