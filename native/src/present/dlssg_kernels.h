#pragma once

#include <cstdint>

// DLSS Frame Generation's GPU work is CUDA kernels that it creates and
// launches through NVAPI's D3D12 CuModule functions (NvAPI_D3D12_CreateCuModule,
// CreateCuFunction, LaunchCuKernelChain), which it looks up through
// nvapi64.dll's nvapi_QueryInterface. This hooks that lookup so every kernel
// module DLSS-G creates is known by its SHA-256, and a launch of a kernel that
// has a byte-identical faster replacement of ours runs ours. Modules we do not
// know, GPUs our kernels are not built for, and any launch whose parameters a
// rule does not accept run stock.
//
// Any thread: DLSS-G calls NVAPI from its own threads. Nothing here throws.
namespace renderer::present::dlssg_kernels {

// Once a process, before Streamline's slInit, so DLSS-G's first lookup is
// already ours. The hook stays for the process; RADSER2_DLSSG_KERNELS=0
// leaves nvapi64.dll untouched.
void install() noexcept;

// After slShutdown, before the device Streamline was given is released:
// destroys our kernels on it and forgets DLSS-G's.
void forget() noexcept;

// Every 20th call that has something new, an FG_KERNELS_STATS line in
// engine.log: kernel modules DLSS-G created and how many a rule names, its
// kernel launches, how many ran ours, how many a rule left stock, and its
// longest chain.
void report() noexcept;

// "off" (not installed), "hooked", "disabled", or why the hook is absent.
const char* state() noexcept;

// Spectra Boost: a launch a rule accepts runs ours when on (the default),
// stock when off. Each launch of ours writes what stock's would, byte for
// byte, so either may follow the other. Any thread; the next launch takes it.
void boost(bool on) noexcept;

// For the menu. Any thread.
struct BoostCounts {
    std::uint32_t ready = 0;    // DLSS-G's kernels with ours ready now
    std::uint32_t named = 0;    // the kernels the rules name
    std::uint32_t modules = 0;  // DLSS-G's modules now; 0 before it starts
    bool refused = false;       // the device refused a module of ours: not built for its GPU
    bool unhooked = false;      // NVAPI is left as it is (state() says why)
    // Since the process started: DLSS-G's kernel launches, those ours ran in
    // place of, and those of a kernel we have ours for whose launch no rule
    // fits, which ran stock.
    std::uint64_t launches = 0;
    std::uint64_t substituted = 0;
    std::uint64_t kept = 0;
};
BoostCounts boost_counts() noexcept;

}  // namespace renderer::present::dlssg_kernels
