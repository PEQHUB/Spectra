// Every operator new and delete in this DLL is mimalloc's. The CRT's sends
// blocks over 16 KB to the process heap's back end, behind one lock that the
// JVM's own native allocations share, so a frame could wait milliseconds on a
// mesh worker or a JIT thread to grow a vector. mimalloc gives each thread its
// own heap, and a block freed on another thread goes back without a lock.
// malloc and free stay the CRT's: stb allocates with malloc and frees with
// stbi_image_free.
//
// This is the only file that includes mimalloc's headers. They must be
// compiled with /Zc:__cplusplus (CMakeLists.txt), or the new/delete header
// leaves out the aligned forms, which would then stay the CRT's, and every
// file that includes them must see the same __cplusplus.
#include "native_allocator.h"

#include <cstdint>
#include <memory>

#include <mimalloc-new-delete.h>

namespace {

// Memory freed stays with mimalloc for its next allocations. By default it
// gives freed memory back to Windows four seconds later (purge_delay times
// arena_purge_mult), all of it at once, on whichever thread next collects:
// a world's load frees 0.4 to 1.4 GB together, and the render thread stalled
// 26 to 101 ms in VirtualFree 1.4 to 4.4 s after the player went in. Kept,
// the process holds about 1.2 GB more committed after a load and 0.6 GB
// more resident.
const bool g_keep_freed_memory = [] {
    mi_option_set(mi_option_purge_delay, -1);
    return true;
}();

}  // namespace

std::string renderer::native_allocator_report() {
    const auto probe = std::make_unique<std::uint64_t>();
    return "mimalloc=" + std::to_string(mi_version())
        + " operatorNew=" + (mi_is_in_heap_region(probe.get()) ? "mimalloc" : "crt")
        + " purgeDelay=" + std::to_string(mi_option_get(mi_option_purge_delay));
}
