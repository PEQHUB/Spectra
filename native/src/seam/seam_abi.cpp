// Native Renderer native — ABI seam (lane L7/seam). The narrow JNI boundary lives here.
//
// Round 0 seeds only the ABI version export: it proves the contracts include path
// resolves and that renderer_runtime.dll exports a stable handshake symbol. The real
// JNI entrypoints arrive with the integration pass (primitives only — NO Minecraft
// objects, NO Vulkan handles cross):
//     nativeCreate(abiMajor, abiMinor, hostConfig) -> handle
//     nativeDestroy(handle)
//     nativeSubmitPacketRing(handle, address, bytes) -> result
//     nativePollStatus(handle, address, maxBytes) -> int
//     nativeNotifyResize / nativeNotifyReloadBegin / Commit / Abort

#include <cstdint>
#include "r2/r2_abi.h"

extern "C" {

// ABI version probe: (MAJOR << 16) | MINOR. Java reads this through R2Abi before the
// handshake and refuses to proceed on a MAJOR mismatch. Keep in sync with R2_ABI_*.
__declspec(dllexport) uint32_t renderer_abi_version(void) {
    return (R2_ABI_MAJOR << 16) | R2_ABI_MINOR;
}

}  // extern "C"
