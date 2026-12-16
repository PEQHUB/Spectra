// Native Renderer native — contract layout self-check.
// Including the contract headers compiles their static_asserts, so any drift in
// the binary wire format fails the build HERE instead of corrupting memory at
// runtime. There is no code to run; the asserts are the test.
#include "r2/r2_abi.h"
#include "r2/r2_packet.h"
#include "r2/r2_present.h"

namespace renderer::contracts {
const char* layout_check_tag() { return "r2-contract-layout-ok"; }
}  // namespace renderer::contracts
