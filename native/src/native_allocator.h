#pragma once

#include <string>

namespace renderer {

// "mimalloc=<version> operatorNew=<mimalloc|crt>": which allocator served a
// block from this DLL's operator new.
std::string native_allocator_report();

} // namespace renderer
