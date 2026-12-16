#ifndef NATIVE_RENDERER_DIAG_THREAD_CPU_H
#define NATIVE_RENDERER_DIAG_THREAD_CPU_H

#include <string>
#include <thread>

namespace renderer::diag {

// Names a renderer thread, for the bench's CPU sampler (which counts names
// starting "r2-") and for profilers. Best effort: a failure leaves the thread
// unnamed.
void name_thread(std::thread& thread, const wchar_t* name);

// The process's CPU time and each "r2-" thread's, user plus kernel in 100 ns
// units, as JSON: {"process":n,"threads":{"r2-mesh-0":n,...}}. A thread that
// has exited is absent. Touches no renderer state.
std::string thread_cpu_json();

}  // namespace renderer::diag

#endif
