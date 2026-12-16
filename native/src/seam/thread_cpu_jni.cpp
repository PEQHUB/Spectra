// JNI entry point for the bench's CPU sampler (diag/thread_cpu.h). The
// sampler calls it once a second from its own thread; it touches no renderer
// state and nothing throws into Java.

#include <string>

#include <jni.h>

#include "../diag/thread_cpu.h"

extern "C" JNIEXPORT jstring JNICALL
Java_renderer_client_nativebridge_RendererNative_threadCpuJson(JNIEnv* env, jclass) {
    std::string json;
    try {
        json = renderer::diag::thread_cpu_json();
    } catch (...) {
        json = "{}";
    }
    return env->NewStringUTF(json.c_str());
}
