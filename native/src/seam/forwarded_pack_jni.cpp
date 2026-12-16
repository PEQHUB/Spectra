// Native reads forwarded packs (asset/forwarded_pack_reader.h) by calling
// renderer.client.capture.section.ForwardedPacks from its own worker threads.
// A thread that is not already the JVM's attaches as a daemon on first use,
// under its own name (the bench's sampler counts "r2-" threads once, as
// native's), and detaches when it exits. Nothing here throws, and a failed
// call reads as a missing file or a failed listing.

#include <charconv>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#include <jni.h>

#include "../asset/forwarded_pack_reader.h"

namespace {

JavaVM* g_vm = nullptr;
jclass g_forwarded_packs = nullptr;
jmethodID g_read = nullptr;
jmethodID g_list = nullptr;

// Detaches, as the thread ends, a thread this file attached (JNI Invocation
// API: a native thread attached to the VM must detach before it exits).
struct Attachment {
    bool attached = false;
    ~Attachment() {
        if (attached && g_vm != nullptr) {
            g_vm->DetachCurrentThread();
        }
    }
};

// The calling thread's description (diag/thread_cpu.h name_thread), or empty.
std::string thread_name() {
    std::string name;
#if defined(_WIN32)
    PWSTR wide = nullptr;
    if (SUCCEEDED(GetThreadDescription(GetCurrentThread(), &wide)) && wide != nullptr) {
        const int bytes = WideCharToMultiByte(CP_UTF8, 0, wide, -1, nullptr, 0, nullptr, nullptr);
        if (bytes > 1) {
            name.resize(static_cast<std::size_t>(bytes - 1));
            WideCharToMultiByte(CP_UTF8, 0, wide, -1, name.data(), bytes, nullptr, nullptr);
        }
        LocalFree(wide);
    }
#endif
    return name;
}

JNIEnv* attached_env() {
    if (g_vm == nullptr) {
        return nullptr;
    }
    JNIEnv* env = nullptr;
    const jint state = g_vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_8);
    if (state == JNI_OK) {
        return env;
    }
    thread_local Attachment attachment;
    std::string name = state == JNI_EDETACHED ? thread_name() : std::string();
    JavaVMAttachArgs args{JNI_VERSION_1_8, name.empty() ? nullptr : name.data(), nullptr};
    if (state == JNI_EDETACHED
        && g_vm->AttachCurrentThreadAsDaemon(reinterpret_cast<void**>(&env), &args) == JNI_OK) {
        attachment.attached = true;
        return env;
    }
    return nullptr;
}

bool parse_handle(const std::string_view handle, jlong& epoch, jint& index) {
    const std::size_t colon = handle.find(':');
    if (colon == std::string_view::npos) {
        return false;
    }
    long long epoch_value = 0;
    int index_value = 0;
    const auto first = std::from_chars(handle.data(), handle.data() + colon, epoch_value);
    const auto second = std::from_chars(handle.data() + colon + 1, handle.data() + handle.size(), index_value);
    if (first.ec != std::errc{} || second.ec != std::errc{}) {
        return false;
    }
    epoch = static_cast<jlong>(epoch_value);
    index = static_cast<jint>(index_value);
    return true;
}

// Calls into Java on a thread that may never return to it, so every local
// reference is released in a frame of its own; any exception is cleared.
struct LocalFrame {
    JNIEnv* env;
    bool pushed;
    explicit LocalFrame(JNIEnv* value) : env(value), pushed(value->PushLocalFrame(16) == JNI_OK) {
        if (!pushed) {
            env->ExceptionClear();
        }
    }
    ~LocalFrame() {
        env->ExceptionClear();
        if (pushed) {
            env->PopLocalFrame(nullptr);
        }
    }
};

struct Utf8Chars {
    JNIEnv* env;
    jstring string;
    const char* chars;
    Utf8Chars(JNIEnv* e, jstring s) : env(e), string(s), chars(e->GetStringUTFChars(s, nullptr)) {}
    ~Utf8Chars() {
        if (chars != nullptr) {
            env->ReleaseStringUTFChars(string, chars);
        }
    }
};

std::optional<std::vector<std::uint8_t>> read_forwarded(const std::string_view handle, const std::string& relative) {
    try {
        jlong epoch = 0;
        jint index = 0;
        JNIEnv* const env = parse_handle(handle, epoch, index) ? attached_env() : nullptr;
        if (env == nullptr || g_read == nullptr) {
            return std::nullopt;
        }
        const LocalFrame frame(env);
        if (!frame.pushed) {
            return std::nullopt;
        }
        const jstring path = env->NewStringUTF(relative.c_str());
        if (path == nullptr) {
            return std::nullopt;
        }
        const auto bytes = static_cast<jbyteArray>(
            env->CallStaticObjectMethod(g_forwarded_packs, g_read, epoch, index, path));
        if (env->ExceptionCheck() || bytes == nullptr) {
            return std::nullopt;
        }
        std::vector<std::uint8_t> out(static_cast<std::size_t>(env->GetArrayLength(bytes)));
        env->GetByteArrayRegion(bytes, 0, static_cast<jsize>(out.size()), reinterpret_cast<jbyte*>(out.data()));
        if (env->ExceptionCheck()) {
            return std::nullopt;
        }
        return out;
    } catch (...) {
        return std::nullopt;
    }
}

bool list_forwarded(const std::string_view handle, const std::string& relative_directory,
                    std::vector<std::string>& out) {
    try {
        jlong epoch = 0;
        jint index = 0;
        JNIEnv* const env = parse_handle(handle, epoch, index) ? attached_env() : nullptr;
        if (env == nullptr || g_list == nullptr) {
            return false;
        }
        const LocalFrame frame(env);
        if (!frame.pushed) {
            return false;
        }
        const jstring directory = env->NewStringUTF(relative_directory.c_str());
        if (directory == nullptr) {
            return false;
        }
        const auto names = static_cast<jobjectArray>(
            env->CallStaticObjectMethod(g_forwarded_packs, g_list, epoch, index, directory));
        if (env->ExceptionCheck() || names == nullptr) {
            return false;
        }
        const jsize count = env->GetArrayLength(names);
        for (jsize i = 0; i < count; ++i) {
            const auto name = static_cast<jstring>(env->GetObjectArrayElement(names, i));
            if (env->ExceptionCheck()) {
                return false;
            }
            if (name == nullptr) {
                continue;
            }
            {
                const Utf8Chars chars(env, name);
                if (chars.chars == nullptr) {
                    return false;
                }
                out.emplace_back(chars.chars);
            }
            env->DeleteLocalRef(name);
        }
        return true;
    } catch (...) {
        return false;
    }
}

}  // namespace

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_bindForwardedPacks(JNIEnv* env, jclass) {
    if (g_forwarded_packs != nullptr || env->GetJavaVM(&g_vm) != JNI_OK) {
        return;
    }
    const jclass local = env->FindClass("renderer/client/capture/section/ForwardedPacks");
    if (local == nullptr) {
        env->ExceptionClear();
        return;
    }
    const auto global = static_cast<jclass>(env->NewGlobalRef(local));
    env->DeleteLocalRef(local);
    if (global == nullptr) {
        env->ExceptionClear();
        return;
    }
    const jmethodID read = env->GetStaticMethodID(global, "read", "(JILjava/lang/String;)[B");
    const jmethodID list = read == nullptr
        ? nullptr
        : env->GetStaticMethodID(global, "list", "(JILjava/lang/String;)[Ljava/lang/String;");
    if (env->ExceptionCheck() || read == nullptr || list == nullptr) {
        env->ExceptionClear();
        env->DeleteGlobalRef(global);
        return;
    }
    g_forwarded_packs = global;
    g_read = read;
    g_list = list;
    renderer::asset::set_forwarded_pack_reader({&read_forwarded, &list_forwarded});
}
