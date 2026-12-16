// The files the renderer finds outside the mod's jar and may not ship: NVIDIA's
// DLLs (THIRD_PARTY_NOTICES.md), OpenRR on GPUs NGX does not serve, and the
// Prague sky dataset. Before Minecraft
// starts, the mod (renderer.client.setup.RuntimeFiles) asks which are missing
// and installs them beside this DLL, where each lookup searches. Nothing here
// throws; a failed call reads as nothing missing.

#include <cstddef>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include <jni.h>

#include "../ngx/dlss_rr.h"
#include "../ngx/openrr.h"
#include "../present/streamline.h"
#include "../sky/prague_sky_gpu.h"

namespace {

bool prague_dataset_missing() noexcept {
    try {
        const std::filesystem::path path = renderer::sky::prague_sky_dataset_path();
        std::error_code error;
        return path.empty() || !std::filesystem::is_regular_file(path, error);
    } catch (...) {
        return false;
    }
}

}  // namespace

// "dlssd", "openrr", "streamline:<SDK version>" and "prague", for each that
// is missing and of use on the startup check's device: OpenRR off NVIDIA's
// GPUs (with NVIDIA's DLL for its weights), Streamline on them. For OpenRR
// NVIDIA's DLL is "dlssd:openrr": its 310.9.1 release alone will do, also in
// place of another build beside this DLL. For NGX it is "dlssd", also in
// place of a copy beside this DLL older than the renderer's release, as
// Streamline is in place of copies older than the SDK built against.
extern "C" JNIEXPORT jobjectArray JNICALL
Java_renderer_client_nativebridge_RendererNative_missingRuntimeFiles(JNIEnv* env, jclass) {
    try {
        std::vector<std::string> missing;
        const bool openrr = renderer::ngx::openrr::probed_runs_openrr();
        if (renderer::ngx::rr_feature_dll_missing()
            || (openrr ? renderer::ngx::openrr::foreign_weights_dll() : renderer::ngx::rr_feature_dll_outdated())) {
            missing.emplace_back(openrr ? "dlssd:openrr" : "dlssd");
        }
        if (renderer::ngx::openrr::files_missing()) {
            missing.emplace_back("openrr");
        }
        if (renderer::ngx::openrr::nvidia_probed()
            && (renderer::present::streamline::dlls_missing() || renderer::present::streamline::dlls_outdated())) {
            missing.push_back("streamline:" + renderer::present::streamline::sdk_version());
        }
        if (prague_dataset_missing()) {
            missing.emplace_back("prague");
        }
        jclass string_class = env->FindClass("java/lang/String");
        if (string_class == nullptr) {
            return nullptr;
        }
        jobjectArray array = env->NewObjectArray(static_cast<jsize>(missing.size()), string_class, nullptr);
        for (std::size_t i = 0; array != nullptr && i < missing.size(); ++i) {
            jstring item = env->NewStringUTF(missing[i].c_str());
            if (item == nullptr) {
                return nullptr;
            }
            env->SetObjectArrayElement(array, static_cast<jsize>(i), item);
            env->DeleteLocalRef(item);
        }
        return array;
    } catch (...) {
        return nullptr;
    }
}
