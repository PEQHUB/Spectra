// JNI entry points for DXGI flip-model presentation (present/dxgi_presenter.h).
// FlipGpuSurface calls them on Minecraft's render thread in place of its
// VkSwapchainKHR surface; handles are passed as jlong. Nothing throws into Java.

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <jni.h>
#include <vulkan/vulkan.h>

#include "../present/dxgi_presenter.h"

namespace present = renderer::present;

namespace {

// RendererNative.DXGI_PRESENT_*.
present::DxgiPresentMode present_mode(jint mode) {
    return mode == 1 ? present::DxgiPresentMode::Immediate
        : mode == 2  ? present::DxgiPresentMode::Mailbox
                     : present::DxgiPresentMode::Fifo;
}

std::uint32_t unsigned_value(jint value) {
    return static_cast<std::uint32_t>(std::max<jint>(value, 0));
}

template <std::size_t N>
jlongArray long_array(JNIEnv* env, const jlong (&values)[N]) {
    jlongArray result = env->NewLongArray(static_cast<jsize>(N));
    if (result != nullptr) {
        env->SetLongArrayRegion(result, 0, static_cast<jsize>(N), values);
    }
    return result;
}

}  // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiStart(
    JNIEnv*, jclass, jlong hwnd, jint queue_family, jint width, jint height, jint mode) {
    try {
        return present::dxgi_start(static_cast<std::uint64_t>(hwnd), unsigned_value(queue_family),
                   unsigned_value(width), unsigned_value(height), present_mode(mode))
            ? JNI_TRUE
            : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiConfigure(
    JNIEnv*, jclass, jint width, jint height, jint mode, jboolean hdr, jfloat peak_nits) {
    try {
        return present::dxgi_configure(unsigned_value(width), unsigned_value(height), present_mode(mode), hdr == JNI_TRUE, peak_nits)
            ? JNI_TRUE
            : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiWaitFrameLatency(JNIEnv*, jclass) {
    try {
        return present::dxgi_wait_frame_latency() ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiOpenFrame(JNIEnv*, jclass) {
    try {
        present::dxgi_open_frame();
    } catch (...) {
    }
}

// The limit first, so the frame's Reflex sleep already paces to it.
extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiBeginFrame(
    JNIEnv*, jclass, jint frame_limit, jint ticks_this_frame, jint ticks_next_frame) {
    try {
        const bool limits = present::dxgi_limit_frame_rate(unsigned_value(frame_limit));
        present::dxgi_begin_frame({unsigned_value(ticks_this_frame), unsigned_value(ticks_next_frame)});
        return limits ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

// RendererNative.MARKER_* are streamline::Marker's values.
extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiMark(JNIEnv*, jclass, jint marker) {
    try {
        if (marker < 0 || marker > static_cast<jint>(present::streamline::Marker::trigger_flash)) return;
        present::dxgi_mark(static_cast<present::streamline::Marker>(marker));
    } catch (...) {
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiInputPolled(JNIEnv*, jclass) {
    present::pacer::input_polled();
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiSetGameplay(JNIEnv*, jclass, jboolean gameplay) {
    try {
        present::dxgi_set_gameplay(gameplay == JNI_TRUE);
    } catch (...) {
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiDeferWindowChange(JNIEnv*, jclass) {
    try {
        return present::dxgi_defer_window_change() ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

// Any thread: only the request is stored (streamline::request).
extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiSetPacing(JNIEnv*, jclass, jint reflex_mode,
    jint frame_generation_mode, jint frames_to_generate, jfloat dynamic_target_fps, jboolean ui_recomposition,
    jboolean show_only_generated) {
    try {
        present::streamline::Settings settings{};
        settings.reflex = static_cast<present::streamline::ReflexMode>(std::clamp<jint>(reflex_mode, 0, 2));
        settings.frame_generation =
            static_cast<present::streamline::FrameGenerationMode>(std::clamp<jint>(frame_generation_mode, 0, 3));
        settings.frames_to_generate = unsigned_value(frames_to_generate);
        settings.dynamic_target_fps = dynamic_target_fps;
        settings.ui_recomposition = ui_recomposition == JNI_TRUE;
        settings.show_only_generated = show_only_generated == JNI_TRUE;
        present::streamline::request(settings);
    } catch (...) {
    }
}

// Indexed by RendererNative.PACING_*.
extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiPacingSupport(JNIEnv* env, jclass) {
    try {
        const present::streamline::Support support = present::streamline::support();
        const present::streamline::Counters& last = present::streamline::last_frame();
        const jlong values[] = {
            present::streamline::loaded() ? 1 : 0,
            support.reflex ? 1 : 0,
            support.low_latency ? 1 : 0,
            support.frame_generation ? 1 : 0,
            static_cast<jlong>(support.max_frames_to_generate) + 1,
            support.dynamic ? 1 : 0,
            support.vsync ? 1 : 0,
            last.generating ? 1 : 0,
            static_cast<jlong>(last.status)};
        return long_array(env, values);
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiRecordPresent(JNIEnv* env, jclass,
    jlong command_buffer, jlong source_view, jint source_width, jint source_height, jboolean source_hdr) {
    // Allocate the return seam BEFORE recording: an OOM cannot strand vkDone
    // at a value whose command buffer Java will never submit.
    jlongArray result = env->NewLongArray(4);
    if (result == nullptr) { env->ExceptionClear(); return nullptr; }
    try {
        present::DxgiDrawSync sync{};
        if (!present::dxgi_record_present(reinterpret_cast<VkCommandBuffer>(command_buffer),
                reinterpret_cast<VkImageView>(source_view), unsigned_value(source_width),
                unsigned_value(source_height), source_hdr == JNI_TRUE, sync)) return nullptr;
        const jlong values[] = {
            static_cast<jlong>(reinterpret_cast<std::uintptr_t>(sync.wait)), static_cast<jlong>(sync.wait_value),
            static_cast<jlong>(reinterpret_cast<std::uintptr_t>(sync.signal)), static_cast<jlong>(sync.signal_value)};
        env->SetLongArrayRegion(result, 0, 4, values);
        return result;
    } catch (...) {
        present::dxgi_cancel_draw(false);
        return nullptr;
    }
}

extern "C" JNIEXPORT jlong JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiPresent(JNIEnv*, jclass) {
    try {
        return static_cast<jlong>(present::dxgi_present());
    } catch (...) {
        return 0;
    }
}

extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiDrainDisplayNanos(JNIEnv* env, jclass) {
    constexpr std::size_t k_values = 5;
    static thread_local std::int64_t values[k_values * 4096];
    std::size_t entries = 0;
    try {
        entries = present::dxgi_drain_display_nanos(values, 4096);
    } catch (...) {
        entries = 0;
    }
    const auto length = static_cast<jsize>(k_values * entries);
    jlongArray result = env->NewLongArray(length);
    if (result != nullptr && entries != 0) {
        env->SetLongArrayRegion(result, 0, length, reinterpret_cast<const jlong*>(values));
    }
    return result;
}

// Eleven values a timed frame (present/frame_pacer.h FrameRecord), oldest first.
extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiDrainPacerFrames(JNIEnv* env, jclass) {
    constexpr std::size_t k_values = 11;
    try {
        std::vector<present::pacer::FrameRecord> records(4096);
        const std::size_t count = present::pacer::drain_frames(records.data(), records.size());
        std::vector<jlong> values(k_values * count);
        for (std::size_t i = 0; i < count; ++i) {
            const present::pacer::FrameRecord& r = records[i];
            jlong* v = &values[k_values * i];
            v[0] = r.arrive;
            v[1] = r.target;
            v[2] = r.wake;
            v[3] = r.submit;
            v[4] = r.present;
            v[5] = r.gpu_begin;
            v[6] = r.gpu_end;
            v[7] = r.ticks;
            v[8] = r.ticks_next;
            v[9] = r.input;
            v[10] = r.generated;
        }
        const auto length = static_cast<jsize>(values.size());
        jlongArray result = env->NewLongArray(length);
        if (result != nullptr && length != 0) env->SetLongArrayRegion(result, 0, length, values.data());
        return result;
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiStop(JNIEnv*, jclass) {
    try {
        return present::dxgi_stop() ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiFailed(JNIEnv*, jclass) {
    try {
        return present::dxgi_failed() ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_TRUE;
    }
}

// Indexed by RendererNative.PRESENT_STAT_*.
extern "C" JNIEXPORT jlongArray JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiDrainStats(JNIEnv* env, jclass) {
    try {
        const present::DxgiPresentStats stats = present::dxgi_drain_stats();
        const jlong values[] = {
            stats.composition_mode,
            static_cast<jlong>(stats.presents),
            static_cast<jlong>(stats.skips),
            static_cast<jlong>(stats.copy_samples),
            static_cast<jlong>(stats.copy_ns_sum),
            static_cast<jlong>(stats.copy_ns_max),
            stats.tearing ? 1 : 0,
            static_cast<jlong>(stats.latency_waits),
            static_cast<jlong>(stats.latency_wait_ns_sum),
            static_cast<jlong>(stats.latency_wait_ns_max),
            static_cast<jlong>(stats.latency_timeouts),
            static_cast<jlong>(stats.occluded),
            static_cast<jlong>(stats.streamline.frames),
            static_cast<jlong>(stats.streamline.presented_frames),
            static_cast<jlong>(stats.streamline.generated_frames),
            static_cast<jlong>(stats.streamline.sleep_ns_sum),
            static_cast<jlong>(stats.streamline.sleep_ns_max),
            static_cast<jlong>(stats.streamline.latency_samples),
            static_cast<jlong>(stats.streamline.sim_to_render_end_us_sum),
            static_cast<jlong>(stats.streamline.gpu_render_us_sum),
            static_cast<jlong>(stats.streamline.pings),
            static_cast<jlong>(stats.streamline.flashes),
            static_cast<jlong>(stats.streamline.failures),
            static_cast<jlong>(stats.streamline.status),
            static_cast<jlong>(stats.pacer.paced),
            static_cast<jlong>(stats.pacer.sleep_ns_sum),
            static_cast<jlong>(stats.pacer.sleep_ns_max),
            static_cast<jlong>(stats.pacer.traces),
            static_cast<jlong>(stats.pacer.queued_ns_sum),
            static_cast<jlong>(stats.pacer.starved),
            static_cast<jlong>(stats.pacer.idle_ns_sum),
            static_cast<jlong>(stats.frame_generation_samples),
            static_cast<jlong>(stats.frame_generation_ns_sum),
            static_cast<jlong>(stats.frame_generation_ns_max)};
        return long_array(env, values);
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiReport(JNIEnv* env, jclass) {
    try {
        return env->NewStringUTF(present::dxgi_report().c_str());
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiNeedsConfigure(JNIEnv*, jclass) {
    try {
        return present::dxgi_needs_configure() ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jdoubleArray JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiOutputInfo(JNIEnv* env, jclass) {
    try {
        double values[5]{0, 0, 0, 1, -1};
        present::dxgi_output_info(values);
        jdoubleArray result = env->NewDoubleArray(5);
        if (result != nullptr) env->SetDoubleArrayRegion(result, 0, 5, values);
        else env->ExceptionClear();
        return result;
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiDiscardFrameSource(JNIEnv*, jclass) {
    present::dxgi_set_frame_source(nullptr);
}

extern "C" JNIEXPORT void JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiCancelDraw(JNIEnv*, jclass, jboolean enqueued) {
    try {
        present::dxgi_cancel_draw(enqueued == JNI_TRUE);
    } catch (...) {
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiRequestCapture(JNIEnv*, jclass) {
    try {
        return present::dxgi_request_capture() ? JNI_TRUE : JNI_FALSE;
    } catch (...) {
        return JNI_FALSE;
    }
}

extern "C" JNIEXPORT jint JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiWriteCapture(JNIEnv* env, jclass, jstring path) {
    if (path == nullptr) return -1;
    const jchar* characters = env->GetStringChars(path, nullptr);
    if (characters == nullptr) { env->ExceptionClear(); return -1; }
    int result = -1;
    try {
        // GetStringChars need not terminate the UTF-16 path.
        const std::wstring filename(reinterpret_cast<const wchar_t*>(characters), env->GetStringLength(path));
        result = present::dxgi_write_capture(filename.c_str());
    } catch (...) { }
    env->ReleaseStringChars(path, characters);
    return result;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_renderer_client_nativebridge_RendererNative_dxgiReadCapture(JNIEnv* env, jclass) {
    try {
        std::vector<std::uint8_t> bytes;
        const int status = present::dxgi_read_capture(bytes);
        if (status == 0) return nullptr;
        const jsize size = status == 1 ? static_cast<jsize>(bytes.size()) : 0;
        jbyteArray result = env->NewByteArray(size);
        if (result != nullptr && size != 0)
            env->SetByteArrayRegion(result, 0, size, reinterpret_cast<const jbyte*>(bytes.data()));
        if (env->ExceptionCheck()) { env->ExceptionClear(); return nullptr; }
        return result;
    } catch (...) {
        if (env->ExceptionCheck()) env->ExceptionClear();
        return env->NewByteArray(0);
    }
}
