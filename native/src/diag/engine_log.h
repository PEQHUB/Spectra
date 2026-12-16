#ifndef NATIVE_RENDERER_DIAG_ENGINE_LOG_H
#define NATIVE_RENDERER_DIAG_ENGINE_LOG_H

#include <filesystem>
#include <string_view>

namespace renderer::diag {

// The engine log, <runtime dir>/logs/engine.log. Each session starts a new
// file; the last one becomes engine.prev.log. A caller stamps and queues its
// line; one writer thread does every file operation, so no frame, worker or
// lock holder waits on the disk. Lines before open or after close are
// dropped; a second open keeps the first file.
void engine_log_open(const std::filesystem::path& runtime_dir);

// Never throws: a line that cannot be queued is lost.
void engine_log_line(std::string_view line);

// Writes what is queued, then stops the writer.
void engine_log_close();

}  // namespace renderer::diag

#endif  // NATIVE_RENDERER_DIAG_ENGINE_LOG_H
