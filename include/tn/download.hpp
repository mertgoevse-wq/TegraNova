// Model download manager: queue, resume, verification, atomic completion.
//
// Storage rules: downloads stream into "<dest>.part", resume with HTTP Range,
// and are renamed only after size + SHA-256 verification. FAT32's 4 GiB file
// limit is checked before starting, and TegraNova never concatenates shards
// into an unsupported single file.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "tn/http.hpp"
#include "tn/json.hpp"
#include "tn/status.hpp"

namespace tn {

enum class DownloadState { Queued, Running, Verifying, Completed, Failed, Paused, Cancelled };

const char* download_state_name(DownloadState s);

struct DownloadTask {
    std::string id;
    std::string display_name;
    std::string url;
    std::string dest_path;
    std::string expected_sha256;
    uint64_t expected_bytes = 0;
    uint64_t bytes_done = 0;
    DownloadState state = DownloadState::Queued;
    std::string error;
    int attempts = 0;
    bool allow_resume = true;
    std::string model_id;
    std::string revision;
    std::string file_name;

    // Atomics make the task move-only; it lives inside the manager's vector
    // and is never copied out, so workers and UI observe the same flags.
    std::atomic<bool> cancel_requested{false};
    std::atomic<bool> pause_requested{false};

    DownloadTask() = default;
    DownloadTask(const DownloadTask&) = delete;
    DownloadTask& operator=(const DownloadTask&) = delete;
    DownloadTask(DownloadTask&& other) noexcept;
    DownloadTask& operator=(DownloadTask&& other) noexcept;

    Json to_json() const;
    static Result<DownloadTask> from_json(const Json& j);
};

struct DownloadProgress {
    std::string id;
    DownloadState state;
    uint64_t bytes_done = 0;
    uint64_t bytes_total = 0;
    double bytes_per_s = 0.0;
    std::string message;
};

using DownloadProgressFn = std::function<void(const DownloadProgress&)>;

class DownloadManager {
public:
    DownloadManager(HttpTransport& transport, std::string download_dir);

    // Adds a task and validates storage space before any byte is fetched.
    // Returns the index into tasks() so callers never copy the task.
    Result<size_t> enqueue(DownloadTask task);
    // Downloads one task (a reference from tasks()). Retries transient network
    // errors with backoff; on success task.state == Completed.
    Status run(DownloadTask& task, const DownloadProgressFn& progress = nullptr,
               const CancelFn& should_cancel = nullptr, const std::string& bearer = {});
    Status pause(DownloadTask& task);
    Status cancel(DownloadTask& task);

    const std::vector<DownloadTask>& tasks() const { return tasks_; }
    std::vector<DownloadTask>& tasks() { return tasks_; }

    Status save_queue(const std::string& path) const;
    Status load_queue(const std::string& path);
    void clear_finished();

    // Static helpers (also used by the UI before enqueueing).
    static bool storage_preflight(const std::string& dir, uint64_t needed_bytes, uint64_t reserve_bytes,
                                  std::string* error);
    static std::string part_path(const std::string& dest) { return dest + ".part"; }

private:
    HttpTransport& transport_;
    std::string dir_;
    std::vector<DownloadTask> tasks_;
};

}  // namespace tn
