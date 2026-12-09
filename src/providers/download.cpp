// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/download.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>

#include "tn/fs.hpp"
#include "tn/log.hpp"
#include "tn/platform.hpp"
#include "tn/safety.hpp"
#include "tn/sha256.hpp"

namespace tn {

const char* download_state_name(DownloadState s) {
    switch (s) {
        case DownloadState::Queued: return "queued";
        case DownloadState::Running: return "running";
        case DownloadState::Verifying: return "verifying";
        case DownloadState::Completed: return "completed";
        case DownloadState::Failed: return "failed";
        case DownloadState::Paused: return "paused";
        case DownloadState::Cancelled: return "cancelled";
    }
    return "unknown";
}

DownloadTask::DownloadTask(DownloadTask&& o) noexcept { *this = std::move(o); }

DownloadTask& DownloadTask::operator=(DownloadTask&& o) noexcept {
    if (this == &o) return *this;
    id = std::move(o.id);
    display_name = std::move(o.display_name);
    url = std::move(o.url);
    dest_path = std::move(o.dest_path);
    expected_sha256 = std::move(o.expected_sha256);
    expected_bytes = o.expected_bytes;
    bytes_done = o.bytes_done;
    state = o.state;
    error = std::move(o.error);
    attempts = o.attempts;
    allow_resume = o.allow_resume;
    model_id = std::move(o.model_id);
    revision = std::move(o.revision);
    file_name = std::move(o.file_name);
    cancel_requested.store(o.cancel_requested.load());
    pause_requested.store(o.pause_requested.load());
    o.cancel_requested.store(false);
    o.pause_requested.store(false);
    return *this;
}

Json DownloadTask::to_json() const {
    Json j = Json::object();
    j["id"] = id;
    j["display_name"] = display_name;
    j["url"] = url;
    j["dest_path"] = dest_path;
    j["expected_sha256"] = expected_sha256;
    j["expected_bytes"] = expected_bytes;
    j["bytes_done"] = bytes_done;
    j["state"] = download_state_name(state);
    j["error"] = error;
    j["attempts"] = attempts;
    j["model_id"] = model_id;
    j["revision"] = revision;
    j["file_name"] = file_name;
    return j;
}

Result<DownloadTask> DownloadTask::from_json(const Json& j) {
    DownloadTask t;
    t.id = j["id"].as_string("");
    t.display_name = j["display_name"].as_string("");
    t.url = j["url"].as_string("");
    t.dest_path = j["dest_path"].as_string("");
    t.expected_sha256 = j["expected_sha256"].as_string("");
    t.expected_bytes = j["expected_bytes"].as_uint(0);
    t.bytes_done = j["bytes_done"].as_uint(0);
    t.error = j["error"].as_string("");
    t.attempts = static_cast<int>(j["attempts"].as_int(0));
    t.model_id = j["model_id"].as_string("");
    t.revision = j["revision"].as_string("");
    t.file_name = j["file_name"].as_string("");
    const std::string state = j["state"].as_string("queued");
    t.state = DownloadState::Queued;
    if (state == "completed") t.state = DownloadState::Completed;
    else if (state == "failed") t.state = DownloadState::Failed;
    else if (state == "paused") t.state = DownloadState::Paused;
    else if (state == "cancelled") t.state = DownloadState::Cancelled;
    if (t.url.empty() || t.dest_path.empty()) {
        return Result<DownloadTask>::failure(Code::ParseError, "download task is missing url or destination");
    }
    return Result<DownloadTask>::success(std::move(t));
}

DownloadManager::DownloadManager(HttpTransport& transport, std::string download_dir)
    : transport_(transport), dir_(std::move(download_dir)) {}

bool DownloadManager::storage_preflight(const std::string& dir, uint64_t needed_bytes, uint64_t reserve_bytes,
                                        std::string* error) {
    auto sp = fs::space(dir);
    if (!sp.valid) {
        if (error) *error = "cannot determine free space for " + dir;
        return false;
    }
    if (needed_bytes > std::numeric_limits<uint64_t>::max() - reserve_bytes ||
        sp.free_bytes < needed_bytes + reserve_bytes) {
        if (error) {
            char buf[256];
            std::snprintf(buf, sizeof(buf), "not enough space: need %.1f MiB, free %.1f MiB (reserve %.1f MiB)",
                          static_cast<double>(needed_bytes + reserve_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(sp.free_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(reserve_bytes) / (1024.0 * 1024.0));
            *error = buf;
        }
        return false;
    }
    return true;
}

namespace {

// Derive a safe local filename from a URL. Provider URLs may contain query
// strings or hostile path segments; only the last path segment is kept, and any
// character that could escape the download directory is replaced.
std::string safe_filename(const std::string& url) {
    std::string path = url;
    const size_t query = path.find_first_of("?#");
    if (query != std::string::npos) path = path.substr(0, query);
    std::string name = fs::basename(path);
    for (char& c : name) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (u < 0x20 || c == '\\' || c == '/' || c == ':' || c == '*' || c == '"' || c == '<' || c == '>' ||
            c == '|' || c == '?' || c == '#')
            c = '_';
    }
    if (name.empty() || name == "." || name == "..") name = "download.bin";
    while (name.find("..") != std::string::npos) name.replace(name.find(".."), 2, "__");
    if (name.size() > 180) {
        const std::string ext = fs::extension(name);
        name = name.substr(0, 180 - (ext.size() + 1)) + "." + ext;
    }
    return name;
}

}  // namespace

Result<size_t> DownloadManager::enqueue(DownloadTask task) {
    if (task.id.empty()) task.id = "dl-" + std::to_string(Clock::monotonic_ns());
    if (task.dest_path.empty()) {
        task.dest_path = fs::join(dir_, safe_filename(task.url));
    } else if (task.dest_path.find("..") != std::string::npos) {
        // Caller-supplied paths stay as given (the hub builds them inside the
        // model root) but may never traverse upwards.
        return Result<size_t>::failure(Code::InvalidArgument, "invalid download destination: " + task.dest_path);
    }
    if (fs::exists(task.dest_path) && !task.expected_sha256.empty()) {
        auto existing = sha256_file(task.dest_path);
        if (existing.ok() && *existing == task.expected_sha256) {
            task.state = DownloadState::Completed;
            task.bytes_done = fs::file_size(task.dest_path);
            task.error.clear();
            tasks_.push_back(std::move(task));
            return Result<size_t>::success(tasks_.size() - 1);
        }
    }
    if (fs::exists(task.dest_path))
        return Result<size_t>::failure(Code::IoError, "A different file already occupies the destination.");
    if (is_fat32_oversize(task.expected_bytes, fs::space(dir_).fs_type)) {
        const std::string error = "Files over 4 GiB require a confirmed exFAT volume (or GGUF split files).";
        task.state = DownloadState::Failed;
        task.error = error;
        tasks_.push_back(std::move(task));
        return Result<size_t>::failure(Code::Exhausted, error);
    }
    const uint64_t part = fs::file_size(part_path(task.dest_path));
    const uint64_t needed = part <= task.expected_bytes ? task.expected_bytes - part : task.expected_bytes;
    std::string err;
    if (needed > 0 && !storage_preflight(dir_, needed, 256ull * 1024 * 1024, &err)) {
        task.state = DownloadState::Failed;
        task.error = err;
        tasks_.push_back(std::move(task));
        return Result<size_t>::failure(Code::Exhausted, err);
    }
    task.state = DownloadState::Queued;
    tasks_.push_back(std::move(task));
    return Result<size_t>::success(tasks_.size() - 1);
}

Status DownloadManager::pause(DownloadTask& task) {
    if (task.state != DownloadState::Running) return Status(Code::Busy, "task is not running");
    task.pause_requested.store(true);
    return Status::success();
}

Status DownloadManager::cancel(DownloadTask& task) {
    task.cancel_requested.store(true);
    if (task.state == DownloadState::Queued || task.state == DownloadState::Paused) {
        task.state = DownloadState::Cancelled;
        fs::remove_file(part_path(task.dest_path));
    }
    return Status::success();
}

Status DownloadManager::run(DownloadTask& task, const DownloadProgressFn& progress, const CancelFn& should_cancel,
                            const std::string& bearer) {
    task.cancel_requested.store(false);
    task.pause_requested.store(false);
    task.error.clear();
    task.state = DownloadState::Running;
    Status st = fs::ensure_dirs(fs::dirname(task.dest_path));
    if (!st.ok()) {
        task.state = DownloadState::Failed;
        task.error = st.message;
        return st;
    }
    const std::string part = part_path(task.dest_path);
    uint64_t resumed_from = task.allow_resume ? fs::file_size(part) : 0;
    if (!task.allow_resume) fs::remove_file(part);
    if (task.expected_bytes > 0 && resumed_from > task.expected_bytes) {
        fs::remove_file(part);
        resumed_from = 0;
    }
    if (task.expected_bytes > 0 && resumed_from == task.expected_bytes) {
        // Fully downloaded already; skip to verification.
        task.state = DownloadState::Verifying;
    } else {
        std::FILE* fp = std::fopen(part.c_str(), resumed_from > 0 ? "ab" : "wb");
        if (!fp) {
            task.state = DownloadState::Failed;
            task.error = "cannot open " + part + " for writing";
            return Status(Code::IoError, task.error);
        }
        uint64_t written = resumed_from;
        const double t0 = Clock::monotonic_s();
        double last_report = t0;
        uint64_t last_bytes = written;
        auto sink = [&](const void* data, size_t len) {
            if (task.cancel_requested.load()) return false;
            if (task.pause_requested.load()) return false;
            const size_t n = std::fwrite(data, 1, len, fp);
            if (n != len) return false;
            written += n;
            task.bytes_done = written;
            const double now = Clock::monotonic_s();
            if (progress && now - last_report > 0.2) {
                DownloadProgress p;
                p.id = task.id;
                p.state = DownloadState::Running;
                p.bytes_done = written;
                p.bytes_total = task.expected_bytes;
                p.bytes_per_s = static_cast<double>(written - last_bytes) / std::max(1e-6, now - last_report);
                progress(p);
                last_report = now;
                last_bytes = written;
            }
            return true;
        };

        int failures = 0;
        while (failures < 3) {
            HttpRequest req;
            req.method = "GET";
            req.url = task.url;
            if (!bearer.empty()) req.headers.emplace_back("Authorization", "Bearer " + bearer);
            HttpOptions opt;
            opt.timeout_ms = 60000;
            if (task.expected_bytes > written) opt.max_body_bytes = task.expected_bytes - written;
            if (written > 0) {
                opt.has_range = true;
                opt.range_start = written;
            }
            auto resp = transport_.request(req, opt, sink, [&] {
                return (should_cancel && should_cancel()) || task.pause_requested.load() || task.cancel_requested.load();
            });
            const bool paused = task.pause_requested.load();
            const bool cancelled = task.cancel_requested.load() || (should_cancel && should_cancel());
            if (paused) {
                std::fflush(fp);
                std::fclose(fp);
                task.state = DownloadState::Paused;
                task.bytes_done = written;
                if (progress) progress(DownloadProgress{task.id, DownloadState::Paused, written, task.expected_bytes, 0.0, "paused"});
                return Status(Code::Cancelled, "paused");
            }
            if (cancelled) {
                std::fflush(fp);
                std::fclose(fp);
                task.state = DownloadState::Cancelled;
                fs::remove_file(part);
                return Status(Code::Cancelled, "cancelled");
            }
            if (resp.ok() && accepts_stream_body(*resp, opt) && !resp->truncated) {
                break;
            }
            if (task.expected_bytes > 0 && written == task.expected_bytes) break;
            ++failures;
            ++task.attempts;
            if (resp.ok() && (resp->status == 401 || resp->status == 403)) {
                std::fclose(fp);
                task.state = DownloadState::Failed;
                task.error = "HTTP " + std::to_string(resp->status) + " — the provider denied this file request.";
                return Status(Code::Auth, task.error);
            }
            if (resp.ok() && resp->status == 200 && opt.has_range) {
                std::fclose(fp);
                fp = std::fopen(part.c_str(), "wb");
                if (!fp) {
                    task.state = DownloadState::Failed;
                    task.error = "Unable to restart the download";
                    return Status(Code::IoError, task.error);
                }
                written = 0;
                last_bytes = 0;
                continue;
            }
            if (resp.ok() && resp->status == 416) {
                std::fclose(fp);
                fs::remove_file(part);
                task.state = DownloadState::Failed;
                task.error = "server rejected the resume range (416); partial file removed, retry";
                return Status(Code::Network, task.error);
            }
            if (!resp.ok()) {
                task.error = resp.status.message;
            } else {
                task.error = "HTTP " + std::to_string(resp->status);
            }
            TN_WARN("download", "attempt %d failed: %s", failures, task.error.c_str());
            Clock::sleep_ms(300u * static_cast<uint32_t>(failures));
        }
        std::fflush(fp);
        std::fclose(fp);
        if (failures >= 3) {
            task.state = DownloadState::Failed;
            task.bytes_done = written;
            return Status(Code::Network, task.error.empty() ? "download failed" : task.error);
        }
        task.bytes_done = written;
        task.state = DownloadState::Verifying;
    }

    // Size check
    const uint64_t actual = fs::file_size(part);
    if (task.expected_bytes > 0 && actual != task.expected_bytes) {
        task.state = DownloadState::Failed;
        task.error = "size mismatch: expected " + std::to_string(task.expected_bytes) + ", got " +
                     std::to_string(actual) + " (partial file kept for resume)";
        return Status(Code::IoError, task.error);
    }
    // Hash check
    if (!task.expected_sha256.empty()) {
        if (progress) progress(DownloadProgress{task.id, DownloadState::Verifying, actual, actual, 0.0, "verifying sha256"});
        auto hash = sha256_file(part);
        if (!hash.ok()) {
            task.state = DownloadState::Failed;
            task.error = hash.status.message;
            return hash.status;
        }
        if (*hash != task.expected_sha256) {
            fs::remove_file(part);
            task.state = DownloadState::Failed;
            task.error = "SHA-256 mismatch: expected " + task.expected_sha256 + ", got " + *hash;
            return Status(Code::Permission, task.error);
        }
    }
    st = fs::rename(part, task.dest_path);
    if (!st.ok()) {
        task.state = DownloadState::Failed;
        task.error = st.message;
        return st;
    }
    task.state = DownloadState::Completed;
    task.bytes_done = actual;
    if (progress) progress(DownloadProgress{task.id, DownloadState::Completed, actual, actual, 0.0, "completed"});
    TN_INFO("download", "%s completed (%llu bytes)", fs::basename(task.dest_path).c_str(),
            static_cast<unsigned long long>(actual));
    return Status::success();
}

Status DownloadManager::save_queue(const std::string& path) const {
    Json j = Json::object();
    Json arr = Json::array();
    for (const auto& t : tasks_) arr.push_back(t.to_json());
    j["tasks"] = arr;
    Status st = fs::ensure_dirs(fs::dirname(path));
    if (!st.ok()) return st;
    return j.write_file(path, 2);
}

Status DownloadManager::load_queue(const std::string& path) {
    auto text = fs::read_file(path);
    if (!text.ok()) return text.status;
    auto j = Json::parse(*text);
    if (!j.ok()) return j.status;
    tasks_.clear();
    for (size_t i = 0; i < (*j)["tasks"].size(); ++i) {
        auto t = DownloadTask::from_json((*j)["tasks"][i]);
        if (t.ok()) tasks_.push_back(std::move(*t));
    }
    return Status::success();
}

void DownloadManager::clear_finished() {
    tasks_.erase(std::remove_if(tasks_.begin(), tasks_.end(),
                                [](const DownloadTask& t) {
                                    return t.state == DownloadState::Completed || t.state == DownloadState::Cancelled;
                                }),
                 tasks_.end());
}

}  // namespace tn
