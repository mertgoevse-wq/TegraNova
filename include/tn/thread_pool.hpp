// Fixed-size thread pool with a blocking parallel_for used by the CPU
// matvec kernels. Fixed partitioning keeps it allocation-free per call.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#ifdef __SWITCH__
#include <memory>
#else
#include <thread>
#endif
#include <vector>

namespace tn {

class ThreadPool {
public:
    // threads == 0 means "detect"; the calling thread always participates,
    // so capacity is workers.size() + 1.
    explicit ThreadPool(unsigned threads = 0);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Horizon workers get 256 KiB each: the recursive GGUF/JSON parsers and the
    // HTTP/TLS paths need more than the libnx default 64 KiB. Core 3 is left to
    // Horizon's system/applet work, so workers are pinned to cores 0..2.
    static constexpr unsigned kWorkerStackBytes = 256u * 1024u;
    static constexpr unsigned kMaxPinnedCore = 2;

    unsigned concurrency() const { return static_cast<unsigned>(workers_.size()) + 1; }
    void set_concurrency(unsigned threads);  // 0 = detect, clamped to [1,16]
    static unsigned detect_cores();

    // Calls fn(begin, end) over [0, count), split across participants.
    // Only one parallel_for may run at a time (not reentrant).
    void parallel_for(int64_t count, const std::function<void(int64_t, int64_t)>& fn);

private:
    void worker_loop(unsigned index);
    void run_range(int64_t begin, int64_t end, const std::function<void(int64_t, int64_t)>& fn);

#ifdef __SWITCH__
    struct Worker;
    std::vector<std::unique_ptr<Worker>> workers_;
#else
    std::vector<std::thread> workers_;
#endif
    void stop_workers();
    std::mutex mutex_;
    std::condition_variable start_cv_;
    std::condition_variable done_cv_;
    const std::function<void(int64_t, int64_t)>* fn_ = nullptr;
    int64_t count_ = 0;
    int64_t chunk_ = 0;
    int pending_ = 0;
    uint64_t epoch_ = 0;
    bool stop_ = false;
};

}  // namespace tn
