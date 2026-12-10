// Fixed-size thread pool with a blocking parallel_for used by the CPU
// matvec kernels. Fixed partitioning keeps it allocation-free per call.
//
// The pool knows two worker roles:
//   * compute workers run the quantized matvec kernels and are pinned to the
//     fastest cores the OS allows (Cortex-A57 on the Switch),
//   * helper workers run I/O bound background jobs (tokenizer, HTTP, file
//     encodes) and are pinned to the slower cores when the process mask
//     allows it (Cortex-A53 on the Switch).
//
// The placement itself lives in tn/cpu_plan.hpp so that it can be unit
// tested on the host; this class only performs the platform syscalls.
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

#include "tn/cpu_plan.hpp"

namespace tn {

class ThreadPool {
public:
    // threads == 0 means "detect"; the calling thread always participates,
    // so capacity is workers.size() + 1.
    explicit ThreadPool(unsigned threads = 0);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    // Pool workers get 256 KiB each (headroom over the 64 KiB libnx default for
    // inlined matvec kernels).
    static constexpr unsigned kWorkerStackBytes = 256u * 1024u;

    unsigned concurrency() const { return static_cast<unsigned>(compute_workers_.size()) + 1; }
    unsigned helper_count() const { return static_cast<unsigned>(helper_workers_.size()); }
    void set_concurrency(unsigned threads);  // 0 = detect, clamped to [1,16]

    // Enables (or disables) the helper worker group. When the platform does
    // not expose slower cores the helpers are still created, but they run on
    // the fast cores and share them with the compute workers.
    void set_helper_workers(unsigned count);
    unsigned helper_workers_requested() const { return helper_workers_requested_; }

    // The topology the pool was planned against (measured on the console).
    const CoreTopology& topology() const { return topology_; }

    // Calls fn(begin, end) over [0, count), split across compute participants.
    // Only one parallel_for may run at a time (not reentrant).
    void parallel_for(int64_t count, const std::function<void(int64_t, int64_t)>& fn);

    // Queues one background job for the helper workers. Returns false when no
    // helper worker exists. The job runs asynchronously; use wait_background()
    // to join it.
    bool submit_background(std::function<void()> job);

    // Blocks until every queued background job finished.
    void wait_background();

    // Detects the core topology of the running platform.
    static CoreTopology detect_topology();
    static unsigned detect_cores();

private:
    struct Worker;
    void worker_loop(unsigned index);
    void helper_loop(unsigned index);
    void run_range(int64_t begin, int64_t end, const std::function<void(int64_t, int64_t)>& fn);

#ifdef __SWITCH__
    std::vector<std::unique_ptr<Worker>> compute_workers_;
    std::vector<std::unique_ptr<Worker>> helper_workers_;
#else
    std::vector<std::thread> compute_workers_;
    std::vector<std::thread> helper_workers_;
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

    // Background job queue (helper workers).
    std::vector<std::function<void()>> jobs_;
    int jobs_running_ = 0;
    unsigned helper_workers_requested_ = 0;
    CoreTopology topology_;
};

}  // namespace tn
