// Thread pool and shared benchmark record writer.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/thread_pool.hpp"

#include <algorithm>
#include <string>

#include "tn/benchmark.hpp"
#include "tn/fs.hpp"
#include "tn/log.hpp"

#ifdef __SWITCH__
#include <switch.h>

#include "tn/platform.hpp"
#endif

namespace tn {

#ifdef __SWITCH__
struct ThreadPool::Worker {
    Thread thread{};
    ThreadPool* pool;
    unsigned index;
    bool helper;

    static void entry(void* arg) {
        auto& worker = *static_cast<Worker*>(arg);
        if (worker.helper)
            worker.pool->helper_loop(worker.index);
        else
            worker.pool->worker_loop(worker.index);
    }
};
#endif

CoreTopology ThreadPool::detect_topology() {
    CoreTopology topo;
#ifdef __SWITCH__
    topo.fast_core_count = 4;   // Cortex-A57 application cores
    topo.slow_core_count = 4;   // Cortex-A53 system cores
    const auto mask = horizon_allowed_core_mask();
    topo.process_mask = mask;
    topo.mask_known = mask != 0;
    // In applet mode the applet host shares the A57s with the title, so one
    // core stays free for Horizon. In application mode (title override) the
    // OS runs on the A53s and all four A57s belong to the title.
    const AppletType applet = appletGetAppletType();
    if (applet != AppletType_Application && applet != AppletType_SystemApplication) {
        topo.fast_core_count = 3;
    }
#else
    unsigned hc = std::thread::hardware_concurrency();
    if (hc == 0) hc = 1;
    topo.fast_core_count = hc;
    topo.slow_core_count = 0;
    topo.process_mask = 0;
    topo.mask_known = false;
#endif
    return topo;
}

unsigned ThreadPool::detect_cores() {
    const CoreTopology topo = detect_topology();
    const uint32_t usable = topo.usable_count();
    return usable ? usable : 1u;
}

ThreadPool::ThreadPool(unsigned threads) {
    topology_ = detect_topology();
    set_concurrency(threads);
}
ThreadPool::~ThreadPool() { stop_workers(); }

void ThreadPool::stop_workers() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    start_cv_.notify_all();
    done_cv_.notify_all();
    for (auto& worker : compute_workers_) {
#ifdef __SWITCH__
        threadWaitForExit(&worker->thread);
        threadClose(&worker->thread);
#else
        worker.join();
#endif
    }
    for (auto& worker : helper_workers_) {
#ifdef __SWITCH__
        threadWaitForExit(&worker->thread);
        threadClose(&worker->thread);
#else
        worker.join();
#endif
    }
    compute_workers_.clear();
    helper_workers_.clear();
}

void ThreadPool::set_concurrency(unsigned threads) {
    if (threads == 0) threads = detect_cores();
    threads = std::clamp(threads, 1u, 16u);
    stop_workers();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = false;
    }

    const unsigned compute_workers = plan_compute_workers(threads);
    const unsigned helper_workers = helper_workers_requested_;

    // The plan decides which core each worker gets. It is a pure function, so
    // the same policy is unit tested on the host.
    const CoreTopology topo = topology_;
#ifdef __SWITCH__
    const auto caller_core = svcGetCurrentProcessorNumber();
#else
    const unsigned caller_core = 0xFFFFFFFFu;
#endif
    const auto plan = plan_core_assignments(topo, compute_workers, helper_workers, caller_core);

    unsigned compute_index = 0;
    unsigned helper_index = 0;
    for (const auto& assignment : plan) {
#ifdef __SWITCH__
        auto worker = std::make_unique<Worker>();
        worker->pool = this;
        worker->helper = assignment.role == CoreRole::Helper;
        worker->index = worker->helper ? helper_index : compute_index;
        const int priority = assignment.priority;
        if (R_FAILED(threadCreate(&worker->thread, Worker::entry, worker.get(), nullptr, kWorkerStackBytes, priority,
                                  static_cast<int>(assignment.core))))
            continue;
        // threadCreate records the preferred core; the explicit mask keeps the
        // worker on that core if the scheduler migrates it. The kernel clamps
        // the mask to the process core mask, so an out-of-range request is
        // harmless - it simply keeps the default affinity.
        svcSetThreadCoreMask(worker->thread.handle, static_cast<int>(assignment.core),
                              static_cast<u32>(assignment.affinity));
        svcSetThreadPriority(worker->thread.handle, static_cast<u32>(priority));
        if (R_FAILED(threadStart(&worker->thread))) {
            threadClose(&worker->thread);
            continue;
        }
        if (worker->helper) {
            helper_workers_.push_back(std::move(worker));
            ++helper_index;
        } else {
            compute_workers_.push_back(std::move(worker));
            ++compute_index;
        }
#else
        if (assignment.role == CoreRole::Helper) {
            helper_workers_.emplace_back([this, helper_index] { helper_loop(helper_index); });
            ++helper_index;
        } else {
            compute_workers_.emplace_back([this, compute_index] { worker_loop(compute_index); });
            ++compute_index;
        }
#endif
    }
}

void ThreadPool::set_helper_workers(unsigned count) {
    helper_workers_requested_ = std::clamp(count, 0u, 8u);
    set_concurrency(concurrency());
}

bool ThreadPool::submit_background(std::function<void()> job) {
    if (!job) return false;
    if (helper_workers_.empty()) return false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        jobs_.push_back(std::move(job));
    }
    start_cv_.notify_all();
    return true;
}

void ThreadPool::wait_background() {
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [&] { return jobs_.empty() && jobs_running_ == 0; });
}

void ThreadPool::run_range(int64_t begin, int64_t end, const std::function<void(int64_t, int64_t)>& fn) {
    if (end > begin) fn(begin, end);
}

void ThreadPool::worker_loop(unsigned index) {
    uint64_t seen = 0;
    while (true) {
        const std::function<void(int64_t, int64_t)>* fn;
        int64_t count, chunk;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, [&] { return stop_ || (fn_ && epoch_ != seen); });
            if (stop_) return;
            seen = epoch_;
            fn = fn_;
            count = count_;
            chunk = chunk_;
        }
        const int64_t begin = (static_cast<int64_t>(index) + 1) * chunk;
        run_range(begin, std::min(begin + chunk, count), *fn);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            --pending_;
        }
        done_cv_.notify_one();
    }
}

void ThreadPool::helper_loop(unsigned /*index*/) {
    while (true) {
        std::function<void()> job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, [&] { return stop_ || !jobs_.empty(); });
            if (stop_ && jobs_.empty()) return;
            if (jobs_.empty()) continue;
            job = jobs_.front();
            jobs_.erase(jobs_.begin());
            ++jobs_running_;
        }
        if (job) job();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            --jobs_running_;
        }
        done_cv_.notify_all();
    }
}

void ThreadPool::parallel_for(int64_t count, const std::function<void(int64_t, int64_t)>& fn) {
    if (count <= 0) return;
    const int64_t parts = static_cast<int64_t>(compute_workers_.size()) + 1;
    if (parts <= 1 || count < parts * 4) {
        fn(0, count);
        return;
    }
    const int64_t chunk = (count + parts - 1) / parts;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        fn_ = &fn;
        count_ = count;
        chunk_ = chunk;
        pending_ = static_cast<int>(compute_workers_.size());
        ++epoch_;
    }
    start_cv_.notify_all();
    run_range(0, std::min(chunk, count), fn);
    std::unique_lock<std::mutex> lock(mutex_);
    done_cv_.wait(lock, [&] { return pending_ == 0; });
    fn_ = nullptr;
}

Status record_benchmark_run(const Paths& paths, const Json& run) {
    const std::string file = fs::join(paths.benchmarks, "latest.json");
    Json latest = Json::object();
    if (auto existing = fs::read_file(file); existing.ok()) {
        auto parsed = Json::parse(*existing);
        if (parsed.ok()) latest = *parsed;
    }
    latest["schema"] = "tegranova.benchmark/1";
    Json runs = latest["runs"].is_array() ? latest["runs"] : Json::array();
    Json kept = Json::array();
    kept.push_back(run);
    for (size_t i = 0; i < runs.size() && kept.size() < 8; ++i) kept.push_back(runs[i]);
    latest["runs"] = kept;
    fs::ensure_dirs(paths.benchmarks);
    const Status st = latest.write_file(file, 2);
    if (!st.ok()) TN_WARN("bench", "could not write %s: %s", file.c_str(), st.message.c_str());
    return st;
}

}  // namespace tn
