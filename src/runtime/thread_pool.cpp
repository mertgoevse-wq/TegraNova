// Thread pool and shared benchmark record writer.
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

    static void entry(void* arg) {
        auto& worker = *static_cast<Worker*>(arg);
        worker.pool->worker_loop(worker.index);
    }
};
#endif

unsigned ThreadPool::detect_cores() {
#ifdef __SWITCH__
    const auto mask = horizon_allowed_core_mask();
    return mask ? static_cast<unsigned>(__builtin_popcountll(mask)) : 1;
#else
    const auto count = std::thread::hardware_concurrency();
    return std::clamp(count, 1u, 16u);
#endif
}

ThreadPool::ThreadPool(unsigned threads) { set_concurrency(threads); }
ThreadPool::~ThreadPool() { stop_workers(); }

void ThreadPool::stop_workers() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    start_cv_.notify_all();
    for (auto& worker : workers_) {
#ifdef __SWITCH__
        threadWaitForExit(&worker->thread);
        threadClose(&worker->thread);
#else
        worker.join();
#endif
    }
    workers_.clear();
}

void ThreadPool::set_concurrency(unsigned threads) {
    if (threads == 0) threads = detect_cores();
    threads = std::clamp(threads, 1u, 16u);
    stop_workers();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = false;
    }
#ifdef __SWITCH__
    // The calling thread participates. Start one worker per other allowed core.
    // Core 3 is Horizon's system/applet core: workers stay on 0..2 so an
    // applet-mode launch cannot starve the OS. Pool workers only run matvec
    // row ranges; the 256 KiB stack is headroom for LTO-inlined kernels.
    const auto mask = horizon_allowed_core_mask();
    const auto caller_core = svcGetCurrentProcessorNumber();
    for (unsigned core = 0; core <= kMaxPinnedCore && concurrency() < threads; ++core) {
        if (core == caller_core || (mask & (1ull << core)) == 0) continue;
        auto worker = std::make_unique<Worker>();
        worker->pool = this;
        worker->index = static_cast<unsigned>(workers_.size());
        if (R_FAILED(threadCreate(&worker->thread, Worker::entry, worker.get(), nullptr, kWorkerStackBytes, 0x2C,
                                  static_cast<int>(core))))
            continue;
        // threadCreate already records the preferred core; the explicit mask
        // keeps the worker on that single core if the scheduler migrates it.
        svcSetThreadCoreMask(worker->thread.handle, core, 1ull << core);
        if (R_FAILED(threadStart(&worker->thread))) {
            threadClose(&worker->thread);
            continue;
        }
        workers_.push_back(std::move(worker));
    }
#else
    for (unsigned i = 0; i + 1 < threads; ++i) workers_.emplace_back([this, i] { worker_loop(i); });
#endif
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

void ThreadPool::parallel_for(int64_t count, const std::function<void(int64_t, int64_t)>& fn) {
    if (count <= 0) return;
    const int64_t parts = static_cast<int64_t>(workers_.size()) + 1;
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
        pending_ = static_cast<int>(workers_.size());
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
