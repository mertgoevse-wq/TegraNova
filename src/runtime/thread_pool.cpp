// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/thread_pool.hpp"

#include <algorithm>

namespace tn {

unsigned ThreadPool::detect_cores() {
    unsigned n = std::thread::hardware_concurrency();
    if (n == 0) n = 1;
    return std::min(n, 16u);
}

ThreadPool::ThreadPool(unsigned threads) { set_concurrency(threads); }

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        ++epoch_;
    }
    start_cv_.notify_all();
    for (auto& t : workers_)
        if (t.joinable()) t.join();
}

void ThreadPool::set_concurrency(unsigned threads) {
    if (threads == 0) threads = detect_cores();
    threads = std::max(1u, std::min(threads, 16u));
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        ++epoch_;
    }
    start_cv_.notify_all();
    for (auto& t : workers_)
        if (t.joinable()) t.join();
    workers_.clear();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = false;
    }
    for (unsigned i = 0; i + 1 < threads; ++i) workers_.emplace_back([this, i] { worker_loop(i); });
}

void ThreadPool::run_range(int64_t begin, int64_t end, const std::function<void(int64_t, int64_t)>& fn) {
    if (end > begin) fn(begin, end);
}

void ThreadPool::worker_loop(unsigned index) {
    uint64_t seen = 0;
    while (true) {
        const std::function<void(int64_t, int64_t)>* fn = nullptr;
        int64_t count = 0, chunk = 0;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            start_cv_.wait(lock, [&] { return stop_ || epoch_ != seen; });
            if (stop_) return;
            seen = epoch_;
            fn = fn_;
            count = count_;
            chunk = chunk_;
        }
        if (fn) {
            const int64_t begin = (static_cast<int64_t>(index) + 1) * chunk;
            const int64_t end = std::min(begin + chunk, count);
            run_range(begin, end, *fn);
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (pending_ > 0) --pending_;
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

}  // namespace tn
