// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/thread.hpp"

#include <memory>
#include <utility>

#ifdef __SWITCH__
#include <switch.h>
#else
#include <thread>
#endif

namespace tn {
namespace {

#ifdef __SWITCH__
struct SwitchJob {
    std::function<void()> fn;
};

void switch_entry(void* arg) {
    auto* job = static_cast<SwitchJob*>(arg);
    if (job && job->fn) job->fn();
}
#endif

}  // namespace

bool BackgroundThread::supported() {
#ifdef __SWITCH__
    return true;
#else
    return true;
#endif
}

BackgroundThread::~BackgroundThread() { join(); }

bool BackgroundThread::start(std::function<void()> fn, size_t stack_bytes, int priority) {
    if (running_) return false;
    if (!fn) return false;
#ifdef __SWITCH__
    auto job = std::make_unique<SwitchJob>();
    job->fn = std::move(fn);
    Thread thread{};
    // Priority 0x2C is the libnx default for application threads; lower
    // numbers mean higher priority in Horizon.
    if (R_FAILED(threadCreate(&thread, switch_entry, job.get(), nullptr, stack_bytes, priority, -1))) return false;
    if (R_FAILED(threadStart(&thread))) {
        threadClose(&thread);
        return false;
    }
    // The job must outlive the thread, so it is kept alive here.
    auto* raw = job.release();
    handle_ = raw;
    running_ = true;
    // The thread object itself is closed by join(); keep a second copy of the
    // handle in a member so join() can wait for it.
    thread_handles_.push_back(thread);
    return true;
#else
    auto handle = std::make_unique<std::thread>(std::move(fn));
    if (!handle->joinable()) return false;
    handle_ = handle.release();
    running_ = true;
    return true;
#endif
}

void BackgroundThread::join() {
    if (!running_) {
        handle_ = nullptr;
        return;
    }
#ifdef __SWITCH__
    for (auto& thread : thread_handles_) {
        threadWaitForExit(&thread);
        threadClose(&thread);
    }
    thread_handles_.clear();
    delete static_cast<SwitchJob*>(handle_);
#else
    auto* thread = static_cast<std::thread*>(handle_);
    if (thread->joinable()) thread->join();
    delete thread;
#endif
    handle_ = nullptr;
    running_ = false;
}

}  // namespace tn
