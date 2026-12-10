// A thin, exception-free thread abstraction.
//
// The console build must not use std::thread (the devkitA64 toolchain and the
// Horizon sandbox are happier with the libnx thread wrapper), while the host
// build uses std::thread. Both are hidden behind this type so that services
// which need a background thread (the local API server, the download
// manager) can run on both platforms.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

#ifdef __SWITCH__
#include <switch.h>
#endif

namespace tn {

// One background thread. Not copyable, movable through reset().
class BackgroundThread {
public:
    BackgroundThread() = default;
    ~BackgroundThread();
    BackgroundThread(const BackgroundThread&) = delete;
    BackgroundThread& operator=(const BackgroundThread&) = delete;

    // Starts the thread. `fn` runs on the new thread until it returns or the
    // thread is stopped. Returns false when the platform refused to create
    // the thread (the caller then has to run the work inline).
    bool start(std::function<void()> fn, size_t stack_bytes = 256u * 1024u, int priority = 0x2C);

    // Asks the thread to stop and waits for it. Safe to call from any thread.
    void join();

    bool running() const { return running_; }
    const std::string& name() const { return name_; }
    void set_name(std::string name) { name_ = std::move(name); }

    // True when the platform supports background threads at all.
    static bool supported();

private:
    bool running_ = false;
    std::string name_ = "worker";
    void* handle_ = nullptr;  // job payload / std::thread
#ifdef __SWITCH__
    std::vector<::Thread> thread_handles_;
#endif
};

}  // namespace tn
