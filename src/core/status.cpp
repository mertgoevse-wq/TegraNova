// Core error code names and monotonic/wall clock helpers.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/status.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <thread>

#include "tn/platform.hpp"

namespace tn {

const char* code_name(Code c) {
    switch (c) {
        case Code::Ok: return "ok";
        case Code::InvalidArgument: return "invalid_argument";
        case Code::NotFound: return "not_found";
        case Code::IoError: return "io_error";
        case Code::ParseError: return "parse_error";
        case Code::Unsupported: return "unsupported";
        case Code::OutOfMemory: return "out_of_memory";
        case Code::Cancelled: return "cancelled";
        case Code::Busy: return "busy";
        case Code::Internal: return "internal";
        case Code::Network: return "network";
        case Code::Auth: return "auth";
        case Code::Timeout: return "timeout";
        case Code::Permission: return "permission";
        case Code::Exhausted: return "exhausted";
    }
    return "unknown";
}

uint64_t Clock::monotonic_ns() {
    using namespace std::chrono;
    return static_cast<uint64_t>(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

double Clock::monotonic_s() {
    return static_cast<double>(monotonic_ns()) / 1e9;
}

std::string Clock::iso8601_now() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm);
    return std::string(buf);
}

void Clock::sleep_ms(uint32_t ms) {
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

}  // namespace tn
