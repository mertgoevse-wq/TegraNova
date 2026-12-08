// Structured logging with redaction support.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdarg>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "tn/status.hpp"

namespace tn {

enum class LogLevel : int { Trace = 0, Debug = 1, Info = 2, Warn = 3, Error = 4, Off = 5 };

struct LogRecord {
    LogLevel level;
    std::string tag;
    std::string message;
    double timestamp_s;
};

using LogSink = std::function<void(const LogRecord&)>;

// Global logger. Thread-safe. Every message passes through the redaction
// filter so API tokens can never reach logs or the diagnostics export.
class Log {
public:
    static Log& instance();

    void set_level(LogLevel level);
    LogLevel level() const;
    void add_sink(LogSink sink);
    Status set_file(const std::string& path, bool truncate);
    void close_file();
    bool file_open() const;

    void log(LogLevel level, const char* tag, const std::string& message);
    void logf(LogLevel level, const char* tag, const char* fmt, ...);

    // Redacts well-known credential shapes (Bearer tokens, hf_/civitai keys)
    // and any exact secret registered with add_secret().
    void add_secret(const std::string& secret);
    std::string redact(const std::string& text) const;

    // In-memory ring buffer used by the Logs & Diagnostics screen.
    std::vector<LogRecord> recent(size_t max_count) const;

private:
    Log() = default;
    std::string redact_locked(const std::string& text) const;
    mutable std::mutex mutex_;
    std::vector<LogSink> sinks_;
    std::vector<std::string> secrets_;
    std::vector<LogRecord> ring_;
    LogLevel level_ = LogLevel::Info;
    void* file_ = nullptr;  // FILE*
};

#define TN_LOG(level, tag, ...)                        \
    do {                                               \
        ::tn::Log::instance().logf(level, tag, __VA_ARGS__); \
    } while (0)

#define TN_TRACE(tag, ...) TN_LOG(::tn::LogLevel::Trace, tag, __VA_ARGS__)
#define TN_DEBUG(tag, ...) TN_LOG(::tn::LogLevel::Debug, tag, __VA_ARGS__)
#define TN_INFO(tag, ...) TN_LOG(::tn::LogLevel::Info, tag, __VA_ARGS__)
#define TN_WARN(tag, ...) TN_LOG(::tn::LogLevel::Warn, tag, __VA_ARGS__)
#define TN_ERROR(tag, ...) TN_LOG(::tn::LogLevel::Error, tag, __VA_ARGS__)

}  // namespace tn
