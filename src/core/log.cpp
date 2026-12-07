// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/log.hpp"

#include <cstdio>
#include <cstring>
#include <ctime>

#include "tn/platform.hpp"

namespace tn {
namespace {

const char* level_name(LogLevel l) {
    switch (l) {
        case LogLevel::Trace: return "TRACE";
        case LogLevel::Debug: return "DEBUG";
        case LogLevel::Info: return "INFO";
        case LogLevel::Warn: return "WARN";
        case LogLevel::Error: return "ERROR";
        default: return "OFF";
    }
}

std::string timestamp() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char buf[24];
    std::strftime(buf, sizeof(buf), "%H:%M:%S", &tm);
    return std::string(buf);
}

[[maybe_unused]] bool starts_with(const std::string& s, const char* prefix) {
    size_t n = std::strlen(prefix);
    return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}

}  // namespace

Log& Log::instance() {
    static Log log;
    return log;
}

void Log::set_level(LogLevel level) {
    std::lock_guard<std::mutex> lock(mutex_);
    level_ = level;
}

LogLevel Log::level() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return level_;
}

void Log::add_sink(LogSink sink) {
    std::lock_guard<std::mutex> lock(mutex_);
    sinks_.push_back(std::move(sink));
}

void Log::set_file(const std::string& path, bool truncate) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_) {
        std::fclose(static_cast<std::FILE*>(file_));
        file_ = nullptr;
    }
    std::FILE* fp = std::fopen(path.c_str(), truncate ? "wb" : "ab");
    if (fp) file_ = fp;
}

void Log::close_file() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (file_) {
        std::fclose(static_cast<std::FILE*>(file_));
        file_ = nullptr;
    }
}

void Log::add_secret(const std::string& secret) {
    if (secret.size() < 8) return;  // never register short strings
    std::lock_guard<std::mutex> lock(mutex_);
    secrets_.push_back(secret);
}

std::string Log::redact(const std::string& text) const {
    std::string out = text;
    for (const auto& s : secrets_) {
        size_t pos = 0;
        while ((pos = out.find(s, pos)) != std::string::npos) {
            out.replace(pos, s.size(), "[REDACTED]");
            pos += 10;
        }
    }
    // Bearer tokens
    size_t pos = 0;
    while ((pos = out.find("Bearer ", pos)) != std::string::npos) {
        size_t end = out.find_first_of(" \t\r\n\"'", pos + 7);
        if (end == std::string::npos) end = out.size();
        if (end - (pos + 7) > 4) out.replace(pos + 7, end - (pos + 7), "[REDACTED]");
        pos += 7;
    }
    // Hugging Face / Civitai style keys
    static const char* patterns[] = {"hf_", "api_token=", "token=", "Authorization: "};
    for (const char* pat : patterns) {
        pos = 0;
        while ((pos = out.find(pat, pos)) != std::string::npos) {
            size_t start = pos + std::strlen(pat);
            size_t end = out.find_first_of(" \t\r\n\"'&,", start);
            if (end == std::string::npos) end = out.size();
            if (end - start >= 8) {
                out.replace(start, end - start, "[REDACTED]");
                pos = start + 10;
            } else {
                pos = end;
            }
        }
    }
    return out;
}

void Log::log(LogLevel level, const char* tag, const std::string& message) {
    std::vector<LogSink> sinks;
    std::vector<LogRecord> ring_copy;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (level < level_) return;
        LogRecord rec{level, tag ? tag : "tn", redact(message), Clock::monotonic_s()};
        ring_.push_back(rec);
        if (ring_.size() > 2000) ring_.erase(ring_.begin(), ring_.begin() + 1000);
        if (file_) {
            std::fprintf(static_cast<std::FILE*>(file_), "%s %-5s [%s] %s\n", timestamp().c_str(),
                         level_name(level), rec.tag.c_str(), rec.message.c_str());
            std::fflush(static_cast<std::FILE*>(file_));
        }
        sinks = sinks_;
    }
    for (auto& sink : sinks) sink(LogRecord{level, tag ? tag : "tn", message, Clock::monotonic_s()});
}

void Log::logf(LogLevel level, const char* tag, const char* fmt, ...) {
    char stackbuf[1024];
    va_list args;
    va_start(args, fmt);
    int needed = std::vsnprintf(stackbuf, sizeof(stackbuf), fmt, args);
    va_end(args);
    std::string msg;
    if (needed < 0) {
        msg = fmt;
    } else if (static_cast<size_t>(needed) < sizeof(stackbuf)) {
        msg.assign(stackbuf, static_cast<size_t>(needed));
    } else {
        msg.resize(static_cast<size_t>(needed) + 1);
        va_start(args, fmt);
        std::vsnprintf(&msg[0], msg.size(), fmt, args);
        va_end(args);
        msg.resize(static_cast<size_t>(needed));
    }
    log(level, tag, msg);
}

std::vector<LogRecord> Log::recent(size_t max_count) const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t n = ring_.size() < max_count ? ring_.size() : max_count;
    return std::vector<LogRecord>(ring_.end() - static_cast<long>(n), ring_.end());
}

}  // namespace tn
