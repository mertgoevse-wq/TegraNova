// Hardware safety, crash snapshot logging, OOM headroom probe, FAT32 rules & cache pruner.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/safety.hpp"

#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "tn/fs.hpp"
#include "tn/platform.hpp"

namespace tn {
namespace {

char g_crash_file[512] = {};
char g_crash_msg[512] = {};

void format_snapshot_text(const CrashSnapshot& snap, char* dst, size_t cap) {
    std::snprintf(dst, cap,
                  "timestamp=%s\nsafe_mode=%s\nscreen=%s\nmodel=%s\nfree_heap_mib=%.1f\nbattery_pct=%d\nreason=%s\n",
                  Clock::iso8601_now().c_str(), snap.safe_mode ? "yes" : "no", snap.screen.c_str(),
                  snap.model.empty() ? "none" : snap.model.c_str(),
                  static_cast<double>(snap.free_heap_bytes) / (1024.0 * 1024.0), snap.battery_pct,
                  snap.reason.empty() ? "clean" : snap.reason.c_str());
}

void crash_signal_handler(int sig) {
    if (g_crash_file[0] != '\0') {
        FILE* fp = std::fopen(g_crash_file, "wb");
        if (fp) {
            char buf[640];
            const int n = std::snprintf(buf, sizeof(buf), "signal=%d\n%s", sig, g_crash_msg);
            if (n > 0) std::fwrite(buf, 1, static_cast<size_t>(n), fp);
            std::fclose(fp);
        }
    }
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

bool parse_five_digits(const char* p, int* out) {
    int v = 0;
    for (int i = 0; i < 5; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(p[i]))) return false;
        v = v * 10 + (p[i] - '0');
    }
    if (out) *out = v;
    return true;
}

}  // namespace

Status write_crash_snapshot(const Paths& paths, const CrashSnapshot& snap) {
    if (paths.logs.empty()) return Status(Code::InvalidArgument, "Logs path is empty.");
    auto st = fs::ensure_dirs(paths.logs);
    if (!st.ok()) return st;
    char buf[768];
    format_snapshot_text(snap, buf, sizeof(buf));
    return fs::write_file_atomic(fs::join(paths.logs, "crash_last.txt"), std::string(buf));
}

void install_crash_hooks(const Paths& paths, const CrashSnapshot* live_snap) {
    const std::string p = fs::join(paths.logs, "crash_last.txt");
    std::snprintf(g_crash_file, sizeof(g_crash_file), "%s", p.c_str());
    if (live_snap) update_crash_snapshot_view(*live_snap);
    std::signal(SIGABRT, crash_signal_handler);
    std::signal(SIGSEGV, crash_signal_handler);
    std::signal(SIGFPE, crash_signal_handler);
    std::signal(SIGILL, crash_signal_handler);
}

void update_crash_snapshot_view(const CrashSnapshot& snap) {
    format_snapshot_text(snap, g_crash_msg, sizeof(g_crash_msg));
}

bool check_oom_headroom(uint64_t reserve_bytes) {
    if (reserve_bytes == 0) return true;
    const size_t want = static_cast<size_t>(std::min<uint64_t>(reserve_bytes, 512ull * 1024 * 1024));
    void* ptr = std::malloc(want);
    if (!ptr) return false;
    volatile uint8_t* p = static_cast<volatile uint8_t*>(ptr);
    p[0] = 0xA5;
    p[want - 1] = 0x5A;
    std::free(ptr);
    return true;
}

std::string sanitize_fat32_filename(const std::string& raw) {
    std::string trimmed = raw;
    while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.front()))) trimmed.erase(trimmed.begin());
    while (!trimmed.empty() && (std::isspace(static_cast<unsigned char>(trimmed.back())) || trimmed.back() == '.')) {
        trimmed.pop_back();
    }
    std::string out;
    out.reserve(trimmed.size());
    for (unsigned char ch : trimmed) {
        if (ch < 32 || ch == '<' || ch == '>' || ch == ':' || ch == '"' || ch == '/' || ch == '\\' || ch == '|' ||
            ch == '?' || ch == '*') {
            out.push_back('_');
        } else {
            out.push_back(static_cast<char>(ch));
        }
    }
    while (!out.empty() && (out.back() == ' ' || out.back() == '.')) out.pop_back();
    if (out.empty()) out = "file.bin";
    if (out.size() > 128) out.resize(128);
    return out;
}

bool is_fat32_oversize(uint64_t bytes, const std::string& fs_type) {
    constexpr uint64_t kFat32Limit = 0x100000000ULL;  // 4 GiB exact limit
    if (bytes < kFat32Limit) return false;
    return to_lower_ascii(fs_type) != "exfat";
}

std::vector<std::string> discover_gguf_splits(const std::string& path) {
    std::vector<std::string> out;
    if (path.empty()) return out;
    const std::string dir = fs::dirname(path);
    const std::string base = fs::basename(path);
    // Pattern: "<prefix>-XXXXX-of-YYYYY.gguf" -> minimum 20 chars for "-00001-of-00002.gguf"
    constexpr size_t kSuffixLen = 20;
    if (base.size() > kSuffixLen && base.compare(base.size() - 5, 5, ".gguf") == 0) {
        const size_t start = base.size() - kSuffixLen;
        int idx = 0;
        int total = 0;
        if (base[start] == '-' && base.compare(start + 6, 4, "-of-") == 0 &&
            parse_five_digits(base.c_str() + start + 1, &idx) &&
            parse_five_digits(base.c_str() + start + 10, &total) && total >= 2 && total <= 512) {
            const std::string prefix = base.substr(0, start);
            for (int k = 1; k <= total; ++k) {
                char suffix[32];
                std::snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", k, total);
                const std::string shard = dir.empty() ? (prefix + suffix) : fs::join(dir, prefix + suffix);
                if (fs::exists(shard)) out.push_back(shard);
            }
            if (!out.empty()) return out;
        }
    }
    if (fs::exists(path)) out.push_back(path);
    return out;
}

size_t prune_cache_dir(const std::string& cache_dir, uint64_t max_bytes) {
    if (cache_dir.empty() || !fs::is_dir(cache_dir)) return 0;
    auto entries = fs::list_dir(cache_dir);
    if (!entries.ok()) return 0;

    struct CacheItem {
        std::string name;
        std::string path;
        uint64_t bytes = 0;
        int priority = 0;  // lower deletes first
    };
    std::vector<CacheItem> items;
    uint64_t total = 0;
    for (const auto& name : *entries) {
        if (name.empty() || name[0] == '.') continue;
        const std::string full = fs::join(cache_dir, name);
        if (fs::is_dir(full)) continue;
        const uint64_t sz = fs::file_size(full);
        total += sz;
        if (name == "rag_index.json") continue;  // keep active knowledge index intact
        CacheItem ci;
        ci.name = name;
        ci.path = full;
        ci.bytes = sz;
        ci.priority = (name == "library.json") ? 10 : 0;
        items.push_back(std::move(ci));
    }
    if (total <= max_bytes) return 0;

    std::sort(items.begin(), items.end(), [](const CacheItem& a, const CacheItem& b) {
        if (a.priority != b.priority) return a.priority < b.priority;
        return a.bytes > b.bytes;
    });

    size_t removed = 0;
    for (const auto& item : items) {
        if (total <= max_bytes) break;
        if (fs::remove_file(item.path).ok()) {
            total = (item.bytes <= total) ? (total - item.bytes) : 0;
            ++removed;
        }
    }
    return removed;
}

}  // namespace tn
