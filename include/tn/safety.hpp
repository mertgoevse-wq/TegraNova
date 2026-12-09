// Hardware safety, pre-exit crash snapshot, OOM reserve probe, FAT32 rules,
// split-GGUF discovery, and bounded cache cleanup utilities.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/config.hpp"
#include "tn/status.hpp"

namespace tn {

struct CrashSnapshot {
    std::string screen = "boot";
    std::string model;
    std::string reason;
    uint64_t free_heap_bytes = 0;
    int battery_pct = -1;
    bool safe_mode = false;
};

// Writes logs/crash_last.txt atomically so sudden failures leave an inspectable breadcrumb.
Status write_crash_snapshot(const Paths& paths, const CrashSnapshot& snap);

// Registers C signal/terminate handlers that flush a pre-formatted breadcrumb path safely.
void install_crash_hooks(const Paths& paths, const CrashSnapshot* live_snap);
void update_crash_snapshot_view(const CrashSnapshot& snap);

// Probes whether `reserve_bytes` can be allocated safely without triggering Horizon OOM.
bool check_oom_headroom(uint64_t reserve_bytes = 48ull * 1024 * 1024);

// Sanitizes arbitrary download/hub filenames for Switch FAT32/exFAT compliance.
std::string sanitize_fat32_filename(const std::string& raw);

// Returns true when `bytes >= 4 GiB` and the storage filesystem is FAT32 (or unverified non-exFAT on Switch).
bool is_fat32_oversize(uint64_t bytes, const std::string& fs_type);

// Discovers all shards matching `<stem>-00001-of-0000N.gguf` in ascending shard order.
std::vector<std::string> discover_gguf_splits(const std::string& path);

// Deletes non-critical cached files in `cache_dir` (preserving `rag_index.json`) until total <= `max_bytes`.
size_t prune_cache_dir(const std::string& cache_dir, uint64_t max_bytes);

}  // namespace tn
