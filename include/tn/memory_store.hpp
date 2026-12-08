// Persistent atomic key-value memory store (config/memory.json).
// Bounded to 64 entries and 256 bytes per value for compact local prompt injection.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "tn/status.hpp"

namespace tn {

struct MemoryEntry {
    std::string id;
    std::string key;
    std::string value;
    std::string updated_at;
};

class MemoryStore {
public:
    static constexpr size_t kMaxEntries = 64;
    static constexpr size_t kMaxKeyBytes = 64;
    static constexpr size_t kMaxValueBytes = 256;

    Status load(const std::string& path);
    Status save(const std::string& path) const;

    Status upsert(const std::string& key, const std::string& value);
    bool remove(const std::string& key_or_id);
    void clear();

    const std::vector<MemoryEntry>& entries() const { return entries_; }
    const std::string& path() const { return path_; }
    std::string format_for_prompt() const;

private:
    std::string path_;
    std::vector<MemoryEntry> entries_;
};

}  // namespace tn
