// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/memory_store.hpp"

#include <algorithm>
#include <cctype>

#include "tn/fs.hpp"
#include "tn/json.hpp"
#include "tn/platform.hpp"

namespace tn {
namespace {

std::string trim_copy(std::string s) {
    auto is_sp = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::string lower_copy(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

}  // namespace

Status MemoryStore::load(const std::string& path) {
    path_ = path;
    entries_.clear();
    if (!fs::exists(path)) return Status::success();
    auto parsed = Json::parse_file(path);
    if (!parsed.ok()) return parsed.status;
    const Json& arr = (*parsed)["entries"];
    if (!arr.is_array()) return Status::success();
    for (size_t i = 0; i < arr.size() && entries_.size() < kMaxEntries; ++i) {
        const Json& item = arr[i];
        MemoryEntry e;
        e.id = item["id"].as_string("");
        e.key = trim_copy(item["key"].as_string(""));
        e.value = trim_copy(item["value"].as_string(""));
        e.updated_at = item["updated_at"].as_string("");
        if (!e.key.empty() && !e.value.empty()) {
            if (e.id.empty()) e.id = "mem_" + std::to_string(entries_.size() + 1);
            if (e.value.size() > kMaxValueBytes) e.value.resize(kMaxValueBytes);
            entries_.push_back(std::move(e));
        }
    }
    return Status::success();
}

Status MemoryStore::save(const std::string& path) const {
    if (path.empty()) return Status(Code::InvalidArgument, "Memory store path is empty.");
    const std::string dir = fs::dirname(path);
    if (!dir.empty()) {
        const Status mk = fs::ensure_dirs(dir);
        if (!mk.ok()) return mk;
    }
    Json root = Json::object();
    root["schema"] = 1;
    Json arr = Json::array();
    for (const auto& e : entries_) {
        Json item = Json::object();
        item["id"] = e.id;
        item["key"] = e.key;
        item["value"] = e.value;
        item["updated_at"] = e.updated_at;
        arr.push_back(std::move(item));
    }
    root["entries"] = std::move(arr);
    return root.write_file(path, 2);
}

Status MemoryStore::upsert(const std::string& key, const std::string& value) {
    std::string clean_key = trim_copy(key);
    std::string clean_val = trim_copy(value);
    if (clean_key.empty() || clean_val.empty())
        return Status(Code::InvalidArgument, "Memory key and value must not be empty.");
    if (clean_key.size() > kMaxKeyBytes) clean_key.resize(kMaxKeyBytes);
    if (clean_val.size() > kMaxValueBytes) clean_val.resize(kMaxValueBytes);

    const std::string lk = lower_copy(clean_key);
    const std::string now = Clock::iso8601_now();
    for (auto& e : entries_) {
        if (lower_copy(e.key) == lk) {
            e.key = clean_key;
            e.value = clean_val;
            e.updated_at = now;
            return path_.empty() ? Status::success() : save(path_);
        }
    }
    if (entries_.size() >= kMaxEntries) entries_.erase(entries_.begin());
    MemoryEntry added;
    added.id = "mem_" + std::to_string(Clock::monotonic_ns() % 1000000ULL) + "_" + std::to_string(entries_.size() + 1);
    added.key = std::move(clean_key);
    added.value = std::move(clean_val);
    added.updated_at = now;
    entries_.push_back(std::move(added));
    return path_.empty() ? Status::success() : save(path_);
}

bool MemoryStore::remove(const std::string& key_or_id) {
    const std::string target = lower_copy(trim_copy(key_or_id));
    if (target.empty()) return false;
    const auto before = entries_.size();
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                  [&](const MemoryEntry& e) {
                                      return lower_copy(e.key) == target || lower_copy(e.id) == target;
                                  }),
                   entries_.end());
    if (entries_.size() == before) return false;
    if (!path_.empty()) save(path_);
    return true;
}

void MemoryStore::clear() {
    entries_.clear();
    if (!path_.empty()) save(path_);
}

std::string MemoryStore::format_for_prompt() const {
    if (entries_.empty()) return {};
    std::string out = "Memory:\n";
    for (const auto& e : entries_) {
        const std::string line = "- " + e.key + ": " + e.value + "\n";
        if (out.size() + line.size() > 1100) break;
        out += line;
    }
    return out;
}

}  // namespace tn
