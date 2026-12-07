// Portable filesystem helpers built on the C stdio / POSIX statvfs API.
// std::filesystem is deliberately avoided: devkitA64's newlib support is
// incomplete and std::filesystem throws, while TegraNova is exception-free.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/status.hpp"

namespace tn::fs {

struct SpaceInfo {
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    bool valid = false;
    std::string fs_type;  // "sdmc", "fat32", "exfat", "unknown"
};

bool exists(const std::string& path);
bool is_dir(const std::string& path);
uint64_t file_size(const std::string& path);
Result<uint64_t> file_size_checked(const std::string& path);
Result<std::string> read_file(const std::string& path);
Result<std::vector<uint8_t>> read_binary(const std::string& path);
Status write_file(const std::string& path, const std::string& data);
Status write_binary(const std::string& path, const void* data, size_t len);
// write temp file + fsync + rename: settings and manifests are never
// half-written if the console loses power.
Status write_file_atomic(const std::string& path, const std::string& data);
Status write_binary_atomic(const std::string& path, const void* data, size_t len);
Status ensure_dir(const std::string& path);
Status ensure_dirs(const std::string& path);
Status remove_file(const std::string& path);
Status rename(const std::string& from, const std::string& to);
Result<std::vector<std::string>> list_dir(const std::string& path);
std::string join(const std::string& a, const std::string& b);
std::string basename(const std::string& path);
std::string dirname(const std::string& path);
std::string extension(const std::string& path);  // lowercase, without dot
std::string stem(const std::string& path);
SpaceInfo space(const std::string& path);
std::string home_dir();
// Converts a platform-relative path ("sdmc:/switch/...") for the host build.
std::string normalize(const std::string& path);

// Buffered sequential reader with explicit cancellation-safe chunking.
class Reader {
public:
    Reader() = default;
    ~Reader();
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    Status open(const std::string& path);
    void close();
    bool is_open() const { return fp_ != nullptr; }
    Status seek(uint64_t offset);
    Status read(void* dst, size_t len);
    uint64_t size() const { return size_; }

private:
    void* fp_ = nullptr;  // FILE*
    uint64_t size_ = 0;
};

// Atomic writer used by the download manager: data is appended, then
// committed with a rename so a partial download is never mistakable for a
// complete model.
class AtomicWriter {
public:
    ~AtomicWriter();
    Status open(const std::string& final_path);
    Status append(const void* data, size_t len);
    Status commit();
    void abort();
    uint64_t written() const { return written_; }
    const std::string& temp_path() const { return temp_; }

private:
    void* fp_ = nullptr;
    std::string final_;
    std::string temp_;
    uint64_t written_ = 0;
};

}  // namespace tn::fs
