// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/fs.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>

#ifdef _WIN32
#include <direct.h>
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <dirent.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace tn::fs {
namespace {

Status errno_status(const std::string& what, const std::string& path) {
    char buf[512];
    std::snprintf(buf, sizeof(buf), "%s '%s' failed: %s", what.c_str(), path.c_str(), std::strerror(errno));
    return Status(Code::IoError, buf);
}

struct FileStat {
    uint64_t size = 0;
    bool is_dir = false;
    bool valid = false;
};

FileStat stat_path(const std::string& path) {
    FileStat out;
#ifdef _WIN32
    struct _stat64 st;
    if (_stat64(path.c_str(), &st) != 0) return out;
    out.size = static_cast<uint64_t>(st.st_size);
    out.is_dir = (st.st_mode & _S_IFDIR) != 0;
#else
    struct stat st;
    if (::stat(path.c_str(), &st) != 0) return out;
    out.size = static_cast<uint64_t>(st.st_size);
    out.is_dir = S_ISDIR(st.st_mode);
#endif
    out.valid = true;
    return out;
}

}  // namespace

bool exists(const std::string& path) { return stat_path(path).valid; }

bool is_dir(const std::string& path) {
    FileStat st = stat_path(path);
    return st.valid && st.is_dir;
}

uint64_t file_size(const std::string& path) {
    FileStat st = stat_path(path);
    return st.valid ? st.size : 0;
}

Result<uint64_t> file_size_checked(const std::string& path) {
    FileStat st = stat_path(path);
    if (!st.valid) return Result<uint64_t>::failure(errno_status("stat", path));
    return Result<uint64_t>::success(st.size);
}

Result<std::string> read_file(const std::string& path) {
    auto bin = read_binary(path);
    if (!bin.ok()) return Result<std::string>::failure(bin.status);
    return Result<std::string>::success(std::string(reinterpret_cast<const char*>(bin->data()), bin->size()));
}

Result<std::vector<uint8_t>> read_binary(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return Result<std::vector<uint8_t>>::failure(errno_status("open", path));
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return Result<std::vector<uint8_t>>::failure(errno_status("seek", path));
    }
    long sz = std::ftell(fp);
    if (sz < 0) {
        std::fclose(fp);
        return Result<std::vector<uint8_t>>::failure(errno_status("tell", path));
    }
    std::rewind(fp);
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    size_t got = sz > 0 ? std::fread(data.data(), 1, data.size(), fp) : 0;
    std::fclose(fp);
    if (got != data.size()) {
        return Result<std::vector<uint8_t>>::failure(Code::IoError, "short read on " + path);
    }
    return Result<std::vector<uint8_t>>::success(std::move(data));
}

Status write_binary(const std::string& path, const void* data, size_t len) {
    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return errno_status("open", path);
    size_t wrote = len ? std::fwrite(data, 1, len, fp) : 0;
    std::fflush(fp);
    std::fclose(fp);
    if (wrote != len) return Status(Code::IoError, "short write on " + path);
    return Status::success();
}

Status write_file(const std::string& path, const std::string& data) {
    return write_binary(path, data.data(), data.size());
}

Status write_binary_atomic(const std::string& path, const void* data, size_t len) {
    const std::string tmp = path + ".tmp";
    std::FILE* fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) return errno_status("open", tmp);
    size_t wrote = len ? std::fwrite(data, 1, len, fp) : 0;
    bool flushed = std::fflush(fp) == 0;
#ifdef _WIN32
    bool synced = _commit(_fileno(fp)) == 0;
#else
    bool synced = fsync(fileno(fp)) == 0;
#endif
    std::fclose(fp);
    if (wrote != len || !flushed || !synced) {
        std::remove(tmp.c_str());
        return Status(Code::IoError, "failed writing " + tmp);
    }
#ifdef _WIN32
    if (!MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::remove(tmp.c_str());
        return Status(Code::IoError, "atomic rename failed for " + path);
    }
#else
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return errno_status("rename", path);
    }
#endif
    return Status::success();
}

Status write_file_atomic(const std::string& path, const std::string& data) {
    return write_binary_atomic(path, data.data(), data.size());
}

Status ensure_dir(const std::string& path) {
    if (path.empty() || is_dir(path)) return Status::success();
#ifdef _WIN32
    int rc = _mkdir(path.c_str());
#else
    int rc = mkdir(path.c_str(), 0777);
#endif
    if (rc == 0 || errno == EEXIST) return Status::success();
    return errno_status("mkdir", path);
}

Status ensure_dirs(const std::string& path) {
    std::string acc;
    acc.reserve(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        char c = path[i];
        acc.push_back(c);
        bool sep = (c == '/' || c == '\\');
        bool last = (i + 1 == path.size());
        if (sep || last) {
            // Skip drive roots like "C:/" and leading slashes.
            if (acc.size() >= 2 && acc[acc.size() - 2] == ':' && sep) continue;
            if (acc == "/" || acc == "\\") continue;
            Status st = ensure_dir(acc);
            if (!st.ok()) return st;
        }
    }
    return Status::success();
}

Status remove_file(const std::string& path) {
    if (std::remove(path.c_str()) != 0) {
        if (errno == ENOENT) return Status::success();
        return errno_status("remove", path);
    }
    return Status::success();
}

Status rename(const std::string& from, const std::string& to) {
#ifdef _WIN32
    if (!MoveFileExA(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        return errno_status("rename", from);
    }
#else
    if (std::rename(from.c_str(), to.c_str()) != 0) return errno_status("rename", from);
#endif
    return Status::success();
}

Result<std::vector<std::string>> list_dir(const std::string& path) {
    std::vector<std::string> out;
#ifdef _WIN32
    std::string pattern = path;
    if (!pattern.empty() && pattern.back() != '/' && pattern.back() != '\\') pattern += "\\";
    pattern += "*";
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pattern.c_str(), &fd);
    if (h == INVALID_HANDLE_VALUE) {
        return Result<std::vector<std::string>>::failure(errno_status("list", path));
    }
    do {
        std::string name = fd.cFileName;
        if (name != "." && name != "..") out.push_back(name);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR* d = opendir(path.c_str());
    if (!d) return Result<std::vector<std::string>>::failure(errno_status("list", path));
    while (struct dirent* e = readdir(d)) {
        std::string name = e->d_name;
        if (name != "." && name != "..") out.push_back(name);
    }
    closedir(d);
#endif
    std::sort(out.begin(), out.end());
    return Result<std::vector<std::string>>::success(std::move(out));
}

std::string join(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    if (b.empty()) return a;
    char last = a.back();
    if (last == '/' || last == '\\') return a + b;
    return a + "/" + b;
}

std::string basename(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    return pos == std::string::npos ? path : path.substr(pos + 1);
}

std::string dirname(const std::string& path) {
    size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) return ".";
    if (pos == 0) return path.substr(0, 1);
    return path.substr(0, pos);
}

std::string extension(const std::string& path) {
    std::string name = basename(path);
    size_t pos = name.find_last_of('.');
    if (pos == std::string::npos || pos == 0) return "";
    std::string ext = name.substr(pos + 1);
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(::tolower(c)); });
    return ext;
}

std::string stem(const std::string& path) {
    std::string name = basename(path);
    size_t pos = name.find_last_of('.');
    return pos == std::string::npos ? name : name.substr(0, pos);
}

SpaceInfo space(const std::string& path) {
    SpaceInfo info;
#ifdef _WIN32
    ULARGE_INTEGER free_bytes, total_bytes;
    if (GetDiskFreeSpaceExA(path.c_str(), &free_bytes, &total_bytes, nullptr)) {
        info.total_bytes = total_bytes.QuadPart;
        info.free_bytes = free_bytes.QuadPart;
        info.valid = true;
        info.fs_type = "ntfs";
    }
#else
    struct statvfs vfs;
    if (statvfs(path.c_str(), &vfs) == 0) {
        info.total_bytes = static_cast<uint64_t>(vfs.f_blocks) * vfs.f_frsize;
        info.free_bytes = static_cast<uint64_t>(vfs.f_bavail) * vfs.f_frsize;
        info.valid = true;
        info.fs_type = "posix";
    }
#endif
    return info;
}

std::string home_dir() {
    const char* home = std::getenv("HOME");
#ifdef _WIN32
    if (!home) home = std::getenv("USERPROFILE");
#endif
    return home ? std::string(home) : std::string(".");
}

std::string normalize(const std::string& path) {
    return path;
}

Reader::~Reader() { close(); }

Status Reader::open(const std::string& path) {
    close();
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return errno_status("open", path);
    fp_ = fp;
#ifdef _WIN32
    _fseeki64(fp, 0, SEEK_END);
    long long sz = _ftelli64(fp);
    _fseeki64(fp, 0, SEEK_SET);
#else
    std::fseek(fp, 0, SEEK_END);
    long sz = std::ftell(fp);
    std::rewind(fp);
#endif
    size_ = sz > 0 ? static_cast<uint64_t>(sz) : 0;
    return Status::success();
}

void Reader::close() {
    if (fp_) {
        std::fclose(static_cast<std::FILE*>(fp_));
        fp_ = nullptr;
    }
    size_ = 0;
}

Status Reader::seek(uint64_t offset) {
    if (!fp_) return Status(Code::IoError, "reader not open");
#ifdef _WIN32
    if (_fseeki64(static_cast<std::FILE*>(fp_), static_cast<long long>(offset), SEEK_SET) != 0) {
        return Status(Code::IoError, "seek failed");
    }
#else
    if (fseeko(static_cast<std::FILE*>(fp_), static_cast<off_t>(offset), SEEK_SET) != 0) {
        return Status(Code::IoError, "seek failed");
    }
#endif
    return Status::success();
}

Status Reader::read(void* dst, size_t len) {
    if (!fp_) return Status(Code::IoError, "reader not open");
    if (len == 0) return Status::success();
    size_t got = std::fread(dst, 1, len, static_cast<std::FILE*>(fp_));
    if (got != len) return Status(Code::IoError, "short read");
    return Status::success();
}

AtomicWriter::~AtomicWriter() {
    if (fp_) abort();
}

Status AtomicWriter::open(const std::string& final_path) {
    final_ = final_path;
    temp_ = final_path + ".part";
    std::FILE* fp = std::fopen(temp_.c_str(), "wb");
    if (!fp) return errno_status("open", temp_);
    fp_ = fp;
    written_ = 0;
    return Status::success();
}

Status AtomicWriter::append(const void* data, size_t len) {
    if (!fp_) return Status(Code::IoError, "writer not open");
    size_t wrote = len ? std::fwrite(data, 1, len, static_cast<std::FILE*>(fp_)) : 0;
    if (wrote != len) return Status(Code::IoError, "short write");
    written_ += len;
    return Status::success();
}

Status AtomicWriter::commit() {
    if (!fp_) return Status(Code::IoError, "writer not open");
    std::FILE* fp = static_cast<std::FILE*>(fp_);
    bool okflush = std::fflush(fp) == 0;
#ifdef _WIN32
    bool oksync = _commit(_fileno(fp)) == 0;
#else
    bool oksync = fsync(fileno(fp)) == 0;
#endif
    std::fclose(fp);
    fp_ = nullptr;
    if (!okflush || !oksync) {
        std::remove(temp_.c_str());
        return Status(Code::IoError, "flush failed for " + temp_);
    }
    return rename(temp_, final_);
}

void AtomicWriter::abort() {
    if (fp_) {
        std::fclose(static_cast<std::FILE*>(fp_));
        fp_ = nullptr;
    }
    std::remove(temp_.c_str());
}

}  // namespace tn::fs
