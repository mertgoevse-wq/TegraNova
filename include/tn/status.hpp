// TegraNova AI Studio - error handling primitives.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <utility>

namespace tn {

// Stable error taxonomy. The numeric values are part of the on-disk/API
// contract (diagnostics JSON, HTTP error bodies), so only append.
enum class Code : int {
    Ok = 0,
    InvalidArgument = 1,
    NotFound = 2,
    IoError = 3,
    ParseError = 4,
    Unsupported = 5,
    OutOfMemory = 6,
    Cancelled = 7,
    Busy = 8,
    Internal = 9,
    Network = 10,
    Auth = 11,
    Timeout = 12,
    Permission = 13,
    Exhausted = 14,  // resource budget exhausted (e.g. storage, tokens)
};

struct Status {
    Code code = Code::Ok;
    std::string message;

    Status() = default;
    Status(Code c, std::string m) : code(c), message(std::move(m)) {}

    bool ok() const { return code == Code::Ok; }
    explicit operator bool() const { return ok(); }

    static Status success() { return Status{}; }
    static Status error(Code c, std::string m) { return Status(c, std::move(m)); }
};

const char* code_name(Code c);

// Small monadic result type. No exceptions are used anywhere in TegraNova:
// the Switch build is compiled with -fno-exceptions.
template <class T>
struct Result {
    Status status;
    T value{};

    bool ok() const { return status.ok(); }
    explicit operator bool() const { return ok(); }

    T& operator*() { return value; }
    const T& operator*() const { return value; }
    T* operator->() { return &value; }
    const T* operator->() const { return &value; }

    static Result success(T v) {
        Result r;
        r.value = std::move(v);
        return r;
    }
    static Result failure(Code c, std::string m) {
        Result r;
        r.status = Status(c, std::move(m));
        return r;
    }
    static Result failure(Status s) {
        Result r;
        r.status = std::move(s);
        return r;
    }
};

// Specialisation for operations that only report success/failure.
template <>
struct Result<void> {
    Status status;
    bool ok() const { return status.ok(); }
    explicit operator bool() const { return ok(); }
    static Result success() { return Result{}; }
    static Result failure(Code c, std::string m) { return Result{Status(c, std::move(m))}; }
    static Result failure(Status s) { return Result{std::move(s)}; }
};

using VoidResult = Result<void>;

inline VoidResult ok() { return VoidResult::success(); }
inline VoidResult fail(Code c, std::string m) { return VoidResult::failure(c, std::move(m)); }

}  // namespace tn
