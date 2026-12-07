// SHA-256 implementation (FIPS 180-4), used for model integrity checks.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

#include "tn/status.hpp"

namespace tn {

class Sha256 {
public:
    Sha256();
    void update(const void* data, size_t len);
    std::string hex_final();  // resets the hasher

    static std::string hex(const void* data, size_t len);

private:
    void transform(const uint8_t block[64]);
    uint32_t state_[8];
    uint64_t bitlen_;
    uint8_t buffer_[64];
    size_t buffer_len_;
};

using ProgressFn = std::function<bool(uint64_t done, uint64_t total)>;  // return false to cancel

// Streams a file through SHA-256. Returns lowercase hex; empty on error.
Result<std::string> sha256_file(const std::string& path, const ProgressFn& progress = nullptr);

}  // namespace tn
