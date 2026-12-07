// GGUF v2/v3 reader.
//
// Format reference: ggml-org/ggml docs/gguf.md (MIT). TegraNova implements an
// independent reader; see THIRD_PARTY_NOTICES.md for the format derivation.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "tn/fs.hpp"
#include "tn/status.hpp"

namespace tn::gguf {

enum class ValueType : uint32_t {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
};

// Subset of ggml_type that TegraNova can dequantise on the CPU.
enum class TensorType : uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30,
    Unknown = 0xFFFFFFFFu,
};

const char* tensor_type_name(TensorType t);
uint32_t tensor_type_block_size(TensorType t);   // elements per block
uint32_t tensor_type_block_bytes(TensorType t);  // bytes per block
bool tensor_type_supported(TensorType t);        // has a CPU dequant kernel
uint64_t tensor_bytes(TensorType t, uint64_t elements);
// Approximate bits per weight, used by the memory estimator.
double tensor_type_bits_per_weight(TensorType t);

struct Value {
    ValueType type = ValueType::Uint8;
    bool b = false;
    int64_t i = 0;
    uint64_t u = 0;
    double f = 0.0;
    std::string str;
    ValueType elem_type = ValueType::Uint8;
    std::vector<Value> arr;

    int64_t as_int() const;
    uint64_t as_uint() const;
    double as_double() const;
    bool as_bool() const;
    const std::string& as_str() const;
};

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape;
    TensorType type = TensorType::Unknown;
    uint64_t offset = 0;  // relative to the tensor data section

    uint64_t elements() const;
    uint64_t bytes() const;
    uint32_t n_dims() const { return static_cast<uint32_t>(shape.size()); }
    bool valid() const;
};

class File {
public:
    File() = default;
    ~File();
    File(File&&) noexcept = default;
    File& operator=(File&&) noexcept = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    static Result<File> open(const std::string& path);

    const std::string& path() const { return path_; }
    uint32_t version() const { return version_; }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t file_size() const;
    uint32_t alignment() const { return alignment_; }
    const std::map<std::string, Value>& metadata() const { return kv_; }
    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const TensorInfo* find_tensor(const std::string& name) const;
    const Value* find(const std::string& key) const;

    // Typed metadata helpers; return false when absent or of the wrong type.
    bool get_uint(const std::string& key, uint64_t& out) const;
    bool get_int(const std::string& key, int64_t& out) const;
    bool get_float(const std::string& key, double& out) const;
    bool get_string(const std::string& key, std::string& out) const;
    bool get_bool(const std::string& key, bool& out) const;
    bool get_string_array(const std::string& key, std::vector<std::string>& out) const;
    bool get_float_array(const std::string& key, std::vector<double>& out) const;

    // Reads raw tensor bytes into dst (dst must hold t.bytes()).
    Status read_tensor(const TensorInfo& t, void* dst);
    Status read_at(uint64_t absolute_offset, void* dst, size_t len);
    // Streams tensor data in chunks; used to validate huge files without RAM.
    Status scan_tensor(const TensorInfo& t, const std::function<bool(const void*, size_t)>& sink);

    // Sum of all tensor payload bytes (weights only, excludes metadata).
    uint64_t total_tensor_bytes() const;
    // Counts unsupported tensor types; fills first few names for reporting.
    std::vector<std::string> unsupported_tensors(size_t max_report = 8) const;

private:
    std::unique_ptr<fs::Reader> reader_;
    std::string path_;
    uint32_t version_ = 0;
    uint32_t alignment_ = 32;
    uint64_t data_offset_ = 0;
    std::map<std::string, Value> kv_;
    std::vector<TensorInfo> tensors_;
};

}  // namespace tn::gguf
