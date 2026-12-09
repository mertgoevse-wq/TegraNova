// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/gguf.hpp"

#include <cstring>
#include <functional>
#include <utility>

#include "tn/log.hpp"

namespace tn::gguf {
namespace {

constexpr uint32_t kMaxCount = 1u << 24;      // sanity bound for metadata arrays
constexpr uint64_t kMaxStringLen = 1u << 26;  // 64 MiB

uint64_t align_up(uint64_t v, uint64_t a) {
    if (a <= 1) return v;
    return (v + a - 1) / a * a;
}

struct Cursor {
    fs::Reader* reader = nullptr;
    uint64_t pos = 0;
    uint64_t size = 0;

    Status read(void* dst, size_t len) {
        if (len > size - pos) return Status(Code::ParseError, "gguf: truncated metadata");
        Status st = reader->read(dst, len);
        if (!st.ok()) return st;
        pos += len;
        return Status::success();
    }
    Status u8(uint8_t& v) { return read(&v, 1); }
    Status u16(uint16_t& v) { return read(&v, 2); }
    Status u32(uint32_t& v) { return read(&v, 4); }
    Status u64(uint64_t& v) { return read(&v, 8); }
    Status str(std::string& out) {
        uint64_t len = 0;
        Status st = u64(len);
        if (!st.ok()) return st;
        if (len > kMaxStringLen) return Status(Code::ParseError, "gguf: string too long");
        out.resize(static_cast<size_t>(len));
        if (len == 0) return Status::success();
        return read(&out[0], static_cast<size_t>(len));
    }
};

Status parse_value(Cursor& c, Value& v, int depth) {
    if (depth > 24) return Status(Code::ParseError, "gguf: metadata nesting too deep");
    uint32_t type_raw = 0;
    Status st = c.u32(type_raw);
    if (!st.ok()) return st;
    v.type = static_cast<ValueType>(type_raw);
    switch (v.type) {
        case ValueType::Uint8: { uint8_t x; st = c.u8(x); v.u = x; v.i = x; break; }
        case ValueType::Int8: { uint8_t x; st = c.u8(x); v.i = static_cast<int8_t>(x); v.u = static_cast<uint64_t>(v.i); break; }
        case ValueType::Uint16: { uint16_t x; st = c.u16(x); v.u = x; v.i = x; break; }
        case ValueType::Int16: { uint16_t x; st = c.u16(x); v.i = static_cast<int16_t>(x); v.u = static_cast<uint64_t>(v.i); break; }
        case ValueType::Uint32: { uint32_t x; st = c.u32(x); v.u = x; v.i = x; break; }
        case ValueType::Int32: { uint32_t x; st = c.u32(x); v.i = static_cast<int32_t>(x); v.u = static_cast<uint64_t>(v.i); break; }
        case ValueType::Float32: { uint32_t x; st = c.u32(x); float f; std::memcpy(&f, &x, 4); v.f = f; break; }
        case ValueType::Bool: { uint8_t x; st = c.u8(x); v.b = x != 0; break; }
        case ValueType::String: st = c.str(v.str); break;
        case ValueType::Array: {
            uint32_t elem_raw = 0;
            st = c.u32(elem_raw);
            if (!st.ok()) return st;
            v.elem_type = static_cast<ValueType>(elem_raw);
            uint64_t count = 0;
            st = c.u64(count);
            if (!st.ok()) return st;
            if (count > kMaxCount) return Status(Code::ParseError, "gguf: array too large");
            v.arr.resize(static_cast<size_t>(count));
            for (uint64_t i = 0; i < count; ++i) {
                // Elements are encoded without repeating the type tag.
                Value& e = v.arr[static_cast<size_t>(i)];
                e.type = v.elem_type;
                switch (e.type) {
                    case ValueType::Uint8: { uint8_t x; st = c.u8(x); e.u = x; e.i = x; break; }
                    case ValueType::Int8: { uint8_t x; st = c.u8(x); e.i = static_cast<int8_t>(x); break; }
                    case ValueType::Uint16: { uint16_t x; st = c.u16(x); e.u = x; e.i = x; break; }
                    case ValueType::Int16: { uint16_t x; st = c.u16(x); e.i = static_cast<int16_t>(x); break; }
                    case ValueType::Uint32: { uint32_t x; st = c.u32(x); e.u = x; e.i = x; break; }
                    case ValueType::Int32: { uint32_t x; st = c.u32(x); e.i = static_cast<int32_t>(x); break; }
                    case ValueType::Float32: { uint32_t x; st = c.u32(x); float f; std::memcpy(&f, &x, 4); e.f = f; break; }
                    case ValueType::Bool: { uint8_t x; st = c.u8(x); e.b = x != 0; break; }
                    case ValueType::String: st = c.str(e.str); break;
                    case ValueType::Uint64: { uint64_t x; st = c.u64(x); e.u = x; e.i = static_cast<int64_t>(x); break; }
                    case ValueType::Int64: { uint64_t x; st = c.u64(x); e.i = static_cast<int64_t>(x); break; }
                    case ValueType::Float64: { uint64_t x; st = c.u64(x); double d; std::memcpy(&d, &x, 8); e.f = d; break; }
                    default: return Status(Code::ParseError, "gguf: unsupported array element type");
                }
                if (!st.ok()) return st;
            }
            return Status::success();
        }
        case ValueType::Uint64: { uint64_t x; st = c.u64(x); v.u = x; v.i = static_cast<int64_t>(x); break; }
        case ValueType::Int64: { uint64_t x; st = c.u64(x); v.i = static_cast<int64_t>(x); v.u = static_cast<uint64_t>(v.i); break; }
        case ValueType::Float64: { uint64_t x; st = c.u64(x); double d; std::memcpy(&d, &x, 8); v.f = d; break; }
        default: return Status(Code::ParseError, "gguf: unknown metadata type");
    }
    return st;
}

}  // namespace

int64_t Value::as_int() const {
    switch (type) {
        case ValueType::Int8:
        case ValueType::Int16:
        case ValueType::Int32:
        case ValueType::Int64: return i;
        case ValueType::Uint8:
        case ValueType::Uint16:
        case ValueType::Uint32:
        case ValueType::Uint64: return static_cast<int64_t>(u);
        case ValueType::Float32:
        case ValueType::Float64: return static_cast<int64_t>(f);
        case ValueType::Bool: return b ? 1 : 0;
        default: return 0;
    }
}
uint64_t Value::as_uint() const { return static_cast<uint64_t>(as_int()); }
double Value::as_double() const {
    switch (type) {
        case ValueType::Float32:
        case ValueType::Float64: return f;
        default: return static_cast<double>(as_int());
    }
}
bool Value::as_bool() const {
    if (type == ValueType::Bool) return b;
    return as_int() != 0;
}
const std::string& Value::as_str() const { return str; }

const char* tensor_type_name(TensorType t) {
    switch (t) {
        case TensorType::F32: return "F32";
        case TensorType::F16: return "F16";
        case TensorType::Q4_0: return "Q4_0";
        case TensorType::Q4_1: return "Q4_1";
        case TensorType::Q5_0: return "Q5_0";
        case TensorType::Q5_1: return "Q5_1";
        case TensorType::Q8_0: return "Q8_0";
        case TensorType::Q8_1: return "Q8_1";
        case TensorType::Q2_K: return "Q2_K";
        case TensorType::Q3_K: return "Q3_K";
        case TensorType::Q4_K: return "Q4_K";
        case TensorType::Q5_K: return "Q5_K";
        case TensorType::Q6_K: return "Q6_K";
        case TensorType::Q8_K: return "Q8_K";
        case TensorType::BF16: return "BF16";
        case TensorType::I8: return "I8";
        case TensorType::I16: return "I16";
        case TensorType::I32: return "I32";
        case TensorType::F64: return "F64";
        default: return "UNKNOWN";
    }
}

uint32_t tensor_type_block_size(TensorType t) {
    switch (t) {
        case TensorType::F32:
        case TensorType::F16:
        case TensorType::BF16:
        case TensorType::I8:
        case TensorType::I16:
        case TensorType::I32:
        case TensorType::I64:
        case TensorType::F64: return 1;
        case TensorType::Q4_0:
        case TensorType::Q4_1:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
        case TensorType::Q8_0:
        case TensorType::Q8_1: return 32;
        case TensorType::Q2_K:
        case TensorType::Q3_K:
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::Q6_K:
        case TensorType::Q8_K: return 256;
        default: return 1;
    }
}

uint32_t tensor_type_block_bytes(TensorType t) {
    switch (t) {
        case TensorType::F32: return 4;
        case TensorType::F16:
        case TensorType::BF16: return 2;
        case TensorType::I8: return 1;
        case TensorType::I16: return 2;
        case TensorType::I32: return 4;
        case TensorType::I64: return 8;
        case TensorType::F64: return 8;
        case TensorType::Q4_0: return 18;
        case TensorType::Q4_1: return 20;
        case TensorType::Q5_0: return 22;
        case TensorType::Q5_1: return 24;
        case TensorType::Q8_0: return 34;
        case TensorType::Q8_1: return 36;
        case TensorType::Q2_K: return 84;
        case TensorType::Q3_K: return 110;
        case TensorType::Q4_K: return 144;
        case TensorType::Q5_K: return 176;
        case TensorType::Q6_K: return 210;
        case TensorType::Q8_K: return 292;
        default: return 0;
    }
}

bool tensor_type_supported(TensorType t) {
    switch (t) {
        case TensorType::F32:
        case TensorType::F16:
        case TensorType::BF16:
        case TensorType::Q4_0:
        case TensorType::Q4_1:
        case TensorType::Q5_0:
        case TensorType::Q5_1:
        case TensorType::Q8_0:
        case TensorType::Q2_K:
        case TensorType::Q3_K:
        case TensorType::Q4_K:
        case TensorType::Q5_K:
        case TensorType::Q6_K: return true;
        default: return false;
    }
}

uint64_t tensor_bytes(TensorType t, uint64_t elements) {
    const uint32_t bs = tensor_type_block_size(t);
    const uint32_t bb = tensor_type_block_bytes(t);
    if (bs == 0 || bb == 0) return 0;
    if (elements % bs != 0) return 0;
    return (elements / bs) * bb;
}

double tensor_type_bits_per_weight(TensorType t) {
    const uint32_t bs = tensor_type_block_size(t);
    const uint32_t bb = tensor_type_block_bytes(t);
    if (bs == 0) return 0.0;
    return static_cast<double>(bb) * 8.0 / static_cast<double>(bs);
}

uint64_t TensorInfo::elements() const {
    uint64_t n = 1;
    for (uint64_t d : shape) n *= d;
    return n;
}

uint64_t TensorInfo::bytes() const { return tensor_bytes(type, elements()); }

bool TensorInfo::valid() const {
    return !name.empty() && type != TensorType::Unknown && bytes() > 0;
}

File::~File() = default;

Result<File> File::open(const std::string& path) {
    auto reader = std::make_unique<fs::Reader>();
    Status st = reader->open(path);
    if (!st.ok()) return Result<File>::failure(st);
    const uint64_t file_size = reader->size();
    if (file_size < 32) return Result<File>::failure(Code::ParseError, "gguf: file too small");

    Cursor c{reader.get(), 0, file_size};
    uint32_t magic = 0;
    st = c.u32(magic);
    if (!st.ok()) return Result<File>::failure(st);
    if (magic != 0x46554747u) {  // "GGUF"
        return Result<File>::failure(Code::ParseError, "gguf: bad magic (not a GGUF file)");
    }
    uint32_t version = 0;
    uint64_t tensor_count = 0, kv_count = 0;
    st = c.u32(version);
    if (!st.ok()) return Result<File>::failure(st);
    st = c.u64(tensor_count);
    if (!st.ok()) return Result<File>::failure(st);
    st = c.u64(kv_count);
    if (!st.ok()) return Result<File>::failure(st);
    if (version < 2 || version > 3) {
        char buf[96];
        std::snprintf(buf, sizeof(buf), "gguf: unsupported version %u (expect 2 or 3)", version);
        return Result<File>::failure(Code::Unsupported, buf);
    }
    if (tensor_count > kMaxCount || kv_count > kMaxCount) {
        return Result<File>::failure(Code::ParseError, "gguf: implausible header counts");
    }

    File f;
    f.reader_ = std::move(reader);
    f.path_ = path;
    f.version_ = version;

    for (uint64_t i = 0; i < kv_count; ++i) {
        std::string key;
        st = c.str(key);
        if (!st.ok()) return Result<File>::failure(st);
        Value v;
        st = parse_value(c, v, 0);
        if (!st.ok()) return Result<File>::failure(st);
        f.kv_[std::move(key)] = std::move(v);
    }

    uint64_t alignment = 32;
    if (const Value* a = f.find("general.alignment")) {
        uint64_t v = a->as_uint();
        if (v >= 8 && v <= 4096 && (v & (v - 1)) == 0) alignment = v;
    }
    f.alignment_ = static_cast<uint32_t>(alignment);

    f.tensors_.reserve(static_cast<size_t>(tensor_count));
    for (uint64_t i = 0; i < tensor_count; ++i) {
        TensorInfo t;
        st = c.str(t.name);
        if (!st.ok()) return Result<File>::failure(st);
        uint32_t n_dims = 0;
        st = c.u32(n_dims);
        if (!st.ok()) return Result<File>::failure(st);
        if (n_dims > 8) return Result<File>::failure(Code::ParseError, "gguf: tensor rank > 8");
        t.shape.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            uint64_t dim = 0;
            st = c.u64(dim);
            if (!st.ok()) return Result<File>::failure(st);
            t.shape[d] = dim;
        }
        uint32_t type_raw = 0;
        st = c.u32(type_raw);
        if (!st.ok()) return Result<File>::failure(st);
        t.type = static_cast<TensorType>(type_raw);
        st = c.u64(t.offset);
        if (!st.ok()) return Result<File>::failure(st);
        f.tensors_.push_back(std::move(t));
    }

    f.data_offset_ = align_up(c.pos, f.alignment_);
    if (f.data_offset_ > file_size) {
        return Result<File>::failure(Code::ParseError, "gguf: tensor data offset beyond EOF");
    }
    // Validate every tensor range eagerly so a corrupt file fails at load time,
    // not halfway through a download or a generation.
    for (const auto& t : f.tensors_) {
        if (!t.valid()) {
            return Result<File>::failure(
                Code::Unsupported,
                "gguf: tensor '" + t.name + "' has unsupported type " + tensor_type_name(t.type));
        }
        const uint64_t end = f.data_offset_ + t.offset + t.bytes();
        if (f.data_offset_ + t.offset < f.data_offset_ || end > file_size) {
            return Result<File>::failure(Code::ParseError, "gguf: tensor '" + t.name + "' out of bounds");
        }
    }
    TN_DEBUG("gguf", "opened %s: v%u, %zu tensors, %zu kv, %.2f MiB payload", path.c_str(), version,
             f.tensors_.size(), f.kv_.size(), static_cast<double>(f.total_tensor_bytes()) / (1024.0 * 1024.0));
    return Result<File>::success(std::move(f));
}

uint64_t File::file_size() const { return reader_ ? reader_->size() : 0; }

const TensorInfo* File::find_tensor(const std::string& name) const {
    for (const auto& t : tensors_)
        if (t.name == name) return &t;
    return nullptr;
}

const Value* File::find(const std::string& key) const {
    auto it = kv_.find(key);
    return it == kv_.end() ? nullptr : &it->second;
}

bool File::get_uint(const std::string& key, uint64_t& out) const {
    const Value* v = find(key);
    if (!v) return false;
    out = v->as_uint();
    return true;
}
bool File::get_int(const std::string& key, int64_t& out) const {
    const Value* v = find(key);
    if (!v) return false;
    out = v->as_int();
    return true;
}
bool File::get_float(const std::string& key, double& out) const {
    const Value* v = find(key);
    if (!v) return false;
    out = v->as_double();
    return true;
}
bool File::get_string(const std::string& key, std::string& out) const {
    const Value* v = find(key);
    if (!v || v->type != ValueType::String) return false;
    out = v->str;
    return true;
}
bool File::get_bool(const std::string& key, bool& out) const {
    const Value* v = find(key);
    if (!v) return false;
    out = v->as_bool();
    return true;
}
bool File::get_string_array(const std::string& key, std::vector<std::string>& out) const {
    const Value* v = find(key);
    if (!v || v->type != ValueType::Array || v->elem_type != ValueType::String) return false;
    out.clear();
    out.reserve(v->arr.size());
    for (const auto& e : v->arr) out.push_back(e.str);
    return true;
}
bool File::get_float_array(const std::string& key, std::vector<double>& out) const {
    const Value* v = find(key);
    if (!v || v->type != ValueType::Array) return false;
    out.clear();
    out.reserve(v->arr.size());
    for (const auto& e : v->arr) out.push_back(e.as_double());
    return true;
}

Status File::read_at(uint64_t absolute_offset, void* dst, size_t len) {
    if (!reader_) return Status(Code::IoError, "gguf: file closed");
    if (absolute_offset + len > reader_->size()) return Status(Code::IoError, "gguf: read past EOF");
    Status st = reader_->seek(absolute_offset);
    if (!st.ok()) return st;
    return reader_->read(dst, len);
}

Status File::read_tensor(const TensorInfo& t, void* dst) {
    const uint64_t bytes = t.bytes();
    if (bytes == 0) return Status(Code::ParseError, "gguf: empty tensor " + t.name);
    return read_at(data_offset_ + t.offset, dst, static_cast<size_t>(bytes));
}

Status File::scan_tensor(const TensorInfo& t, const std::function<bool(const void*, size_t)>& sink) {
    const uint64_t bytes = t.bytes();
    if (bytes == 0) return Status(Code::ParseError, "gguf: empty tensor " + t.name);
    Status st = reader_->seek(data_offset_ + t.offset);
    if (!st.ok()) return st;
    std::vector<uint8_t> buf(1u << 16);
    uint64_t done = 0;
    while (done < bytes) {
        size_t want = buf.size();
        if (want > bytes - done) want = static_cast<size_t>(bytes - done);
        st = reader_->read(buf.data(), want);
        if (!st.ok()) return st;
        if (!sink(buf.data(), want)) return Status(Code::Cancelled, "scan cancelled");
        done += want;
    }
    return Status::success();
}

uint64_t File::total_tensor_bytes() const {
    uint64_t total = 0;
    for (const auto& t : tensors_) total += t.bytes();
    return total;
}

std::vector<std::string> File::unsupported_tensors(size_t max_report) const {
    std::vector<std::string> out;
    for (const auto& t : tensors_) {
        if (!tensor_type_supported(t.type)) {
            if (out.size() < max_report) out.push_back(t.name + ":" + tensor_type_name(t.type));
        }
    }
    return out;
}

}  // namespace tn::gguf
