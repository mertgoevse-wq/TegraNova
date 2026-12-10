// TNX container implementation (manifest, inspection, verification).
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/tnx.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "tn/fs.hpp"
#include "tn/json.hpp"
#include "tn/log.hpp"
#include "tn/sha256.hpp"

namespace tn::tnx {
namespace {

constexpr uint32_t kHeaderBytes = 12;  // magic + version + json length

const char* value_type_name(gguf::ValueType t) {
    switch (t) {
        case gguf::ValueType::Uint8: return "u8";
        case gguf::ValueType::Int8: return "i8";
        case gguf::ValueType::Uint16: return "u16";
        case gguf::ValueType::Int16: return "i16";
        case gguf::ValueType::Uint32: return "u32";
        case gguf::ValueType::Int32: return "i32";
        case gguf::ValueType::Float32: return "f32";
        case gguf::ValueType::Bool: return "bool";
        case gguf::ValueType::String: return "str";
        case gguf::ValueType::Array: return "arr";
        case gguf::ValueType::Uint64: return "u64";
        case gguf::ValueType::Int64: return "i64";
        case gguf::ValueType::Float64: return "f64";
    }
    return "raw";
}

gguf::ValueType value_type_from_name(const std::string& name) {
    if (name == "u8") return gguf::ValueType::Uint8;
    if (name == "i8") return gguf::ValueType::Int8;
    if (name == "u16") return gguf::ValueType::Uint16;
    if (name == "i16") return gguf::ValueType::Int16;
    if (name == "u32") return gguf::ValueType::Uint32;
    if (name == "i32") return gguf::ValueType::Int32;
    if (name == "f32") return gguf::ValueType::Float32;
    if (name == "bool") return gguf::ValueType::Bool;
    if (name == "str") return gguf::ValueType::String;
    if (name == "arr") return gguf::ValueType::Array;
    if (name == "u64") return gguf::ValueType::Uint64;
    if (name == "i64") return gguf::ValueType::Int64;
    if (name == "f64") return gguf::ValueType::Float64;
    return gguf::ValueType::Uint8;
}

gguf::TensorType tensor_type_from_name(const std::string& name) {
    for (uint32_t i = 0; i <= 30; ++i) {
        const auto type = static_cast<gguf::TensorType>(i);
        if (name == gguf::tensor_type_name(type)) return type;
    }
    return gguf::TensorType::Unknown;
}

// The group of a tensor: "meta", "0" for the resident part, or the block
// index for transformer blocks.
std::string group_for_tensor(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return "0";
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return "0";
    return name.substr(4, dot - 4);
}

}  // namespace

const char* model_kind_name(ModelKind kind) {
    switch (kind) {
        case ModelKind::Llm: return "llm";
        case ModelKind::Diffusion: return "diffusion";
        case ModelKind::Vision: return "vision";
        case ModelKind::Embedding: return "embedding";
        case ModelKind::Adapter: return "adapter";
        case ModelKind::Audio: return "audio";
        case ModelKind::Unknown: break;
    }
    return "unknown";
}

ModelKind model_kind_from_name(const std::string& name) {
    if (name == "llm") return ModelKind::Llm;
    if (name == "diffusion") return ModelKind::Diffusion;
    if (name == "vision") return ModelKind::Vision;
    if (name == "embedding") return ModelKind::Embedding;
    if (name == "adapter") return ModelKind::Adapter;
    if (name == "audio") return ModelKind::Audio;
    return ModelKind::Unknown;
}

uint64_t TensorEntry::elements() const {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return dims.empty() ? 0 : n;
}

bool TensorEntry::valid() const {
    return !name.empty() && type != gguf::TensorType::Unknown && elements() > 0;
}

const TensorEntry* Manifest::find_tensor(const std::string& name) const {
    for (const auto& t : tensors) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

uint64_t Manifest::tensor_file_offset(const TensorEntry& t) const {
    if (t.shard >= shards.size()) return 0;
    (void)shards;
    return t.offset;  // shard payloads are raw, the offset is absolute in the shard
}

std::string manifest_to_json(const Manifest& manifest) {
    Json root = Json::object();
    root["schema"] = "tegranova.tnx/1";
    root["version"] = static_cast<uint64_t>(manifest.version);
    root["kind"] = model_kind_name(manifest.kind);
    root["name"] = manifest.name;
    root["architecture"] = manifest.architecture;
    root["source_format"] = manifest.source_format;
    root["quantization"] = manifest.quantization;
    root["created_at"] = manifest.created_at;
    root["source_model"] = manifest.source_model;
    root["total_payload_bytes"] = manifest.total_payload_bytes;
    root["max_group"] = static_cast<uint64_t>(manifest.max_group);

    Json general = Json::object();
    for (const auto& kv : manifest.general) {
        const auto& v = kv.second;
        if (v.type == gguf::ValueType::Array) {
            Json arr = Json::array();
            for (const auto& e : v.arr) {
                if (e.type == gguf::ValueType::String) {
                    arr.push_back(e.str);
                } else if (e.type == gguf::ValueType::Float32 || e.type == gguf::ValueType::Float64) {
                    arr.push_back(e.f);
                } else {
                    arr.push_back(static_cast<int64_t>(e.i));
                }
            }
            general[kv.first] = arr;
        } else if (v.type == gguf::ValueType::String) {
            general[kv.first] = v.str;
        } else if (v.type == gguf::ValueType::Float32 || v.type == gguf::ValueType::Float64) {
            general[kv.first] = v.f;
        } else if (v.type == gguf::ValueType::Bool) {
            general[kv.first] = v.b;
        } else {
            general[kv.first] = static_cast<int64_t>(v.i);
        }
    }
    root["general"] = general;

    Json shards = Json::array();
    for (const auto& s : manifest.shards) {
        Json j = Json::object();
        j["file"] = s.file;
        j["bytes"] = s.bytes;
        j["sha256"] = s.sha256;
        if (s.oversized) j["oversized"] = true;
        shards.push_back(j);
    }
    root["shards"] = shards;

    Json tensors = Json::array();
    for (const auto& t : manifest.tensors) {
        Json j = Json::object();
        j["name"] = t.name;
        Json dims = Json::array();
        for (uint64_t d : t.dims) dims.push_back(d);
        j["dims"] = dims;
        j["type"] = gguf::tensor_type_name(t.type);
        j["offset"] = t.offset;
        j["size"] = t.size;
        j["shard"] = static_cast<uint64_t>(t.shard);
        j["group"] = t.group;
        if (!t.sha256.empty()) j["sha256"] = t.sha256;
        tensors.push_back(j);
    }
    root["tensors"] = tensors;
    return root.dump(-1);
}

Result<Manifest> manifest_from_json(const std::string& json) {
    auto parsed = Json::parse(json);
    if (!parsed.ok()) return Result<Manifest>::failure(parsed.status);
    if (!parsed->is_object()) return Result<Manifest>::failure(Code::ParseError, "manifest is not a JSON object");
    Manifest m;
    m.version = static_cast<uint32_t>((*parsed)["version"].as_uint(kManifestVersion));
    m.kind = model_kind_from_name((*parsed)["kind"].as_string("unknown"));
    m.name = (*parsed)["name"].as_string("");
    m.architecture = (*parsed)["architecture"].as_string("");
    m.source_format = (*parsed)["source_format"].as_string("");
    m.quantization = (*parsed)["quantization"].as_string("");
    m.created_at = (*parsed)["created_at"].as_string("");
    m.source_model = (*parsed)["source_model"].as_string("");
    m.total_payload_bytes = (*parsed)["total_payload_bytes"].as_uint(0);
    m.max_group = static_cast<uint32_t>((*parsed)["max_group"].as_uint(0));

    const Json& general = (*parsed)["general"];
    if (general.is_object()) {
        for (const auto& kv : general.members()) {
            gguf::Value v;
            const Json& jv = kv.second;
            if (jv.is_string()) {
                v.type = gguf::ValueType::String;
                v.str = jv.as_string();
            } else if (jv.is_bool()) {
                v.type = gguf::ValueType::Bool;
                v.b = jv.as_bool();
            } else if (jv.is_array()) {
                v.type = gguf::ValueType::Array;
                v.elem_type = gguf::ValueType::String;
                for (size_t i = 0; i < jv.size(); ++i) {
                    gguf::Value e;
                    const Json& item = jv[i];
                    if (item.is_string()) {
                        e.type = gguf::ValueType::String;
                        e.str = item.as_string();
                    } else {
                        e.type = gguf::ValueType::Float32;
                        e.f = item.as_double();
                    }
                    v.arr.push_back(e);
                }
            } else if (jv.is_number()) {
                v.type = gguf::ValueType::Float32;
                v.f = jv.as_double();
                v.i = static_cast<int64_t>(jv.as_double());
            } else {
                continue;
            }
            m.general[kv.first] = v;
        }
    }

    const Json& shards = (*parsed)["shards"];
    for (size_t i = 0; i < shards.size(); ++i) {
        ShardEntry s;
        s.file = shards[i]["file"].as_string("");
        s.bytes = shards[i]["bytes"].as_uint(0);
        s.sha256 = shards[i]["sha256"].as_string("");
        s.oversized = shards[i]["oversized"].as_bool(false);
        m.shards.push_back(std::move(s));
    }

    const Json& tensors = (*parsed)["tensors"];
    for (size_t i = 0; i < tensors.size(); ++i) {
        TensorEntry t;
        t.name = tensors[i]["name"].as_string("");
        const Json& dims = tensors[i]["dims"];
        for (size_t d = 0; d < dims.size(); ++d) t.dims.push_back(dims[d].as_uint(0));
        t.type = tensor_type_from_name(tensors[i]["type"].as_string(""));
        t.offset = tensors[i]["offset"].as_uint(0);
        t.size = tensors[i]["size"].as_uint(0);
        t.shard = static_cast<uint32_t>(tensors[i]["shard"].as_uint(0));
        t.group = tensors[i]["group"].as_string("0");
        t.sha256 = tensors[i]["sha256"].as_string("");
        m.tensors.push_back(std::move(t));
    }
    return Result<Manifest>::success(m);
}

Status ManifestWriter::write(const std::string& path, const Manifest& manifest) const {
    const std::string json = manifest_to_json(manifest);
    std::string blob;
    blob.reserve(kHeaderBytes + json.size() + 64);
    blob.append(kMagic, 4);
    const uint32_t version = manifest.version;
    const uint32_t len = static_cast<uint32_t>(json.size());
    blob.append(reinterpret_cast<const char*>(&version), 4);
    blob.append(reinterpret_cast<const char*>(&len), 4);
    blob.append(json);
    // Pad to a 64 byte boundary so the header never straddles a cache line
    // in the reader.
    while (blob.size() % 64 != 0) blob.push_back('\0');
    return fs::write_binary_atomic(path, blob.data(), blob.size());
}

Status ManifestReader::read(const std::string& path, Manifest& out) const {
    fs::Reader reader;
    const Status opened = reader.open(path);
    if (!opened.ok()) return opened;
    char header[kHeaderBytes];
    const Status got = reader.read(header, sizeof(header));
    if (!got.ok()) return got;
    if (std::memcmp(header, kMagic, 4) != 0) return Status(Code::ParseError, "not a TNX manifest");
    uint32_t version = 0;
    uint32_t len = 0;
    std::memcpy(&version, header + 4, 4);
    std::memcpy(&len, header + 8, 4);
    if (version > kManifestVersion) {
        return Status(Code::Unsupported, "manifest version " + std::to_string(version) + " is newer than " +
                                            std::to_string(kManifestVersion));
    }
    if (len > 64u * 1024 * 1024) return Status(Code::ParseError, "manifest length is implausible");
    std::string json;
    json.resize(len);
    if (len > 0) {
        const Status body = reader.read(&json[0], len);
        if (!body.ok()) return body;
    }
    auto parsed = manifest_from_json(json);
    if (!parsed.ok()) return parsed.status;
    out = *parsed;
    return Status::success();
}

InspectResult inspect(const std::string& path) {
    InspectResult result;
    Manifest manifest;
    const Status st = ManifestReader{}.read(path, manifest);
    if (!st.ok()) {
        result.error = st.message;
        return result;
    }
    result.manifest = std::move(manifest);
    result.ok = true;
    return result;
}

VerifyReport verify(const std::string& manifest_path, const ProgressFn& progress, uint64_t max_bytes) {
    VerifyReport report;
    Manifest manifest;
    const Status st = ManifestReader{}.read(manifest_path, manifest);
    if (!st.ok()) {
        report.problems.push_back(st.message);
        return report;
    }
    const std::string base = fs::dirname(manifest_path);
    uint64_t checked = 0;
    for (const auto& t : manifest.tensors) {
        if (max_bytes && checked >= max_bytes) break;
        if (t.shard >= manifest.shards.size()) {
            report.missing_tensors++;
            report.problems.push_back(t.name + ": shard index out of range");
            continue;
        }
        const std::string shard_path = fs::join(base, manifest.shards[t.shard].file);
        if (!fs::exists(shard_path)) {
            report.missing_tensors++;
            report.problems.push_back(t.name + ": shard file missing (" + manifest.shards[t.shard].file + ")");
            continue;
        }
        if (t.sha256.empty()) {
            report.checked_tensors++;
            checked += t.size;
            continue;
        }
        fs::Reader reader;
        if (!reader.open(shard_path).ok()) {
            report.missing_tensors++;
            report.problems.push_back(t.name + ": shard could not be opened");
            continue;
        }
        if (!reader.seek(t.offset).ok()) {
            report.missing_tensors++;
            report.problems.push_back(t.name + ": seek failed");
            continue;
        }
        Sha256 hasher;
        std::vector<uint8_t> buffer(64 * 1024);
        uint64_t left = t.size;
        while (left > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(left, buffer.size()));
            if (!reader.read(buffer.data(), chunk).ok()) break;
            hasher.update(buffer.data(), chunk);
            left -= chunk;
            checked += chunk;
            if (progress && !progress(checked, manifest.total_payload_bytes)) break;
        }
        const std::string digest = hasher.hex_final();
        report.checked_tensors++;
        report.checked_bytes += t.size;
        if (digest != t.sha256) {
            report.mismatched_tensors++;
            report.problems.push_back(t.name + ": digest mismatch");
        }
    }
    report.ok = report.mismatched_tensors == 0 && report.missing_tensors == 0;
    return report;
}

}  // namespace tn::tnx
