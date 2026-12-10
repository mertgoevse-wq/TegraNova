// TNX - the TegraNova eXchange container.
//
// One container for every model kind and every quantization.
//
// Why a container at all? A GGUF file is a fine interchange format, but the
// Switch has three hard constraints that a single flat file fights:
//
//   1. FAT32 caps a file at 4 GiB. A 7B model in Q4_K is ~4.7 GB, so it does
//      not fit on a FAT32 card.
//   2. The console has ~3.2 GiB of usable heap. A model larger than that
//      must be streamed from the SD card layer by layer.
//   3. The reader wants to know the architecture, the quantization and the
//      per-tensor layout *before* it opens the payload, so it can plan the
//      RAM budget and the split schedule.
//
// TNX therefore separates the directory from the payload:
//
//   model.tnx              manifest: JSON header + tensor directory
//   model.tnx.00000.bin   payload shard 0
//   model.tnx.00001.bin   payload shard 1
//
// The manifest is a small JSON document (a few hundred KiB for a large
// model). It records the model kind (llm, diffusion, vision, embedding),
// the source quantization, the per-tensor storage type, and - crucially - the
// "layer group" each tensor belongs to. A loader can therefore compute
// exactly which shard holds which transformer layer and read only that shard.
//
// The payload shards store tensors in the GGUF block formats, so all existing
// dequantisation kernels apply unchanged. TNX is thus a *transport and
// planning* format, not a new numeric format: no re-quantisation happens
// unless the writer is asked to do so explicitly.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "tn/gguf.hpp"
#include "tn/sha256.hpp"
#include "tn/status.hpp"

namespace tn::tnx {

// Magic bytes at the start of a manifest: "TNX1".
constexpr char kMagic[4] = {'T', 'N', 'X', '1'};
constexpr uint32_t kManifestVersion = 1;
// Default shard size: 2 GiB, comfortably below the FAT32 limit even after
// the file system overhead.
constexpr uint64_t kDefaultShardBytes = 2ull * 1024 * 1024 * 1024;

enum class ModelKind : uint32_t {
    Unknown = 0,
    Llm = 1,
    Diffusion = 2,
    Vision = 3,
    Embedding = 4,
    Adapter = 5,   // LoRA and other low-rank adapters
    Audio = 6,
};

const char* model_kind_name(ModelKind kind);
ModelKind model_kind_from_name(const std::string& name);

// One tensor in the directory.
struct TensorEntry {
    std::string name;
    std::vector<uint64_t> dims;
    gguf::TensorType type = gguf::TensorType::Unknown;
    uint64_t offset = 0;   // byte offset inside its shard
    uint64_t size = 0;     // byte length
    uint32_t shard = 0;    // index into Manifest::shards
    // The layer group this tensor belongs to. The loader uses it to decide
    // which shard to prefetch. "0" is the always-resident part (embeddings,
    // output norm), "1..N" are transformer blocks, "meta" is metadata.
    std::string group;
    std::string sha256;  // hex digest of the payload bytes, may be empty

    uint64_t elements() const;
    bool valid() const;
};

// One payload shard.
struct ShardEntry {
    std::string file;      // file name relative to the manifest
    uint64_t bytes = 0;    // payload bytes in this shard
    std::string sha256;    // digest of the whole shard file, may be empty
    // True when the shard exceeds the requested size because a single tensor
    // did not fit. A tensor is never split, so this can happen; the writer
    // refuses such a shard on FAT32 cards.
    bool oversized = false;
};

// The manifest: everything the reader needs before it touches the payload.
struct Manifest {
    uint32_t version = kManifestVersion;
    ModelKind kind = ModelKind::Unknown;
    std::string name;
    std::string architecture;
    std::string source_format;   // "gguf", "safetensors", ...
    std::string quantization;    // "Q4_K", "Q8_0", "F16", "mixed", ...
    std::string created_at;
    std::string source_model;    // original file name or repo id
    uint64_t total_payload_bytes = 0;
    uint32_t max_group = 0;      // highest layer group index
    // Original GGUF metadata, copied verbatim so architecture detection keeps
    // working without the source file.
    std::map<std::string, gguf::Value> general;
    std::vector<TensorEntry> tensors;
    std::vector<ShardEntry> shards;

    const TensorEntry* find_tensor(const std::string& name) const;
    // Byte offset of a tensor inside its shard file (header included).
    uint64_t tensor_file_offset(const TensorEntry& t) const;
};

// Result of inspecting a container.
struct InspectResult {
    Manifest manifest;
    bool ok = false;
    std::string error;
};

// Reads and writes the manifest format. The payload is written by the
// converter; this class only deals with the directory.
//
// File layout of a manifest:
//
//   offset 0   : 4 bytes magic "TNX1"
//   offset 4   : uint32 version (little endian)
//   offset 8   : uint32 json length (little endian)
//   offset 12  : json bytes (the manifest document)
//   offset 12+len : padding to a 64 byte boundary
class ManifestWriter {
public:
    Status write(const std::string& path, const Manifest& manifest) const;
};

class ManifestReader {
public:
    Status read(const std::string& path, Manifest& out) const;
};

// Serialises the manifest to JSON and back.
std::string manifest_to_json(const Manifest& manifest);
Result<Manifest> manifest_from_json(const std::string& json);

// Reads the manifest of a container located at `path` (the .tnx file).
InspectResult inspect(const std::string& path);

// Verifies the payload of a container against the manifest digests.
// `progress` may be null. `max_bytes` limits how much is checked (0 = all).
struct VerifyReport {
    uint64_t checked_tensors = 0;
    uint64_t mismatched_tensors = 0;
    uint64_t missing_tensors = 0;
    uint64_t checked_bytes = 0;
    bool ok = false;
    std::vector<std::string> problems;
};
VerifyReport verify(const std::string& manifest_path, const ProgressFn& progress = nullptr,
                    uint64_t max_bytes = 0);

}  // namespace tn::tnx
