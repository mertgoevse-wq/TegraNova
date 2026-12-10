// Converter: any source model format -> TNX container.
//
// The converter is the piece that makes the container useful. It reads a
// source model, groups its tensors into layer groups, splits the payload into
// FAT32-safe shards and writes the manifest.
//
// Supported sources today:
//   * GGUF (any quantization the CPU backend can dequantise)
//
// The converter never re-quantises unless it is asked to: the payload bytes
// are copied verbatim, so the result is bit-identical to the source weights.
//
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/status.hpp"
#include "tn/tnx.hpp"

namespace tn::tnx {

struct ConvertOptions {
    std::string source_path;
    std::string output_path;   // the .tnx manifest path
    ModelKind kind = ModelKind::Unknown;  // Unknown -> derived from the source
    uint64_t shard_bytes = kDefaultShardBytes;
    bool compute_digests = true;  // SHA-256 per tensor (slow but verifiable)
    bool progress = true;
};

struct ConvertReport {
    uint64_t tensors = 0;
    uint64_t payload_bytes = 0;
    uint32_t shards = 0;
    uint32_t layer_groups = 0;
    std::string quantization;
    std::string architecture;
    std::vector<std::string> shard_files;
};

// Converts a GGUF file into a TNX container. The payload is written next to
// the manifest as <stem>.00000.bin, <stem>.00001.bin, ...
Result<ConvertReport> convert_gguf(const ConvertOptions& options);

// Builds a manifest from an open GGUF file and writes the payload shards.
// Split out so the tests can exercise the manifest logic without touching
// the disk twice.
Result<Manifest> build_manifest(const gguf::File& file, const ConvertOptions& options, ConvertReport& report);

}  // namespace tn::tnx
