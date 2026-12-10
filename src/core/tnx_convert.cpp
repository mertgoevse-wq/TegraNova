// GGUF -> TNX converter.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/tnx_convert.hpp"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>

#include "tn/fs.hpp"
#include "tn/log.hpp"
#include "tn/platform.hpp"
#include "tn/sha256.hpp"

namespace tn::tnx {
namespace {

// The layer group of a tensor. "meta" never streams, "0" is the resident
// part (embedding + output norm), "L" is transformer block L.
std::string group_of(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) {
        if (name.find("token_embd") != std::string::npos) return "0";
        return "0";
    }
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return "0";
    return name.substr(4, dot - 4);
}

uint32_t group_index(const std::string& group) {
    if (group == "meta") return 0xFFFFFFFFu;
    uint32_t value = 0;
    for (char c : group) {
        if (c < '0' || c > '9') return 0xFFFFFFFFu;
        value = value * 10 + static_cast<uint32_t>(c - '0');
    }
    return value;
}

ModelKind kind_for(const std::string& architecture, const gguf::File& file) {
    // A model that carries a CLIP text tower or an image encoder is a
    // multi-modal model; the container keeps the kind explicit.
    bool has_vision = false;
    bool has_text = false;
    for (const auto& t : file.tensors()) {
        if (t.name.find("vision") != std::string::npos || t.name.find("visual") != std::string::npos) {
            has_vision = true;
        }
        if (t.name.find("text_model") != std::string::npos || t.name.find("text_encoder") != std::string::npos) {
            has_text = true;
        }
    }
    if (has_vision && has_text) return ModelKind::Vision;
    if (architecture == "clip" || architecture == "text-encoder") return ModelKind::Embedding;
    if (architecture == "unet" || architecture == "diffusion") return ModelKind::Diffusion;
    if (architecture == "t5" || architecture == "ae" || architecture == "vae") return ModelKind::Diffusion;
    return ModelKind::Llm;
}

std::string dominant_quantization(const gguf::File& file) {
    // The quantization of the biggest tensor wins: it is the one that
    // dominates the file size and the RAM budget.
    const gguf::TensorInfo* biggest = nullptr;
    uint64_t best = 0;
    for (const auto& t : file.tensors()) {
        if (t.bytes() > best) {
            best = t.bytes();
            biggest = &t;
        }
    }
    return biggest ? gguf::tensor_type_name(biggest->type) : "unknown";
}

std::string architecture_of(const gguf::File& file) {
    for (const auto& kv : file.metadata()) {
        if (kv.first == "general.architecture") return kv.second.as_str();
    }
    return "";
}

}  // namespace

Result<Manifest> build_manifest(const gguf::File& file, const ConvertOptions& options, ConvertReport& report) {
    Manifest manifest;
    manifest.version = kManifestVersion;
    manifest.architecture = architecture_of(file);
    manifest.source_format = "gguf";
    manifest.quantization = dominant_quantization(file);
    manifest.source_model = fs::basename(options.source_path);
    manifest.created_at = Clock::iso8601_now();
    manifest.kind = options.kind != ModelKind::Unknown ? options.kind : kind_for(manifest.architecture, file);

    // Copy the metadata that the loader needs for architecture detection.
    for (const auto& kv : file.metadata()) manifest.general[kv.first] = kv.second;

    // Group tensors by layer group and order the payload group by group, so a
    // streaming reader can pull one shard per transformer block.
    std::map<uint32_t, std::vector<const gguf::TensorInfo*>> groups;
    for (const auto& t : file.tensors()) {
        const std::string group = group_of(t.name);
        const uint32_t index = group_index(group);
        manifest.tensors.push_back(TensorEntry{});
        manifest.tensors.back().name = t.name;
        manifest.tensors.back().dims = t.shape;
        manifest.tensors.back().type = t.type;
        manifest.tensors.back().group = group;
        groups[index].push_back(&t);
    }
    // Order the manifest by group so the payload layout matches.
    std::stable_sort(manifest.tensors.begin(), manifest.tensors.end(),
                     [](const TensorEntry& a, const TensorEntry& b) {
                         const uint32_t ga = group_index(a.group);
                         const uint32_t gb = group_index(b.group);
                         if (ga != gb) {
                             // meta (0xFFFFFFFF) sorts last, the numeric
                             // groups keep their natural order.
                             if (ga == 0xFFFFFFFFu) return false;
                             if (gb == 0xFFFFFFFFu) return true;
                             return ga < gb;
                         }
                         return a.name < b.name;
                     });

    report.quantization = manifest.quantization;
    report.architecture = manifest.architecture;
    report.layer_groups = static_cast<uint32_t>(groups.size());
    for (const auto& kv : groups) {
        if (kv.first != 0xFFFFFFFFu) manifest.max_group = std::max(manifest.max_group, kv.first);
    }
    return Result<Manifest>::success(manifest);
}

Result<ConvertReport> convert_gguf(const ConvertOptions& options) {
    if (options.source_path.empty()) return Result<ConvertReport>::failure(Code::InvalidArgument, "no source file");
    if (options.output_path.empty()) return Result<ConvertReport>::failure(Code::InvalidArgument, "no output file");
    const uint64_t shard_limit = options.shard_bytes ? options.shard_bytes : kDefaultShardBytes;

    auto file = gguf::File::open(options.source_path);
    if (!file.ok()) return Result<ConvertReport>::failure(file.status);
    gguf::File& source = *file;

    ConvertReport report;
    auto built = build_manifest(source, options, report);
    if (!built.ok()) return Result<ConvertReport>::failure(built.status);
    Manifest manifest = *built;

    // Sort the tensors into payload order (already done in build_manifest) and
    // write the shards.
    const std::string base = fs::dirname(options.output_path);
    const std::string stem = fs::stem(options.output_path);
    fs::ensure_dirs(base);

    std::string current_file;
    fs::AtomicWriter writer;
    uint64_t shard_bytes = 0;
    uint32_t shard_index = 0;
    std::vector<uint8_t> buffer;

    auto open_shard = [&](uint32_t index) -> Status {
        char name[64];
        std::snprintf(name, sizeof(name), "%s.%05u.bin", stem.c_str(), index);
        current_file = name;
        shard_bytes = 0;
        return writer.open(fs::join(base, current_file));
    };

    Status open_status = open_shard(shard_index);
    if (!open_status.ok()) return Result<ConvertReport>::failure(open_status);

    uint64_t total = 0;
    std::set<uint32_t> oversized_shards;
    for (auto& entry : manifest.tensors) {
        const gguf::TensorInfo* info = source.find_tensor(entry.name);
        if (!info) return Result<ConvertReport>::failure(Code::NotFound, "tensor vanished: " + entry.name);
        const uint64_t bytes = info->bytes();
        if (bytes == 0) return Result<ConvertReport>::failure(Code::ParseError, "empty tensor: " + entry.name);

        // A tensor that does not fit into the current shard starts a new one.
        if (shard_bytes > 0 && shard_bytes + bytes > shard_limit) {
            const Status committed = writer.commit();
            if (!committed.ok()) return Result<ConvertReport>::failure(committed);
            ShardEntry shard;
            shard.file = current_file;
            shard.bytes = shard_bytes;
            manifest.shards.push_back(shard);
            report.shard_files.push_back(shard.file);
            ++shard_index;
            const Status next = open_shard(shard_index);
            if (!next.ok()) return Result<ConvertReport>::failure(next);
        }
        // A single tensor that is larger than the shard limit cannot be
        // split: it gets a shard of its own and is marked as oversized. The
        // writer reports this so the caller can warn about FAT32.
        const bool tensor_exceeds_limit = bytes > shard_limit;

        entry.shard = shard_index;
        entry.offset = shard_bytes;
        entry.size = bytes;

        // Copy the payload in chunks so a huge tensor never needs a huge
        // buffer.
        buffer.resize(std::min<uint64_t>(bytes, 4u * 1024 * 1024));
        uint64_t left = bytes;
        uint64_t pos = source.data_offset() + info->offset;
        Sha256 hasher;
        while (left > 0) {
            const size_t chunk = static_cast<size_t>(std::min<uint64_t>(left, buffer.size()));
            const Status read = source.read_at(pos, buffer.data(), chunk);
            if (!read.ok()) return Result<ConvertReport>::failure(read);
            const Status written = writer.append(buffer.data(), chunk);
            if (!written.ok()) return Result<ConvertReport>::failure(written);
            if (options.compute_digests) hasher.update(buffer.data(), chunk);
            pos += chunk;
            left -= chunk;
            shard_bytes += chunk;
            total += chunk;
        }
        if (options.compute_digests) entry.sha256 = hasher.hex_final();
        if (tensor_exceeds_limit) oversized_shards.insert(shard_index);
        ++report.tensors;
    }

    {
        const Status committed = writer.commit();
        if (!committed.ok()) return Result<ConvertReport>::failure(committed);
        ShardEntry shard;
        shard.file = current_file;
        shard.bytes = shard_bytes;
        manifest.shards.push_back(shard);
        report.shard_files.push_back(shard.file);
    }
    report.shards = static_cast<uint32_t>(manifest.shards.size());
    report.payload_bytes = total;
    manifest.total_payload_bytes = total;
    for (size_t i = 0; i < manifest.shards.size(); ++i) {
        if (oversized_shards.count(static_cast<uint32_t>(i))) manifest.shards[i].oversized = true;
    }

    const ManifestWriter mw;
    const Status written = mw.write(options.output_path, manifest);
    if (!written.ok()) return Result<ConvertReport>::failure(written);
    TN_INFO("tnx", "converted %s -> %s (%llu tensors, %u shards, %.1f MiB)",
            options.source_path.c_str(), options.output_path.c_str(), static_cast<unsigned long long>(report.tensors),
            report.shards, static_cast<double>(total) / (1024.0 * 1024.0));
    return Result<ConvertReport>::success(report);
}

}  // namespace tn::tnx
