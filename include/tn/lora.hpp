// CPU LoRA adapters for llama/qwen GGUF models.
//
// Adapter format (llama.cpp-compatible GGUF):
//   general.architecture = "llama" | "qwen2" | "qwen3"
//   adapter.type         = "lora"
//   adapter.lora.alpha   = float (scale = alpha / rank)
//   tensors              = "<base>.lora_a", "<base>.lora_b"
//
// A is [cols, rank] or [rank, cols]; B is [rank, rows] or [rows, rank] in
// ggml dimension order. The loader normalises both orientations into
// row-major A[cols][rank] and B[rows][rank]. Application is CPU-only and
// produces an F32 replacement for the adapted base tensor.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/json.hpp"
#include "tn/status.hpp"

namespace tn::lora {

struct Pair {
    std::string base;                  // e.g. blk.0.attn_q.weight
    std::vector<uint64_t> a_shape;     // ggml dims (ne[0] first)
    std::vector<uint64_t> b_shape;
    std::vector<float> a;              // file order
    std::vector<float> b;
    uint32_t rank = 0;                 // set by bind_shape()
    std::vector<float> canonical_a;    // cols * rank, row-major A[i][r]
    std::vector<float> canonical_b;    // rows * rank, row-major B[o][r]
};

struct Adapter {
    std::string path;
    std::string arch;
    std::string name;
    float alpha = 0.0f;
    std::vector<Pair> pairs;
    std::vector<std::string> warnings;
    uint64_t override_bytes = 0;  // F32 replacements for matched base tensors

    // Per-pair alpha / rank, or 1.0 when alpha is absent (with a warning).
    // A single adapter can contain pairs with different ranks.
    float scale_for(const Pair& pair) const;
    Json to_json() const;
};

// Reads metadata and all A/B tensor payloads. Rejects files that are not
// adapter-type LoRA GGUF containers.
Result<Adapter> load(const std::string& path);

// load() plus an architecture check against the base model.
Result<Adapter> load_for_arch(const std::string& path, const std::string& base_arch);

// Infers the tensor orientation from the base shape, builds canonical A/B and
// sets rank. Fails when no orientation is consistent with rows x cols.
Status bind_shape(Pair& pair, uint64_t rows, uint64_t cols);

// new_weight[o][i] = base[o][i] + scale * sum_r B[o][r] * A[i][r].
// base is row-major [rows][cols]. pair must have bind_shape() applied.
std::vector<float> apply(const Pair& pair, const float* base, uint64_t rows, uint64_t cols, float scale);

// In-place variant used by the engine: avoids a second full matrix copy, so
// the memory peak is base weights + one F32 override.
void apply_inplace(const Pair& pair, float* weights, uint64_t rows, uint64_t cols, float scale);

}  // namespace tn::lora
