// Hardware-aware model compatibility intelligence.
//
// The catalogue never declares a model runnable just because it exists: each
// verdict is derived from the inspected file plus the *detected* hardware.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/json.hpp"
#include "tn/memory.hpp"
#include "tn/platform.hpp"
#include "tn/status.hpp"

namespace tn {

enum class CompatibilityState {
    VerifiedOnSwitch,
    ExpectedUntested,
    RequiresConversion,
    Experimental,
    InsufficientMemory,
    UnsupportedArchitecture,
    UnsupportedOperator,
    MissingDependency,
    RemoteOnly,
    Unknown,
};

const char* compat_state_name(CompatibilityState s);
const char* compat_state_label_en(CompatibilityState s);
const char* compat_state_label_de(CompatibilityState s);

struct ModelFacts {
    std::string path;
    std::string name;
    std::string arch;
    std::string family;       // llama, qwen2, ... or diffusion/sd1/...
    std::string quantization; // Q4_K_M etc, derived from tensor types
    std::string license;      // from metadata if present, else "unknown"
    std::string format;       // gguf | safetensors | pickle | unknown
    uint64_t file_bytes = 0;
    uint64_t weight_bytes = 0;
    uint64_t params_estimate = 0;
    double bits_per_weight = 0.0;
    uint32_t n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    uint32_t n_ctx_train = 0, n_vocab = 0;
    uint32_t split_count = 0;
    bool has_tokenizer = false;
    bool has_output_weight = false;
    std::vector<std::string> unsupported_tensors;
    std::vector<std::string> missing_tensors;
    std::vector<std::string> notes;
    std::string inspect_error;

    static Result<ModelFacts> inspect(const std::string& path);
    Json to_json() const;
};

struct CompatibilityVerdict {
    CompatibilityState state = CompatibilityState::Unknown;
    std::string reason_de;
    std::string reason_en;
    std::vector<std::string> details;
    PreflightEstimate memory;
    double estimated_tokens_per_s = 0.0;
    bool can_activate = false;
    bool estimated = true;
    Json to_json() const;
};

CompatibilityVerdict evaluate(const ModelFacts& facts, const HardwareProfile& hw, uint32_t ctx);

struct KnownModel {
    const char* name;
    const char* family;
    const char* arch;
    double params_billions;
    const char* license;
    const char* note_de;
    const char* note_en;
};

const std::vector<KnownModel>& known_models();
// Suggests models that the *detected* memory budget can hold, smallest first.
std::vector<const KnownModel*> recommend_models(const HardwareProfile& hw, size_t max_count);

}  // namespace tn
