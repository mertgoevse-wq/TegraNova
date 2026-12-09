// CPU / GPU / Hybrid execution planner for Nintendo Switch (Tegra X1 / Horizon OS).
// Keeps CPU as the default verified backend; experimental GPU offload is strictly opt-in.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>

#include "tn/backend.hpp"
#include "tn/engine.hpp"
#include "tn/platform.hpp"

namespace tn {

enum class ComputeMode {
    CpuOnly,
    HybridExperimental,
    HybridStreaming,
    GpuExperimental,
};

const char* compute_mode_name(ComputeMode mode);
const char* compute_mode_label(ComputeMode mode);
ComputeMode parse_compute_mode(const std::string& s);
ComputeMode next_compute_mode(ComputeMode mode);

struct HybridPlan {
    ComputeMode requested = ComputeMode::CpuOnly;
    BackendKind primary_backend = BackendKind::CPU;
    uint32_t gpu_layers = 0;
    uint32_t cpu_layers = 0;
    uint32_t ram_layers = 0;
    uint32_t stream_layers = 0;
    uint64_t gpu_weight_bytes = 0;
    uint64_t cpu_weight_bytes = 0;
    uint64_t resident_weight_bytes = 0;
    uint64_t stream_buffer_bytes = 0;
    float gpu_split_ratio = 1.0f;
    bool layer_streaming_enabled = false;
    KvQuant recommended_kv_quant = KvQuant::Fp32;
    bool experimental = false;
    std::string rationale;
};

HybridPlan plan_hybrid_execution(const ModelInfo& info, const HardwareProfile& hw, ComputeMode mode,
                                 uint32_t requested_gpu_layers = 0);

}  // namespace tn
