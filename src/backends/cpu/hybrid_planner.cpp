// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/hybrid.hpp"

#include <algorithm>
#include <cctype>

#include "tn/memory.hpp"

namespace tn {
namespace {

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

}  // namespace

const char* compute_mode_name(ComputeMode mode) {
    switch (mode) {
        case ComputeMode::CpuOnly: return "cpu";
        case ComputeMode::HybridExperimental: return "hybrid_exp";
        case ComputeMode::GpuExperimental: return "gpu_exp";
    }
    return "cpu";
}

const char* compute_mode_label(ComputeMode mode) {
    switch (mode) {
        case ComputeMode::CpuOnly: return "CPU";
        case ComputeMode::HybridExperimental: return "Hybrid (Exp.)";
        case ComputeMode::GpuExperimental: return "GPU (Exp.)";
    }
    return "CPU";
}

ComputeMode parse_compute_mode(const std::string& s) {
    const std::string l = to_lower(s);
    if (l == "hybrid" || l == "hybrid_exp" || l == "hybrid (exp.)") return ComputeMode::HybridExperimental;
    if (l == "gpu" || l == "gpu_exp" || l == "gpu (exp.)" || l == "deko3d") return ComputeMode::GpuExperimental;
    return ComputeMode::CpuOnly;
}

ComputeMode next_compute_mode(ComputeMode mode) {
    switch (mode) {
        case ComputeMode::CpuOnly: return ComputeMode::HybridExperimental;
        case ComputeMode::HybridExperimental: return ComputeMode::GpuExperimental;
        case ComputeMode::GpuExperimental: return ComputeMode::CpuOnly;
    }
    return ComputeMode::CpuOnly;
}

HybridPlan plan_hybrid_execution(const ModelInfo& info, const HardwareProfile& hw, ComputeMode mode,
                                 uint32_t requested_gpu_layers) {
    HybridPlan plan;
    plan.requested = mode;
    plan.cpu_layers = info.n_layer;
    plan.cpu_weight_bytes = info.weight_bytes;

    if (mode == ComputeMode::CpuOnly) {
        plan.primary_backend = BackendKind::CPU;
        plan.experimental = false;
        plan.rationale = "Verified CPU-only execution (ARM NEON / scalar fallback).";
        return plan;
    }

    if (hw.platform != PlatformKind::Horizon) {
        plan.primary_backend = BackendKind::CPU;
        plan.gpu_layers = 0;
        plan.cpu_layers = info.n_layer;
        plan.experimental = true;
        plan.rationale = "Host platform has no Maxwell deko3d device; running on CPU.";
        return plan;
    }

    const uint64_t usable = usable_model_memory(hw);
    const uint64_t overhead = info.kv_bytes + info.scratch_bytes + 64ull * 1024 * 1024;
    const uint64_t gpu_budget = usable > overhead ? (usable - overhead) : 0;
    const uint64_t layer_bytes =
        info.n_layer > 0 ? std::max<uint64_t>(1, (info.weight_bytes * 85 / 100) / info.n_layer) : 0;
    uint32_t max_safe_layers =
        (layer_bytes > 0) ? static_cast<uint32_t>(std::min<uint64_t>(info.n_layer, gpu_budget / layer_bytes)) : 0;
    if (hw.applet_mode && max_safe_layers > info.n_layer / 2 && info.n_layer >= 2) {
        max_safe_layers = info.n_layer / 2;
    }

    if (max_safe_layers == 0 || info.n_layer == 0) {
        plan.primary_backend = BackendKind::CPU;
        plan.gpu_layers = 0;
        plan.cpu_layers = info.n_layer;
        plan.experimental = true;
        plan.rationale = "Insufficient unified memory margin for experimental deko3d offload; falling back to CPU.";
        return plan;
    }

    uint32_t target_gpu = 0;
    if (mode == ComputeMode::GpuExperimental) {
        target_gpu = requested_gpu_layers > 0 ? std::min(requested_gpu_layers, max_safe_layers) : max_safe_layers;
    } else {
        const uint32_t half = std::max<uint32_t>(1, max_safe_layers / 2);
        target_gpu = requested_gpu_layers > 0 ? std::min(requested_gpu_layers, max_safe_layers) : half;
    }

    plan.primary_backend = BackendKind::Deko3D;
    plan.experimental = true;
    plan.gpu_layers = target_gpu;
    plan.cpu_layers = info.n_layer > target_gpu ? info.n_layer - target_gpu : 0;
    plan.gpu_weight_bytes = static_cast<uint64_t>(target_gpu) * layer_bytes;
    plan.cpu_weight_bytes = info.weight_bytes > plan.gpu_weight_bytes ? info.weight_bytes - plan.gpu_weight_bytes : 0;
    plan.rationale =
        "Experimental deko3d Q8_0/F32 matvec offload (" + std::to_string(plan.gpu_layers) + " GPU / " +
        std::to_string(plan.cpu_layers) + " CPU layers) gated by runtime self-parity check.";
    return plan;
}

}  // namespace tn
