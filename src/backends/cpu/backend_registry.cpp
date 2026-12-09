// Backend capability registry and hybrid CPU/deko3d layer planner.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/backend.hpp"
#include "tn/hybrid.hpp"

#include <algorithm>
#include <cctype>

#include "tn/memory.hpp"

namespace tn {

const char* support_level_name(SupportLevel level) {
    switch (level) {
        case SupportLevel::Unsupported: return "UNSUPPORTED";
        case SupportLevel::NotImplemented: return "NOT_IMPLEMENTED";
        case SupportLevel::Experimental: return "EXPERIMENTAL";
        case SupportLevel::Supported: return "SUPPORTED";
        case SupportLevel::Verified: return "VERIFIED";
    }
    return "UNKNOWN";
}

const char* backend_kind_name(BackendKind kind) {
    switch (kind) {
        case BackendKind::CPU: return "cpu";
        case BackendKind::Vulkan: return "vulkan";
        case BackendKind::Deko3D: return "deko3d";
        case BackendKind::OpenGL: return "opengl";
    }
    return "unknown";
}

namespace {

// The operator names are shared with GPU_OPERATOR_MATRIX.md and the tests.
const char* const kCpuOps[] = {"dequantize", "matvec",    "rmsnorm", "softmax",  "silu",
                               "rope",       "attention", "embedding", "kv_append", "argmax",
                               "copy",       "fill",      "add",      "mul"};

BackendCapabilities make_cpu(const HardwareProfile& hw) {
    BackendCapabilities cpu;
    cpu.kind = BackendKind::CPU;
    cpu.name = hw.cpu.isa.empty() ? "CPU" : ("CPU (" + hw.cpu.isa + ")");
    cpu.api_version = hw.cpu.model_name;
    cpu.level = SupportLevel::Supported;
    cpu.compute = true;
    cpu.fp32 = true;
    cpu.fp16_storage = true;      // fp16 weights are decoded to fp32
    cpu.fp16_arithmetic = hw.cpu.fp16_arithmetic;
    cpu.int8_dot = hw.cpu.dotprod;
    cpu.max_workgroup = hw.cpu.usable_cores;
    cpu.max_storage_buffer_bytes = hw.memory.app_heap_bytes;
    cpu.max_shared_bytes = 0;
    cpu.subgroup_size = 0;
    for (const char* op : kCpuOps) cpu.operators.push_back(op);
    cpu.reason = "CPU kernels are implemented and host-verified against llama.cpp.";
    cpu.notes = std::string("threads: ") + std::to_string(hw.cpu.usable_cores) +
                ", NEON: " + (hw.cpu.neon ? "yes" : "no");
    if (hw.platform == PlatformKind::Horizon && !hw.cpu.fp16_arithmetic) {
        cpu.notes += ", fp16 arithmetic: no (Cortex-A57 is ARMv8.0-A)";
    }
    return cpu;
}

BackendCapabilities make_vulkan(const HardwareProfile& hw) {
    BackendCapabilities vk;
    vk.kind = BackendKind::Vulkan;
    vk.name = "Vulkan (NVK / mesa-switch)";
    vk.api_version = "unknown";
    vk.level = SupportLevel::NotImplemented;
    vk.compute = false;
    vk.reason =
        "No Vulkan loader or ICD is present in the homebrew target. mesa-switch/NVK are experimental and not "
        "packaged for Horizon NROs; without a compute queue and a SPIR-V path there is nothing to dispatch.";
    vk.notes =
        "ggml's Vulkan backend additionally needs storage buffers, subgroup ops, 8/16-bit storage and a shader "
        "compiler on device. None of that has been demonstrated on Horizon, so TegraNova does not claim it.";
    if (hw.gpu.api.find("vulkan") != std::string::npos) {
        vk.level = SupportLevel::Experimental;
        vk.reason = "Vulkan reported by the platform, but the TegraNova Vulkan backend has no kernels yet.";
    }
    return vk;
}

BackendCapabilities make_deko3d(const HardwareProfile& hw) {
    BackendCapabilities dk;
    dk.kind = BackendKind::Deko3D;
    dk.name = "deko3d compute";
    dk.api_version = "deko3d";
    dk.level = SupportLevel::NotImplemented;
    dk.compute = true;  // the API has compute stages; our kernels do not exist yet
    dk.fp32 = true;
    dk.reason =
        "deko3d compute kernels are not implemented. The graphics path (UI blit) is the only deko3d usage, and no "
        "AI operator has been dispatched to Maxwell.";
    dk.notes =
        "Requires DK_SHADER_STAGE_COMPUTE shaders compiled ahead of time, storage-buffer bindings, workgroup "
        "planning for Maxwell's 32-thread warps and barriers. Each operator must be validated numerically against "
        "the CPU reference before it may be advertised.";
    if (hw.platform != PlatformKind::Horizon) {
        dk.reason += " This host is not a Switch, so deko3d cannot be initialised at all.";
    }
    return dk;
}

BackendCapabilities make_gl(const HardwareProfile& hw) {
    BackendCapabilities gl;
    gl.kind = BackendKind::OpenGL;
    gl.name = "OpenGL compute";
    gl.level = SupportLevel::Unsupported;
    gl.reason =
        "Horizon exposes no OpenGL compute path to homebrew applications; the available GL implementation targets "
        "graphics only.";
    if (hw.platform != PlatformKind::Horizon) gl.reason += " (host harness has no compute GL backend either)";
    return gl;
}

}  // namespace

std::vector<BackendCapabilities> enumerate_backends(const HardwareProfile& hw) {
    std::vector<BackendCapabilities> out;
    out.push_back(make_cpu(hw));
    out.push_back(make_vulkan(hw));
    out.push_back(make_deko3d(hw));
    out.push_back(make_gl(hw));
    return out;
}

BackendChoice choose_backend(const std::vector<BackendCapabilities>& caps, const std::vector<std::string>& operators) {
    BackendChoice choice;
    choice.kind = BackendKind::CPU;
    choice.rationale = "CPU backend is the only route with implemented, host-verified kernels.";
    // A GPU backend may only win if every requested operator is listed AND the
    // backend is at least Supported (i.e. host-verified).
    for (const auto& cap : caps) {
        if (cap.kind == BackendKind::CPU) continue;
        if (cap.level != SupportLevel::Supported && cap.level != SupportLevel::Verified) continue;
        bool all = true;
        for (const auto& op : operators) {
            if (std::find(cap.operators.begin(), cap.operators.end(), op) == cap.operators.end()) {
                all = false;
                break;
            }
        }
        if (all) {
            choice.kind = cap.kind;
            choice.rationale = cap.name + " covers every requested operator.";
            break;
        }
    }
    return choice;
}

const char* compute_mode_name(ComputeMode mode) {
    switch (mode) {
        case ComputeMode::CpuOnly: return "cpu";
        case ComputeMode::HybridExperimental: return "hybrid_exp";
        case ComputeMode::HybridStreaming: return "hybrid_stream";
        case ComputeMode::GpuExperimental: return "gpu_exp";
    }
    return "cpu";
}

const char* compute_mode_label(ComputeMode mode) {
    switch (mode) {
        case ComputeMode::CpuOnly: return "CPU";
        case ComputeMode::HybridExperimental: return "Hybrid (Exp.)";
        case ComputeMode::HybridStreaming: return "Hybrid+Stream";
        case ComputeMode::GpuExperimental: return "GPU (Exp.)";
    }
    return "CPU";
}

ComputeMode parse_compute_mode(const std::string& s) {
    std::string l = s;
    for (char& ch : l) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (l == "hybrid" || l == "hybrid_exp" || l == "hybrid (exp.)") return ComputeMode::HybridExperimental;
    if (l == "hybrid_stream" || l == "hybrid+stream" || l == "stream" || l == "airllm")
        return ComputeMode::HybridStreaming;
    if (l == "gpu" || l == "gpu_exp" || l == "gpu (exp.)" || l == "deko3d") return ComputeMode::GpuExperimental;
    return ComputeMode::CpuOnly;
}

ComputeMode next_compute_mode(ComputeMode mode) {
    switch (mode) {
        case ComputeMode::CpuOnly: return ComputeMode::HybridExperimental;
        case ComputeMode::HybridExperimental: return ComputeMode::HybridStreaming;
        case ComputeMode::HybridStreaming: return ComputeMode::GpuExperimental;
        case ComputeMode::GpuExperimental: return ComputeMode::CpuOnly;
    }
    return ComputeMode::CpuOnly;
}

HybridPlan plan_hybrid_execution(const ModelInfo& info, const HardwareProfile& hw, ComputeMode mode,
                                 uint32_t requested_gpu_layers) {
    HybridPlan plan;
    plan.requested = mode;
    plan.cpu_layers = info.n_layer;
    plan.ram_layers = info.n_layer;
    plan.cpu_weight_bytes = info.weight_bytes;
    plan.resident_weight_bytes = info.weight_bytes;

    if (mode == ComputeMode::CpuOnly) {
        plan.primary_backend = BackendKind::CPU;
        plan.experimental = false;
        plan.rationale = "Verified CPU-only execution (ARM NEON / scalar fallback).";
        return plan;
    }

    const uint64_t layer_bytes =
        info.n_layer > 0 ? std::max<uint64_t>(1, (info.weight_bytes * 85 / 100) / info.n_layer) : 0;
    const uint64_t base_bytes = info.weight_bytes > layer_bytes * info.n_layer
                                    ? (info.weight_bytes - layer_bytes * info.n_layer)
                                    : (info.weight_bytes * 15 / 100);
    const uint64_t usable = usable_model_memory(hw);

    if (mode == ComputeMode::HybridStreaming) {
        plan.experimental = (hw.platform == PlatformKind::Horizon);
        plan.recommended_kv_quant = KvQuant::Q8_0;
        const uint64_t kv_est = (info.n_head_kv > 0 && info.head_dim > 0)
                                    ? kv_cache_bytes(info.n_layer, info.n_head_kv, info.head_dim, 1024, KvQuant::Q8_0)
                                    : (info.kv_bytes > 0 ? info.kv_bytes : 16ull * 1024 * 1024);
        const uint64_t scratch_est = info.scratch_bytes > 0 ? info.scratch_bytes : 16ull * 1024 * 1024;
        const bool fits_full =
            (usable > 0) && (info.weight_bytes + kv_est + scratch_est + 32ull * 1024 * 1024 <= usable);

        if (fits_full || info.n_layer <= 1 || layer_bytes == 0) {
            plan.layer_streaming_enabled = false;
            plan.stream_layers = 0;
            plan.stream_buffer_bytes = 0;
            if (hw.platform == PlatformKind::Horizon) {
                const uint32_t gpu_target = requested_gpu_layers > 0
                                                ? std::min(requested_gpu_layers, info.n_layer)
                                                : std::max<uint32_t>(1, info.n_layer / 2);
                plan.primary_backend = BackendKind::Deko3D;
                plan.gpu_layers = gpu_target;
                plan.ram_layers = info.n_layer - gpu_target;
                plan.cpu_layers = plan.ram_layers;
                plan.gpu_split_ratio = 0.5f;
                plan.gpu_weight_bytes = static_cast<uint64_t>(plan.gpu_layers) * layer_bytes;
                plan.cpu_weight_bytes =
                    info.weight_bytes > plan.gpu_weight_bytes ? info.weight_bytes - plan.gpu_weight_bytes : 0;
            } else {
                plan.primary_backend = BackendKind::CPU;
                plan.gpu_layers = 0;
                plan.ram_layers = info.n_layer;
                plan.cpu_layers = info.n_layer;
                plan.gpu_split_ratio = 0.0f;
            }
            plan.resident_weight_bytes = info.weight_bytes;
            plan.rationale = "3-tier hybrid planner fit full model in RAM with Q8_0 KV cache (streaming not needed).";
            return plan;
        }

        // Oversized model: pin base + as many layers as fit in RAM/GPU, stream remaining layers 1-by-1.
        plan.layer_streaming_enabled = true;
        plan.stream_buffer_bytes = layer_bytes;
        const uint64_t safety = std::min(kv_est, usable / 4) + scratch_est / 2 + 16ull * 1024 * 1024;
        const uint64_t fixed = base_bytes + plan.stream_buffer_bytes;
        const uint64_t layer_budget =
            usable > fixed + safety ? (usable - fixed - safety) : (usable > fixed ? usable - fixed : 0);
        uint32_t max_resident = static_cast<uint32_t>(std::min<uint64_t>(info.n_layer - 1, layer_budget / layer_bytes));
        if (hw.platform == PlatformKind::Horizon && hw.applet_mode && max_resident > 2) {
            max_resident = std::min<uint32_t>(max_resident, 2u);
        }

        if (hw.platform == PlatformKind::Horizon && max_resident > 0) {
            const uint32_t half_gpu = hw.applet_mode ? 1u : std::max<uint32_t>(1u, max_resident / 2);
            const uint32_t gpu_target =
                requested_gpu_layers > 0 ? std::min(requested_gpu_layers, max_resident) : half_gpu;
            plan.primary_backend = BackendKind::Deko3D;
            plan.gpu_layers = std::min(gpu_target, max_resident);
            plan.ram_layers = max_resident - plan.gpu_layers;
            plan.gpu_split_ratio = 0.5f;
        } else {
            plan.primary_backend = BackendKind::CPU;
            plan.gpu_layers = 0;
            plan.ram_layers = max_resident;
            plan.gpu_split_ratio = 0.0f;
        }
        plan.stream_layers = info.n_layer - plan.gpu_layers - plan.ram_layers;
        plan.cpu_layers = plan.ram_layers + plan.stream_layers;
        plan.gpu_weight_bytes = static_cast<uint64_t>(plan.gpu_layers) * layer_bytes;
        plan.cpu_weight_bytes =
            info.weight_bytes > plan.gpu_weight_bytes ? info.weight_bytes - plan.gpu_weight_bytes : 0;
        plan.resident_weight_bytes =
            base_bytes + static_cast<uint64_t>(plan.gpu_layers + plan.ram_layers) * layer_bytes +
            plan.stream_buffer_bytes;
        plan.rationale = "3-tier hybrid (AirLLM+FlexGen): " + std::to_string(plan.gpu_layers) + " GPU + " +
                         std::to_string(plan.ram_layers) + " RAM + " + std::to_string(plan.stream_layers) +
                         " disk-streamed layers, Q8_0 KV.";
        return plan;
    }

    if (hw.platform != PlatformKind::Horizon) {
        plan.primary_backend = BackendKind::CPU;
        plan.gpu_layers = 0;
        plan.cpu_layers = info.n_layer;
        plan.ram_layers = info.n_layer;
        plan.stream_layers = 0;
        plan.experimental = true;
        plan.rationale = "Host platform has no Maxwell deko3d device; running on CPU.";
        return plan;
    }

    const uint64_t overhead = info.kv_bytes + info.scratch_bytes + 64ull * 1024 * 1024;
    const uint64_t gpu_budget = usable > overhead ? (usable - overhead) : 0;
    uint32_t max_safe_layers =
        (layer_bytes > 0) ? static_cast<uint32_t>(std::min<uint64_t>(info.n_layer, gpu_budget / layer_bytes)) : 0;
    if (hw.applet_mode && max_safe_layers > info.n_layer / 2 && info.n_layer >= 2) {
        max_safe_layers = info.n_layer / 2;
    }

    if (max_safe_layers == 0 || info.n_layer == 0) {
        plan.primary_backend = BackendKind::CPU;
        plan.gpu_layers = 0;
        plan.cpu_layers = info.n_layer;
        plan.ram_layers = info.n_layer;
        plan.experimental = true;
        plan.rationale = "Insufficient unified memory margin for experimental deko3d offload; falling back to CPU.";
        return plan;
    }

    uint32_t target_gpu = 0;
    if (mode == ComputeMode::GpuExperimental) {
        target_gpu = requested_gpu_layers > 0 ? std::min(requested_gpu_layers, max_safe_layers) : max_safe_layers;
        plan.gpu_split_ratio = 1.0f;
    } else {
        const uint32_t half = std::max<uint32_t>(1, max_safe_layers / 2);
        target_gpu = requested_gpu_layers > 0 ? std::min(requested_gpu_layers, max_safe_layers) : half;
        plan.gpu_split_ratio = 0.5f;
    }

    plan.primary_backend = BackendKind::Deko3D;
    plan.experimental = true;
    plan.gpu_layers = target_gpu;
    plan.cpu_layers = info.n_layer > target_gpu ? info.n_layer - target_gpu : 0;
    plan.ram_layers = plan.cpu_layers;
    plan.stream_layers = 0;
    plan.gpu_weight_bytes = static_cast<uint64_t>(target_gpu) * layer_bytes;
    plan.cpu_weight_bytes = info.weight_bytes > plan.gpu_weight_bytes ? info.weight_bytes - plan.gpu_weight_bytes : 0;
    plan.resident_weight_bytes = info.weight_bytes;
    plan.rationale =
        "Experimental deko3d matvec offload (" + std::to_string(plan.gpu_layers) + " GPU / " +
        std::to_string(plan.cpu_layers) + " CPU layers) gated by runtime self-parity check.";
    return plan;
}

}  // namespace tn
