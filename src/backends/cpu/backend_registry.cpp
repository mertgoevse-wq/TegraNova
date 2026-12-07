// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/backend.hpp"

#include <algorithm>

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

}  // namespace tn
