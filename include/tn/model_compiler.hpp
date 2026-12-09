// Ahead-of-time model compiler: lowers a GGUF transformer graph + hybrid CPU/GPU/RAM
// schedule into specialized GLSL 430 (deko3d/Vulkan), native C++17, or WGSL WebGPU artifacts.
// Reads GGUF metadata & tensor headers only, so 7B-70B models compile even on 4 GiB RAM.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/engine.hpp"
#include "tn/hybrid.hpp"
#include "tn/platform.hpp"
#include "tn/status.hpp"

namespace tn {

enum class CompileTarget {
    GlslCompute,
    CppNative,
    WgslWebGpu,
};

struct CompileOptions {
    CompileTarget target = CompileTarget::GlslCompute;
    std::string output_dir;
    ComputeMode mode = ComputeMode::HybridStreaming;
    KvQuant kv_quant = KvQuant::Q8_0;
    uint32_t n_ctx = 1024;
};

struct CompileResult {
    bool ok = false;
    CompileTarget target = CompileTarget::GlslCompute;
    std::string model_name;
    std::vector<std::string> emitted_files;
    std::string plan_json_path;
    std::string build_command;
    std::string summary;
};

const char* compile_target_name(CompileTarget target);
CompileTarget parse_compile_target(const std::string& s);

Result<CompileResult> compile_model_target(const std::string& gguf_path, const CompileOptions& opts,
                                           const HardwareProfile* hw = nullptr);

}  // namespace tn
