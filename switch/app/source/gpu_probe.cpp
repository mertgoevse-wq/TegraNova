// SPDX-License-Identifier: GPL-3.0-or-later
#include "gpu_probe.hpp"

#include <switch.h>
#include <deko3d.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <vector>

#include "tn/platform.hpp"
#include "tn/thread_pool.hpp"
#include "tn/version.hpp"

extern "C" const unsigned char tn_probe_shader[], tn_probe_shader_end[];

tn::Json run_gpu_probe() {
    constexpr uint32_t rows = 512;
    constexpr uint32_t cols = 1024;
    constexpr uint32_t matrix_size = rows * cols * sizeof(float);
    constexpr uint32_t vector_size = cols * sizeof(float);
    constexpr uint32_t output_size = rows * sizeof(float);
    constexpr uint32_t memory_size = matrix_size + vector_size + DK_MEMBLOCK_ALIGNMENT;
    constexpr uint32_t cmd_size = 0x10000;

    tn::Json report = tn::Json::object();
    report["schema"] = "tegranova.gpu-probe/1";
    report["created_at"] = tn::Clock::iso8601_now();
    report["app_version"] = tn::kVersionString;
    const auto applet = appletGetAppletType();
    report["applet_mode"] = applet != AppletType_Application && applet != AppletType_SystemApplication;
    report["docked"] = appletGetOperationMode() == AppletOperationMode_Console;
    report["rows"] = rows;
    report["columns"] = cols;
    report["allowed_cpu_core_mask"] = tn::horizon_allowed_core_mask();
    auto failure = [&](const char* reason) {
        report["status"] = "failed";
        report["reason"] = reason;
        return report;
    };

    dk::UniqueDevice device = dk::DeviceMaker{}.create();
    if (!device) return failure("deko3d device creation failed");
    constexpr auto uncached = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuUncached;
    dk::UniqueMemBlock code = dk::MemBlockMaker{device, cmd_size}
        .setFlags(DkMemBlockFlags_Code | DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached).create();
    dk::UniqueMemBlock data = dk::MemBlockMaker{device, memory_size}.setFlags(uncached).create();
    dk::UniqueMemBlock cmd_memory = dk::MemBlockMaker{device, cmd_size}
        .setFlags(DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached).create();
    if (!code || !data || !cmd_memory) return failure("deko3d memory allocation failed");
    dk::UniqueCmdBuf commands = dk::CmdBufMaker{device}.create();
    dk::UniqueQueue queue = dk::QueueMaker{device}.setFlags(DkQueueFlags_Compute).create();
    if (!commands || !queue) return failure("deko3d command buffer or queue creation failed");

    const auto shader_size = reinterpret_cast<uintptr_t>(tn_probe_shader_end) -
                             reinterpret_cast<uintptr_t>(tn_probe_shader);
    if (shader_size == 0 || shader_size > cmd_size) return failure("invalid embedded shader size");
    std::memcpy(code.getCpuAddr(), tn_probe_shader, shader_size);
    dk::Shader shader;
    dk::ShaderMaker{code, 0}.initialize(shader);
    if (!shader.isValid()) return failure("invalid embedded compute shader");

    auto* weights = static_cast<float*>(data.getCpuAddr());
    auto* input = weights + rows * cols;
    auto* output = input + cols;
    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t col = 0; col < cols; ++col)
            weights[row * cols + col] = (static_cast<int>((row + 1) * (col + 7) % 97) - 48) / 64.0f;
    for (uint32_t col = 0; col < cols; ++col)
        input[col] = (static_cast<int>(col % 13) - 6) / 8.0f;
    std::fill_n(output, rows, -10000.0f);

    // Time the CPU using the same data in normal cached memory.
    const std::vector<float> cpu_weights(weights, weights + rows * cols);
    const std::vector<float> cpu_input(input, input + cols);
    std::array<float, rows> reference{};
    std::atomic<uint64_t> observed_mask{0};
    tn::ThreadPool pool;
    const auto cpu_start = tn::Clock::monotonic_ns();
    pool.parallel_for(rows, [&](int64_t begin, int64_t end) {
        observed_mask.fetch_or(1ull << svcGetCurrentProcessorNumber(), std::memory_order_relaxed);
        for (int64_t row = begin; row < end; ++row) {
            float sum = 0.0f;
            for (uint32_t col = 0; col < cols; ++col)
                sum += cpu_weights[row * cols + col] * cpu_input[col];
            reference[row] = sum;
        }
    });
    report["cpu_dispatch_ns"] = tn::Clock::monotonic_ns() - cpu_start;
    report["cpu_threads"] = pool.concurrency();
    report["observed_cpu_core_mask"] = observed_mask.load();

    const auto base = data.getGpuAddr();
    commands.addMemory(cmd_memory, 0, cmd_size);
    commands.bindShaders(DkStageFlag_Compute, {&shader});
    commands.bindStorageBuffer(DkStage_Compute, 0, base, matrix_size);
    commands.bindStorageBuffer(DkStage_Compute, 1, base + matrix_size, vector_size);
    commands.bindStorageBuffer(DkStage_Compute, 2, base + matrix_size + vector_size, output_size);
    commands.dispatchCompute(rows / 32, 1, 1);
    const auto list = commands.finishList();
    const auto gpu_start = tn::Clock::monotonic_ns();
    queue.submitCommands(list);
    queue.waitIdle();
    report["gpu_submit_and_wait_ns"] = tn::Clock::monotonic_ns() - gpu_start;
    if (queue.isInErrorState()) return failure("deko3d queue reported a GPU error");

    float max_error = 0.0f;
    uint32_t mismatches = 0;
    for (uint32_t row = 0; row < rows; ++row) {
        const float actual = output[row];
        if (!std::isfinite(actual)) {
            ++mismatches;
            continue;
        }
        const float error = std::fabs(reference[row] - actual);
        max_error = std::max(max_error, error);
        if (error > 1e-4f * std::max(1.0f, std::fabs(reference[row]))) ++mismatches;
    }
    report["max_finite_absolute_error"] = static_cast<double>(max_error);
    report["mismatched_rows"] = mismatches;
    report["status"] = mismatches == 0 ? "passed" : "failed";
    return report;
}
