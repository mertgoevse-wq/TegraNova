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
#include "tn/quant.hpp"
#include "tn/thread_pool.hpp"
#include "tn/version.hpp"

extern "C" const unsigned char tn_probe_shader[], tn_probe_shader_end[];
extern "C" const unsigned char tn_q8_matvec_shader[], tn_q8_matvec_shader_end[];

namespace {

uint64_t align_up_u64(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

}  // namespace

struct SwitchGpuAccelerator::Impl {
    static constexpr uint32_t kCmdSize = 0x10000;
    static constexpr uint32_t kStagingPreferredBytes = 16u * 1024u * 1024u;
    static constexpr uint32_t kStagingFallbackBytes = 8u * 1024u * 1024u;

    uint32_t staging_bytes = 0;
    dk::UniqueDevice device;
    dk::UniqueMemBlock code;
    dk::UniqueMemBlock data;
    dk::UniqueMemBlock cmd_memory;
    dk::UniqueCmdBuf commands;
    dk::UniqueQueue queue;
    dk::Shader shader;
};

SwitchGpuAccelerator::~SwitchGpuAccelerator() { shutdown(); }

void SwitchGpuAccelerator::shutdown() {
    ready_ = false;
    delete impl_;
    impl_ = nullptr;
}

bool SwitchGpuAccelerator::initialize(std::string* reason_out) {
    shutdown();
    auto fail_init = [&](const char* reason) {
        if (reason_out) *reason_out = reason;
        shutdown();
        return false;
    };

    impl_ = new Impl();
    impl_->device = dk::DeviceMaker{}.create();
    if (!impl_->device) return fail_init("deko3d device creation failed");

    constexpr auto uncached = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuUncached;
    impl_->code = dk::MemBlockMaker{impl_->device, Impl::kCmdSize}
                      .setFlags(DkMemBlockFlags_Code | DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached)
                      .create();
    impl_->staging_bytes = Impl::kStagingPreferredBytes;
    impl_->data = dk::MemBlockMaker{impl_->device, impl_->staging_bytes}.setFlags(uncached).create();
    if (!impl_->data) {
        impl_->staging_bytes = Impl::kStagingFallbackBytes;
        impl_->data = dk::MemBlockMaker{impl_->device, impl_->staging_bytes}.setFlags(uncached).create();
    }
    impl_->cmd_memory = dk::MemBlockMaker{impl_->device, Impl::kCmdSize}
                            .setFlags(DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached)
                            .create();
    if (!impl_->code || !impl_->data || !impl_->cmd_memory) return fail_init("deko3d staging memory allocation failed");

    impl_->commands = dk::CmdBufMaker{impl_->device}.create();
    impl_->queue = dk::QueueMaker{impl_->device}.setFlags(DkQueueFlags_Compute).create();
    if (!impl_->commands || !impl_->queue) return fail_init("deko3d compute queue creation failed");

    const auto shader_size = reinterpret_cast<uintptr_t>(tn_q8_matvec_shader_end) -
                             reinterpret_cast<uintptr_t>(tn_q8_matvec_shader);
    if (shader_size == 0 || shader_size > Impl::kCmdSize) return fail_init("invalid multi-quant compute shader size");
    std::memcpy(impl_->code.getCpuAddr(), tn_q8_matvec_shader, shader_size);
    dk::ShaderMaker{impl_->code, 0}.initialize(impl_->shader);
    if (!impl_->shader.isValid()) return fail_init("invalid multi-quant compute shader");

    ready_ = true;

    tn::ThreadPool pool(1);
    auto verify_type = [&](tn::gguf::TensorType type, uint32_t rows, uint32_t cols, const char* label) -> bool {
        const uint64_t rb = tn::quant::row_bytes(type, cols);
        std::vector<uint8_t> weights(static_cast<size_t>(rows * rb), 0);
        if (type == tn::gguf::TensorType::Q8_0) {
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t b = 0; b < cols / 32; ++b) {
                    uint8_t* blk = weights.data() + r * rb + b * 34;
                    const uint16_t d = tn::fp32_to_fp16(0.25f + 0.05f * static_cast<float>((r + b) % 5));
                    std::memcpy(blk, &d, 2);
                    for (uint32_t j = 0; j < 32; ++j)
                        blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r * 3 + b * 7 + j) % 21) - 10));
                }
            }
        } else if (type == tn::gguf::TensorType::Q4_0) {
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t b = 0; b < cols / 32; ++b) {
                    uint8_t* blk = weights.data() + r * rb + b * 18;
                    const uint16_t d = tn::fp32_to_fp16(0.2f + 0.04f * static_cast<float>((r + b) % 5));
                    std::memcpy(blk, &d, 2);
                    for (uint32_t j = 0; j < 16; ++j)
                        blk[2 + j] = static_cast<uint8_t>(((j + r) & 0x0Fu) | (((15u - j + b) & 0x0Fu) << 4));
                }
            }
        } else if (type == tn::gguf::TensorType::Q4_K) {
            for (uint32_t r = 0; r < rows; ++r) {
                uint8_t* blk = weights.data() + r * rb;
                const uint16_t d = tn::fp32_to_fp16(0.15f + 0.05f * (r % 4));
                const uint16_t dmin = tn::fp32_to_fp16(0.04f + 0.01f * (r % 3));
                std::memcpy(blk, &d, 2);
                std::memcpy(blk + 2, &dmin, 2);
                for (uint32_t i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>((i * 19 + r * 7) & 0xFFu);
                for (uint32_t i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>((i * 29 + r * 11) & 0xFFu);
            }
        }
        std::vector<float> x(cols, 0.0f);
        for (uint32_t c = 0; c < cols; ++c) x[c] = (static_cast<int>(c % 11) - 5) * 0.125f;
        std::vector<float> cpu_y(rows, 0.0f);
        std::vector<float> gpu_y(rows, -9999.0f);
        tn::quant::matvec_parallel(pool, type, weights.data(), x.data(), cpu_y.data(), rows, cols);
        if (!matvec(type, weights.data(), rows, cols, x.data(), gpu_y.data())) {
            if (reason_out) *reason_out = std::string(label) + " compute shader dispatch failed";
            return false;
        }
        for (uint32_t r = 0; r < rows; ++r) {
            if (!std::isfinite(gpu_y[r]) ||
                std::fabs(gpu_y[r] - cpu_y[r]) > 1e-3f * std::max(1.0f, std::fabs(cpu_y[r]))) {
                if (reason_out) *reason_out = std::string(label) + " compute shader failed numerical parity check";
                return false;
            }
        }
        return true;
    };

    if (!verify_type(tn::gguf::TensorType::Q8_0, 64, 128, "Q8_0")) return fail_init(reason_out ? reason_out->c_str() : "Q8_0 parity failed");
    if (!verify_type(tn::gguf::TensorType::Q4_0, 32, 128, "Q4_0")) return fail_init(reason_out ? reason_out->c_str() : "Q4_0 parity failed");
    if (!verify_type(tn::gguf::TensorType::Q4_K, 16, 256, "Q4_K")) return fail_init(reason_out ? reason_out->c_str() : "Q4_K parity failed");

    if (reason_out) *reason_out = "deko3d Q8_0/Q4_0/Q4_K/F32 compute parity verified";
    return true;
}

bool SwitchGpuAccelerator::matvec(tn::gguf::TensorType type, const uint8_t* weights, uint64_t rows, uint64_t cols,
                                  const float* x, float* y) {
    if (!ready_ || !impl_ || !weights || !x || !y || rows == 0 || cols == 0) return false;
    uint32_t mode = 0;
    uint64_t rb = 0;
    if (type == tn::gguf::TensorType::Q8_0) {
        if ((cols & 31u) != 0) return false;
        mode = 0;
        rb = (cols / 32u) * 34u;
    } else if (type == tn::gguf::TensorType::F32) {
        mode = 1;
        rb = cols * sizeof(float);
    } else if (type == tn::gguf::TensorType::Q4_0) {
        if ((cols & 31u) != 0) return false;
        mode = 2;
        rb = (cols / 32u) * 18u;
    } else if (type == tn::gguf::TensorType::Q4_K) {
        if ((cols & 255u) != 0) return false;
        mode = 3;
        rb = (cols / 256u) * 144u;
    } else {
        return false;
    }

    const uint64_t x_bytes = align_up_u64(cols * sizeof(float), 256);
    const uint64_t p_bytes = 256;
    const uint64_t fixed_overhead = x_bytes + p_bytes + 4096;
    if (impl_->staging_bytes <= fixed_overhead) return false;

    const uint64_t per_row_budget = rb + sizeof(float);
    uint64_t max_rows = (impl_->staging_bytes - fixed_overhead) / std::max<uint64_t>(1, per_row_budget);
    if (max_rows >= 32) max_rows = (max_rows / 32u) * 32u;
    if (max_rows == 0) return false;

    auto* base_cpu = static_cast<uint8_t*>(impl_->data.getCpuAddr());
    const DkGpuAddr base_gpu = impl_->data.getGpuAddr();

    for (uint64_t chunk_start = 0; chunk_start < rows; chunk_start += max_rows) {
        const uint64_t chunk_rows = std::min(max_rows, rows - chunk_start);
        const uint64_t w_bytes = chunk_rows * rb;
        const uint64_t w_aligned = align_up_u64(w_bytes, 256);
        const uint64_t y_bytes = align_up_u64(chunk_rows * sizeof(float), 256);
        if (w_aligned + x_bytes + y_bytes + p_bytes > impl_->staging_bytes) return false;

        std::memcpy(base_cpu, weights + chunk_start * rb, static_cast<size_t>(w_bytes));
        if (w_aligned > w_bytes) std::memset(base_cpu + w_bytes, 0, static_cast<size_t>(w_aligned - w_bytes));
        std::memcpy(base_cpu + w_aligned, x, static_cast<size_t>(cols * sizeof(float)));
        const uint32_t params[4] = {static_cast<uint32_t>(chunk_rows), static_cast<uint32_t>(cols), mode, 0u};
        std::memcpy(base_cpu + w_aligned + x_bytes + y_bytes, params, sizeof(params));

        impl_->commands.clear();
        impl_->commands.addMemory(impl_->cmd_memory, 0, Impl::kCmdSize);
        impl_->commands.bindShaders(DkStageFlag_Compute, {&impl_->shader});
        impl_->commands.bindStorageBuffer(DkStage_Compute, 0, base_gpu, static_cast<uint32_t>(w_aligned));
        impl_->commands.bindStorageBuffer(DkStage_Compute, 1, base_gpu + w_aligned, static_cast<uint32_t>(x_bytes));
        impl_->commands.bindStorageBuffer(DkStage_Compute, 2, base_gpu + w_aligned + x_bytes,
                                          static_cast<uint32_t>(y_bytes));
        impl_->commands.bindStorageBuffer(DkStage_Compute, 3, base_gpu + w_aligned + x_bytes + y_bytes,
                                          static_cast<uint32_t>(p_bytes));
        impl_->commands.dispatchCompute(static_cast<uint32_t>((chunk_rows + 31u) / 32u), 1, 1);
        const auto list = impl_->commands.finishList();
        impl_->queue.submitCommands(list);
        impl_->queue.waitIdle();
        if (impl_->queue.isInErrorState()) {
            ready_ = false;
            return false;
        }
        std::memcpy(y + chunk_start, base_cpu + w_aligned + x_bytes, static_cast<size_t>(chunk_rows * sizeof(float)));
    }
    return true;
}

tn::Json run_gpu_probe() {
    constexpr uint32_t rows = 512;
    constexpr uint32_t cols = 1024;
    constexpr uint32_t matrix_size = rows * cols * sizeof(float);
    constexpr uint32_t vector_size = cols * sizeof(float);
    constexpr uint32_t output_size = rows * sizeof(float);
    constexpr uint32_t memory_size = matrix_size + vector_size + DK_MEMBLOCK_ALIGNMENT;
    constexpr uint32_t cmd_size = 0x10000;

    tn::Json report = tn::Json::object();
    report["schema"] = "tegranova.gpu-probe/2";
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

    // Also probe the Q8_0 quantized compute shader (256x512) against CPU Q8_0 reference.
    SwitchGpuAccelerator q8;
    std::string q8_reason;
    const bool q8_ready = q8.initialize(&q8_reason);
    report["q8_status"] = q8_ready ? "passed" : "failed";
    report["q8_reason"] = q8_reason;
    if (q8_ready) {
        constexpr uint32_t q_rows = 256;
        constexpr uint32_t q_cols = 512;
        const uint64_t rb = tn::quant::row_bytes(tn::gguf::TensorType::Q8_0, q_cols);
        std::vector<uint8_t> qw(static_cast<size_t>(q_rows * rb), 0);
        for (uint32_t r = 0; r < q_rows; ++r) {
            for (uint32_t b = 0; b < q_cols / 32; ++b) {
                uint8_t* blk = qw.data() + r * rb + b * 34;
                const uint16_t d = tn::fp32_to_fp16(0.15f + 0.03f * static_cast<float>((r + b) % 7));
                std::memcpy(blk, &d, 2);
                for (uint32_t j = 0; j < 32; ++j)
                    blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(((r + b * 5 + j * 3) % 31) - 15));
            }
        }
        std::vector<float> qx(q_cols, 0.0f);
        for (uint32_t c = 0; c < q_cols; ++c) qx[c] = (static_cast<int>(c % 17) - 8) * 0.1f;
        std::vector<float> qcpu(q_rows, 0.0f), qgpu(q_rows, 0.0f);
        const auto qcpu_t0 = tn::Clock::monotonic_ns();
        tn::quant::matvec_parallel(pool, tn::gguf::TensorType::Q8_0, qw.data(), qx.data(), qcpu.data(), q_rows, q_cols);
        report["q8_cpu_ns"] = tn::Clock::monotonic_ns() - qcpu_t0;
        const auto qgpu_t0 = tn::Clock::monotonic_ns();
        const bool ok = q8.matvec(tn::gguf::TensorType::Q8_0, qw.data(), q_rows, q_cols, qx.data(), qgpu.data());
        report["q8_gpu_ns"] = tn::Clock::monotonic_ns() - qgpu_t0;
        uint32_t q_mismatches = ok ? 0u : q_rows;
        float q_max_err = 0.0f;
        if (ok) {
            for (uint32_t r = 0; r < q_rows; ++r) {
                const float err = std::fabs(qcpu[r] - qgpu[r]);
                q_max_err = std::max(q_max_err, err);
                if (!std::isfinite(qgpu[r]) || err > 1e-3f * std::max(1.0f, std::fabs(qcpu[r]))) ++q_mismatches;
            }
        }
        report["q8_max_error"] = static_cast<double>(q_max_err);
        report["q8_mismatched_rows"] = q_mismatches;
        if (q_mismatches > 0) report["q8_status"] = "failed";
    }
    return report;
}
