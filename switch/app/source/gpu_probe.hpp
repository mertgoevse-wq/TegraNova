// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>

#include "tn/gguf.hpp"
#include "tn/json.hpp"

tn::Json run_gpu_probe();

// Experimental deko3d compute accelerator for Q8_0 and F32 matrix-vector products.
// Runs a self-parity check on initialize(); falls back cleanly on any mismatch or OOM.
class SwitchGpuAccelerator {
public:
    SwitchGpuAccelerator() = default;
    ~SwitchGpuAccelerator();

    SwitchGpuAccelerator(const SwitchGpuAccelerator&) = delete;
    SwitchGpuAccelerator& operator=(const SwitchGpuAccelerator&) = delete;

    bool initialize(std::string* reason_out = nullptr);
    void shutdown();

    bool is_ready() const { return ready_; }
    bool matvec(tn::gguf::TensorType type, const uint8_t* weights, uint64_t rows, uint64_t cols, const float* x,
                float* y);

private:
    struct Impl;
    Impl* impl_ = nullptr;
    bool ready_ = false;
};
