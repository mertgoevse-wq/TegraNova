// Memory management: arena allocator, model budget and preflight estimation.
//
// Horizon has no usable mmap for homebrew, so "paging" a model from SD is not
// possible; TegraNova instead budgets explicitly and refuses to load a model
// that cannot fit, with a human-readable explanation.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "tn/engine.hpp"
#include "tn/platform.hpp"

namespace tn {

// Bump allocator with explicit alignment; used for scratch buffers so the
// steady-state inference path performs no heap allocation.
class Arena {
public:
    explicit Arena(size_t capacity);
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    void* alloc(size_t bytes, size_t alignment = 64);
    size_t used() const { return used_; }
    size_t capacity() const { return capacity_; }
    size_t remaining() const { return capacity_ - used_; }
    void reset() { used_ = 0; }

private:
    std::vector<uint8_t> storage_;
    size_t capacity_ = 0;
    size_t used_ = 0;
};

enum class PerformanceProfile { BatterySaver, Balanced, Performance, Custom };

const char* profile_name(PerformanceProfile profile);

struct ResourcePlan {
    PerformanceProfile profile = PerformanceProfile::Balanced;
    uint32_t threads = 4;
    uint32_t max_ctx = 1024;
    uint32_t gpu_layers = 0;  // always 0 until a GPU backend is verified
    std::string explanation;
};

ResourcePlan plan_for_profile(PerformanceProfile profile, const HardwareProfile& hw);

struct PreflightEstimate {
    uint64_t weights_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_bytes = 0;
    uint64_t ui_reserve_bytes = 0;
    uint64_t total_bytes = 0;
    uint64_t budget_bytes = 0;
    bool fits = false;
    bool fits_applet = false;
    std::string explanation_de;
    std::string explanation_en;
};

PreflightEstimate preflight(const ModelInfo& info, const HardwareProfile& hw, uint32_t ctx);
PreflightEstimate preflight_file(const std::string& path, const HardwareProfile& hw, uint32_t ctx);

// Rough KV bytes for a model configuration at a given context length and quantization.
uint64_t kv_cache_bytes(uint32_t n_layer, uint32_t n_head_kv, uint32_t head_dim, uint32_t ctx,
                        KvQuant kvq = KvQuant::Fp32);

// Estimated generation ceiling under a memory-bandwidth model. Marked as an
// estimate everywhere it is displayed; never reported as a measurement.
double estimate_tokens_per_second(uint64_t bytes_per_token, double bandwidth_gb_s);

}  // namespace tn
