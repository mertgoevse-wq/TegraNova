// Autonomous hardware-aware runtime AutoTuner for TegraNova AI Studio.
// Measures CPU quantized matvec thread scaling, evaluates memory/storage budget,
// chooses optimal compute mode & KV cache precision, and persists tuner reports.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/config.hpp"
#include "tn/json.hpp"
#include "tn/platform.hpp"
#include "tn/status.hpp"

namespace tn {

struct ThreadBenchmarkPoint {
    uint32_t threads = 1;
    double elapsed_ms = 0.0;
    double gops = 0.0;
};

struct AutoTuneReport {
    std::string generated_at;
    uint32_t best_threads = 1;
    uint32_t recommended_context = 1024;
    std::string compute_mode = "cpu";
    std::string kv_quant = "fp32";
    bool speculative_lookup = false;
    bool gpu_available = false;
    double measured_gops = 0.0;
    double ram_budget_mib = 0.0;
    std::string kernel_isa;
    std::string summary;
    std::vector<ThreadBenchmarkPoint> thread_points;

    Json to_json() const;
};

class AutoTuner {
public:
    static Result<AutoTuneReport> run(const Paths& paths, const HardwareProfile& hw, const Settings& current);
    static void apply(Settings& settings, const AutoTuneReport& report);
    static Result<AutoTuneReport> load_saved(const Paths& paths);
};

}  // namespace tn
