// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/autotuner.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "tn/fs.hpp"
#include "tn/log.hpp"
#include "tn/quant.hpp"
#include "tn/thread_pool.hpp"

namespace tn {
namespace {

constexpr uint64_t kMiB = 1024ull * 1024ull;

uint64_t detect_largest_local_gguf(const Paths& paths) {
    const std::string llm_dir = fs::join(paths.models, "llm");
    auto entries = fs::list_dir(llm_dir);
    if (!entries.ok()) return 0;
    uint64_t largest = 0;
    for (const auto& name : *entries) {
        if (fs::extension(name) == "gguf") {
            largest = std::max(largest, fs::file_size(fs::join(llm_dir, name)));
        }
    }
    return largest;
}

}  // namespace

Json AutoTuneReport::to_json() const {
    Json j = Json::object();
    j["generated_at"] = generated_at;
    j["best_threads"] = best_threads;
    j["recommended_context"] = recommended_context;
    j["compute_mode"] = compute_mode;
    j["kv_quant"] = kv_quant;
    j["speculative_lookup"] = speculative_lookup;
    j["gpu_available"] = gpu_available;
    j["measured_gops"] = measured_gops;
    j["ram_budget_mib"] = ram_budget_mib;
    j["kernel_isa"] = kernel_isa;
    j["summary"] = summary;
    Json pts = Json::array();
    for (const auto& pt : thread_points) {
        Json p = Json::object();
        p["threads"] = pt.threads;
        p["elapsed_ms"] = pt.elapsed_ms;
        p["gops"] = pt.gops;
        pts.push_back(std::move(p));
    }
    j["thread_points"] = std::move(pts);
    return j;
}

Result<AutoTuneReport> AutoTuner::run(const Paths& paths, const HardwareProfile& hw, const Settings&) {
    Status dir_st = fs::ensure_dirs(paths.config);
    if (!dir_st.ok()) return Result<AutoTuneReport>::failure(dir_st);
    dir_st = fs::ensure_dirs(paths.diagnostics);
    if (!dir_st.ok()) return Result<AutoTuneReport>::failure(dir_st);

    AutoTuneReport rep;
    rep.generated_at = Clock::iso8601_now();
    rep.kernel_isa = quant::active_kernel_isa();
    rep.gpu_available = hw.gpu.compute_supported;

    // Synthetic Q4_K micro-matrix benchmark (256 rows x 512 cols = 131,072 weights, ~72 KiB)
    constexpr uint64_t kRows = 256;
    constexpr uint64_t kCols = 512;
    const uint64_t rb = quant::row_bytes(gguf::TensorType::Q4_K, kCols);
    std::vector<uint8_t> weights(static_cast<size_t>(kRows * rb), 0x33u);
    std::vector<float> x(kCols);
    for (uint64_t i = 0; i < kCols; ++i) x[static_cast<size_t>(i)] = std::sin(0.05f * static_cast<float>(i));
    std::vector<float> y(kRows, 0.0f);

    const uint32_t max_cores = std::max<uint32_t>(1, std::min<uint32_t>(hw.cpu.usable_cores ? hw.cpu.usable_cores : 3, 8));
    double best_elapsed = 1e30;
    uint32_t best_t = max_cores;
    double best_gops = 0.0;

    std::vector<uint32_t> candidates = {1};
    if (max_cores >= 2) candidates.push_back(2);
    if (max_cores >= 3) candidates.push_back(3);
    if (max_cores >= 4) candidates.push_back(4);
    if (max_cores > 4) candidates.push_back(max_cores);

    constexpr int kIters = 12;
    const double total_ops = 2.0 * static_cast<double>(kRows) * static_cast<double>(kCols) * static_cast<double>(kIters);

    for (uint32_t t : candidates) {
        ThreadPool pool(t);
        // Warmup
        quant::matvec_parallel(pool, gguf::TensorType::Q4_K, weights.data(), x.data(), y.data(), kRows, kCols);

        const double t0 = Clock::monotonic_s();
        for (int it = 0; it < kIters; ++it) {
            quant::matvec_parallel(pool, gguf::TensorType::Q4_K, weights.data(), x.data(), y.data(), kRows, kCols);
        }
        const double dt = std::max(Clock::monotonic_s() - t0, 1e-6);
        const double ms = dt * 1000.0;
        const double gops = total_ops / (dt * 1e9);
        rep.thread_points.push_back({t, ms, gops});
        if (ms < best_elapsed) {
            best_elapsed = ms;
            best_t = t;
            best_gops = gops;
        }
    }

    rep.best_threads = best_t;
    rep.measured_gops = best_gops;

    const uint64_t budget = usable_model_memory(hw);
    rep.ram_budget_mib = static_cast<double>(budget) / static_cast<double>(kMiB);
    const uint64_t largest_model = detect_largest_local_gguf(paths);

    // Memory & mode selection heuristics anchored in measured headroom
    if (budget <= 1600ull * kMiB) {
        rep.kv_quant = "q8_0";
        rep.recommended_context = 1024;
    } else if (budget <= 3800ull * kMiB) {
        rep.kv_quant = "q8_0";
        rep.recommended_context = 2048;
    } else if (budget <= 6500ull * kMiB) {
        rep.kv_quant = "fp16";
        rep.recommended_context = 2048;
    } else {
        rep.kv_quant = "fp32";
        rep.recommended_context = 4096;
    }

    const bool model_needs_stream = largest_model > 0 && budget > 0 && (largest_model + 128ull * kMiB) > budget;
    if (model_needs_stream || hw.applet_mode) {
        rep.compute_mode = "hybrid_stream";
    } else if (hw.gpu.compute_supported) {
        rep.compute_mode = "hybrid_exp";
    } else {
        rep.compute_mode = "cpu";
    }
    rep.speculative_lookup = true;

    char sum[192];
    std::snprintf(sum, sizeof(sum), "%ut | %s | kv=%s | %.2f GOPS", rep.best_threads, rep.compute_mode.c_str(),
                  rep.kv_quant.c_str(), rep.measured_gops);
    rep.summary = sum;

    const Status wr = rep.to_json().write_file(fs::join(paths.config, "autotuner.json"), 2);
    if (!wr.ok()) return Result<AutoTuneReport>::failure(wr);

    // Append run log to diagnostics/autotuner_log.json (bounded last 32 runs)
    const std::string log_path = fs::join(paths.diagnostics, "autotuner_log.json");
    Json log_doc = Json::object();
    if (fs::exists(log_path)) {
        auto parsed = Json::parse_file(log_path);
        if (parsed.ok() && parsed->is_object()) log_doc = *parsed;
    }
    Json runs = log_doc["runs"].is_array() ? log_doc["runs"] : Json::array();
    runs.push_back(rep.to_json());
    if (runs.size() > 32) {
        Json trimmed = Json::array();
        for (size_t i = runs.size() - 32; i < runs.size(); ++i) trimmed.push_back(runs[i]);
        runs = std::move(trimmed);
    }
    log_doc["runs"] = std::move(runs);
    log_doc["latest"] = rep.to_json();
    log_doc.write_file(log_path, 2);

    TN_INFO("autotune", "AutoTuner complete: %s", rep.summary.c_str());
    return Result<AutoTuneReport>::success(std::move(rep));
}

void AutoTuner::apply(Settings& settings, const AutoTuneReport& report) {
    settings.threads = report.best_threads;
    settings.compute_mode = report.compute_mode;
    settings.kv_quant = report.kv_quant;
    settings.context = report.recommended_context;
    settings.speculative_lookup = report.speculative_lookup;
    settings.autotune_summary = report.summary;
    settings.validate();
}

Result<AutoTuneReport> AutoTuner::load_saved(const Paths& paths) {
    const std::string p = fs::join(paths.config, "autotuner.json");
    auto parsed = Json::parse_file(p);
    if (!parsed.ok()) return Result<AutoTuneReport>::failure(parsed.status);
    AutoTuneReport rep;
    rep.generated_at = (*parsed)["generated_at"].as_string("");
    rep.best_threads = static_cast<uint32_t>((*parsed)["best_threads"].as_uint(1));
    rep.recommended_context = static_cast<uint32_t>((*parsed)["recommended_context"].as_uint(1024));
    rep.compute_mode = (*parsed)["compute_mode"].as_string("cpu");
    rep.kv_quant = (*parsed)["kv_quant"].as_string("fp32");
    rep.speculative_lookup = (*parsed)["speculative_lookup"].as_bool(false);
    rep.gpu_available = (*parsed)["gpu_available"].as_bool(false);
    rep.measured_gops = (*parsed)["measured_gops"].as_double(0.0);
    rep.ram_budget_mib = (*parsed)["ram_budget_mib"].as_double(0.0);
    rep.kernel_isa = (*parsed)["kernel_isa"].as_string("");
    rep.summary = (*parsed)["summary"].as_string("");
    return Result<AutoTuneReport>::success(std::move(rep));
}

}  // namespace tn
