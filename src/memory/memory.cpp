// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/memory.hpp"

#include <algorithm>
#include <cstdio>

#include "tn/engine.hpp"
#include "tn/log.hpp"

namespace tn {
namespace {
constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kAppletBudget = 380ull * kMiB;      // ~442 MiB pool minus reserve
constexpr uint64_t kApplicationBudget = 3072ull * kMiB;  // title override, conservative
}  // namespace

Arena::Arena(size_t capacity) : storage_(capacity, 0), capacity_(capacity) {}

void* Arena::alloc(size_t bytes, size_t alignment) {
    if (alignment == 0) alignment = 1;
    const size_t aligned = (used_ + alignment - 1) / alignment * alignment;
    if (aligned + bytes > capacity_) return nullptr;
    used_ = aligned + bytes;
    return storage_.data() + aligned;
}

const char* profile_name(PerformanceProfile profile) {
    switch (profile) {
        case PerformanceProfile::BatterySaver: return "battery_saver";
        case PerformanceProfile::Balanced: return "balanced";
        case PerformanceProfile::Performance: return "performance";
        case PerformanceProfile::Custom: return "custom";
    }
    return "balanced";
}

ResourcePlan plan_for_profile(PerformanceProfile profile, const HardwareProfile& hw) {
    ResourcePlan plan;
    plan.profile = profile;
    const uint32_t cores = std::max(1u, hw.cpu.usable_cores);
    switch (profile) {
        case PerformanceProfile::BatterySaver:
            plan.threads = std::max(1u, cores / 2);
            plan.max_ctx = 512;
            plan.explanation = "2 threads, 512 context: lowest power draw, slowest generation.";
            break;
        case PerformanceProfile::Balanced:
            plan.threads = cores > 2 ? cores - 1 : cores;  // leave one core for UI/audio
            plan.max_ctx = 1024;
            plan.explanation = "all but one core, 1024 context: responsive UI while generating.";
            break;
        case PerformanceProfile::Performance:
            plan.threads = cores;
            plan.max_ctx = 2048;
            plan.explanation = "all cores, 2048 context: the UI may stutter during long prompts.";
            break;
        case PerformanceProfile::Custom:
            plan.threads = cores;
            plan.max_ctx = 1024;
            plan.explanation = "user-defined thread count and context.";
            break;
    }
    if (hw.platform != PlatformKind::Horizon) {
        // Host harness: keep a sane number for CI machines with many cores.
        plan.threads = std::min(plan.threads, 8u);
    }
    // Never advertise GPU offload: no verified GPU backend exists.
    plan.gpu_layers = 0;
    return plan;
}

uint64_t kv_cache_bytes(uint32_t n_layer, uint32_t n_head_kv, uint32_t head_dim, uint32_t ctx, KvQuant kvq) {
    // K and V per layer, per position, per kv_head.
    const uint64_t slots = static_cast<uint64_t>(n_layer) * 2ull * n_head_kv * ctx;
    switch (kvq) {
        case KvQuant::Fp16: return slots * head_dim * 2ull;
        case KvQuant::Q8_0: return slots * (static_cast<uint64_t>(head_dim) + sizeof(float));
        case KvQuant::Q4_0: return slots * ((static_cast<uint64_t>(head_dim) + 1ull) / 2ull + sizeof(float));
        case KvQuant::Fp32:
        default: return slots * head_dim * 4ull;
    }
}

double estimate_tokens_per_second(uint64_t bytes_per_token, double bandwidth_gb_s) {
    if (bytes_per_token == 0 || bandwidth_gb_s <= 0.0) return 0.0;
    // Memory-bound decode: every token streams the weights once.
    return (bandwidth_gb_s * 1e9) / static_cast<double>(bytes_per_token) * 0.55;  // 55% achievable
}

uint64_t usable_model_memory(const HardwareProfile& hw) {
    // Reserve for the UI framebuffer, scratch, TLS and allocator fragmentation.
    constexpr uint64_t kReserve = 96ull * 1024 * 1024;
    const uint64_t base = hw.memory.app_heap_bytes ? hw.memory.app_heap_bytes : hw.memory.available_bytes;
    if (base == 0) return 0;
    if (base <= kReserve) return base / 2;
    return static_cast<uint64_t>(static_cast<double>(base - kReserve) * 0.9);
}

PreflightEstimate preflight(const ModelInfo& info, const HardwareProfile& hw, uint32_t ctx) {
    PreflightEstimate e;
    e.weights_bytes = info.weight_bytes;
    e.kv_bytes = kv_cache_bytes(info.n_layer, info.n_head_kv, info.head_dim, ctx);
    e.scratch_bytes = info.scratch_bytes ? info.scratch_bytes : 8 * kMiB;
    e.ui_reserve_bytes = 48 * kMiB;
    e.total_bytes = e.weights_bytes + e.kv_bytes + e.scratch_bytes + e.ui_reserve_bytes;
    e.budget_bytes = usable_model_memory(hw) + 96 * kMiB;  // usable_model_memory already reserves
    const bool applet = hw.applet_mode_measured ? hw.applet_mode : (hw.platform == PlatformKind::Horizon);
    const uint64_t applet_budget = kAppletBudget;
    const uint64_t app_budget = kApplicationBudget;
    e.fits = e.total_bytes <= e.budget_bytes;
    e.fits_applet = e.total_bytes <= applet_budget;
    char buf[512];
    std::snprintf(buf, sizeof(buf),
                  "%.0f MiB Gewichte + %.0f MiB KV-Cache + %.0f MiB Reserve = %.0f MiB; verfuegbar %.0f MiB%s",
                  static_cast<double>(e.weights_bytes) / kMiB, static_cast<double>(e.kv_bytes) / kMiB,
                  static_cast<double>(e.scratch_bytes + e.ui_reserve_bytes) / kMiB,
                  static_cast<double>(e.total_bytes) / kMiB, static_cast<double>(e.budget_bytes) / kMiB,
                  e.fits_applet ? "" : (applet ? " (zu gross fuer Applet-Modus, Titel-Override noetig)"
                                               : ""));
    e.explanation_de = buf;
    std::snprintf(buf, sizeof(buf), "%.0f MiB weights + %.0f MiB KV + %.0f MiB reserve = %.0f MiB, %.0f MiB usable",
                  static_cast<double>(e.weights_bytes) / kMiB, static_cast<double>(e.kv_bytes) / kMiB,
                  static_cast<double>(e.scratch_bytes + e.ui_reserve_bytes) / kMiB,
                  static_cast<double>(e.total_bytes) / kMiB, static_cast<double>(e.budget_bytes) / kMiB);
    e.explanation_en = buf;
    (void)app_budget;
    (void)applet;
    return e;
}

PreflightEstimate preflight_file(const std::string& path, const HardwareProfile& hw, uint32_t ctx) {
    Engine::Options opts;
    opts.n_ctx = ctx;
    auto engine = Engine::load(path, opts);
    if (!engine.ok()) {
        PreflightEstimate e;
        e.explanation_en = engine.status.message;
        e.explanation_de = engine.status.message;
        return e;
    }
    return preflight((*engine)->info(), hw, ctx);
}

}  // namespace tn
