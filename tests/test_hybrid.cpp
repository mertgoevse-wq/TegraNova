// Unit tests for CPU/GPU/Hybrid execution planner, Engine accelerator hook, and new Settings fields.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tiny_model.hpp"
#include "tn/backend.hpp"
#include "tn/config.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/hybrid.hpp"
#include "tn/quant.hpp"

using namespace tn;

namespace {

HardwareProfile synthetic_switch_profile(bool applet) {
    HardwareProfile hw;
    hw.platform = PlatformKind::Horizon;
    hw.platform_name = "Nintendo Switch";
    hw.soc = "NVIDIA Tegra X1 (T210)";
    hw.hardware_revision = "Erista (HAC-001)";
    hw.applet_mode = applet;
    hw.cpu.logical_cores = 4;
    hw.cpu.usable_cores = 3;
    hw.cpu.neon = true;
    hw.memory.total_bytes = 4ull * 1024 * 1024 * 1024;
    hw.memory.app_heap_bytes = applet ? (442ull * 1024 * 1024) : (3200ull * 1024 * 1024);
    hw.memory.available_bytes = hw.memory.app_heap_bytes;
    hw.memory.heap_measured = true;
    return hw;
}

}  // namespace

TEST_CASE(hybrid_default_backend_remains_cpu) {
    const HardwareProfile hw = synthetic_switch_profile(false);
    const auto caps = enumerate_backends(hw);
    const auto choice = choose_backend(caps, {"matvec", "rmsnorm", "attention"});
    CHECK_EQ(static_cast<int>(choice.kind), static_cast<int>(BackendKind::CPU));
}

TEST_CASE(hybrid_planner_respects_cpu_hybrid_and_gpu_modes) {
    ModelInfo info;
    info.n_layer = 24;
    info.weight_bytes = 240ull * 1024 * 1024;
    info.kv_bytes = 32ull * 1024 * 1024;
    info.scratch_bytes = 16ull * 1024 * 1024;

    const HardwareProfile switch_app = synthetic_switch_profile(false);

    const auto cpu_plan = plan_hybrid_execution(info, switch_app, ComputeMode::CpuOnly);
    CHECK_EQ(static_cast<int>(cpu_plan.primary_backend), static_cast<int>(BackendKind::CPU));
    CHECK_EQ(cpu_plan.gpu_layers, static_cast<uint32_t>(0));
    CHECK_EQ(cpu_plan.cpu_layers, static_cast<uint32_t>(24));
    CHECK(!cpu_plan.experimental);

    const auto hyb_plan = plan_hybrid_execution(info, switch_app, ComputeMode::HybridExperimental);
    CHECK_EQ(static_cast<int>(hyb_plan.primary_backend), static_cast<int>(BackendKind::Deko3D));
    CHECK(hyb_plan.experimental);
    CHECK(hyb_plan.gpu_layers > 0 && hyb_plan.gpu_layers < 24);
    CHECK_EQ(hyb_plan.gpu_layers + hyb_plan.cpu_layers, static_cast<uint32_t>(24));

    const auto gpu_plan = plan_hybrid_execution(info, switch_app, ComputeMode::GpuExperimental);
    CHECK_EQ(static_cast<int>(gpu_plan.primary_backend), static_cast<int>(BackendKind::Deko3D));
    CHECK(gpu_plan.experimental);
    CHECK_EQ(gpu_plan.gpu_layers, static_cast<uint32_t>(24));
    CHECK_EQ(gpu_plan.cpu_layers, static_cast<uint32_t>(0));

    // Host desktop profile has no deko3d hardware, so planner cleanly keeps CPU fallback.
    HardwareProfile host;
    host.platform = PlatformKind::Desktop;
    host.memory.available_bytes = 8ull * 1024 * 1024 * 1024;
    const auto host_hyb = plan_hybrid_execution(info, host, ComputeMode::HybridExperimental);
    CHECK_EQ(static_cast<int>(host_hyb.primary_backend), static_cast<int>(BackendKind::CPU));
    CHECK_EQ(host_hyb.gpu_layers, static_cast<uint32_t>(0));
}

TEST_CASE(hybrid_engine_matvec_accelerator_matches_cpu_logits) {
    const std::string dir = "build/testdata_hybrid";
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string model_path = fs::join(dir, "tiny_hybrid.gguf");
    CHECK(tn_test::write_tiny_llama_model(model_path));

    Engine::Options base_opts;
    base_opts.n_ctx = 32;
    base_opts.n_threads = 1;
    auto cpu_engine = Engine::load(model_path, base_opts);
    CHECK(cpu_engine.ok());
    if (!cpu_engine.ok()) return;
    const auto prompt = (*cpu_engine)->tokenizer().encode("Hi", true);
    auto cpu_logits = (*cpu_engine)->logits_for(prompt);
    REQUIRE_OK(cpu_logits);

    int accel_calls = 0;
    Engine::Options hyb_opts;
    hyb_opts.n_ctx = 32;
    hyb_opts.n_threads = 1;
    hyb_opts.gpu_layers = 1;
    hyb_opts.matvec_accelerator = [&](uint32_t layer_index, const char*, gguf::TensorType type,
                                      const uint8_t* weights, uint64_t rows, uint64_t cols, const float* x,
                                      float* y) -> bool {
        if (layer_index != 0 || type != gguf::TensorType::F32) return false;
        ++accel_calls;
        const float* fw = reinterpret_cast<const float*>(weights);
        for (uint64_t r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (uint64_t c = 0; c < cols; ++c) sum += fw[r * cols + c] * x[c];
            y[r] = sum;
        }
        return true;
    };
    auto hyb_engine = Engine::load(model_path, hyb_opts);
    CHECK(hyb_engine.ok());
    if (!hyb_engine.ok()) return;
    auto hyb_logits = (*hyb_engine)->logits_for(prompt);
    REQUIRE_OK(hyb_logits);

    CHECK(accel_calls >= 6);
    CHECK_EQ(hyb_logits->size(), cpu_logits->size());
    for (size_t i = 0; i < cpu_logits->size(); ++i) {
        CHECK_NEAR((*hyb_logits)[i], (*cpu_logits)[i], 1e-5);
    }

    fs::remove_file(model_path);
}

TEST_CASE(hybrid_settings_new_fields_roundtrip_and_validate) {
    Settings s;
    CHECK_EQ(s.compute_mode, std::string("cpu"));
    CHECK(s.tools_enabled);
    CHECK(s.memory_enabled);
    CHECK_EQ(s.persona, std::string("agent"));
    CHECK(!s.show_thinking);

    s.compute_mode = "hybrid_exp";
    s.tools_enabled = false;
    s.memory_enabled = false;
    s.persona = "coder";
    s.show_thinking = true;
    const Settings back = Settings::from_json(s.to_json());
    CHECK_EQ(back.compute_mode, std::string("hybrid_exp"));
    CHECK(!back.tools_enabled);
    CHECK(!back.memory_enabled);
    CHECK_EQ(back.persona, std::string("coder"));
    CHECK(back.show_thinking);

    Settings bad = back;
    bad.compute_mode = "quantum";
    bad.persona = "nonexistent";
    bad.validate();
    CHECK_EQ(bad.compute_mode, std::string("cpu"));
    CHECK_EQ(bad.persona, std::string("agent"));
}
