// Compatibility verdicts: hard blocks must win over optimistic memory math.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>

#include "test_framework.hpp"
#include "tn/compat.hpp"
#include "tn/platform.hpp"

using namespace tn;

namespace {

constexpr uint64_t kMib = 1024ull * 1024ull;

ModelFacts llama_facts() {
    ModelFacts f;
    f.path = "models/llm/tiny.gguf";
    f.name = "tiny";
    f.arch = "llama";
    f.family = "llama";
    f.format = "gguf";
    f.weight_bytes = 1 * kMib;
    f.n_layer = 2;
    f.n_head_kv = 2;
    f.head_dim = 64;
    f.n_ctx_train = 2048;
    f.has_tokenizer = true;
    f.has_output_weight = true;
    return f;
}

}  // namespace

TEST_CASE(compat_small_llama_is_expected_and_activatable) {
    HardwareProfile hw;
    hw.platform = PlatformKind::Horizon;
    const CompatibilityVerdict v = evaluate(llama_facts(), hw, 512);
    CHECK_EQ(compat_state_name(v.state), std::string("expected_untested"));
    CHECK(v.memory.fits);
    CHECK(v.can_activate);
}

TEST_CASE(compat_applet_mode_blocks_models_that_only_fit_title_override_memory) {
    ModelFacts facts = llama_facts();
    facts.weight_bytes = 500ull * kMib;
    HardwareProfile hw;
    hw.platform = PlatformKind::Horizon;
    hw.applet_mode = true;
    hw.applet_mode_measured = true;
    hw.memory.app_heap_bytes = 2ull * 1024 * kMib;

    const auto verdict = evaluate(facts, hw, 512);
    CHECK(verdict.memory.fits);
    CHECK(!verdict.memory.fits_applet);
    CHECK(!verdict.can_activate);
    CHECK(verdict.reason_en.find("applet") != std::string::npos);
    CHECK(verdict.reason_en.find("title override") != std::string::npos);

    hw.applet_mode = false;
    const auto title_override = evaluate(facts, hw, 512);
    CHECK(title_override.can_activate);
}

TEST_CASE(compat_diffusion_verdict_never_activatable) {
    // The image engine does not exist; a diffusion GGUF must not reach a load
    // button even when its weights would fit in memory.
    ModelFacts f = llama_facts();
    f.arch = "stable-diffusion";
    f.family = "diffusion";
    HardwareProfile hw;
    hw.platform = PlatformKind::Horizon;
    const CompatibilityVerdict v = evaluate(f, hw, 512);
    CHECK_EQ(compat_state_name(v.state), std::string("experimental"));
    CHECK(v.memory.fits);
    CHECK(!v.can_activate);
}

TEST_CASE(compat_insufficient_memory_is_not_activatable) {
    ModelFacts f = llama_facts();
    f.weight_bytes = 64ull * 1024 * kMib;  // 64 GiB on a 4 GB device
    HardwareProfile hw;
    hw.platform = PlatformKind::Horizon;
    hw.memory.total_bytes = 4ull * 1024 * kMib;
    const CompatibilityVerdict v = evaluate(f, hw, 512);
    CHECK_EQ(compat_state_name(v.state), std::string("insufficient_memory"));
    CHECK(!v.memory.fits);
    CHECK(!v.can_activate);
}

TEST_CASE(compat_qwen4_moe_is_remote_only_on_switch) {
    ModelFacts facts = llama_facts();
    facts.arch = "qwen4_moe";
    facts.weight_bytes = 22ull * 1024 * kMib;
    HardwareProfile hw;
    hw.platform = PlatformKind::Horizon;
    hw.memory.total_bytes = 4ull * 1024 * kMib;
    const auto verdict = evaluate(facts, hw, 512);
    CHECK(verdict.state == CompatibilityState::RemoteOnly);
    CHECK(!verdict.memory.fits);
    CHECK(!verdict.can_activate);
    facts.arch = "qwen4exp";
    facts.split_count = 3;
    facts.weight_bytes = 0;
    const auto shard = evaluate(facts, hw, 512);
    CHECK(shard.state == CompatibilityState::RemoteOnly);
    CHECK(!shard.memory.fits);
    CHECK(!shard.memory.fits_applet);
}

TEST_CASE(compat_unsupported_tensors_block_activation) {
    ModelFacts f = llama_facts();
    f.unsupported_tensors.push_back("IQ2_XXS");
    HardwareProfile hw;
    hw.platform = PlatformKind::Horizon;
    const CompatibilityVerdict v = evaluate(f, hw, 512);
    CHECK_EQ(compat_state_name(v.state), std::string("unsupported_operator"));
    CHECK(!v.can_activate);
}
