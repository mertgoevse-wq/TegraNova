// Loader and forward-pass checks for the supported dense families (llama,
// qwen2, qwen3). Tiny generated checkpoints keep this reproducible offline.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tiny_model.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"

using namespace tn;

// REQUIRE_OK copies its argument, which non-copyable Result types cannot do.
#define TEST_REQUIRE_OK(expr)                         do {                                                  auto&& _st = (expr);                              CHECK(_st.ok());                                  if (!_st.ok()) return;                        } while (0)


namespace {

Engine::Options tiny_options() {
    Engine::Options opts;
    opts.n_ctx = 32;
    opts.n_threads = 2;
    return opts;
}

}  // namespace

TEST_CASE(architectures_load_and_run_deterministically) {
    struct Case {
        const char* arch;
        bool qk_norm;
    };
    for (const Case c : {Case{"llama", false}, Case{"qwen2", false}, Case{"qwen3", true}}) {
        const std::string model = std::string("tn_arch_") + c.arch + ".gguf";
        CHECK(tn_test::write_tiny_llama_model(model, c.arch, c.qk_norm));
        auto engine = Engine::load(model, tiny_options());
        TEST_REQUIRE_OK(engine);
        CHECK_EQ((**engine).info().arch, std::string(c.arch));
        CHECK_EQ((**engine).info().qk_norm, c.qk_norm);

        const std::vector<int32_t> ids = {1, 2, 3, 4};
        auto first = (**engine).logits_for(ids);
        TEST_REQUIRE_OK(first);
        auto second = (**engine).logits_for(ids);
        TEST_REQUIRE_OK(second);
        CHECK_EQ(first->size(), second->size());
        bool finite = true;
        for (float v : *first) finite = finite && std::isfinite(v);
        CHECK(finite);
        CHECK(*first == *second);
        fs::remove_file(model);
    }
}

TEST_CASE(qwen3_without_qk_norm_tensors_is_not_flagged) {
    const std::string model = "tn_arch_qwen3_plain.gguf";
    CHECK(tn_test::write_tiny_llama_model(model, "qwen3", false));
    auto engine = Engine::load(model, tiny_options());
    TEST_REQUIRE_OK(engine);
    CHECK_EQ((**engine).info().qk_norm, false);
    fs::remove_file(model);
}

TEST_CASE(unknown_architecture_is_rejected_not_thrown) {
    const std::string model = "tn_arch_unknown.gguf";
    CHECK(tn_test::write_tiny_llama_model(model, "mamba", false));
    auto engine = Engine::load(model, tiny_options());
    CHECK(!engine.ok());
    fs::remove_file(model);
}
