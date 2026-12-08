// Loader and forward-pass checks for the supported dense families (llama,
// qwen2, qwen3). Tiny generated checkpoints keep this reproducible offline.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "reference_tiny_logits.hpp"
#include "tiny_model.hpp"
#include "tn/engine.hpp"
#include "tn/compat.hpp"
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
        {
            // The engine must be destroyed before the file is removed (Windows
            // refuses to delete a file that is still open).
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
        }
        fs::remove_file(model);
    }
}

TEST_CASE(qwen3_without_qk_norm_tensors_is_not_flagged) {
    const std::string model = "tn_arch_qwen3_plain.gguf";
    CHECK(tn_test::write_tiny_llama_model(model, "qwen3", false));
    {
        auto engine = Engine::load(model, tiny_options());
        TEST_REQUIRE_OK(engine);
        CHECK_EQ((**engine).info().qk_norm, false);
    }
    fs::remove_file(model);
}

TEST_CASE(qwen3_accepts_attention_width_different_from_embedding_width) {
    const std::string model = "tn_arch_qwen3_wide.gguf";
    CHECK(tn_test::write_tiny_llama_model(model, "qwen3", true, 6));
    const auto facts = ModelFacts::inspect(model);
    CHECK(facts.ok());
    if (facts.ok()) CHECK_EQ(facts->head_dim, 6u);
    {
        auto engine = Engine::load(model, tiny_options());
        CHECK(engine.ok());
        if (engine.ok()) {
            const auto logits = (**engine).logits_for({1, 2, 3});
            CHECK(logits.ok());
            if (logits.ok()) {
                CHECK_EQ(logits->size(), size_t{256});
                for (const float logit : *logits) CHECK(std::isfinite(logit));
            }
        }
    }
    fs::remove_file(model);
}

TEST_CASE(unknown_architecture_is_rejected_not_thrown) {
    const std::string model = "tn_arch_unknown.gguf";
    CHECK(tn_test::write_tiny_llama_model(model, "mamba", false));
    auto engine = Engine::load(model, tiny_options());
    CHECK(!engine.ok());
    fs::remove_file(model);
}

TEST_CASE(tinyllama_selects_zephyr_chat_template) {
    const auto chat = ChatTemplate::detect(Tokenizer{}, "<|user|> <|assistant|> eos_token");
    CHECK_EQ(chat.name, std::string("zephyr"));
    CHECK_EQ(chat.format({{"system", "Be brief."}, {"user", "Hi"}, {"assistant", "Hello"}, {"user", "Bye"}}),
             std::string("<|system|>\nBe brief.</s>\n<|user|>\nHi</s>\n<|assistant|>\nHello</s>\n"
                         "<|user|>\nBye</s>\n<|assistant|>\n"));
}

// Compares the engine's last-position logits with the float64 reference in
// reference_tiny_logits.hpp (regenerate with scripts/reference_tiny_llama.py).
// The tiny weights make RoPE pairing only weakly visible, so this guards tensor
// layout, norm placement, GQA and the output projection rather than RoPE alone.
TEST_CASE(logits_match_independent_float64_reference) {
    struct Case {
        const char* arch;
        bool qk_norm;
        const std::vector<float>* reference;
    };
    const Case cases[] = {
        {"llama", false, &tn_test::kReferenceLlama},
        {"qwen2", false, &tn_test::kReferenceQwen2},
        {"qwen3", true, &tn_test::kReferenceQwen3},
    };
    for (const Case& c : cases) {
        const std::string model = std::string("tn_ref_") + c.arch + ".gguf";
        CHECK(tn_test::write_tiny_llama_model(model, c.arch, c.qk_norm));
        {
            auto engine = Engine::load(model, tiny_options());
            TEST_REQUIRE_OK(engine);
            auto logits = (**engine).logits_for(tn_test::kReferenceIds);
            TEST_REQUIRE_OK(logits);
            CHECK_EQ(logits->size(), c.reference->size());
            if (logits->size() != c.reference->size()) {
                fs::remove_file(model);
                continue;
            }
            double max_diff = 0.0;
            for (size_t i = 0; i < logits->size(); ++i) {
                const double d = std::fabs(static_cast<double>((*logits)[i]) - (*c.reference)[i]);
                if (d > max_diff) max_diff = d;
            }
            // Observed max deviation is ~1e-7 (float32 engine vs float64 reference).
            CHECK(max_diff < 1e-5);
        }
        fs::remove_file(model);
    }
}
