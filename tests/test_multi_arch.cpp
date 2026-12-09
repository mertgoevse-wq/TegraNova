// TDD tests for extended LLM architectures: mistral, gemma2, phi3, qwen2moe, qwen3moe.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tiny_model.hpp"
#include "tn/compat.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"

using namespace tn;

namespace {

std::vector<float> make_weights(uint64_t n, float scale, size_t seed) {
    std::vector<float> v(static_cast<size_t>(n));
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = scale * std::sin(0.31f * static_cast<float>(i) + 0.13f * static_cast<float>(seed));
    }
    return v;
}

bool write_variant_gguf(const std::string& path, const std::string& arch, bool fused_phi3, bool gemma2,
                        bool moe, uint32_t n_layers = 1) {
    constexpr uint32_t kVocab = 256;
    constexpr uint32_t kEmbd = 8;
    constexpr uint32_t kHead = 2;
    constexpr uint32_t kHeadDim = 4;
    constexpr uint32_t kFF = 16;
    constexpr uint32_t kExp = 4;
    constexpr uint32_t kExpUsed = 2;
    constexpr uint32_t kFFExp = 8;
    constexpr uint32_t kCtx = 32;

    std::vector<tn_test::TmTensor> tensors;
    auto add = [&](const std::string& name, std::vector<uint64_t> dims, float scale) {
        tn_test::TmTensor t;
        t.name = name;
        t.dims = std::move(dims);
        uint64_t n = 1;
        for (uint64_t d : t.dims) n *= d;
        t.data = make_weights(n, scale, tensors.size() + 1);
        tensors.push_back(std::move(t));
    };

    add("token_embd.weight", {kEmbd, kVocab}, 0.2f);
    add("output_norm.weight", {kEmbd}, gemma2 ? 0.05f : 1.0f);

    for (uint32_t l = 0; l < n_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add(p + "attn_norm.weight", {kEmbd}, gemma2 ? 0.05f : 1.0f);
        if (fused_phi3) {
            add(p + "attn_qkv.weight", {kEmbd, 3 * kEmbd}, 0.2f);
        } else {
            add(p + "attn_q.weight", {kEmbd, kEmbd}, 0.2f);
            add(p + "attn_k.weight", {kEmbd, kEmbd}, 0.2f);
            add(p + "attn_v.weight", {kEmbd, kEmbd}, 0.2f);
        }
        add(p + "attn_output.weight", {kEmbd, kEmbd}, 0.2f);
        if (gemma2) {
            add(p + "post_attention_norm.weight", {kEmbd}, 0.05f);
            add(p + "post_ffw_norm.weight", {kEmbd}, 0.05f);
        }
        add(p + "ffn_norm.weight", {kEmbd}, gemma2 ? 0.05f : 1.0f);
        if (moe) {
            add(p + "ffn_gate_inp.weight", {kEmbd, kExp}, 0.25f);
            add(p + "ffn_gate_exps.weight", {kEmbd, kFFExp, kExp}, 0.2f);
            add(p + "ffn_up_exps.weight", {kEmbd, kFFExp, kExp}, 0.2f);
            add(p + "ffn_down_exps.weight", {kFFExp, kEmbd, kExp}, 0.2f);
            add(p + "ffn_gate_shexp.weight", {kEmbd, kFFExp}, 0.15f);
            add(p + "ffn_up_shexp.weight", {kEmbd, kFFExp}, 0.15f);
            add(p + "ffn_down_shexp.weight", {kFFExp, kEmbd}, 0.15f);
            add(p + "ffn_gate_inp_shexp.weight", {kEmbd}, 0.1f);
        } else if (fused_phi3) {
            add(p + "ffn_up.weight", {kEmbd, 2 * kFF}, 0.2f);
            add(p + "ffn_down.weight", {kFF, kEmbd}, 0.2f);
        } else {
            add(p + "ffn_gate.weight", {kEmbd, kFF}, 0.2f);
            add(p + "ffn_up.weight", {kEmbd, kFF}, 0.2f);
            add(p + "ffn_down.weight", {kFF, kEmbd}, 0.2f);
        }
    }

    std::string meta;
    uint64_t kv_count = 0;
    const std::string p = arch + ".";
    auto key = [&](const std::string& k) {
        ++kv_count;
        tn_test::tm_str(meta, k);
    };
    key("general.architecture"); tn_test::tm_u32(meta, 8); tn_test::tm_str(meta, arch);
    auto akey = [&](const char* suffix, uint32_t type) {
        key(p + suffix);
        tn_test::tm_u32(meta, type);
    };
    akey("block_count", 4); tn_test::tm_u32(meta, n_layers);
    akey("embedding_length", 4); tn_test::tm_u32(meta, kEmbd);
    akey("attention.head_count", 4); tn_test::tm_u32(meta, kHead);
    akey("attention.head_count_kv", 4); tn_test::tm_u32(meta, kHead);
    akey("feed_forward_length", 4); tn_test::tm_u32(meta, moe ? kFFExp : kFF);
    akey("context_length", 4); tn_test::tm_u32(meta, kCtx);
    akey("vocab_size", 4); tn_test::tm_u32(meta, kVocab);
    akey("attention.key_length", 4); tn_test::tm_u32(meta, kHeadDim);
    akey("rope.dimension_count", 4); tn_test::tm_u32(meta, kHeadDim);
    akey("attention.layer_norm_rms_epsilon", 6); tn_test::tm_f32(meta, 1e-5f);
    if (gemma2) {
        akey("attn_logit_softcapping", 6); tn_test::tm_f32(meta, 50.0f);
        akey("final_logit_softcapping", 6); tn_test::tm_f32(meta, 30.0f);
    }
    if (moe) {
        akey("expert_count", 4); tn_test::tm_u32(meta, kExp);
        akey("expert_used_count", 4); tn_test::tm_u32(meta, kExpUsed);
        akey("expert_feed_forward_length", 4); tn_test::tm_u32(meta, kFFExp);
        akey("expert_shared_feed_forward_length", 4); tn_test::tm_u32(meta, kFFExp);
    }
    key("tokenizer.ggml.model"); tn_test::tm_u32(meta, 8); tn_test::tm_str(meta, "gpt2");
    key("tokenizer.ggml.tokens"); tn_test::tm_array_str(meta, tn_test::tm_byte_level_tokens());
    key("tokenizer.ggml.token_type"); tn_test::tm_array_i32(meta, std::vector<int32_t>(kVocab, 1));
    key("tokenizer.ggml.bos_token_id"); tn_test::tm_u32(meta, 4); tn_test::tm_u32(meta, 1);
    key("tokenizer.ggml.eos_token_id"); tn_test::tm_u32(meta, 4); tn_test::tm_u32(meta, 2);
    key("tokenizer.ggml.add_bos_token"); tn_test::tm_u32(meta, 7); meta.push_back('\0');

    std::string out;
    tn_test::tm_u32(out, 0x46554747u);
    tn_test::tm_u32(out, 3);
    tn_test::tm_u64(out, tensors.size());
    tn_test::tm_u64(out, kv_count);
    out += meta;
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        tn_test::tm_str(out, t.name);
        tn_test::tm_u32(out, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) tn_test::tm_u64(out, d);
        tn_test::tm_u32(out, 0);
        tn_test::tm_u64(out, offset);
        offset += t.data.size() * 4;
    }
    while (out.size() % 32 != 0) out.push_back('\0');
    for (const auto& t : tensors) {
        out.append(reinterpret_cast<const char*>(t.data.data()), t.data.size() * 4);
    }
    return fs::write_file(path, out).ok();
}

}  // namespace

TEST_CASE(extended_architectures_matrix_and_moe_run_cleanly) {
    CHECK(is_supported_llm_arch("mistral"));
    CHECK(is_supported_llm_arch("gemma2"));
    CHECK(is_supported_llm_arch("phi3"));
    CHECK(is_supported_llm_arch("internlm2"));
    CHECK(is_supported_llm_arch("granite"));
    CHECK(is_supported_llm_arch("qwen2moe"));
    CHECK(is_supported_llm_arch("qwen3moe"));
    CHECK(is_supported_llm_arch("mixtral"));
    CHECK(!is_supported_llm_arch("mamba"));

    struct Case {
        const char* arch;
        bool phi3;
        bool gemma2;
        bool moe;
        uint32_t layers;
        bool stream;
    };
    const Case cases[] = {
        {"mistral", false, false, false, 1, false},
        {"gemma2", false, true, false, 1, false},
        {"phi3", true, false, false, 1, false},
        {"qwen2moe", false, false, true, 2, false},
        {"qwen3moe", false, false, true, 2, true},
    };
    HardwareProfile hw;
    hw.memory.available_bytes = 256ull * 1024 * 1024;
    hw.memory.app_heap_bytes = 256ull * 1024 * 1024;

    for (const Case& c : cases) {
        const std::string path = std::string("tn_ext_") + c.arch + (c.stream ? "_stream" : "") + ".gguf";
        CHECK(write_variant_gguf(path, c.arch, c.phi3, c.gemma2, c.moe, c.layers));
        const auto facts = ModelFacts::inspect(path);
        CHECK(facts.ok());
        if (facts.ok()) {
            CHECK(facts->missing_tensors.empty());
            const auto verdict = evaluate(*facts, hw, 32);
            CHECK(verdict.can_activate);
        }
        {
            Engine::Options opts;
            opts.n_ctx = 32;
            opts.n_threads = 2;
            opts.allow_layer_streaming = c.stream;
            if (c.stream) opts.max_resident_layers = 1;
            auto engine = Engine::load(path, opts);
            CHECK(engine.ok());
            if (engine.ok()) {
                if (c.moe) {
                    CHECK_EQ((**engine).info().expert_count, 4u);
                    CHECK_EQ((**engine).info().expert_used_count, 2u);
                }
                const auto logits = (**engine).logits_for({1, 42, 77});
                CHECK(logits.ok());
                if (logits.ok()) {
                    CHECK_EQ(logits->size(), size_t{256});
                    for (float v : *logits) CHECK(std::isfinite(v));
                }
            }
        }
        fs::remove_file(path);
    }
}
