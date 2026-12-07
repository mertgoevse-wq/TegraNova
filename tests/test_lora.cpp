// CPU LoRA parser and delta application, checked against an independent sum.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/gguf.hpp"
#include "tn/lora.hpp"
#include "tn/quant.hpp"
#include "tiny_model.hpp"

using namespace tn;

// REQUIRE_OK copies its argument, which non-copyable Result types cannot do.
#define TEST_REQUIRE_OK(expr)                     \
    do {                                          \
        auto&& _st = (expr);                      \
        CHECK(_st.ok());                          \
        if (!_st.ok()) return;                    \
    } while (0)

namespace {

void put_u32(std::string& b, uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); }
void put_u64(std::string& b, uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); }
void put_f32(std::string& b, float v) { b.append(reinterpret_cast<const char*>(&v), 4); }
void put_str(std::string& b, const std::string& s) {
    put_u64(b, s.size());
    b.append(s);
}

struct TensorFixture {
    std::string name;
    std::vector<uint64_t> dims;
    std::vector<float> data;
    uint32_t type = 0;  // 0 = F32, 1 = F16
};

struct AdapterFixture {
    std::string arch = "llama";
    float alpha = 4.0f;
    bool write_alpha = true;
    bool adapter_type = true;
    std::vector<TensorFixture> tensors;
};

// Minimal GGUF v3 writer for adapter fixtures; mirrors the documented layout.
bool write_adapter(const std::string& path, const AdapterFixture& fx) {
    std::string out;
    put_u32(out, 0x46554747u);
    put_u32(out, 3);
    put_u64(out, fx.tensors.size());
    const uint64_t kv_count = 2 + (fx.write_alpha ? 1 : 0) + (fx.adapter_type ? 1 : 0);
    put_u64(out, kv_count);
    put_str(out, "general.architecture");
    put_u32(out, 8);  // string
    put_str(out, fx.arch);
    put_str(out, "general.name");
    put_u32(out, 8);
    put_str(out, "fixture-lora");
    if (fx.write_alpha) {
        put_str(out, "adapter.lora.alpha");
        put_u32(out, 6);  // float32
        put_f32(out, fx.alpha);
    }
    if (fx.adapter_type) {
        put_str(out, "adapter.type");
        put_u32(out, 8);
        put_str(out, "lora");
    }

    uint64_t offset = 0;
    for (const auto& t : fx.tensors) {
        put_str(out, t.name);
        put_u32(out, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) put_u64(out, d);
        put_u32(out, t.type);
        put_u64(out, offset);
        offset += t.data.size() * (t.type == 0 ? 4 : 2);
    }
    while (out.size() % 32 != 0) out.push_back('\0');
    for (const auto& t : fx.tensors) {
        if (t.type == 30) {
            for (float v : t.data) {
                uint32_t bits = 0;
                std::memcpy(&bits, &v, 4);
                const uint16_t h = static_cast<uint16_t>(bits >> 16);
                out.append(reinterpret_cast<const char*>(&h), 2);
            }
        } else if (t.type == 1) {
            for (float v : t.data) {
                const uint16_t h = fp32_to_fp16(v);
                out.append(reinterpret_cast<const char*>(&h), 2);
            }
        } else {
            out.append(reinterpret_cast<const char*>(t.data.data()), t.data.size() * sizeof(float));
        }
    }
    const Status st = fs::write_file(path, out);
    return st.ok();
}

}  // namespace

TEST_CASE(lora_parses_adapter_and_applies_delta) {
    const std::string path = "tn_lora_fixture.gguf";
    AdapterFixture fx;
    // Base: rows=3, cols=2, rank=2. A canonical rows: {1,2},{3,4}.
    // GGML layout for shape [cols=2, rank=2]: index i + r*2.
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {2, 2}, {1, 3, 2, 4}});
    // B canonical rows: {1,0},{0,1},{2,1}; shape [rank=2, rows=3].
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 3}, {1, 0, 0, 1, 2, 1}});
    CHECK(write_adapter(path, fx));

    auto loaded = lora::load_for_arch(path, "llama");
    TEST_REQUIRE_OK(loaded);
    CHECK_EQ(loaded->pairs.size(), static_cast<size_t>(1));
    CHECK_EQ(loaded->pairs[0].base, std::string("blk.0.attn_q.weight"));

    TEST_REQUIRE_OK(lora::bind_shape(loaded->pairs[0], 3, 2));
    lora::Pair pair = loaded->pairs[0];
    CHECK_NEAR(loaded->scale_for(pair), 2.0, 1e-6);  // alpha 4 / rank 2
    CHECK_EQ(pair.rank, static_cast<uint32_t>(2));
    const float base[6] = {0, 0, 0, 0, 0, 0};
    const std::vector<float> out = lora::apply(pair, base, 3, 2, loaded->scale_for(pair));
    CHECK_NEAR(out[0], 2.0, 1e-5);
    CHECK_NEAR(out[1], 6.0, 1e-5);
    CHECK_NEAR(out[2], 4.0, 1e-5);
    CHECK_NEAR(out[3], 8.0, 1e-5);
    CHECK_NEAR(out[4], 8.0, 1e-5);
    CHECK_NEAR(out[5], 20.0, 1e-5);

    const float base2[6] = {1, 1, 1, 1, 1, 1};
    const std::vector<float> out2 = lora::apply(pair, base2, 3, 2, loaded->scale_for(pair));
    CHECK_NEAR(out2[0], 3.0, 1e-5);
    CHECK_NEAR(out2[5], 21.0, 1e-5);
    fs::remove_file(path);
}

TEST_CASE(lora_accepts_transposed_tensor_layouts) {
    const std::string path = "tn_lora_transposed.gguf";
    AdapterFixture fx;
    // Same values as the first test, with B stored [rows=3][rank=2] instead
    // of [rank][rows]; A is square so its two layouts coincide.
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {2, 2}, {1, 3, 2, 4}});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {3, 2}, {1, 0, 2, 0, 1, 1}});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load(path);
    TEST_REQUIRE_OK(loaded);
    lora::Pair pair = loaded->pairs[0];
    TEST_REQUIRE_OK(lora::bind_shape(pair, 3, 2));
    const float base[6] = {0, 0, 0, 0, 0, 0};
    const std::vector<float> out = lora::apply(pair, base, 3, 2, 2.0f);
    CHECK_NEAR(out[0], 2.0, 1e-5);
    CHECK_NEAR(out[1], 6.0, 1e-5);
    CHECK_NEAR(out[3], 8.0, 1e-5);
    CHECK_NEAR(out[5], 20.0, 1e-5);
    fs::remove_file(path);
}

TEST_CASE(lora_accepts_transposed_a_layout) {
    const std::string path = "tn_lora_transposed_a.gguf";
    AdapterFixture fx;
    // rows=2, cols=3, rank=2. A stored with ne0=rank (index r + i*2);
    // canonical A[i] = {1,2},{3,4},{5,6}.
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {2, 3}, {1, 2, 3, 4, 5, 6}});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 2}, {1, 0, 0, 1}});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load(path);
    TEST_REQUIRE_OK(loaded);
    lora::Pair pair = loaded->pairs[0];
    TEST_REQUIRE_OK(lora::bind_shape(pair, 2, 3));
    CHECK_EQ(pair.rank, static_cast<uint32_t>(2));
    const float base[6] = {0, 0, 0, 0, 0, 0};
    const std::vector<float> out = lora::apply(pair, base, 2, 3, 1.0f);
    CHECK_NEAR(out[0], 1.0, 1e-5);
    CHECK_NEAR(out[1], 3.0, 1e-5);
    CHECK_NEAR(out[2], 5.0, 1e-5);
    CHECK_NEAR(out[3], 2.0, 1e-5);
    CHECK_NEAR(out[4], 4.0, 1e-5);
    CHECK_NEAR(out[5], 6.0, 1e-5);
    fs::remove_file(path);
}

TEST_CASE(lora_missing_alpha_uses_scale_one) {
    const std::string path = "tn_lora_no_alpha.gguf";
    AdapterFixture fx;
    fx.write_alpha = false;
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {2, 2}, {1, 3, 2, 4}});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 3}, {1, 0, 0, 1, 2, 1}});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load(path);
    TEST_REQUIRE_OK(loaded);
    CHECK(!loaded->warnings.empty());
    lora::Pair pair = loaded->pairs[0];
    TEST_REQUIRE_OK(lora::bind_shape(pair, 3, 2));
    CHECK_NEAR(loaded->scale_for(pair), 1.0, 1e-6);
    const float base[6] = {0, 0, 0, 0, 0, 0};
    const std::vector<float> out = lora::apply(pair, base, 3, 2, loaded->scale_for(pair));
    CHECK_NEAR(out[0], 1.0, 1e-5);
    CHECK_NEAR(out[1], 3.0, 1e-5);
    CHECK_NEAR(out[5], 10.0, 1e-5);
    fs::remove_file(path);
}

TEST_CASE(lora_scales_each_pair_by_its_own_rank) {
    const std::string path = "tn_lora_mixed_rank.gguf";
    AdapterFixture fx;
    fx.alpha = 6.0f;
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {2, 2}, {1, 0, 0, 1}});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 3}, {1, 0, 0, 1, 0, 0}});
    fx.tensors.push_back({"blk.0.attn_k.weight.lora_a", {2, 3}, {1, 0, 0, 0, 1, 0}});
    fx.tensors.push_back({"blk.0.attn_k.weight.lora_b", {3, 3}, {1, 0, 0, 0, 1, 0, 0, 0, 1}});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load(path);
    TEST_REQUIRE_OK(loaded);
    CHECK_EQ(loaded->pairs.size(), static_cast<size_t>(2));
    for (size_t i = 0; i < loaded->pairs.size(); ++i) {
        TEST_REQUIRE_OK(lora::bind_shape(loaded->pairs[i], 3, 2));
        const float expected = loaded->pairs[i].rank == 2 ? 3.0f : 2.0f;
        CHECK_NEAR(loaded->scale_for(loaded->pairs[i]), expected, 1e-6);
    }
    fs::remove_file(path);
}

TEST_CASE(lora_reads_f16_adapter_tensors) {
    const std::string path = "tn_lora_f16.gguf";
    AdapterFixture fx;
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {2, 2}, {1, 3, 2, 4}, 1});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 3}, {1, 0, 0, 1, 2, 1}, 1});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load(path);
    TEST_REQUIRE_OK(loaded);
    lora::Pair pair = loaded->pairs[0];
    TEST_REQUIRE_OK(lora::bind_shape(pair, 3, 2));
    const float base[6] = {0, 0, 0, 0, 0, 0};
    const std::vector<float> out = lora::apply(pair, base, 3, 2, 2.0f);
    CHECK_NEAR(out[0], 2.0, 1e-4);
    CHECK_NEAR(out[5], 20.0, 1e-4);
    fs::remove_file(path);
}

TEST_CASE(lora_rejects_incompatible_base_shape) {
    const std::string path = "tn_lora_bad_shape.gguf";
    AdapterFixture fx;
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {2, 2}, {1, 3, 2, 4}});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 3}, {1, 0, 0, 1, 2, 1}});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load(path);
    TEST_REQUIRE_OK(loaded);
    lora::Pair pair = loaded->pairs[0];
    CHECK(!lora::bind_shape(pair, 3, 3).ok());
    fs::remove_file(path);
}

TEST_CASE(lora_reads_bf16_adapter_tensors) {
    const std::string path = "tn_lora_bf16.gguf";
    AdapterFixture fx;
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {2, 2}, {1, 3, 2, 4}, 30});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 3}, {1, 0, 0, 1, 2, 1}, 30});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load(path);
    TEST_REQUIRE_OK(loaded);
    lora::Pair pair = loaded->pairs[0];
    TEST_REQUIRE_OK(lora::bind_shape(pair, 3, 2));
    const float base[6] = {0, 0, 0, 0, 0, 0};
    const std::vector<float> out = lora::apply(pair, base, 3, 2, 2.0f);
    CHECK_NEAR(out[0], 2.0, 1e-4);
    CHECK_NEAR(out[5], 20.0, 1e-4);
    fs::remove_file(path);
}

TEST_CASE(lora_engine_loads_adapter_for_llama_and_qwen2) {
    // A tracked, generated tiny model makes this test reproducible in a clean
    // checkout; the same integration path runs for both supported families.
    for (const char* arch : {"llama", "qwen2"}) {
        const std::string model = std::string("tn_lora_tiny_") + arch + ".gguf";
        CHECK(tn_test::write_tiny_llama_model(model, arch));
        {
            Engine::Options base_opts;
            base_opts.n_ctx = 32;
            base_opts.n_threads = 2;
            auto base = Engine::load(model, base_opts);
            TEST_REQUIRE_OK(base);
            const std::vector<int32_t> ids = {1, 2, 3, 4};
            auto logits0 = (**base).logits_for(ids);
            TEST_REQUIRE_OK(logits0);

            const std::string path = std::string("tn_lora_engine_") + arch + ".gguf";
            AdapterFixture fx;
            fx.arch = arch;
            fx.alpha = 2.0f;
            std::vector<float> a(8 * 2), b(8 * 2);
            for (size_t i = 0; i < a.size(); ++i) a[i] = 10.0f * std::sin(0.4f * static_cast<float>(i));
            for (size_t i = 0; i < b.size(); ++i) b[i] = 10.0f * std::cos(0.4f * static_cast<float>(i));
            fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {8, 2}, a});
            fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 8}, b});
            CHECK(write_adapter(path, fx));

            Engine::Options lora_opts = base_opts;
            lora_opts.lora_path = path;
            auto adapted = Engine::load(model, lora_opts);
            TEST_REQUIRE_OK(adapted);
            CHECK_EQ((**adapted).info().lora_tensors, static_cast<uint32_t>(1));
            CHECK((**adapted).info().lora_bytes > 0);
            auto logits1 = (**adapted).logits_for(ids);
            TEST_REQUIRE_OK(logits1);
            double max_diff = 0.0;
            for (size_t i = 0; i < logits0->size() && i < logits1->size(); ++i) {
                max_diff = std::max(max_diff,
                                    std::fabs(static_cast<double>((*logits0)[i]) - (*logits1)[i]));
            }
            CHECK(max_diff > 1e-4);
            fs::remove_file(path);
        }
        fs::remove_file(model);
    }
}

TEST_CASE(lora_rejects_architecture_mismatch) {
    const std::string path = "tn_lora_arch.gguf";
    AdapterFixture fx;
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {3, 2}, {1, 2, 3, 4, 5, 6}});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 2}, {1, 0, 0, 1}});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load_for_arch(path, "qwen2");
    CHECK(!loaded.ok());
    fs::remove_file(path);
}

TEST_CASE(lora_rejects_non_adapter_gguf) {
    const std::string path = "tn_lora_not_adapter.gguf";
    AdapterFixture fx;
    fx.adapter_type = false;
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {3, 2}, {1, 2, 3, 4, 5, 6}});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 2}, {1, 0, 0, 1}});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load(path);
    CHECK(!loaded.ok());
    fs::remove_file(path);
}
