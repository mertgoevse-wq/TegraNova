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
};

struct AdapterFixture {
    std::string arch = "llama";
    float alpha = 4.0f;
    bool adapter_type = true;
    std::vector<TensorFixture> tensors;
};

std::string align32(const std::string& b) {
    std::string out = b;
    while (out.size() % 32 != 0) out.push_back('\0');
    return out;
}

// Minimal GGUF v3 writer for adapter fixtures; mirrors the documented layout.
bool write_adapter(const std::string& path, const AdapterFixture& fx) {
    std::string out;
    put_u32(out, 0x46554747u);
    put_u32(out, 3);
    put_u64(out, fx.tensors.size());
    const uint64_t kv_count = fx.adapter_type ? 4 : 3;
    put_u64(out, kv_count);
    put_str(out, "general.architecture");
    put_u32(out, 8);  // string
    put_str(out, fx.arch);
    put_str(out, "general.name");
    put_u32(out, 8);
    put_str(out, "fixture-lora");
    put_str(out, "adapter.lora.alpha");
    put_u32(out, 6);  // float32
    put_f32(out, fx.alpha);
    if (fx.adapter_type) {
        put_str(out, "adapter.type");
        put_u32(out, 8);
        put_str(out, "lora");
    }

    size_t infos_size = 0;
    for (const auto& t : fx.tensors) {
        infos_size += 8 + t.name.size() + 4 + 8 * t.dims.size() + 4 + 8;
    }
    uint64_t offset = 0;
    const std::string prefix = out;
    for (const auto& t : fx.tensors) {
        put_str(out, t.name);
        put_u32(out, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) put_u64(out, d);
        put_u32(out, 0);  // F32
        put_u64(out, offset);
        offset += t.data.size() * sizeof(float);
    }
    (void)prefix;
    (void)infos_size;
    while (out.size() % 32 != 0) out.push_back('\0');
    for (const auto& t : fx.tensors) {
        out.append(reinterpret_cast<const char*>(t.data.data()), t.data.size() * sizeof(float));
    }
    const Status st = fs::write_file(path, out);
    return st.ok();
}

}  // namespace

TEST_CASE(lora_parses_adapter_and_applies_delta) {
    const std::string path = "tn_lora_fixture.gguf";
    AdapterFixture fx;
    // Base: rows=2, cols=3, rank=2. A canonical rows: {1,2},{3,4},{5,6}.
    // GGML layout for shape [cols=3, rank=2]: index i + r*3.
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {3, 2}, {1, 3, 5, 2, 4, 6}});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 2}, {1, 0, 0, 1}});
    CHECK(write_adapter(path, fx));

    auto loaded = lora::load_for_arch(path, "llama");
    TEST_REQUIRE_OK(loaded);
    CHECK_EQ(loaded->pairs.size(), static_cast<size_t>(1));
    CHECK_EQ(loaded->pairs[0].base, std::string("blk.0.attn_q.weight"));

    TEST_REQUIRE_OK(lora::bind_shape(loaded->pairs[0], 2, 3));
    CHECK_NEAR(loaded->scale(), 2.0, 1e-6);  // alpha 4 / rank 2
    lora::Pair pair = loaded->pairs[0];
    CHECK_EQ(pair.rank, static_cast<uint32_t>(2));
    const float base[6] = {0, 0, 0, 0, 0, 0};
    const std::vector<float> out = lora::apply(pair, base, 2, 3, loaded->scale());
    // Independent expectation: 2 * B (2x2) * A (2x3).
    CHECK_NEAR(out[0], 2.0, 1e-5);
    CHECK_NEAR(out[1], 6.0, 1e-5);
    CHECK_NEAR(out[2], 10.0, 1e-5);
    CHECK_NEAR(out[3], 4.0, 1e-5);
    CHECK_NEAR(out[4], 8.0, 1e-5);
    CHECK_NEAR(out[5], 12.0, 1e-5);

    // Existing base values must be preserved additively.
    const float base2[6] = {1, 1, 1, 1, 1, 1};
    const std::vector<float> out2 = lora::apply(pair, base2, 2, 3, loaded->scale());
    CHECK_NEAR(out2[0], 3.0, 1e-5);
    CHECK_NEAR(out2[5], 13.0, 1e-5);
    fs::remove_file(path);
}

TEST_CASE(lora_accepts_transposed_tensor_layouts) {
    const std::string path = "tn_lora_transposed.gguf";
    AdapterFixture fx;
    // Same values stored as A[rank][cols] and B[rows][rank].
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {2, 3}, {1, 2, 3, 4, 5, 6}});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {2, 2}, {1, 0, 0, 1}});
    CHECK(write_adapter(path, fx));
    auto loaded = lora::load(path);
    TEST_REQUIRE_OK(loaded);
    lora::Pair pair = loaded->pairs[0];
    TEST_REQUIRE_OK(lora::bind_shape(pair, 2, 3));
    const float base[6] = {0, 0, 0, 0, 0, 0};
    const std::vector<float> out = lora::apply(pair, base, 2, 3, 2.0f);
    CHECK_NEAR(out[0], 2.0, 1e-5);
    CHECK_NEAR(out[2], 10.0, 1e-5);
    CHECK_NEAR(out[3], 4.0, 1e-5);
    CHECK_NEAR(out[5], 12.0, 1e-5);
    fs::remove_file(path);
}

TEST_CASE(lora_engine_loads_adapter_and_changes_logits) {
    const char* candidates[] = {
        "testdata/models/SmolLM2-135M-Instruct-Q8_0.gguf",
        "../testdata/models/SmolLM2-135M-Instruct-Q8_0.gguf",
        "../../testdata/models/SmolLM2-135M-Instruct-Q8_0.gguf",
    };
    std::string model;
    for (const char* c : candidates) {
        if (fs::exists(c)) { model = c; break; }
    }
    if (model.empty()) return;  // fixture model not present in this checkout

    auto file_result = gguf::File::open(model);
    TEST_REQUIRE_OK(file_result);
    const gguf::File& file = *file_result;
    const gguf::TensorInfo* q = file.find_tensor("blk.0.attn_q.weight");
    CHECK(q != nullptr);
    if (!q) return;
    CHECK_EQ(q->shape.size(), static_cast<size_t>(2));
    if (q->shape.size() != 2) return;
    const uint64_t cols = q->shape[0];
    const uint64_t rows = q->shape[1];

    Engine::Options base_opts;
    base_opts.n_ctx = 64;
    base_opts.n_threads = 2;
    auto base = Engine::load(model, base_opts);
    TEST_REQUIRE_OK(base);
    const std::vector<int32_t> ids = (**base).tokenizer().encode("Hello world, how are you?");
    CHECK(ids.size() >= 2);  // with one token, attention is V only and Q has no effect
    CHECK(!ids.empty());
    auto logits0 = (**base).logits_for(ids);
    TEST_REQUIRE_OK(logits0);

    const std::string path = "tn_lora_engine.gguf";
    AdapterFixture fx;
    fx.alpha = 4.0f;
    std::vector<float> a(cols * 4), b(rows * 4);
    for (size_t i = 0; i < a.size(); ++i) a[i] = 0.5f * std::sin(0.1f * static_cast<float>(i));
    for (size_t i = 0; i < b.size(); ++i) b[i] = 0.5f * std::cos(0.1f * static_cast<float>(i));
    // GGML layout: A [cols, rank], B [rank, rows].
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_a", {cols, 4}, a});
    fx.tensors.push_back({"blk.0.attn_q.weight.lora_b", {4, rows}, b});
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
        max_diff = std::max(max_diff, std::fabs(static_cast<double>((*logits0)[i]) - (*logits1)[i]));
    }
    std::fprintf(stderr, "[lora-test] max_diff=%g logits=%zu/%zu lora_tensors=%u first=%f/%f\n", max_diff,
                 logits0->size(), logits1->size(), (**adapted).info().lora_tensors,
                 static_cast<double>((*logits0)[0]), static_cast<double>((*logits1)[0]));
    std::fprintf(stderr, "[lora-test] ptrs %p/%p\n", static_cast<const void*>(logits0->data()),
                 static_cast<const void*>(logits1->data()));
    CHECK(max_diff > 1e-3);
    fs::remove_file(path);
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
