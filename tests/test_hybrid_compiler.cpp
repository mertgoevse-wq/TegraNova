// Unit & integration tests for 3-tier Hybrid CPU/GPU/RAM streaming, quantized KV cache,
// cooperative split matvec, prompt-lookup speculative decoding, and AOT model compilation.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#else
#include <unistd.h>
#endif

#include "test_framework.hpp"
#include "tiny_model.hpp"
#include "tn/agent.hpp"
#include "tn/config.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/hybrid.hpp"
#include "tn/memory.hpp"
#include "tn/memory_store.hpp"
#include "tn/model_compiler.hpp"
#include "tn/quant.hpp"
#include "tn/tools.hpp"

using namespace tn;

namespace {

void cleanup_tree(const std::string& dir) {
    if (!fs::exists(dir)) return;
    if (!fs::is_dir(dir)) {
        fs::remove_file(dir);
        return;
    }
    auto entries = fs::list_dir(dir);
    if (entries.ok()) {
        for (const auto& name : *entries) {
            if (name == "." || name == "..") continue;
            cleanup_tree(fs::join(dir, name));
        }
    }
#ifdef _WIN32
    _rmdir(dir.c_str());
#else
    rmdir(dir.c_str());
#endif
}

HardwareProfile make_switch_hw(bool applet) {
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

bool write_synthetic_4layer_model(const std::string& path) {
    constexpr uint32_t kLayers = 4;
    constexpr uint32_t kVocab = 256;
    constexpr uint32_t kEmbd = 64;
    constexpr uint32_t kHead = 4;
    constexpr uint32_t kHeadDim = 16;
    constexpr uint32_t kFF = 128;
    constexpr uint32_t kCtx = 64;

    std::vector<tn_test::TmTensor> tensors;
    auto add = [&](const std::string& name, std::vector<uint64_t> dims, float scale, uint32_t seed) {
        tn_test::TmTensor t;
        t.name = name;
        t.dims = std::move(dims);
        uint64_t n = 1;
        for (uint64_t d : t.dims) n *= d;
        t.data.resize(static_cast<size_t>(n));
        for (size_t i = 0; i < t.data.size(); ++i) {
            t.data[i] = scale * std::sin(0.23f * static_cast<float>(i + 1) + 0.17f * static_cast<float>(seed));
        }
        tensors.push_back(std::move(t));
    };

    add("token_embd.weight", {kEmbd, kVocab}, 0.12f, 1);
    add("output_norm.weight", {kEmbd}, 1.0f, 2);
    for (uint32_t l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        add(p + "attn_norm.weight", {kEmbd}, 1.0f, 10 + l);
        add(p + "attn_q.weight", {kEmbd, kEmbd}, 0.09f, 20 + l);
        add(p + "attn_k.weight", {kEmbd, kEmbd}, 0.09f, 30 + l);
        add(p + "attn_v.weight", {kEmbd, kEmbd}, 0.09f, 40 + l);
        add(p + "attn_output.weight", {kEmbd, kEmbd}, 0.09f, 50 + l);
        add(p + "ffn_norm.weight", {kEmbd}, 1.0f, 60 + l);
        add(p + "ffn_gate.weight", {kEmbd, kFF}, 0.08f, 70 + l);
        add(p + "ffn_up.weight", {kEmbd, kFF}, 0.08f, 80 + l);
        add(p + "ffn_down.weight", {kFF, kEmbd}, 0.08f, 90 + l);
    }

    std::string meta;
    uint64_t kv_count = 0;
    const std::string arch = "llama";
    const std::string p = arch + ".";
    auto key = [&](const char* k) {
        ++kv_count;
        tn_test::tm_str(meta, k);
    };
    key("general.architecture"); tn_test::tm_u32(meta, 8); tn_test::tm_str(meta, arch);
    key("general.name"); tn_test::tm_u32(meta, 8); tn_test::tm_str(meta, "TegraSynth-4L");
    auto akey = [&](const char* suffix, uint32_t type) {
        ++kv_count;
        tn_test::tm_str(meta, p + suffix);
        tn_test::tm_u32(meta, type);
    };
    akey("block_count", 4); tn_test::tm_u32(meta, kLayers);
    akey("embedding_length", 4); tn_test::tm_u32(meta, kEmbd);
    akey("attention.head_count", 4); tn_test::tm_u32(meta, kHead);
    akey("attention.head_count_kv", 4); tn_test::tm_u32(meta, kHead);
    akey("feed_forward_length", 4); tn_test::tm_u32(meta, kFF);
    akey("context_length", 4); tn_test::tm_u32(meta, kCtx);
    akey("vocab_size", 4); tn_test::tm_u32(meta, kVocab);
    akey("attention.key_length", 4); tn_test::tm_u32(meta, kHeadDim);
    akey("rope.dimension_count", 4); tn_test::tm_u32(meta, kHeadDim);
    akey("attention.layer_norm_rms_epsilon", 6); tn_test::tm_f32(meta, 1e-5f);
    key("tokenizer.ggml.model"); tn_test::tm_u32(meta, 8); tn_test::tm_str(meta, "gpt2");
    std::vector<std::string> tokens = tn_test::tm_byte_level_tokens();
    key("tokenizer.ggml.tokens"); tn_test::tm_array_str(meta, tokens);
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
        tn_test::tm_u32(out, 0);  // F32
        tn_test::tm_u64(out, offset);
        offset += t.data.size() * 4;
    }
    while (out.size() % 32 != 0) out.push_back('\0');
    for (const auto& t : tensors) {
        out.append(reinterpret_cast<const char*>(t.data.data()), t.data.size() * 4);
    }
    return fs::write_file(path, out).ok();
}

size_t argmax_of(const std::vector<float>& v) {
    return static_cast<size_t>(std::max_element(v.begin(), v.end()) - v.begin());
}

// Mirror of the uint32-word unaligned readers & Q4_0/Q4_K decoders compiled into gpu_q8_matvec.comp
uint32_t glsl_read_u8(const std::vector<uint32_t>& raw, uint32_t byte_off) {
    const uint32_t w = raw[byte_off >> 2u];
    return (w >> ((byte_off & 3u) * 8u)) & 0xFFu;
}
uint32_t glsl_read_u16(const std::vector<uint32_t>& raw, uint32_t byte_off) {
    return glsl_read_u8(raw, byte_off) | (glsl_read_u8(raw, byte_off + 1u) << 8u);
}

void glsl_get_scale_min_k4(uint32_t j, const std::vector<uint32_t>& raw, uint32_t sc_off, float& d_out,
                           float& m_out) {
    if (j < 4u) {
        d_out = static_cast<float>(glsl_read_u8(raw, sc_off + j) & 63u);
        m_out = static_cast<float>(glsl_read_u8(raw, sc_off + j + 4u) & 63u);
    } else {
        const uint32_t b_lo = glsl_read_u8(raw, sc_off + j + 4u);
        const uint32_t b_dhi = glsl_read_u8(raw, sc_off + j - 4u);
        const uint32_t b_mhi = glsl_read_u8(raw, sc_off + j);
        d_out = static_cast<float>((b_lo & 0xFu) | ((b_dhi >> 6u) << 4u));
        m_out = static_cast<float>((b_lo >> 4u) | ((b_mhi >> 6u) << 4u));
    }
}

}  // namespace

TEST_CASE(hybrid_3tier_planner_handles_oversized_7b_on_switch_ram) {
    ModelInfo oversized_7b;
    oversized_7b.n_layer = 32;
    oversized_7b.n_head_kv = 8;
    oversized_7b.head_dim = 128;
    oversized_7b.weight_bytes = 4200ull * 1024 * 1024;  // 4.2 GiB 7B Q4_K_M model
    oversized_7b.kv_bytes = kv_cache_bytes(32, 8, 128, 1024, KvQuant::Q8_0);
    oversized_7b.scratch_bytes = 32ull * 1024 * 1024;

    const HardwareProfile switch_app = make_switch_hw(false);
    const auto plan = plan_hybrid_execution(oversized_7b, switch_app, ComputeMode::HybridStreaming);
    CHECK(plan.layer_streaming_enabled);
    CHECK(plan.stream_layers > 0);
    CHECK(plan.gpu_layers > 0);
    CHECK_EQ(plan.gpu_layers + plan.ram_layers + plan.stream_layers, static_cast<uint32_t>(32));
    CHECK_EQ(plan.gpu_layers + plan.cpu_layers, static_cast<uint32_t>(32));
    CHECK(plan.stream_buffer_bytes > 0);
    CHECK(plan.resident_weight_bytes <= usable_model_memory(switch_app));
    CHECK_EQ(static_cast<int>(plan.recommended_kv_quant), static_cast<int>(KvQuant::Q8_0));

    // Also works in Switch applet mode (442 MiB pool) by keeping most layers streamed
    const HardwareProfile switch_applet = make_switch_hw(true);
    const auto applet_plan = plan_hybrid_execution(oversized_7b, switch_applet, ComputeMode::HybridStreaming);
    CHECK(applet_plan.layer_streaming_enabled);
    CHECK(applet_plan.stream_layers > plan.stream_layers);
    CHECK_EQ(applet_plan.gpu_layers + applet_plan.ram_layers + applet_plan.stream_layers, static_cast<uint32_t>(32));

    // Works on thin laptops without GPU too (stream from SSD/disk into RAM!)
    HardwareProfile thin_laptop;
    thin_laptop.platform = PlatformKind::Desktop;
    thin_laptop.memory.available_bytes = 2048ull * 1024 * 1024;
    thin_laptop.memory.app_heap_bytes = 2048ull * 1024 * 1024;
    const auto laptop_plan = plan_hybrid_execution(oversized_7b, thin_laptop, ComputeMode::HybridStreaming);
    CHECK_EQ(laptop_plan.gpu_layers, static_cast<uint32_t>(0));
    CHECK(laptop_plan.layer_streaming_enabled);
    CHECK(laptop_plan.ram_layers > 0);
    CHECK(laptop_plan.stream_layers > 0);
    CHECK_EQ(laptop_plan.ram_layers + laptop_plan.stream_layers, static_cast<uint32_t>(32));
}

TEST_CASE(engine_airllm_layer_streaming_matches_full_ram_logits) {
    const std::string dir = "build/testdata_hybrid_compiler";
    cleanup_tree(dir);
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string model_path = fs::join(dir, "model4L.gguf");
    CHECK(write_synthetic_4layer_model(model_path));

    Engine::Options full_opts;
    full_opts.n_ctx = 64;
    full_opts.n_threads = 2;
    auto full_eng = Engine::load(model_path, full_opts);
    CHECK(full_eng.ok());
    if (!full_eng.ok()) return;
    CHECK_EQ((*full_eng)->info().resident_layers, static_cast<uint32_t>(4));
    CHECK_EQ((*full_eng)->info().streamed_layers, static_cast<uint32_t>(0));

    Engine::Options stream_opts;
    stream_opts.n_ctx = 64;
    stream_opts.n_threads = 2;
    stream_opts.allow_layer_streaming = true;
    stream_opts.max_resident_layers = 1;
    auto stream_eng = Engine::load(model_path, stream_opts);
    CHECK(stream_eng.ok());
    if (!stream_eng.ok()) return;
    CHECK_EQ((*stream_eng)->info().resident_layers, static_cast<uint32_t>(1));
    CHECK_EQ((*stream_eng)->info().streamed_layers, static_cast<uint32_t>(3));
    CHECK((*stream_eng)->info().stream_buffer_bytes > 0);
    CHECK((*stream_eng)->memory_bytes() < (*full_eng)->memory_bytes());

    const auto prompt = (*full_eng)->tokenizer().encode("Switch Hybrid Streaming Test", true);
    auto full_logits = (*full_eng)->logits_for(prompt);
    REQUIRE_OK(full_logits);
    auto stream_logits = (*stream_eng)->logits_for(prompt);
    REQUIRE_OK(stream_logits);

    CHECK_EQ(stream_logits->size(), full_logits->size());
    for (size_t i = 0; i < full_logits->size(); ++i) {
        CHECK_NEAR((*stream_logits)[i], (*full_logits)[i], 1e-5);
    }

    GenerationParams gp;
    gp.max_tokens = 3;
    gp.temperature = 0.0f;
    auto st = (*stream_eng)->generate_ids(prompt, gp, nullptr);
    REQUIRE_OK(st);
    CHECK(st->layers_streamed > 0);
    CHECK(st->streamed_bytes > 0);

    cleanup_tree(dir);
}

TEST_CASE(engine_quantized_kv_cache_fp16_and_q8_0_save_ram_and_preserve_logits) {
    const std::string dir = "build/testdata_hybrid_kvq";
    cleanup_tree(dir);
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string model_path = fs::join(dir, "model4L.gguf");
    CHECK(write_synthetic_4layer_model(model_path));

    const uint64_t b32 = kv_cache_bytes(4, 4, 16, 64, KvQuant::Fp32);
    const uint64_t b16 = kv_cache_bytes(4, 4, 16, 64, KvQuant::Fp16);
    const uint64_t b8 = kv_cache_bytes(4, 4, 16, 64, KvQuant::Q8_0);
    CHECK_EQ(b16, b32 / 2);
    CHECK(b8 < b16);

    Engine::Options o32;
    o32.n_ctx = 64;
    o32.n_threads = 2;
    o32.kv_quant = KvQuant::Fp32;
    auto e32 = Engine::load(model_path, o32);
    CHECK(e32.ok());
    if (!e32.ok()) return;

    Engine::Options o16 = o32;
    o16.kv_quant = KvQuant::Fp16;
    auto e16 = Engine::load(model_path, o16);
    CHECK(e16.ok());
    if (!e16.ok()) return;
    CHECK_EQ((*e16)->info().kv_bytes, b16);

    Engine::Options o8 = o32;
    o8.kv_quant = KvQuant::Q8_0;
    auto e8 = Engine::load(model_path, o8);
    CHECK(e8.ok());
    if (!e8.ok()) return;
    CHECK_EQ((*e8)->info().kv_bytes, b8);

    const auto prompt = (*e32)->tokenizer().encode("Quantized KV test sequence", true);
    auto l32 = (*e32)->logits_for(prompt);
    auto l16 = (*e16)->logits_for(prompt);
    auto l8 = (*e8)->logits_for(prompt);
    REQUIRE_OK(l32);
    REQUIRE_OK(l16);
    REQUIRE_OK(l8);

    CHECK_EQ(argmax_of(*l16), argmax_of(*l32));
    CHECK_EQ(argmax_of(*l8), argmax_of(*l32));
    for (size_t i = 0; i < l32->size(); ++i) {
        CHECK_NEAR((*l16)[i], (*l32)[i], 2e-2);
        CHECK_NEAR((*l8)[i], (*l32)[i], 8e-2);
    }

    cleanup_tree(dir);
}

TEST_CASE(engine_cooperative_cpu_gpu_split_matvec_and_powerinfer_sparsity) {
    const std::string dir = "build/testdata_hybrid_split";
    cleanup_tree(dir);
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string model_path = fs::join(dir, "model4L.gguf");
    CHECK(write_synthetic_4layer_model(model_path));

    Engine::Options base_opts;
    base_opts.n_ctx = 64;
    base_opts.n_threads = 2;
    auto base = Engine::load(model_path, base_opts);
    CHECK(base.ok());
    if (!base.ok()) return;
    const auto prompt = (*base)->tokenizer().encode("Hybrid split", true);
    auto base_logits = (*base)->logits_for(prompt);
    REQUIRE_OK(base_logits);

    Engine::Options split_opts = base_opts;
    split_opts.gpu_layers = 2;
    split_opts.hybrid_gpu_split = 0.5f;
    split_opts.matvec_accelerator = [](uint32_t, const char*, gguf::TensorType type, const uint8_t* w,
                                       uint64_t rows, uint64_t cols, const float* x, float* y) -> bool {
        if (type != gguf::TensorType::F32) return false;
        const float* fw = reinterpret_cast<const float*>(w);
        for (uint64_t r = 0; r < rows; ++r) {
            float sum = 0.0f;
            for (uint64_t c = 0; c < cols; ++c) sum += fw[r * cols + c] * x[c];
            y[r] = sum;
        }
        return true;
    };
    auto split_eng = Engine::load(model_path, split_opts);
    CHECK(split_eng.ok());
    if (!split_eng.ok()) return;

    GenerationParams gp;
    gp.max_tokens = 2;
    gp.temperature = 0.0f;
    auto st = (*split_eng)->generate_ids(prompt, gp, nullptr);
    REQUIRE_OK(st);
    CHECK(st->gpu_matvec_calls > 0);
    CHECK(st->cpu_matvec_calls > 0);

    auto split_logits = (*split_eng)->logits_for(prompt);
    REQUIRE_OK(split_logits);
    for (size_t i = 0; i < base_logits->size(); ++i) {
        CHECK_NEAR((*split_logits)[i], (*base_logits)[i], 1e-5);
    }

    Engine::Options sparse_opts = base_opts;
    sparse_opts.ffn_sparsity_threshold = 1e-4f;
    auto sparse_eng = Engine::load(model_path, sparse_opts);
    CHECK(sparse_eng.ok());
    if (!sparse_eng.ok()) return;
    auto sparse_logits = (*sparse_eng)->logits_for(prompt);
    REQUIRE_OK(sparse_logits);
    for (float v : *sparse_logits) CHECK(std::isfinite(v));

    cleanup_tree(dir);
}

TEST_CASE(engine_prompt_lookup_self_speculative_matches_greedy) {
    const std::string dir = "build/testdata_spec_lookup";
    cleanup_tree(dir);
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string model_path = fs::join(dir, "model4L.gguf");
    CHECK(write_synthetic_4layer_model(model_path));

    Engine::Options opts;
    opts.n_ctx = 64;
    opts.n_threads = 2;
    auto eng = Engine::load(model_path, opts);
    CHECK(eng.ok());
    if (!eng.ok()) return;

    const std::string repeated_prompt = "Alpha Beta Alpha Beta Alpha Beta Alpha ";
    std::vector<int32_t> base_ids;
    GenerationParams base_gp;
    base_gp.max_tokens = 8;
    base_gp.temperature = 0.0f;
    base_gp.speculative_lookup = false;
    auto base_st = (*eng)->generate_text(
        repeated_prompt, base_gp, [&](int32_t id, const std::string&) {
            base_ids.push_back(id);
            return true;
        });
    REQUIRE_OK(base_st);

    std::vector<int32_t> spec_ids;
    GenerationParams spec_gp = base_gp;
    spec_gp.speculative_lookup = true;
    auto spec_st = (*eng)->generate_text(
        repeated_prompt, spec_gp, [&](int32_t id, const std::string&) {
            spec_ids.push_back(id);
            return true;
        });
    REQUIRE_OK(spec_st);

    CHECK_EQ(spec_ids.size(), base_ids.size());
    for (size_t i = 0; i < base_ids.size(); ++i) {
        CHECK_EQ(spec_ids[i], base_ids[i]);
    }

    cleanup_tree(dir);
}

TEST_CASE(aot_model_compiler_emits_glsl_cpp_and_wgsl_targets) {
    const std::string dir = "build/testdata_compiler";
    cleanup_tree(dir);
    const Paths paths = Paths::from_root(dir);
    REQUIRE_OK(paths.ensure_all());
    const std::string model_path = fs::join(paths.models, "llm/model4L.gguf");
    REQUIRE_OK(fs::ensure_dirs(fs::dirname(model_path)));
    CHECK(write_synthetic_4layer_model(model_path));

    const HardwareProfile sw_hw = make_switch_hw(false);

    {
        CompileOptions co;
        co.target = CompileTarget::GlslCompute;
        co.output_dir = fs::join(dir, "out_glsl");
        co.mode = ComputeMode::HybridStreaming;
        co.kv_quant = KvQuant::Q8_0;
        auto res = compile_model_target(model_path, co, &sw_hw);
        REQUIRE_OK(res);
        CHECK(res->ok);
        CHECK(!res->emitted_files.empty());
        CHECK(fs::exists(res->plan_json_path));
        bool has_comp = false;
        for (const auto& f : res->emitted_files) {
            CHECK(fs::exists(f));
            if (fs::extension(f) == "comp") {
                has_comp = true;
                auto txt = fs::read_file(f);
                REQUIRE_OK(txt);
                CHECK(txt->find("TN_N_EMBD 64") != std::string::npos);
            }
        }
        CHECK(has_comp);
    }

    {
        CompileOptions co;
        co.target = CompileTarget::CppNative;
        co.output_dir = fs::join(dir, "out_cpp");
        co.mode = ComputeMode::HybridExperimental;
        co.kv_quant = KvQuant::Fp16;
        auto res = compile_model_target(model_path, co, &sw_hw);
        REQUIRE_OK(res);
        bool has_cpp = false;
        for (const auto& f : res->emitted_files) {
            CHECK(fs::exists(f));
            if (fs::extension(f) == "cpp") {
                has_cpp = true;
                auto txt = fs::read_file(f);
                REQUIRE_OK(txt);
                CHECK(txt->find("kLayers = 4") != std::string::npos);
            }
        }
        CHECK(has_cpp);
    }

    {
        CompileOptions co;
        co.target = CompileTarget::WgslWebGpu;
        co.output_dir = fs::join(dir, "out_wgsl");
        auto res = compile_model_target(model_path, co, &sw_hw);
        REQUIRE_OK(res);
        bool has_wgsl = false;
        bool has_html = false;
        for (const auto& f : res->emitted_files) {
            CHECK(fs::exists(f));
            if (fs::extension(f) == "wgsl") {
                has_wgsl = true;
                auto txt = fs::read_file(f);
                REQUIRE_OK(txt);
                CHECK(txt->find("@compute @workgroup_size(32)") != std::string::npos);
            }
            if (fs::extension(f) == "html") has_html = true;
        }
        CHECK(has_wgsl);
        CHECK(has_html);
    }

    // ToolRegistry + /compile slash command integration
    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &memory);
    Json args = Json::object();
    args["model_path"] = "model4L.gguf";
    args["target"] = "wgsl";
    args["mode"] = "hybrid_stream";
    args["kv_quant"] = "q8_0";
    auto tool_res = reg.execute("compile_model", args);
    CHECK(tool_res.ok);
    CHECK(!tool_res.created_file.empty());
    CHECK(fs::exists(tool_res.created_file));

    std::string persona = "agent";
    const auto slash_cmd =
        dispatch_slash_command("/compile glsl model4L.gguf", paths, reg, memory, {}, &persona);
    CHECK(slash_cmd.handled);
    CHECK(!slash_cmd.created_file.empty());
    CHECK(fs::exists(slash_cmd.created_file));

    cleanup_tree(dir);
}

TEST_CASE(quant_q4_0_and_q4_k_glsl_reference_parity) {
    // 1. Q4_0: 2 rows x 64 cols (18 bytes per 32-element block => 36 bytes/row, unaligned to 4B!)
    {
        constexpr uint32_t kRows = 2;
        constexpr uint32_t kCols = 64;
        const uint64_t rb = quant::row_bytes(gguf::TensorType::Q4_0, kCols);
        CHECK_EQ(rb, static_cast<uint64_t>(36));
        std::vector<uint8_t> weights(static_cast<size_t>(kRows * rb), 0);
        for (uint32_t r = 0; r < kRows; ++r) {
            for (uint32_t b = 0; b < kCols / 32; ++b) {
                uint8_t* blk = weights.data() + r * rb + b * 18;
                const uint16_t d = fp32_to_fp16(0.25f + 0.1f * static_cast<float>(r + b));
                std::memcpy(blk, &d, 2);
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint8_t lo = static_cast<uint8_t>((j + r * 3 + b) & 0x0Fu);
                    const uint8_t hi = static_cast<uint8_t>((15u - j + r) & 0x0Fu);
                    blk[2 + j] = static_cast<uint8_t>(lo | (hi << 4));
                }
            }
        }
        std::vector<float> x(kCols);
        for (uint32_t c = 0; c < kCols; ++c) x[c] = (static_cast<int>(c % 7) - 3) * 0.25f;

        std::vector<float> cpu_y(kRows, 0.0f);
        ThreadPool pool(1);
        CHECK(quant::matvec_parallel(pool, gguf::TensorType::Q4_0, weights.data(), x.data(), cpu_y.data(), kRows, kCols));

        std::vector<uint32_t> raw((weights.size() + 3) / 4, 0u);
        std::memcpy(raw.data(), weights.data(), weights.size());
        for (uint32_t r = 0; r < kRows; ++r) {
            float sum = 0.0f;
            const uint32_t blocks = kCols >> 5u;
            const uint32_t row_base = r * blocks * 18u;
            for (uint32_t b = 0; b < blocks; ++b) {
                const uint32_t b_off = row_base + b * 18u;
                const float d = fp16_to_fp32(static_cast<uint16_t>(glsl_read_u16(raw, b_off)));
                const uint32_t x_base = b * 32u;
                float s = 0.0f;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint32_t q = glsl_read_u8(raw, b_off + 2u + j);
                    const float lo = static_cast<float>(q & 0x0Fu) - 8.0f;
                    const float hi = static_cast<float>(q >> 4u) - 8.0f;
                    s += lo * x[x_base + j] + hi * x[x_base + 16u + j];
                }
                sum += d * s;
            }
            CHECK_NEAR(sum, cpu_y[r], 1e-4);
        }
    }

    // 2. Q4_K: 2 rows x 256 cols (144 bytes per 256-element superblock)
    {
        constexpr uint32_t kRows = 2;
        constexpr uint32_t kCols = 256;
        const uint64_t rb = quant::row_bytes(gguf::TensorType::Q4_K, kCols);
        CHECK_EQ(rb, static_cast<uint64_t>(144));
        std::vector<uint8_t> weights(static_cast<size_t>(kRows * rb), 0);
        for (uint32_t r = 0; r < kRows; ++r) {
            uint8_t* blk = weights.data() + r * rb;
            const uint16_t d = fp32_to_fp16(0.15f + 0.05f * r);
            const uint16_t dmin = fp32_to_fp16(0.04f + 0.02f * r);
            std::memcpy(blk, &d, 2);
            std::memcpy(blk + 2, &dmin, 2);
            for (uint32_t i = 0; i < 12; ++i) blk[4 + i] = static_cast<uint8_t>((i * 19 + r * 7) & 0xFFu);
            for (uint32_t i = 0; i < 128; ++i) blk[16 + i] = static_cast<uint8_t>((i * 29 + r * 11) & 0xFFu);
        }
        std::vector<float> x(kCols);
        for (uint32_t c = 0; c < kCols; ++c) x[c] = std::cos(0.13f * static_cast<float>(c));

        std::vector<float> cpu_y(kRows, 0.0f);
        ThreadPool pool(1);
        CHECK(quant::matvec_parallel(pool, gguf::TensorType::Q4_K, weights.data(), x.data(), cpu_y.data(), kRows, kCols));

        std::vector<uint32_t> raw((weights.size() + 3) / 4, 0u);
        std::memcpy(raw.data(), weights.data(), weights.size());
        for (uint32_t r = 0; r < kRows; ++r) {
            float sum = 0.0f;
            const uint32_t b_off = r * 144u;
            const float d = fp16_to_fp32(static_cast<uint16_t>(glsl_read_u16(raw, b_off)));
            const float dmin = fp16_to_fp32(static_cast<uint16_t>(glsl_read_u16(raw, b_off + 2u)));
            const uint32_t sc_off = b_off + 4u;
            uint32_t q_off = b_off + 16u;
            uint32_t is = 0u;
            for (uint32_t off = 0u; off < 256u; off += 64u) {
                float sc0 = 0.0f, m0 = 0.0f, sc1 = 0.0f, m1 = 0.0f;
                glsl_get_scale_min_k4(is + 0u, raw, sc_off, sc0, m0);
                glsl_get_scale_min_k4(is + 1u, raw, sc_off, sc1, m1);
                const float d1 = d * sc0, mn1 = dmin * m0;
                const float d2 = d * sc1, mn2 = dmin * m1;
                float s0 = 0.0f, s1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
                for (uint32_t l = 0u; l < 32u; ++l) {
                    const uint32_t q = glsl_read_u8(raw, q_off + l);
                    const float x0 = x[off + l];
                    const float x1 = x[off + 32u + l];
                    s0 += static_cast<float>(q & 0x0Fu) * x0;
                    s1 += static_cast<float>(q >> 4u) * x1;
                    sx0 += x0;
                    sx1 += x1;
                }
                sum += d1 * s0 - mn1 * sx0 + d2 * s1 - mn2 * sx1;
                q_off += 32u;
                is += 2u;
            }
            CHECK_NEAR(sum, cpu_y[r], 1e-4);
        }
    }
}
