// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>

#include "tn/json.hpp"
#include "tn/log.hpp"
#include "tn/lora.hpp"
#include "tn/quant.hpp"

namespace tn {
namespace {

constexpr uint64_t kAlignment = 64;

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }

void softmax_inplace(float* x, uint32_t n) {
    if (n == 0) return;
    float maxv = x[0];
    for (uint32_t i = 1; i < n; ++i) maxv = std::max(maxv, x[i]);
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - maxv);
        sum += x[i];
    }
    const float inv = sum > 0 ? static_cast<float>(1.0 / sum) : 0.0f;
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

std::string quant_summary(const gguf::File& f) {
    std::map<std::string, int> counts;
    for (const auto& t : f.tensors()) counts[gguf::tensor_type_name(t.type)]++;
    std::string out;
    bool first = true;
    for (const auto& kv : counts) {
        if (!first) out += " / ";
        out += kv.first;
        first = false;
    }
    return out;
}

}  // namespace

Json ModelInfo::to_json() const {
    Json j = Json::object();
    j["arch"] = arch;
    j["name"] = name;
    j["path"] = path;
    j["n_layer"] = n_layer;
    j["n_embd"] = n_embd;
    j["n_head"] = n_head;
    j["n_head_kv"] = n_head_kv;
    j["n_ff"] = n_ff;
    j["n_vocab"] = n_vocab;
    j["n_ctx_train"] = n_ctx_train;
    j["n_ctx_configured"] = n_ctx_configured;
    j["head_dim"] = head_dim;
    j["rope_theta"] = rope_theta;
    j["rope_scaling"] = rope_scaling;
    j["rms_eps"] = rms_eps;
    j["quantization"] = quantization;
    j["lora_path"] = lora_path;
    j["lora_name"] = lora_name;
    j["lora_tensors"] = static_cast<int64_t>(lora_tensors);
    j["lora_bytes"] = lora_bytes;
    j["weight_bytes"] = weight_bytes;
    j["tensor_bytes"] = tensor_bytes;
    j["kv_bytes"] = kv_bytes;
    j["scratch_bytes"] = scratch_bytes;
    j["bits_per_weight"] = bits_per_weight;
    j["chat_format"] = chat_format;
    Json warns = Json::array();
    for (const auto& w : warnings) warns.push_back(Json(w));
    j["warnings"] = warns;
    return j;
}

Json GenerationStats::to_json() const {
    Json j = Json::object();
    j["prompt_tokens"] = prompt_tokens;
    j["generated_tokens"] = generated_tokens;
    j["pp_time_s"] = pp_time_s;
    j["tg_time_s"] = tg_time_s;
    j["pp_tokens_per_s"] = prompt_tokens_per_s();
    j["tg_tokens_per_s"] = gen_tokens_per_s();
    j["peak_memory_bytes"] = peak_memory_bytes;
    j["context_full"] = context_full;
    j["cancelled"] = cancelled;
    return j;
}

Engine::~Engine() = default;

Result<std::unique_ptr<Engine>> Engine::load(const std::string& path, const Options& options,
                                             const HardwareProfile* hw) {
    const double t0 = Clock::monotonic_s();
    auto file = gguf::File::open(path);
    if (!file.ok()) return Result<std::unique_ptr<Engine>>::failure(file.status);

    auto engine = std::unique_ptr<Engine>(new Engine());
    engine->file_ = std::move(*file);

    std::string arch;
    if (!engine->file_.get_string("general.architecture", arch)) {
        return Result<std::unique_ptr<Engine>>::failure(Code::ParseError,
                                                        "gguf: general.architecture missing");
    }
    std::string name = path;
    engine->file_.get_string("general.name", name);

    // --- architecture support matrix -------------------------------------
    const bool is_llama = arch == "llama";
    const bool is_qwen2 = arch == "qwen2";
    const bool is_qwen3 = arch == "qwen3";
    if (!is_llama && !is_qwen2 && !is_qwen3) {
        return Result<std::unique_ptr<Engine>>::failure(
            Code::Unsupported, "architecture '" + arch +
                                   "' is not implemented (supported: llama, qwen2, qwen3)");
    }

    auto get_u32 = [&](const std::string& key, uint32_t fallback) -> uint32_t {
        uint64_t v = 0;
        if (engine->file_.get_uint(arch + "." + key, v) && v <= 0xFFFFFFFFull) return static_cast<uint32_t>(v);
        return fallback;
    };

    ModelInfo& info = engine->info_;
    info.arch = arch;
    info.name = name;
    info.path = path;
    info.n_layer = get_u32("block_count", 0);
    info.n_embd = get_u32("embedding_length", 0);
    info.n_head = get_u32("attention.head_count", 0);
    info.n_head_kv = get_u32("attention.head_count_kv", info.n_head);
    info.n_ff = get_u32("feed_forward_length", 0);
    info.n_ctx_train = get_u32("context_length", 2048);
    info.n_vocab = get_u32("vocab_size", 0);

    double dval = 0.0;
    if (engine->file_.get_float(arch + ".rope.freq_base", dval)) info.rope_theta = dval;
    if (engine->file_.get_float(arch + ".attention.layer_norm_rms_epsilon", dval)) info.rms_eps = dval;
    engine->file_.get_string(arch + ".rope.scaling.type", info.rope_scaling);
    if (engine->file_.get_float(arch + ".rope.scaling.factor", dval)) info.rope_factor = dval;
    if (engine->file_.get_float(arch + ".rope.scaling.low_freq_factor", dval)) info.rope_low_freq = dval;
    if (engine->file_.get_float(arch + ".rope.scaling.high_freq_factor", dval)) info.rope_high_freq = dval;
    info.rope_orig_ctx = get_u32("rope.scaling.original_context_length", info.n_ctx_train);
    info.head_dim = get_u32("attention.key_length", info.n_head ? info.n_embd / info.n_head : 0);
    info.n_rot = get_u32("rope.dimension_count", info.head_dim);

    if (info.n_layer == 0 || info.n_embd == 0 || info.n_head == 0 || info.n_ff == 0) {
        return Result<std::unique_ptr<Engine>>::failure(Code::ParseError,
                                                        "gguf: incomplete hyperparameters for arch " + arch);
    }
    if (info.n_head_kv == 0) info.n_head_kv = info.n_head;
    if (info.n_head % info.n_head_kv != 0) {
        return Result<std::unique_ptr<Engine>>::failure(Code::ParseError,
                                                        "gguf: head_count not divisible by head_count_kv");
    }
    if (info.n_embd != info.n_head * info.head_dim) {
        return Result<std::unique_ptr<Engine>>::failure(Code::ParseError,
                                                        "gguf: embedding_length does not match head dimensions");
    }
    if (info.n_rot > info.head_dim || (info.n_rot % 2) != 0) {
        return Result<std::unique_ptr<Engine>>::failure(Code::ParseError, "gguf: invalid rope.dimension_count");
    }

    auto tok = Tokenizer::from_gguf(engine->file_);
    if (!tok.ok()) return Result<std::unique_ptr<Engine>>::failure(tok.status);
    engine->tokenizer_ = std::move(*tok);
    if (info.n_vocab == 0) info.n_vocab = static_cast<uint32_t>(engine->tokenizer_.vocab_size());
    if (info.n_vocab != engine->tokenizer_.vocab_size()) {
        info.warnings.push_back("tokenizer vocab size differs from metadata; using tokenizer size");
        info.n_vocab = static_cast<uint32_t>(engine->tokenizer_.vocab_size());
    }
    engine->chat_template_ = ChatTemplate::detect(engine->tokenizer_, engine->tokenizer_.chat_template_source());
    info.chat_format = engine->chat_template_.name;

    if (!engine->file_.find_tensor("token_embd.weight")) {
        return Result<std::unique_ptr<Engine>>::failure(Code::ParseError, "gguf: token_embd.weight missing");
    }
    if (!engine->file_.find_tensor("output_norm.weight")) {
        return Result<std::unique_ptr<Engine>>::failure(Code::ParseError, "gguf: output_norm.weight missing");
    }
    info.tied_output = engine->file_.find_tensor("output.weight") == nullptr;
    if (info.tied_output) {
        info.warnings.push_back("output.weight missing: using tied token embeddings (llama.cpp behaviour)");
    }
    info.has_attention_bias = engine->file_.find_tensor("blk.0.attn_q.bias") != nullptr;
    info.qk_norm = engine->file_.find_tensor("blk.0.attn_q_norm.weight") != nullptr;

    // --- tensor loading into one aligned blob ----------------------------
    const auto& tensors = engine->file_.tensors();
    uint64_t total = 0;
    for (const auto& t : tensors) {
        if (!gguf::tensor_type_supported(t.type)) {
            return Result<std::unique_ptr<Engine>>::failure(
                Code::Unsupported, "tensor '" + t.name + "' uses unsupported type " +
                                       gguf::tensor_type_name(t.type) + " (re-quantise to Q8_0/Q4_K_M/Q6_K)");
        }
        total += align_up(t.bytes(), kAlignment);
    }
    info.tensor_bytes = engine->file_.total_tensor_bytes();
    info.weight_bytes = total;
    uint64_t total_elements = 0;
    for (const auto& t : tensors) total_elements += t.elements();
    info.bits_per_weight = total_elements > 0
                               ? static_cast<double>(info.tensor_bytes) * 8.0 / static_cast<double>(total_elements)
                               : 0.0;
    info.quantization = quant_summary(engine->file_);

    // --- optional CPU LoRA adapter ---------------------------------------
    std::unique_ptr<lora::Adapter> adapter;
    uint64_t lora_bytes = 0;
    if (!options.lora_path.empty()) {
        auto loaded = lora::load_for_arch(options.lora_path, info.arch);
        if (!loaded.ok()) return Result<std::unique_ptr<Engine>>::failure(loaded.status);
        adapter = std::make_unique<lora::Adapter>(std::move(*loaded));
        std::vector<lora::Pair> matched;
        for (auto& pair : adapter->pairs) {
            const gguf::TensorInfo* base = engine->file_.find_tensor(pair.base);
            if (!base || base->shape.size() != 2) {
                adapter->warnings.push_back("adapter tensor has no 2D base: " + pair.base);
                continue;
            }
            const uint64_t cols = base->shape[0];
            const uint64_t rows = base->shape[1];
            Status shaped = lora::bind_shape(pair, rows, cols);
            if (!shaped.ok()) {
                return Result<std::unique_ptr<Engine>>::failure(Code::Unsupported,
                                                                shaped.message + " (base " + pair.base + ")");
            }
            lora_bytes += rows * cols * sizeof(float);
            matched.push_back(std::move(pair));
        }
        if (matched.empty()) {
            return Result<std::unique_ptr<Engine>>::failure(Code::Unsupported,
                                                            "LoRA adapter matches no base tensor");
        }
        adapter->pairs = std::move(matched);
        adapter->override_bytes = lora_bytes;
        for (const auto& w : adapter->warnings) info.warnings.push_back(w);
        info.lora_path = adapter->path;
        info.lora_name = adapter->name.empty() ? fs::basename(adapter->path) : adapter->name;
        info.lora_bytes = lora_bytes;
        char lora_note[128];
        std::snprintf(lora_note, sizeof(lora_note), "LoRA: %zu tensors, %.1f MiB F32",
                      adapter->pairs.size(), static_cast<double>(lora_bytes) / (1024.0 * 1024.0));
        info.warnings.push_back(lora_note);
    }

    const uint64_t total_weights = total + lora_bytes;
    info.weight_bytes = total_weights;
    if (hw) {
        const uint64_t budget = usable_model_memory(*hw);
        if (budget > 0 && total_weights > budget) {
            char buf[256];
            std::snprintf(buf, sizeof(buf),
                          "model needs %.1f MiB but only %.1f MiB are usable on this hardware profile",
                          static_cast<double>(total_weights) / (1024.0 * 1024.0),
                          static_cast<double>(budget) / (1024.0 * 1024.0));
            return Result<std::unique_ptr<Engine>>::failure(Code::OutOfMemory, buf);
        }
    }

    uint32_t ctx = options.n_ctx;
    if (ctx == 0) ctx = std::min<uint32_t>(info.n_ctx_train, 2048);
    ctx = std::max<uint32_t>(ctx, 64);
    if (ctx > info.n_ctx_train) {
        info.warnings.push_back("requested context exceeds trained context; clamped");
        ctx = info.n_ctx_train;
    }
    info.n_ctx_configured = ctx;

    // KV cache: [layer][pos][kv_head][head_dim] for K and V, fp32.
    const uint64_t kv_per_token = static_cast<uint64_t>(info.n_layer) * 2ull * info.n_head_kv * info.head_dim * 4ull;
    info.kv_bytes = kv_per_token * ctx;
    const uint64_t scratch = static_cast<uint64_t>(info.n_embd * 4 + info.n_ff * 4 + info.head_dim * info.n_head * 8 +
                                                   info.n_vocab * 4 + ctx * 4) +
                             4ull * 1024 * 1024;
    info.scratch_bytes = scratch;

    engine->pool_.set_concurrency(options.n_threads);
    info.warnings.push_back("cpu threads: " + std::to_string(engine->pool_.concurrency()));

    if (!options.verbose) { /* loading logs at debug level only */ }
    TN_INFO("engine", "loading %s (%s, %s): %.1f MiB weights, %.1f MiB KV, ctx %u",
            path.c_str(), info.name.c_str(), info.quantization.c_str(),
            static_cast<double>(total_weights) / (1024.0 * 1024.0),
            static_cast<double>(info.kv_bytes) / (1024.0 * 1024.0), ctx);

    // Allocate the weight blob.
    const uint64_t total_with_pad = total + 4096;
    if (total_with_pad > static_cast<uint64_t>(SIZE_MAX)) {
        return Result<std::unique_ptr<Engine>>::failure(Code::OutOfMemory, "model too large for this address space");
    }
    engine->blob_.resize(static_cast<size_t>(total_with_pad));
    engine->tensor_offsets_.resize(tensors.size(), 0);

    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (offset + t.bytes() > engine->blob_.size()) {
            return Result<std::unique_ptr<Engine>>::failure(Code::Internal, "weight blob overflow");
        }
        Status st = engine->file_.read_tensor(t, engine->blob_.data() + offset);
        if (!st.ok()) {
            return Result<std::unique_ptr<Engine>>::failure(Code::IoError,
                                                            "reading tensor " + t.name + ": " + st.message);
        }
        engine->tensor_offsets_[i] = offset;
        offset += align_up(t.bytes(), kAlignment);
    }

    // Apply LoRA deltas after the base weights are in memory. Each adapted
    // tensor becomes an F32 override; the quantised original stays untouched.
    if (adapter) {
        engine->lora_scale_ = adapter->scale() * options.lora_strength;
        for (const auto& pair : adapter->pairs) {
            const gguf::TensorInfo* base = engine->file_.find_tensor(pair.base);
            if (!base) continue;
            size_t index = 0;
            bool found = false;
            for (size_t i = 0; i < tensors.size(); ++i) {
                if (tensors[i].name == pair.base) { index = i; found = true; break; }
            }
            if (!found) continue;
            const uint64_t cols = base->shape[0];
            const uint64_t rows = base->shape[1];
            const uint64_t row_bytes = quant::row_bytes(base->type, cols);
            if (row_bytes == 0) {
                return Result<std::unique_ptr<Engine>>::failure(Code::Unsupported,
                                                                "LoRA base row width unsupported: " + pair.base);
            }
            std::vector<float> weights(static_cast<size_t>(rows * cols), 0.0f);
            const uint8_t* src = engine->blob_.data() + engine->tensor_offsets_[index];
            for (uint64_t r = 0; r < rows; ++r) {
                quant::dequantize_row(base->type, src + r * row_bytes,
                                      weights.data() + static_cast<size_t>(r * cols),
                                      static_cast<uint64_t>(cols));
            }
            std::vector<float> adapted = lora::apply(pair, weights.data(), rows, cols, engine->lora_scale_);
            float max_delta = 0.0f;
            for (size_t k = 0; k < adapted.size(); ++k) {
                max_delta = std::max(max_delta, std::fabs(adapted[k] - weights[k]));
            }
            std::fprintf(stderr, "[lora-engine] rank=%u scale=%f max_delta=%f\n", pair.rank,
                         static_cast<double>(engine->lora_scale_), static_cast<double>(max_delta));
            engine->lora_overrides_[pair.base] = std::move(adapted);
        }
        info.lora_tensors = static_cast<uint32_t>(engine->lora_overrides_.size());
    }

    // Scratch buffers.
    const uint32_t hd = info.head_dim;
    engine->x_.assign(info.n_embd, 0.0f);
    engine->hb_.assign(info.n_embd, 0.0f);
    engine->hb2_.assign(std::max(info.n_embd, info.n_ff), 0.0f);
    engine->q_.assign(info.n_head * hd, 0.0f);
    engine->k_.assign(info.n_head_kv * hd, 0.0f);
    engine->v_.assign(info.n_head_kv * hd, 0.0f);
    engine->attn_out_.assign(info.n_head * hd, 0.0f);
    engine->gate_.assign(info.n_ff, 0.0f);
    engine->up_.assign(info.n_ff, 0.0f);
    engine->ff_.assign(info.n_ff, 0.0f);
    engine->attn_scores_.assign(ctx, 0.0f);
    engine->logits_.assign(info.n_vocab, 0.0f);
    engine->k_cache_.assign(static_cast<size_t>(kv_per_token / 8ull * ctx), 0.0f);
    engine->v_cache_.assign(static_cast<size_t>(kv_per_token / 8ull * ctx), 0.0f);

    // RoPE frequency table (optionally corrected for llama3 scaling).
    const uint32_t half = info.n_rot / 2;
    engine->rope_inv_freq_.resize(half);
    const double pi = 3.14159265358979323846;
    for (uint32_t i = 0; i < half; ++i) {
        const double exponent = static_cast<double>(2 * i) / static_cast<double>(info.n_rot);
        double freq = 1.0 / std::pow(info.rope_theta, exponent);
        if (info.rope_scaling == "linear" || info.rope_scaling == "llama3") {
            if (info.rope_scaling == "linear") {
                freq /= info.rope_factor;
            } else {
                // Meta's llama3 frequency correction (HF transformers reference).
                const double wavelength = 2.0 * pi / freq;
                const double low_wavelen = static_cast<double>(info.rope_orig_ctx) / info.rope_low_freq;
                const double high_wavelen = static_cast<double>(info.rope_orig_ctx) / info.rope_high_freq;
                const double scaled = freq / info.rope_factor;
                if (wavelength > low_wavelen) {
                    freq = scaled;
                } else if (wavelength >= high_wavelen && wavelength <= low_wavelen) {
                    const double smooth = (static_cast<double>(info.rope_orig_ctx) / wavelength - info.rope_low_freq) /
                                          (info.rope_high_freq - info.rope_low_freq);
                    freq = (1.0 - smooth) * scaled + smooth * freq;
                }
            }
        } else if (info.rope_scaling != "none" && !info.rope_scaling.empty()) {
            info.warnings.push_back("rope scaling '" + info.rope_scaling +
                                    "' is not implemented; using unscaled frequencies");
        }
        engine->rope_inv_freq_[i] = static_cast<float>(freq);
    }

    Status bind = engine->bind_tensors();
    if (!bind.ok()) return Result<std::unique_ptr<Engine>>::failure(bind);

    const double t1 = Clock::monotonic_s();
    TN_INFO("engine", "model ready in %.2fs (%s kernel)", t1 - t0, quant::active_kernel_isa());
    info.warnings.push_back(std::string("kernel: ") + quant::active_kernel_isa());
    return Result<std::unique_ptr<Engine>>::success(std::move(engine));
}

Engine::TensorRef Engine::bind(const std::string& name, uint64_t rows, uint64_t cols, bool required) {
    TensorRef ref;
    auto override_it = lora_overrides_.find(name);
    if (override_it != lora_overrides_.end()) {
        if (name == "blk.0.attn_q.weight") {
            std::fprintf(stderr, "[lora-bind] override %s type=F32 first=%f\n", name.c_str(),
                         static_cast<double>(override_it->second[0]));
        }
        ref.type = gguf::TensorType::F32;
        ref.rows = rows;
        ref.cols = cols;
        ref.data = reinterpret_cast<const uint8_t*>(override_it->second.data());
        return ref;
    }
    for (size_t i = 0; i < file_.tensors().size(); ++i) {
        const auto& t = file_.tensors()[i];
        if (t.name != name) continue;
        ref.type = t.type;
        ref.rows = rows;
        ref.cols = cols;
        if (!gguf::tensor_type_supported(t.type)) {
            bind_error_ = true;
            bind_error_message_ = "tensor " + name + " has unsupported type " + gguf::tensor_type_name(t.type);
            return ref;
        }
        if (t.elements() != rows * cols) {
            bind_error_ = true;
            char buf[256];
            std::snprintf(buf, sizeof(buf), "tensor %s has %llu elements, expected %llu (%llu x %llu)", name.c_str(),
                          static_cast<unsigned long long>(t.elements()), static_cast<unsigned long long>(rows * cols),
                          static_cast<unsigned long long>(rows), static_cast<unsigned long long>(cols));
            bind_error_message_ = buf;
            return ref;
        }
        if (quant::row_bytes(t.type, cols) == 0) {
            bind_error_ = true;
            bind_error_message_ = "tensor " + name + " has unsupported row width";
            return ref;
        }
        ref.data = blob_.data() + tensor_offsets_[i];
        return ref;
    }
    if (required) {
        bind_error_ = true;
        bind_error_message_ = "required tensor missing: " + name;
    }
    return ref;
}

Status Engine::bind_tensors() {
    const ModelInfo& i = info_;
    const uint64_t qd = static_cast<uint64_t>(i.n_head) * i.head_dim;
    const uint64_t kd = static_cast<uint64_t>(i.n_head_kv) * i.head_dim;
    tok_embd_ = bind("token_embd.weight", i.n_vocab, i.n_embd, true);
    out_norm_ = bind("output_norm.weight", 1, i.n_embd, true);
    out_weight_ = bind("output.weight", i.n_vocab, i.n_embd, false);
    if (!out_weight_.present()) out_weight_ = tok_embd_;
    layers_.resize(i.n_layer);
    for (uint32_t l = 0; l < i.n_layer; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        Layer& layer = layers_[l];
        layer.attn_norm = bind(p + "attn_norm.weight", 1, i.n_embd, true);
        layer.attn_q = bind(p + "attn_q.weight", qd, i.n_embd, true);
        layer.attn_k = bind(p + "attn_k.weight", kd, i.n_embd, true);
        layer.attn_v = bind(p + "attn_v.weight", kd, i.n_embd, true);
        layer.attn_out = bind(p + "attn_output.weight", i.n_embd, qd, true);
        layer.ffn_norm = bind(p + "ffn_norm.weight", 1, i.n_embd, true);
        layer.ffn_gate = bind(p + "ffn_gate.weight", i.n_ff, i.n_embd, true);
        layer.ffn_up = bind(p + "ffn_up.weight", i.n_ff, i.n_embd, true);
        layer.ffn_down = bind(p + "ffn_down.weight", i.n_embd, i.n_ff, true);
        if (i.has_attention_bias) {
            layer.attn_q_bias = bind(p + "attn_q.bias", 1, qd, false);
            layer.attn_k_bias = bind(p + "attn_k.bias", 1, kd, false);
            layer.attn_v_bias = bind(p + "attn_v.bias", 1, kd, false);
        }
        if (i.qk_norm) {
            layer.q_norm = bind(p + "attn_q_norm.weight", 1, i.head_dim, false);
            layer.k_norm = bind(p + "attn_k_norm.weight", 1, i.head_dim, false);
        }
        if (bind_error_) return Status(Code::Unsupported, bind_error_message_);
    }
    if (bind_error_) return Status(Code::Unsupported, bind_error_message_);
    return Status::success();
}

uint64_t Engine::memory_bytes() const {
    return info_.weight_bytes + info_.kv_bytes + info_.scratch_bytes + info_.n_vocab * sizeof(int32_t);
}

void Engine::reset() {
    pos_ = 0;
    clear_cancel();
}

void Engine::cancel() { cancel_.store(true); }

void Engine::matvec(const TensorRef& w, const float* x, float* y, const char* what) const {
    if (!w.present()) {
        std::fill(y, y + w.rows, 0.0f);
        return;
    }
    if (!quant::matvec_parallel(pool_, w.type, w.data, x, y, w.rows, w.cols)) {
        TN_ERROR("engine", "matvec failed for %s (type %s)", what, gguf::tensor_type_name(w.type));
        std::fill(y, y + w.rows, 0.0f);
    }
}

VoidResult Engine::embed_row(int32_t token, float* out) const {
    if (token < 0 || static_cast<uint32_t>(token) >= info_.n_vocab) {
        return fail(Code::InvalidArgument, "token id out of range");
    }
    const uint64_t rb = quant::row_bytes(tok_embd_.type, info_.n_embd);
    if (rb == 0) return fail(Code::Unsupported, "embedding type unsupported");
    const uint8_t* row = tok_embd_.data + static_cast<uint64_t>(token) * rb;
    quant::dequantize_row(tok_embd_.type, row, out, info_.n_embd);
    return ok();
}

void Engine::rmsnorm(const float* x, const float* w, float* out, uint32_t n) const {
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
    const float scale = static_cast<float>(1.0 / std::sqrt(sum / n + info_.rms_eps));
    for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * scale * w[i];
}

void Engine::rope(float* q, float* k, uint32_t pos) const {
    const uint32_t half = info_.n_rot / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const float freq = rope_inv_freq_[i];
        const float val = static_cast<float>(pos) * freq;
        const float c = std::cos(val);
        const float s = std::sin(val);
        // q
        for (uint32_t h = 0; h < info_.n_head; ++h) {
            float* v = q + static_cast<uint64_t>(h) * info_.head_dim + 2 * i;
            const float x0 = v[0], x1 = v[1];
            v[0] = x0 * c - x1 * s;
            v[1] = x0 * s + x1 * c;
        }
        for (uint32_t h = 0; h < info_.n_head_kv; ++h) {
            float* v = k + static_cast<uint64_t>(h) * info_.head_dim + 2 * i;
            const float x0 = v[0], x1 = v[1];
            v[0] = x0 * c - x1 * s;
            v[1] = x0 * s + x1 * c;
        }
    }
}

void Engine::attention(uint32_t layer, const float* q, float* out, uint32_t n_past) const {
    const uint32_t hd = info_.head_dim;
    const uint32_t group = info_.n_head / info_.n_head_kv;
    const uint64_t layer_stride = static_cast<uint64_t>(info_.n_ctx_configured) * info_.n_head_kv * hd;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const float* kbase = k_cache_.data() + static_cast<uint64_t>(layer) * layer_stride;
    const float* vbase = v_cache_.data() + static_cast<uint64_t>(layer) * layer_stride;
    const uint32_t n = n_past + 1;
    for (uint32_t h = 0; h < info_.n_head; ++h) {
        const uint32_t kvh = h / group;
        const float* qh = q + static_cast<uint64_t>(h) * hd;
        for (uint32_t p = 0; p < n; ++p) {
            const float* kh = kbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd;
            float dot = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
            attn_scores_[p] = dot * scale;
        }
        softmax_inplace(attn_scores_.data(), n);
        float* oh = out + static_cast<uint64_t>(h) * hd;
        for (uint32_t d = 0; d < hd; ++d) oh[d] = 0.0f;
        for (uint32_t p = 0; p < n; ++p) {
            const float w = attn_scores_[p];
            if (w == 0.0f) continue;
            const float* vh = vbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd;
            for (uint32_t d = 0; d < hd; ++d) oh[d] += w * vh[d];
        }
    }
}

VoidResult Engine::eval(const std::vector<int32_t>& tokens, uint32_t start_pos, const CancelFn& should_cancel) {
    if (tokens.empty()) return fail(Code::InvalidArgument, "empty token batch");
    if (start_pos + tokens.size() > info_.n_ctx_configured) {
        return fail(Code::Exhausted, "context window full");
    }
    const uint32_t n_embd = info_.n_embd;
    const uint32_t hd = info_.head_dim;
    const uint64_t k_layer_stride =
        static_cast<uint64_t>(info_.n_ctx_configured) * info_.n_head_kv * hd;
    const uint64_t kv_head_stride = hd;

    if (!layers_.empty() && layers_[0].attn_q.present()) {
        std::fprintf(stderr, "[eval] lora=%u qtype=%d q0=%f ptr=%p\n", info_.lora_tensors,
                     static_cast<int>(layers_[0].attn_q.type),
                     static_cast<double>(reinterpret_cast<const float*>(layers_[0].attn_q.data)[0]),
                     static_cast<const void*>(layers_[0].attn_q.data));
    }
    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        // Checked per token so that prompt processing is cancellable too; without
        // this, B did nothing until prefill finished.
        if (cancel_.load(std::memory_order_relaxed) || (should_cancel && should_cancel())) {
            return fail(Code::Cancelled, "generation cancelled during prompt processing");
        }
        const uint32_t pos = start_pos + static_cast<uint32_t>(ti);
        auto st = embed_row(tokens[ti], x_.data());
        if (!st.ok()) return VoidResult::failure(st.status);
        for (uint32_t l = 0; l < info_.n_layer; ++l) {
            const Layer& layer = layers_[l];
            // --- attention block
            rmsnorm(x_.data(), reinterpret_cast<const float*>(layer.attn_norm.data), hb_.data(), n_embd);
            matvec(layer.attn_q, hb_.data(), q_.data(), "attn_q");
            matvec(layer.attn_k, hb_.data(), k_.data(), "attn_k");
            matvec(layer.attn_v, hb_.data(), v_.data(), "attn_v");
            if (layer.attn_q_bias.present()) {
                const float* b = reinterpret_cast<const float*>(layer.attn_q_bias.data);
                for (uint32_t i = 0; i < info_.n_head * hd; ++i) q_[i] += b[i];
            }
            if (layer.attn_k_bias.present()) {
                const float* b = reinterpret_cast<const float*>(layer.attn_k_bias.data);
                for (uint32_t i = 0; i < info_.n_head_kv * hd; ++i) k_[i] += b[i];
            }
            if (layer.attn_v_bias.present()) {
                const float* b = reinterpret_cast<const float*>(layer.attn_v_bias.data);
                for (uint32_t i = 0; i < info_.n_head_kv * hd; ++i) v_[i] += b[i];
            }
            // per-head RMSNorm (Qwen3)
            if (layer.q_norm.present()) {
                const float* w = reinterpret_cast<const float*>(layer.q_norm.data);
                for (uint32_t h = 0; h < info_.n_head; ++h) rmsnorm(q_.data() + h * hd, w, q_.data() + h * hd, hd);
            }
            if (layer.k_norm.present()) {
                const float* w = reinterpret_cast<const float*>(layer.k_norm.data);
                for (uint32_t h = 0; h < info_.n_head_kv; ++h) rmsnorm(k_.data() + h * hd, w, k_.data() + h * hd, hd);
            }
            rope(q_.data(), k_.data(), pos);
            // store K/V for this position
            float* kdest = k_cache_.data() + static_cast<uint64_t>(l) * k_layer_stride +
                           static_cast<uint64_t>(pos) * info_.n_head_kv * kv_head_stride;
            float* vdest = v_cache_.data() + static_cast<uint64_t>(l) * k_layer_stride +
                           static_cast<uint64_t>(pos) * info_.n_head_kv * kv_head_stride;
            std::memcpy(kdest, k_.data(), sizeof(float) * info_.n_head_kv * hd);
            std::memcpy(vdest, v_.data(), sizeof(float) * info_.n_head_kv * hd);

            attention(l, q_.data(), attn_out_.data(), pos);
            matvec(layer.attn_out, attn_out_.data(), hb2_.data(), "attn_output");
            for (uint32_t i = 0; i < n_embd; ++i) x_[i] += hb2_[i];

            // --- feed forward (SwiGLU)
            rmsnorm(x_.data(), reinterpret_cast<const float*>(layer.ffn_norm.data), hb_.data(), n_embd);
            matvec(layer.ffn_gate, hb_.data(), gate_.data(), "ffn_gate");
            matvec(layer.ffn_up, hb_.data(), up_.data(), "ffn_up");
            for (uint32_t i = 0; i < info_.n_ff; ++i) ff_[i] = silu(gate_[i]) * up_[i];
            matvec(layer.ffn_down, ff_.data(), hb2_.data(), "ffn_down");
            for (uint32_t i = 0; i < n_embd; ++i) x_[i] += hb2_[i];
        }
        // --- final norm + output projection (only for the last token of a batch)
        if (ti + 1 == tokens.size()) {
            rmsnorm(x_.data(), reinterpret_cast<const float*>(out_norm_.data), hb_.data(), n_embd);
            matvec(out_weight_, hb_.data(), logits_.data(), "output");
        }
    }
    pos_ = start_pos + static_cast<uint32_t>(tokens.size());
    return ok();
}

Result<std::vector<float>> Engine::logits_for(const std::vector<int32_t>& tokens) {
    reset();
    auto st = eval(tokens, 0);
    if (!st.ok()) return Result<std::vector<float>>::failure(st.status);
    return Result<std::vector<float>>::success(logits_);
}

int32_t Engine::select_token(const GenerationParams& params, const std::vector<int32_t>& recent) const {
    const uint32_t n = static_cast<uint32_t>(logits_.size());
    if (n == 0) return -1;
    std::vector<float> scores(n);
    std::memcpy(scores.data(), logits_.data(), sizeof(float) * n);
    // Repetition penalty (llama.cpp semantics: divide positive, multiply negative).
    if (params.repeat_penalty != 1.0f && params.repeat_last_n > 0 && !recent.empty()) {
        const size_t start = recent.size() > static_cast<size_t>(params.repeat_last_n)
                                 ? recent.size() - static_cast<size_t>(params.repeat_last_n)
                                 : 0;
        for (size_t i = start; i < recent.size(); ++i) {
            const int32_t id = recent[i];
            if (id < 0 || static_cast<uint32_t>(id) >= n) continue;
            float& s = scores[static_cast<size_t>(id)];
            if (s > 0)
                s /= params.repeat_penalty;
            else
                s *= params.repeat_penalty;
        }
    }
    if (params.temperature <= 0.0f) {
        return static_cast<int32_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
    }
    const float inv_temp = 1.0f / params.temperature;
    for (uint32_t i = 0; i < n; ++i) scores[i] *= inv_temp;
    // Softmax
    float maxv = scores[0];
    for (uint32_t i = 1; i < n; ++i) maxv = std::max(maxv, scores[i]);
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        scores[i] = std::exp(scores[i] - maxv);
        sum += scores[i];
    }
    if (sum <= 0.0) return 0;
    const float inv_sum = static_cast<float>(1.0 / sum);
    for (uint32_t i = 0; i < n; ++i) scores[i] *= inv_sum;

    // top-k
    std::vector<uint32_t> idx(n);
    std::iota(idx.begin(), idx.end(), 0u);
    int32_t k = params.top_k > 0 ? params.top_k : 64;
    if (static_cast<uint32_t>(k) < n) {
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
        idx.resize(static_cast<size_t>(k));
    }
    // min-p
    if (params.min_p > 0.0f) {
        const float threshold = scores[idx[0]] * params.min_p;
        size_t keep = 0;
        while (keep < idx.size() && scores[idx[keep]] >= threshold) ++keep;
        idx.resize(std::max<size_t>(keep, 1));
    }
    // top-p
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double cumulative = 0.0;
        size_t keep = 0;
        for (; keep < idx.size(); ++keep) {
            cumulative += scores[idx[keep]];
            if (cumulative >= params.top_p) {
                ++keep;
                break;
            }
        }
        idx.resize(std::max<size_t>(keep, 1));
    }
    double total = 0.0;
    for (uint32_t id : idx) total += scores[id];
    if (total <= 0.0) return static_cast<int32_t>(idx[0]);
    std::uniform_real_distribution<double> dist(0.0, total);
    double pick = dist(rng_);
    for (uint32_t id : idx) {
        pick -= scores[id];
        if (pick <= 0.0) return static_cast<int32_t>(id);
    }
    return static_cast<int32_t>(idx.back());
}

Result<GenerationStats> Engine::generate_ids(const std::vector<int32_t>& prompt, const GenerationParams& params,
                                             const TokenCallback& on_token, const CancelFn& should_cancel) {
    GenerationStats stats;
    stats.peak_memory_bytes = memory_bytes();
    if (prompt.empty()) return Result<GenerationStats>::failure(Code::InvalidArgument, "empty prompt");
    if (prompt.size() >= info_.n_ctx_configured) {
        return Result<GenerationStats>::failure(Code::Exhausted,
                                                "prompt does not fit into the configured context window");
    }
    reset();
    if (params.seed != 0) {
        rng_.seed(params.seed);
    } else {
        rng_.seed(std::random_device{}());
    }
    std::vector<int32_t> recent;
    recent.reserve(prompt.size() + static_cast<size_t>(params.max_tokens));

    const double t0 = Clock::monotonic_s();
    auto st = eval(prompt, 0, should_cancel);
    if (!st.ok() && st.status.code == Code::Cancelled) {
        stats.cancelled = true;
        clear_cancel();
        return Result<GenerationStats>::success(stats);
    }
    if (!st.ok()) return Result<GenerationStats>::failure(st.status);
    const double t1 = Clock::monotonic_s();
    stats.prompt_tokens = static_cast<uint32_t>(prompt.size());
    stats.pp_time_s = t1 - t0;
    recent.insert(recent.end(), prompt.begin(), prompt.end());

    std::string pending_text;
    int32_t next = -1;
    double gen_start = Clock::monotonic_s();
    for (int32_t produced = 0; produced < params.max_tokens; ++produced) {
        if (cancel_.load(std::memory_order_relaxed) || (should_cancel && should_cancel())) {
            stats.cancelled = true;
            clear_cancel();
            break;
        }
        next = select_token(params, recent);
        if (next < 0) break;
        // Stop conditions
        bool stop = false;
        for (int32_t stop_id : chat_template_.stop_tokens) {
            if (next == stop_id) stop = true;
        }
        if (stop) break;
        const std::string piece = tokenizer_.decode(next);
        // Stop strings
        pending_text += piece;
        for (const auto& s : params.stop_strings) {
            if (!s.empty() && pending_text.find(s) != std::string::npos) {
                stop = true;
                break;
            }
        }
        if (stop) break;
        recent.push_back(next);
        ++stats.generated_tokens;
        if (on_token && !on_token(next, piece)) break;
        if (pos_ + 1 >= info_.n_ctx_configured) {
            stats.context_full = true;
            break;
        }
        const double g0 = Clock::monotonic_s();
        auto est = eval({next}, pos_);
        if (!est.ok()) {
            if (est.status.code == Code::Exhausted) {
                stats.context_full = true;
                break;
            }
            return Result<GenerationStats>::failure(est.status);
        }
        stats.tg_time_s += Clock::monotonic_s() - g0;
    }
    (void)gen_start;
    TN_DEBUG("engine", "generated %u tokens in %.2fs (%.2f tok/s), prompt %u in %.2fs (%.2f tok/s)",
             stats.generated_tokens, stats.tg_time_s, stats.gen_tokens_per_s(), stats.prompt_tokens, stats.pp_time_s,
             stats.prompt_tokens_per_s());
    return Result<GenerationStats>::success(stats);
}

Result<GenerationStats> Engine::generate_text(const std::string& prompt, const GenerationParams& params,
                                              const TokenCallback& on_token, bool add_special,
                                              const CancelFn& should_cancel) {
    const auto ids = tokenizer_.encode(prompt, add_special);
    if (ids.empty()) return Result<GenerationStats>::failure(Code::InvalidArgument, "prompt tokenised to nothing");
    return generate_ids(ids, params, on_token, should_cancel);
}

}  // namespace tn
