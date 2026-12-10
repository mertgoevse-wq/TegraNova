// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/engine.hpp"
#include "tn/rope.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>

#include "tn/cpu_plan.hpp"
#include "tn/json.hpp"
#include "tn/log.hpp"
#include "tn/lora.hpp"
#include "tn/memory.hpp"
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

float gelu_tanh(float x) {
    constexpr float kSqrt2OverPi = 0.7978845608f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + 0.044715f * x * x * x)));
}

float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }

int parse_blk_layer_index(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return -1;
    int val = 0;
    for (size_t i = 4; i < dot; ++i) {
        unsigned char c = static_cast<unsigned char>(name[i]);
        if (!std::isdigit(c)) return -1;
        val = val * 10 + (c - '0');
    }
    return val;
}

std::string layer_suffix(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return {};
    size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return {};
    return name.substr(dot + 1);
}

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

const char* kv_quant_name(KvQuant q) {
    switch (q) {
        case KvQuant::Fp32: return "fp32";
        case KvQuant::Fp16: return "fp16";
        case KvQuant::Q8_0: return "q8_0";
        case KvQuant::Q4_0: return "q4_0";
    }
    return "fp32";
}

KvQuant parse_kv_quant(const std::string& s) {
    std::string l = s;
    for (char& ch : l) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (l == "fp16" || l == "f16" || l == "16") return KvQuant::Fp16;
    if (l == "q8_0" || l == "q8" || l == "int8" || l == "8") return KvQuant::Q8_0;
    if (l == "q4_0" || l == "q4" || l == "int4" || l == "4") return KvQuant::Q4_0;
    return KvQuant::Fp32;
}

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
    j["kv_quant"] = kv_quant_name(kv_quant);
    j["resident_layers"] = resident_layers;
    j["streamed_layers"] = streamed_layers;
    j["stream_buffer_bytes"] = stream_buffer_bytes;
    j["expert_count"] = expert_count;
    j["expert_used_count"] = expert_used_count;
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
    j["layers_streamed"] = layers_streamed;
    j["streamed_bytes"] = streamed_bytes;
    j["gpu_matvec_calls"] = gpu_matvec_calls;
    j["cpu_matvec_calls"] = cpu_matvec_calls;
    j["speculative_accepted"] = speculative_accepted;
    j["context_full"] = context_full;
    j["cancelled"] = cancelled;
    return j;
}

bool is_supported_llm_arch(const std::string& arch) {
    return arch == "llama" || arch == "qwen2" || arch == "qwen3" || arch == "mistral" ||
           arch == "gemma" || arch == "gemma2" || arch == "phi3" || arch == "internlm2" ||
           arch == "granite" || arch == "qwen2moe" || arch == "qwen3moe" || arch == "mixtral";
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
    if (!is_supported_llm_arch(arch)) {
        return Result<std::unique_ptr<Engine>>::failure(
            Code::Unsupported,
            "architecture '" + arch +
                "' is not implemented (supported: llama, qwen2, qwen3, mistral, gemma, gemma2, phi3, internlm2, granite, qwen2moe, qwen3moe, mixtral)");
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
    info.expert_count = get_u32("expert_count", 0);
    info.expert_used_count = get_u32("expert_used_count", info.expert_count > 0 ? 2u : 0u);
    info.n_ff_exp = get_u32("expert_feed_forward_length", info.n_ff);
    info.n_ff_shexp = get_u32("expert_shared_feed_forward_length", info.n_ff_exp);
    if (info.n_ff == 0 && info.n_ff_exp > 0) info.n_ff = info.n_ff_exp;
    if (info.expert_count > 0 && info.n_ff_exp == 0) info.n_ff_exp = info.n_ff;
    info.n_ctx_train = get_u32("context_length", 2048);
    info.n_vocab = get_u32("vocab_size", 0);

    double dval = 0.0;
    if (engine->file_.get_float(arch + ".rope.freq_base", dval)) info.rope_theta = dval;
    if (engine->file_.get_float(arch + ".attention.layer_norm_rms_epsilon", dval)) info.rms_eps = dval;
    if (engine->file_.get_float(arch + ".attn_logit_softcapping", dval) && dval > 0.0) {
        info.attn_logit_softcap = static_cast<float>(dval);
    }
    if (engine->file_.get_float(arch + ".final_logit_softcapping", dval) && dval > 0.0) {
        info.final_logit_softcap = static_cast<float>(dval);
    }
    info.norm_add_one = (arch == "gemma" || arch == "gemma2");
    info.use_gelu = (arch == "gemma" || arch == "gemma2");
    info.embd_scale = (arch == "gemma" || arch == "gemma2") ? std::sqrt(static_cast<float>(info.n_embd)) : 1.0f;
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
    uint64_t explicit_head_dim = 0;
    const bool explicit_width = engine->file_.get_uint(arch + ".attention.key_length", explicit_head_dim);
    const uint64_t attention_width = static_cast<uint64_t>(info.n_head) * info.head_dim;
    if (info.head_dim == 0 || info.head_dim > info.n_embd || attention_width > UINT32_MAX ||
        (explicit_width ? explicit_head_dim != info.head_dim : attention_width != info.n_embd)) {
        return Result<std::unique_ptr<Engine>>::failure(Code::ParseError,
                                                        "gguf: invalid attention head dimensions");
    }
    if (get_u32("attention.value_length", info.head_dim) != info.head_dim)
        return Result<std::unique_ptr<Engine>>::failure(Code::Unsupported,
                                                        "gguf: differing key/value head widths are unsupported");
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

    uint32_t ctx = options.n_ctx;
    if (ctx == 0) ctx = std::min<uint32_t>(info.n_ctx_train, 2048);
    ctx = std::max<uint32_t>(ctx, 64);
    if (ctx > info.n_ctx_train) {
        info.warnings.push_back("requested context exceeds trained context; clamped");
        ctx = info.n_ctx_train;
    }
    info.n_ctx_configured = ctx;
    info.kv_quant = options.kv_quant;
    engine->kv_quant_ = options.kv_quant;

    info.kv_bytes = kv_cache_bytes(info.n_layer, info.n_head_kv, info.head_dim, ctx, options.kv_quant);
    const uint64_t scratch = info.n_embd * 4ull + info.n_ff * 4ull + attention_width * 8ull +
                             info.n_vocab * 4ull + static_cast<uint64_t>(info.n_head) * ctx * 4ull +
                             4ull * 1024 * 1024;
    info.scratch_bytes = scratch;

    // Partition tensors into base weights vs per-layer weights for optional 3-tier AirLLM/FlexGen streaming.
    engine->layer_tensor_indices_.assign(info.n_layer, {});
    std::vector<int> tensor_layer(tensors.size(), -1);
    std::vector<uint64_t> layer_bytes(info.n_layer, 0);
    uint64_t base_blob_bytes = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const uint64_t aligned_sz = align_up(tensors[i].bytes(), kAlignment);
        const int lidx = parse_blk_layer_index(tensors[i].name);
        if (lidx >= 0 && static_cast<uint32_t>(lidx) < info.n_layer) {
            tensor_layer[i] = lidx;
            engine->layer_tensor_indices_[static_cast<size_t>(lidx)].push_back(i);
            layer_bytes[static_cast<size_t>(lidx)] += aligned_sz;
        } else {
            base_blob_bytes += aligned_sz;
        }
    }
    uint64_t max_layer_bytes = 0;
    for (uint64_t lb : layer_bytes) max_layer_bytes = std::max(max_layer_bytes, lb);

    uint32_t resident_layers = info.n_layer;
    if (options.allow_layer_streaming) {
        if (options.max_resident_layers > 0) {
            resident_layers = std::min(options.max_resident_layers, info.n_layer);
        } else if (hw) {
            const uint64_t budget = usable_model_memory(*hw);
            const uint64_t non_layer_need = base_blob_bytes + lora_bytes + info.kv_bytes + scratch;
            if (budget > 0 && non_layer_need + max_layer_bytes > budget) {
                char buf[256];
                std::snprintf(buf, sizeof(buf),
                              "streaming buffer + KV needs %.1f MiB but only %.1f MiB are usable",
                              static_cast<double>(non_layer_need + max_layer_bytes) / (1024.0 * 1024.0),
                              static_cast<double>(budget) / (1024.0 * 1024.0));
                return Result<std::unique_ptr<Engine>>::failure(Code::OutOfMemory, buf);
            }
            if (budget > 0) {
                uint64_t rem = budget - non_layer_need;
                uint64_t fit = 0;
                uint32_t fit_layers = 0;
                for (uint32_t l = 0; l < info.n_layer; ++l) {
                    if (fit + layer_bytes[l] <= rem) {
                        fit += layer_bytes[l];
                        ++fit_layers;
                    } else {
                        break;
                    }
                }
                if (fit_layers < info.n_layer) {
                    // Reserve 1 layer worth of RAM for the reusable disk-streaming buffer.
                    while (fit_layers > 0 && fit + max_layer_bytes > rem) {
                        --fit_layers;
                        fit -= layer_bytes[fit_layers];
                    }
                    resident_layers = fit_layers;
                }
            }
        } else {
            resident_layers = std::max<uint32_t>(1, info.n_layer / 2);
        }
    } else if (hw) {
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

    const bool layer_streaming = (resident_layers < info.n_layer);
    engine->layer_streaming_ = layer_streaming;
    engine->resident_layers_ = resident_layers;
    info.resident_layers = resident_layers;
    info.streamed_layers = info.n_layer - resident_layers;
    info.stream_buffer_bytes = layer_streaming ? (max_layer_bytes + 4096) : 0;

    engine->pool_.set_concurrency(options.n_threads);
    {
        // Helper workers (tokenizer, HTTP, file encodes) run on the slow cores
        // when the OS grants them, so they never steal cycles from the matvec
        // kernels on the fast cores.
        const unsigned helpers = options.n_helper_threads ? options.n_helper_threads
                                                         : plan_helper_workers(engine->pool_.topology(), "auto");
        engine->pool_.set_helper_workers(helpers);
        info.warnings.push_back("cpu topology: " + describe_topology(engine->pool_.topology()));
    }
    engine->gpu_layers_ = options.gpu_layers;
    engine->hybrid_gpu_split_ = options.hybrid_gpu_split;
    engine->ffn_sparsity_threshold_ = options.ffn_sparsity_threshold;
    engine->int8_activations_ = options.int8_activations;
    engine->matvec_accelerator_ = options.matvec_accelerator;
    info.warnings.push_back("cpu threads: " + std::to_string(engine->pool_.concurrency()));
    if (options.int8_activations) {
        info.warnings.push_back("activations: int8 q8 blocks (Q8_0/Q4_0/Q4_K weight rows)");
    }
    if (options.kv_quant != KvQuant::Fp32) {
        info.warnings.push_back(std::string("kv cache: ") + kv_quant_name(options.kv_quant));
    }
    if (layer_streaming) {
        info.warnings.push_back("layer streaming: " + std::to_string(resident_layers) + " RAM / " +
                                std::to_string(info.streamed_layers) + " disk");
    }

    if (!options.verbose) { /* loading logs at debug level only */ }
    TN_INFO("engine", "loading %s (%s, %s, kv=%s): %.1f MiB weights, %.1f MiB KV, %u/%u resident layers, ctx %u",
            path.c_str(), info.name.c_str(), info.quantization.c_str(), kv_quant_name(options.kv_quant),
            static_cast<double>(total_weights) / (1024.0 * 1024.0),
            static_cast<double>(info.kv_bytes) / (1024.0 * 1024.0), resident_layers, info.n_layer, ctx);

    // Allocate resident weight blob (only non-layer + resident layers) + single stream buffer if streaming.
    uint64_t resident_total = base_blob_bytes;
    for (uint32_t l = 0; l < resident_layers; ++l) resident_total += layer_bytes[l];
    const uint64_t total_with_pad = resident_total + 4096;
    if (total_with_pad > static_cast<uint64_t>(SIZE_MAX)) {
        return Result<std::unique_ptr<Engine>>::failure(Code::OutOfMemory, "model too large for this address space");
    }
    engine->blob_.resize(static_cast<size_t>(total_with_pad));
    engine->tensor_offsets_.resize(tensors.size(), 0);
    engine->tensor_resident_.assign(tensors.size(), 0);

    uint64_t offset = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const int lidx = tensor_layer[i];
        const bool is_resident = (lidx < 0) || (static_cast<uint32_t>(lidx) < resident_layers);
        if (!is_resident) continue;
        if (offset + t.bytes() > engine->blob_.size()) {
            return Result<std::unique_ptr<Engine>>::failure(Code::Internal, "weight blob overflow");
        }
        Status st = engine->file_.read_tensor(t, engine->blob_.data() + offset);
        if (!st.ok()) {
            return Result<std::unique_ptr<Engine>>::failure(Code::IoError,
                                                            "reading tensor " + t.name + ": " + st.message);
        }
        engine->tensor_offsets_[i] = offset;
        engine->tensor_resident_[i] = 1;
        offset += align_up(t.bytes(), kAlignment);
    }
    if (layer_streaming) {
        engine->stream_layer_buf_.resize(static_cast<size_t>(info.stream_buffer_bytes));
    }

    // Apply LoRA deltas after the base weights are in memory. Each adapted
    // tensor becomes an F32 override; the quantised original stays untouched.
    if (adapter) {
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
            std::vector<uint8_t> streamed_src;
            const uint8_t* src = nullptr;
            if (engine->tensor_resident_[index]) {
                src = engine->blob_.data() + engine->tensor_offsets_[index];
            } else {
                streamed_src.resize(static_cast<size_t>(base->bytes()));
                Status st = engine->file_.read_tensor(*base, streamed_src.data());
                if (!st.ok()) return Result<std::unique_ptr<Engine>>::failure(st);
                src = streamed_src.data();
            }
            for (uint64_t r = 0; r < rows; ++r) {
                quant::dequantize_row(base->type, src + r * row_bytes,
                                      weights.data() + static_cast<size_t>(r * cols),
                                      static_cast<uint64_t>(cols));
            }
            const float pair_scale = adapter->scale_for(pair) * options.lora_strength;
            lora::apply_inplace(pair, weights.data(), rows, cols, pair_scale);
            engine->lora_overrides_[pair.base] = std::move(weights);
        }
        info.lora_tensors = static_cast<uint32_t>(engine->lora_overrides_.size());
    }

    // Scratch buffers + selected KV cache precision.
    const uint32_t hd = info.head_dim;
    const uint32_t ff_scratch = std::max(info.n_ff, std::max(info.n_ff_exp, info.n_ff_shexp));
    engine->x_.assign(info.n_embd, 0.0f);
    engine->hb_.assign(info.n_embd, 0.0f);
    engine->hb2_.assign(std::max(info.n_embd, ff_scratch), 0.0f);
    engine->q_.assign(info.n_head * hd, 0.0f);
    engine->k_.assign(info.n_head_kv * hd, 0.0f);
    engine->v_.assign(info.n_head_kv * hd, 0.0f);
    engine->qkv_buf_.assign((info.n_head + 2u * info.n_head_kv) * hd, 0.0f);
    engine->attn_out_.assign(info.n_head * hd, 0.0f);
    engine->gate_.assign(ff_scratch, 0.0f);
    engine->up_.assign(ff_scratch, 0.0f);
    engine->ffn_gate_up_buf_.assign(static_cast<size_t>(ff_scratch) * 2u, 0.0f);
    engine->ff_.assign(ff_scratch, 0.0f);
    if (info.expert_count > 0) {
        engine->moe_router_logits_.assign(info.expert_count, 0.0f);
        engine->moe_acc_.assign(info.n_embd, 0.0f);
        engine->moe_sub_.assign(info.n_embd, 0.0f);
    }
    engine->prefill_batch_ = std::clamp(options.prefill_batch, 1u, 16u);
    // The accelerator hook works on one activation column, so batched prefill
    // would bypass it. Keep the token loop when an accelerator is installed.
    // Layers are bound later in load(); bind_tensors() clears this flag when a
    // model uses fused QKV or a fused gate+up projection.
    engine->batched_prefill_ok_ = info.expert_count == 0 && !options.matvec_accelerator;
    if (engine->batched_prefill_ok_ && engine->prefill_batch_ > 1) {
        const uint64_t attn_width = static_cast<uint64_t>(info.n_head) * hd;
        const uint64_t kv_width = static_cast<uint64_t>(info.n_head_kv) * hd;
        const size_t pb = engine->prefill_batch_;
        engine->pb_x_.assign(pb * info.n_embd, 0.0f);
        engine->pb_n_.assign(pb * std::max<uint64_t>({info.n_embd, attn_width, kv_width}), 0.0f);
        engine->pb_q_.assign(pb * attn_width, 0.0f);
        engine->pb_k_.assign(pb * kv_width, 0.0f);
        engine->pb_v_.assign(pb * kv_width, 0.0f);
        engine->pb_attn_.assign(pb * attn_width, 0.0f);
        engine->pb_gate_.assign(pb * ff_scratch, 0.0f);
        engine->pb_up_.assign(pb * ff_scratch, 0.0f);
        engine->pb_ff_.assign(pb * ff_scratch, 0.0f);
        info.warnings.push_back("prefill: batched projections, " + std::to_string(pb) + " tokens per tile");
    } else {
        engine->prefill_batch_ = 1;
    }
    engine->sample_scores_.assign(info.n_vocab, 0.0f);
    engine->sample_idx_.assign(info.n_vocab, 0u);
    if (info.expert_count > 0) engine->moe_used_.assign(info.expert_count, 0u);
    // int8 activation scratch covers every matvec input width in the model.
    const uint64_t int8_cols = std::max<uint64_t>({static_cast<uint64_t>(info.n_embd),
                                                   static_cast<uint64_t>(ff_scratch),
                                                   static_cast<uint64_t>(info.n_head) * hd,
                                                   static_cast<uint64_t>(info.n_head_kv) * hd});
    engine->act_q8_.assign(static_cast<size_t>(int8_cols), 0);
    engine->act_q8_scale_.assign(static_cast<size_t>(int8_cols / quant::kActivationBlock + 1), 0.0f);
    engine->logits_.assign(info.n_vocab, 0.0f);
    const size_t kv_elems = static_cast<size_t>(info.n_layer) * ctx * info.n_head_kv * hd;
    const size_t kv_heads_total = static_cast<size_t>(info.n_layer) * ctx * info.n_head_kv;
    if (options.kv_quant == KvQuant::Fp16) {
        engine->k_cache_f16_.assign(kv_elems, 0u);
        engine->v_cache_f16_.assign(kv_elems, 0u);
    } else if (options.kv_quant == KvQuant::Q8_0) {
        engine->k_cache_q8_.assign(kv_elems, 0);
        engine->v_cache_q8_.assign(kv_elems, 0);
        engine->k_scale_q8_.assign(kv_heads_total, 1.0f);
        engine->v_scale_q8_.assign(kv_heads_total, 1.0f);
    } else if (options.kv_quant == KvQuant::Q4_0) {
        const size_t packed_elems = static_cast<size_t>(info.n_layer) * ctx * info.n_head_kv * ((hd + 1u) / 2u);
        engine->k_cache_q4_.assign(packed_elems, 0x88u);
        engine->v_cache_q4_.assign(packed_elems, 0x88u);
        engine->k_scale_q4_.assign(kv_heads_total, 1.0f);
        engine->v_scale_q4_.assign(kv_heads_total, 1.0f);
    } else {
        engine->k_cache_.assign(kv_elems, 0.0f);
        engine->v_cache_.assign(kv_elems, 0.0f);
    }

    // RoPE frequency table (optionally corrected for llama3 scaling).
    engine->split_rope_pairs_ =
        (arch == "qwen2" || arch == "qwen3" || arch == "qwen2moe" || arch == "qwen3moe" ||
         arch == "gemma" || arch == "gemma2" || arch == "phi3" || arch == "granite");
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
        ref.data = tensor_resident_[i] ? (blob_.data() + tensor_offsets_[i]) : nullptr;
        return ref;
    }
    if (required) {
        bind_error_ = true;
        bind_error_message_ = "required tensor missing: " + name;
    }
    return ref;
}

Engine::TensorRef Engine::bind_exps(const std::string& name, uint32_t n_exp, uint64_t rows, uint64_t cols) {
    TensorRef ref;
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
        const uint64_t expected = static_cast<uint64_t>(n_exp) * rows * cols;
        if (t.elements() != expected) {
            bind_error_ = true;
            char buf[256];
            std::snprintf(buf, sizeof(buf), "tensor %s has %llu elements, expected %llu (%u x %llu x %llu)",
                          name.c_str(), static_cast<unsigned long long>(t.elements()),
                          static_cast<unsigned long long>(expected), n_exp,
                          static_cast<unsigned long long>(rows), static_cast<unsigned long long>(cols));
            bind_error_message_ = buf;
            return ref;
        }
        if (quant::row_bytes(t.type, cols) == 0) {
            bind_error_ = true;
            bind_error_message_ = "tensor " + name + " has unsupported row width";
            return ref;
        }
        ref.data = tensor_resident_[i] ? (blob_.data() + tensor_offsets_[i]) : nullptr;
        return ref;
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
        if (file_.find_tensor(p + "attn_q.weight")) {
            layer.attn_q = bind(p + "attn_q.weight", qd, i.n_embd, true);
            layer.attn_k = bind(p + "attn_k.weight", kd, i.n_embd, true);
            layer.attn_v = bind(p + "attn_v.weight", kd, i.n_embd, true);
        } else {
            layer.attn_qkv = bind(p + "attn_qkv.weight", qd + 2u * kd, i.n_embd, true);
            layer.attn_qkv_bias = bind(p + "attn_qkv.bias", 1, qd + 2u * kd, false);
        }
        layer.attn_out = bind(p + "attn_output.weight", i.n_embd, qd, true);
        layer.post_attn_norm = bind(p + "post_attention_norm.weight", 1, i.n_embd, false);
        layer.ffn_norm = bind(p + "ffn_norm.weight", 1, i.n_embd, true);
        layer.post_ffn_norm = bind(p + "post_ffw_norm.weight", 1, i.n_embd, false);

        if (i.expert_count > 0) {
            layer.ffn_gate_inp = bind(p + "ffn_gate_inp.weight", i.expert_count, i.n_embd, true);
            layer.ffn_gate_exps = bind_exps(p + "ffn_gate_exps.weight", i.expert_count, i.n_ff_exp, i.n_embd);
            layer.ffn_up_exps = bind_exps(p + "ffn_up_exps.weight", i.expert_count, i.n_ff_exp, i.n_embd);
            layer.ffn_down_exps = bind_exps(p + "ffn_down_exps.weight", i.expert_count, i.n_embd, i.n_ff_exp);
            if (!file_.find_tensor(p + "ffn_gate_exps.weight")) {
                layer.ffn_gate_exp_list.resize(i.expert_count);
                layer.ffn_up_exp_list.resize(i.expert_count);
                layer.ffn_down_exp_list.resize(i.expert_count);
                for (uint32_t e = 0; e < i.expert_count; ++e) {
                    const std::string es = "." + std::to_string(e) + ".weight";
                    layer.ffn_gate_exp_list[e] = bind(p + "ffn_gate" + es, i.n_ff_exp, i.n_embd, true);
                    layer.ffn_up_exp_list[e] = bind(p + "ffn_up" + es, i.n_ff_exp, i.n_embd, true);
                    layer.ffn_down_exp_list[e] = bind(p + "ffn_down" + es, i.n_embd, i.n_ff_exp, true);
                }
            }
            if (file_.find_tensor(p + "ffn_gate_shexp.weight")) {
                const uint32_t sh = i.n_ff_shexp ? i.n_ff_shexp : i.n_ff_exp;
                layer.ffn_gate_shexp = bind(p + "ffn_gate_shexp.weight", sh, i.n_embd, true);
                layer.ffn_up_shexp = bind(p + "ffn_up_shexp.weight", sh, i.n_embd, true);
                layer.ffn_down_shexp = bind(p + "ffn_down_shexp.weight", i.n_embd, sh, true);
                layer.ffn_gate_inp_shexp = bind(p + "ffn_gate_inp_shexp.weight", 1, i.n_embd, false);
            }
        } else if (file_.find_tensor(p + "ffn_gate.weight")) {
            layer.ffn_gate = bind(p + "ffn_gate.weight", i.n_ff, i.n_embd, true);
            layer.ffn_up = bind(p + "ffn_up.weight", i.n_ff, i.n_embd, true);
            layer.ffn_down = bind(p + "ffn_down.weight", i.n_embd, i.n_ff, true);
        } else {
            // Phi-3 fused gate+up projection (rows = 2 * n_ff)
            layer.ffn_up = bind(p + "ffn_up.weight", static_cast<uint64_t>(i.n_ff) * 2u, i.n_embd, true);
            layer.ffn_down = bind(p + "ffn_down.weight", i.n_embd, i.n_ff, true);
        }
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
    for (const auto& layer : layers_) {
        if (!layer.attn_q.present() || !layer.ffn_gate.present()) {
            batched_prefill_ok_ = false;
            break;
        }
    }
    if (!batched_prefill_ok_) {
        // Fused-QKV / Phi-3 / MoE models use the token-serial path; release the
        // batched scratch instead of keeping it resident.
        prefill_batch_ = 1;
        pb_x_.clear();
        pb_n_.clear();
        pb_q_.clear();
        pb_k_.clear();
        pb_v_.clear();
        pb_attn_.clear();
        pb_gate_.clear();
        pb_up_.clear();
        pb_ff_.clear();
    }
    return Status::success();
}

uint64_t Engine::memory_bytes() const {
    return static_cast<uint64_t>(blob_.size()) + static_cast<uint64_t>(stream_layer_buf_.size()) + info_.kv_bytes +
           info_.scratch_bytes + info_.lora_bytes + static_cast<uint64_t>(info_.n_vocab) * sizeof(int32_t);
}

const Engine::Layer* Engine::resolve_layer(uint32_t layer) const {
    if (layer >= layers_.size()) return nullptr;
    if (!layer_streaming_ || layer < resident_layers_) return &layers_[layer];
    if (streamed_layer_loaded_ == static_cast<int32_t>(layer)) return &streamed_layer_refs_;

    streamed_layer_refs_ = layers_[layer];
    uint64_t off = 0;
    uint64_t layer_bytes = 0;
    for (size_t idx : layer_tensor_indices_[layer]) {
        const auto& t = file_.tensors()[idx];
        const uint64_t sz = t.bytes();
        if (off + sz > stream_layer_buf_.size()) {
            TN_ERROR("engine", "stream buffer overflow at layer %u tensor %s", layer, t.name.c_str());
            return nullptr;
        }
        Status st = const_cast<gguf::File&>(file_).read_tensor(t, stream_layer_buf_.data() + off);
        if (!st.ok()) {
            TN_ERROR("engine", "failed streaming tensor %s: %s", t.name.c_str(), st.message.c_str());
            return nullptr;
        }
        const uint8_t* ptr = stream_layer_buf_.data() + off;
        auto override_it = lora_overrides_.find(t.name);
        if (override_it != lora_overrides_.end()) {
            ptr = reinterpret_cast<const uint8_t*>(override_it->second.data());
        }
        const std::string suf = layer_suffix(t.name);
        if (suf == "attn_norm.weight") streamed_layer_refs_.attn_norm.data = ptr;
        else if (suf == "attn_q.weight") streamed_layer_refs_.attn_q.data = ptr;
        else if (suf == "attn_k.weight") streamed_layer_refs_.attn_k.data = ptr;
        else if (suf == "attn_v.weight") streamed_layer_refs_.attn_v.data = ptr;
        else if (suf == "attn_qkv.weight") streamed_layer_refs_.attn_qkv.data = ptr;
        else if (suf == "attn_output.weight") streamed_layer_refs_.attn_out.data = ptr;
        else if (suf == "post_attention_norm.weight") streamed_layer_refs_.post_attn_norm.data = ptr;
        else if (suf == "ffn_norm.weight") streamed_layer_refs_.ffn_norm.data = ptr;
        else if (suf == "post_ffw_norm.weight") streamed_layer_refs_.post_ffn_norm.data = ptr;
        else if (suf == "ffn_gate.weight") streamed_layer_refs_.ffn_gate.data = ptr;
        else if (suf == "ffn_up.weight") streamed_layer_refs_.ffn_up.data = ptr;
        else if (suf == "ffn_down.weight") streamed_layer_refs_.ffn_down.data = ptr;
        else if (suf == "ffn_gate_inp.weight") streamed_layer_refs_.ffn_gate_inp.data = ptr;
        else if (suf == "ffn_gate_exps.weight") streamed_layer_refs_.ffn_gate_exps.data = ptr;
        else if (suf == "ffn_up_exps.weight") streamed_layer_refs_.ffn_up_exps.data = ptr;
        else if (suf == "ffn_down_exps.weight") streamed_layer_refs_.ffn_down_exps.data = ptr;
        else if (suf == "ffn_gate_shexp.weight") streamed_layer_refs_.ffn_gate_shexp.data = ptr;
        else if (suf == "ffn_up_shexp.weight") streamed_layer_refs_.ffn_up_shexp.data = ptr;
        else if (suf == "ffn_down_shexp.weight") streamed_layer_refs_.ffn_down_shexp.data = ptr;
        else if (suf == "ffn_gate_inp_shexp.weight") streamed_layer_refs_.ffn_gate_inp_shexp.data = ptr;
        else if (suf == "attn_q.bias") streamed_layer_refs_.attn_q_bias.data = ptr;
        else if (suf == "attn_k.bias") streamed_layer_refs_.attn_k_bias.data = ptr;
        else if (suf == "attn_v.bias") streamed_layer_refs_.attn_v_bias.data = ptr;
        else if (suf == "attn_qkv.bias") streamed_layer_refs_.attn_qkv_bias.data = ptr;
        else if (suf == "attn_q_norm.weight") streamed_layer_refs_.q_norm.data = ptr;
        else if (suf == "attn_k_norm.weight") streamed_layer_refs_.k_norm.data = ptr;
        else {
            // Optional per-expert tensors: ffn_gate.<e>.weight / ffn_up.<e>.weight / ffn_down.<e>.weight
            for (size_t e = 0; e < streamed_layer_refs_.ffn_gate_exp_list.size(); ++e) {
                const std::string es = "." + std::to_string(e) + ".weight";
                if (suf == "ffn_gate" + es) streamed_layer_refs_.ffn_gate_exp_list[e].data = ptr;
                else if (suf == "ffn_up" + es) streamed_layer_refs_.ffn_up_exp_list[e].data = ptr;
                else if (suf == "ffn_down" + es) streamed_layer_refs_.ffn_down_exp_list[e].data = ptr;
            }
        }
        off += align_up(sz, kAlignment);
        layer_bytes += sz;
    }
    streamed_layer_loaded_ = static_cast<int32_t>(layer);
    ++eval_layers_streamed_;
    eval_streamed_bytes_ += layer_bytes;
    return &streamed_layer_refs_;
}

void Engine::store_kv(uint32_t layer, uint32_t pos, const float* k, const float* v) {
    const uint32_t hd = info_.head_dim;
    const uint64_t head_elems = static_cast<uint64_t>(info_.n_head_kv) * hd;
    const uint64_t layer_stride = static_cast<uint64_t>(info_.n_ctx_configured) * head_elems;
    const uint64_t elem_off = static_cast<uint64_t>(layer) * layer_stride + static_cast<uint64_t>(pos) * head_elems;
    if (kv_quant_ == KvQuant::Fp16) {
        uint16_t* kd = k_cache_f16_.data() + elem_off;
        uint16_t* vd = v_cache_f16_.data() + elem_off;
        for (uint64_t i = 0; i < head_elems; ++i) {
            kd[i] = fp32_to_fp16(k[i]);
            vd[i] = fp32_to_fp16(v[i]);
        }
    } else if (kv_quant_ == KvQuant::Q8_0) {
        int8_t* kd = k_cache_q8_.data() + elem_off;
        int8_t* vd = v_cache_q8_.data() + elem_off;
        const uint64_t scale_base =
            (static_cast<uint64_t>(layer) * info_.n_ctx_configured + pos) * info_.n_head_kv;
        for (uint32_t kvh = 0; kvh < info_.n_head_kv; ++kvh) {
            const float* kh = k + static_cast<uint64_t>(kvh) * hd;
            const float* vh = v + static_cast<uint64_t>(kvh) * hd;
            int8_t* kdh = kd + static_cast<uint64_t>(kvh) * hd;
            int8_t* vdh = vd + static_cast<uint64_t>(kvh) * hd;
            float kamax = 0.0f, vamax = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) {
                kamax = std::max(kamax, std::fabs(kh[d]));
                vamax = std::max(vamax, std::fabs(vh[d]));
            }
            const float kscale = kamax > 0.0f ? (kamax / 127.0f) : 1.0f;
            const float vscale = vamax > 0.0f ? (vamax / 127.0f) : 1.0f;
            const float kinv = 1.0f / kscale;
            const float vinv = 1.0f / vscale;
            k_scale_q8_[scale_base + kvh] = kscale;
            v_scale_q8_[scale_base + kvh] = vscale;
            for (uint32_t d = 0; d < hd; ++d) {
                const int kq = static_cast<int>(std::lround(kh[d] * kinv));
                const int vq = static_cast<int>(std::lround(vh[d] * vinv));
                kdh[d] = static_cast<int8_t>(std::clamp(kq, -127, 127));
                vdh[d] = static_cast<int8_t>(std::clamp(vq, -127, 127));
            }
        }
    } else if (kv_quant_ == KvQuant::Q4_0) {
        const uint64_t hd_packed = (static_cast<uint64_t>(hd) + 1ull) / 2ull;
        const uint64_t packed_head_elems = static_cast<uint64_t>(info_.n_head_kv) * hd_packed;
        const uint64_t packed_layer_stride = static_cast<uint64_t>(info_.n_ctx_configured) * packed_head_elems;
        const uint64_t packed_off =
            static_cast<uint64_t>(layer) * packed_layer_stride + static_cast<uint64_t>(pos) * packed_head_elems;
        uint8_t* kd = k_cache_q4_.data() + packed_off;
        uint8_t* vd = v_cache_q4_.data() + packed_off;
        const uint64_t scale_base =
            (static_cast<uint64_t>(layer) * info_.n_ctx_configured + pos) * info_.n_head_kv;
        for (uint32_t kvh = 0; kvh < info_.n_head_kv; ++kvh) {
            const float* kh = k + static_cast<uint64_t>(kvh) * hd;
            const float* vh = v + static_cast<uint64_t>(kvh) * hd;
            uint8_t* kdh = kd + static_cast<uint64_t>(kvh) * hd_packed;
            uint8_t* vdh = vd + static_cast<uint64_t>(kvh) * hd_packed;
            float kamax = 0.0f, vamax = 0.0f;
            for (uint32_t d = 0; d < hd; ++d) {
                kamax = std::max(kamax, std::fabs(kh[d]));
                vamax = std::max(vamax, std::fabs(vh[d]));
            }
            const float kscale = kamax > 0.0f ? (kamax / 7.0f) : 1.0f;
            const float vscale = vamax > 0.0f ? (vamax / 7.0f) : 1.0f;
            const float kinv = 1.0f / kscale;
            const float vinv = 1.0f / vscale;
            k_scale_q4_[scale_base + kvh] = kscale;
            v_scale_q4_[scale_base + kvh] = vscale;
            for (uint32_t d = 0; d < hd; d += 2) {
                const int kq0 = std::clamp(static_cast<int>(std::lround(kh[d] * kinv)), -7, 7) + 8;
                const int vq0 = std::clamp(static_cast<int>(std::lround(vh[d] * vinv)), -7, 7) + 8;
                const int kq1 = (d + 1 < hd) ? (std::clamp(static_cast<int>(std::lround(kh[d + 1] * kinv)), -7, 7) + 8) : 8;
                const int vq1 = (d + 1 < hd) ? (std::clamp(static_cast<int>(std::lround(vh[d + 1] * vinv)), -7, 7) + 8) : 8;
                kdh[d / 2] = static_cast<uint8_t>((kq0 & 0xF) | ((kq1 & 0xF) << 4));
                vdh[d / 2] = static_cast<uint8_t>((vq0 & 0xF) | ((vq1 & 0xF) << 4));
            }
        }
    } else {
        std::memcpy(k_cache_.data() + elem_off, k, sizeof(float) * head_elems);
        std::memcpy(v_cache_.data() + elem_off, v, sizeof(float) * head_elems);
    }
}

void Engine::reset() {
    pos_ = 0;
    streamed_layer_loaded_ = -1;
    clear_cancel();
}

void Engine::cancel() { cancel_.store(true); }

void Engine::matvec(const TensorRef& w, const float* x, float* y, const char* what, uint32_t layer_index) const {
    if (!w.present()) {
        std::fill(y, y + w.rows, 0.0f);
        return;
    }
    if (matvec_accelerator_ && layer_index < gpu_layers_) {
        if (hybrid_gpu_split_ > 0.05f && hybrid_gpu_split_ < 0.95f && w.rows >= 64) {
            const uint64_t raw_gpu = static_cast<uint64_t>(static_cast<double>(w.rows) * hybrid_gpu_split_);
            uint64_t gpu_rows = (raw_gpu / 32u) * 32u;
            if (gpu_rows < 32u) gpu_rows = 32u;
            if (gpu_rows < w.rows) {
                const uint64_t rb = quant::row_bytes(w.type, w.cols);
                if (rb > 0 && matvec_accelerator_(layer_index, what, w.type, w.data, gpu_rows, w.cols, x, y)) {
                    gpu_matvec_calls_.fetch_add(1, std::memory_order_relaxed);
                    const uint64_t cpu_rows = w.rows - gpu_rows;
                    if (quant::matvec_parallel(pool_, w.type, w.data + gpu_rows * rb, x, y + gpu_rows, cpu_rows,
                                               w.cols)) {
                        cpu_matvec_calls_.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                }
            }
        }
        if (matvec_accelerator_(layer_index, what, w.type, w.data, w.rows, w.cols, x, y)) {
            gpu_matvec_calls_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
    }
    cpu_matvec_calls_.fetch_add(1, std::memory_order_relaxed);
    if (int8_activations_ && !act_q8_.empty() && w.cols <= act_q8_.size() &&
        quant::matvec_int8_activation(pool_, w.type, w.data, x, act_q8_.data(), act_q8_scale_.data(), y, w.rows,
                                      w.cols)) {
        ++int8_matvec_calls_;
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
    // Shared kernel: sum-of-squares first, then scale; safe in place (qk_norm rewrites q/k per head).
    quant::rmsnorm_f32(x, w, out, n, static_cast<float>(info_.rms_eps), info_.norm_add_one);
}

void Engine::rope(float* q, float* k, uint32_t pos) const {
    const uint32_t half = info_.n_rot / 2;
    for (uint32_t i = 0; i < half; ++i) {
        const float freq = rope_inv_freq_[i];
        const float val = static_cast<float>(pos) * freq;
        const float c = std::cos(val);
        const float s = std::sin(val);
        // Qwen rotates corresponding dimensions from each half of a head.
        // Llama GGUF weights use adjacent pairs.
        rotate_rope_frequency(q, info_.n_head, info_.head_dim, half, i, split_rope_pairs_, c, s);
        rotate_rope_frequency(k, info_.n_head_kv, info_.head_dim, half, i, split_rope_pairs_, c, s);
    }
}

void Engine::attention(uint32_t layer, const float* q, float* out, uint32_t n_past) const {
    const uint32_t hd = info_.head_dim;
    const uint32_t group = info_.n_head / info_.n_head_kv;
    const uint32_t ctx = info_.n_ctx_configured;
    const uint64_t layer_stride = static_cast<uint64_t>(ctx) * info_.n_head_kv * hd;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    const uint32_t n = n_past + 1;

    auto run_heads = [&](int64_t h_begin, int64_t h_end) {
        for (uint32_t h = static_cast<uint32_t>(h_begin); h < static_cast<uint32_t>(h_end); ++h) {
            const uint32_t kvh = h / group;
            const float* qh = q + static_cast<uint64_t>(h) * hd;
            float* oh = out + static_cast<uint64_t>(h) * hd;
            std::fill(oh, oh + hd, 0.0f);
            quant::OnlineSoftmaxState softmax;
            auto constrain_score = [&](float s) {
                if (info_.attn_logit_softcap > 0.0f) {
                    const float cap = info_.attn_logit_softcap;
                    return cap * std::tanh(s / cap);
                }
                return s;
            };

            if (kv_quant_ == KvQuant::Fp16) {
                const uint16_t* kbase = k_cache_f16_.data() + static_cast<uint64_t>(layer) * layer_stride;
                const uint16_t* vbase = v_cache_f16_.data() + static_cast<uint64_t>(layer) * layer_stride;
                for (uint32_t p = 0; p < n; ++p) {
                    const uint16_t* kh = kbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * fp16_to_fp32(kh[d]);
                    float w = 0.0f;
                    const float corr = quant::online_softmax_push(softmax, constrain_score(dot * scale), w);
                    if (corr != 1.0f) {
                        for (uint32_t d = 0; d < hd; ++d) oh[d] *= corr;
                    }
                    const uint16_t* vh = vbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd;
                    for (uint32_t d = 0; d < hd; ++d) oh[d] += w * fp16_to_fp32(vh[d]);
                }
            } else if (kv_quant_ == KvQuant::Q8_0) {
                const int8_t* kbase = k_cache_q8_.data() + static_cast<uint64_t>(layer) * layer_stride;
                const int8_t* vbase = v_cache_q8_.data() + static_cast<uint64_t>(layer) * layer_stride;
                const uint64_t s_layer = static_cast<uint64_t>(layer) * ctx * info_.n_head_kv;
                for (uint32_t p = 0; p < n; ++p) {
                    const int8_t* kh = kbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd;
                    const float ks = k_scale_q8_[s_layer + static_cast<uint64_t>(p) * info_.n_head_kv + kvh];
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * static_cast<float>(kh[d]);
                    float w = 0.0f;
                    const float corr = quant::online_softmax_push(softmax, constrain_score(dot * ks * scale), w);
                    if (corr != 1.0f) {
                        for (uint32_t d = 0; d < hd; ++d) oh[d] *= corr;
                    }
                    const int8_t* vh = vbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd;
                    const float vs = v_scale_q8_[s_layer + static_cast<uint64_t>(p) * info_.n_head_kv + kvh];
                    const float ws = w * vs;
                    for (uint32_t d = 0; d < hd; ++d) oh[d] += ws * static_cast<float>(vh[d]);
                }
            } else if (kv_quant_ == KvQuant::Q4_0) {
                const uint64_t hd_packed = (static_cast<uint64_t>(hd) + 1ull) / 2ull;
                const uint64_t packed_stride =
                    static_cast<uint64_t>(ctx) * static_cast<uint64_t>(info_.n_head_kv) * hd_packed;
                const uint8_t* kbase = k_cache_q4_.data() + static_cast<uint64_t>(layer) * packed_stride;
                const uint8_t* vbase = v_cache_q4_.data() + static_cast<uint64_t>(layer) * packed_stride;
                const uint64_t s_layer = static_cast<uint64_t>(layer) * ctx * info_.n_head_kv;
                for (uint32_t p = 0; p < n; ++p) {
                    const uint8_t* kh = kbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd_packed;
                    const float ks = k_scale_q4_[s_layer + static_cast<uint64_t>(p) * info_.n_head_kv + kvh];
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; d += 2) {
                        const uint8_t b = kh[d / 2];
                        dot += qh[d] * static_cast<float>(static_cast<int>(b & 0xFu) - 8);
                        if (d + 1 < hd) dot += qh[d + 1] * static_cast<float>(static_cast<int>(b >> 4) - 8);
                    }
                    float w = 0.0f;
                    const float corr = quant::online_softmax_push(softmax, constrain_score(dot * ks * scale), w);
                    if (corr != 1.0f) {
                        for (uint32_t d = 0; d < hd; ++d) oh[d] *= corr;
                    }
                    const uint8_t* vh = vbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd_packed;
                    const float vs = v_scale_q4_[s_layer + static_cast<uint64_t>(p) * info_.n_head_kv + kvh];
                    const float ws = w * vs;
                    for (uint32_t d = 0; d < hd; d += 2) {
                        const uint8_t b = vh[d / 2];
                        oh[d] += ws * static_cast<float>(static_cast<int>(b & 0xFu) - 8);
                        if (d + 1 < hd) oh[d + 1] += ws * static_cast<float>(static_cast<int>(b >> 4) - 8);
                    }
                }
            } else {
                const float* kbase = k_cache_.data() + static_cast<uint64_t>(layer) * layer_stride;
                const float* vbase = v_cache_.data() + static_cast<uint64_t>(layer) * layer_stride;
                for (uint32_t p = 0; p < n; ++p) {
                    const float* kh = kbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < hd; ++d) dot += qh[d] * kh[d];
                    float w = 0.0f;
                    const float corr = quant::online_softmax_push(softmax, constrain_score(dot * scale), w);
                    if (corr != 1.0f) {
                        for (uint32_t d = 0; d < hd; ++d) oh[d] *= corr;
                    }
                    const float* vh = vbase + (static_cast<uint64_t>(p) * info_.n_head_kv + kvh) * hd;
                    for (uint32_t d = 0; d < hd; ++d) oh[d] += w * vh[d];
                }
            }
            const float inv_sum = softmax.sum > 0.0 ? static_cast<float>(1.0 / softmax.sum) : 0.0f;
            for (uint32_t d = 0; d < hd; ++d) oh[d] *= inv_sum;
        }
    };

    if (pool_.concurrency() > 1 && info_.n_head >= 2 && n >= 16) {
        pool_.parallel_for(static_cast<int64_t>(info_.n_head), run_heads);
    } else {
        run_heads(0, static_cast<int64_t>(info_.n_head));
    }
}

VoidResult Engine::eval_one(int32_t token, uint32_t pos, const CancelFn& should_cancel, bool final_token) {
    const uint32_t n_embd = info_.n_embd;
    const uint32_t hd = info_.head_dim;
    {
        if (cancel_.load(std::memory_order_relaxed) || (should_cancel && should_cancel())) {
            return fail(Code::Cancelled, "generation cancelled during prompt processing");
        }
        auto st = embed_row(token, x_.data());
        if (!st.ok()) return VoidResult::failure(st.status);
        if (info_.embd_scale != 1.0f) {
            for (uint32_t i = 0; i < n_embd; ++i) x_[i] *= info_.embd_scale;
        }
        const uint32_t qd = info_.n_head * hd;
        const uint32_t kd = info_.n_head_kv * hd;
        for (uint32_t l = 0; l < info_.n_layer; ++l) {
            const Layer* lp = resolve_layer(l);
            if (!lp) return fail(Code::IoError, "failed to load transformer layer " + std::to_string(l));
            const Layer& layer = *lp;
            // --- attention block
            rmsnorm(x_.data(), reinterpret_cast<const float*>(layer.attn_norm.data), hb_.data(), n_embd);
            if (layer.attn_qkv.present()) {
                matvec(layer.attn_qkv, hb_.data(), qkv_buf_.data(), "attn_qkv", l);
                if (layer.attn_qkv_bias.present()) {
                    const float* b = reinterpret_cast<const float*>(layer.attn_qkv_bias.data);
                    for (uint32_t i = 0; i < qd + 2u * kd; ++i) qkv_buf_[i] += b[i];
                }
                std::memcpy(q_.data(), qkv_buf_.data(), sizeof(float) * qd);
                std::memcpy(k_.data(), qkv_buf_.data() + qd, sizeof(float) * kd);
                std::memcpy(v_.data(), qkv_buf_.data() + qd + kd, sizeof(float) * kd);
            } else {
                matvec(layer.attn_q, hb_.data(), q_.data(), "attn_q", l);
                matvec(layer.attn_k, hb_.data(), k_.data(), "attn_k", l);
                matvec(layer.attn_v, hb_.data(), v_.data(), "attn_v", l);
                if (layer.attn_q_bias.present()) {
                    const float* b = reinterpret_cast<const float*>(layer.attn_q_bias.data);
                    for (uint32_t i = 0; i < qd; ++i) q_[i] += b[i];
                }
                if (layer.attn_k_bias.present()) {
                    const float* b = reinterpret_cast<const float*>(layer.attn_k_bias.data);
                    for (uint32_t i = 0; i < kd; ++i) k_[i] += b[i];
                }
                if (layer.attn_v_bias.present()) {
                    const float* b = reinterpret_cast<const float*>(layer.attn_v_bias.data);
                    for (uint32_t i = 0; i < kd; ++i) v_[i] += b[i];
                }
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
            store_kv(l, pos, k_.data(), v_.data());

            attention(l, q_.data(), attn_out_.data(), pos);
            matvec(layer.attn_out, attn_out_.data(), hb2_.data(), "attn_output", l);
            if (layer.post_attn_norm.present()) {
                rmsnorm(hb2_.data(), reinterpret_cast<const float*>(layer.post_attn_norm.data), hb2_.data(), n_embd);
            }
            for (uint32_t i = 0; i < n_embd; ++i) x_[i] += hb2_[i];

            // --- feed forward (Dense SwiGLU/GeGLU, Phi-3 fused, or Sparse top-k MoE)
            rmsnorm(x_.data(), reinterpret_cast<const float*>(layer.ffn_norm.data), hb_.data(), n_embd);
            auto activate_ffn = [&](uint32_t width) {
                if (info_.use_gelu) {
                    for (uint32_t i = 0; i < width; ++i) {
                        const float act = gelu_tanh(gate_[i]) * up_[i];
                        ff_[i] = (ffn_sparsity_threshold_ > 0.0f && std::fabs(act) < ffn_sparsity_threshold_) ? 0.0f
                                                                                                          : act;
                    }
                    return;
                }
                // Fused SwiGLU: gate and up are read once and written once.
                quant::swiglu_f32(gate_.data(), up_.data(), ff_.data(), width);
                if (ffn_sparsity_threshold_ > 0.0f) {
                    for (uint32_t i = 0; i < width; ++i) {
                        if (std::fabs(ff_[i]) < ffn_sparsity_threshold_) ff_[i] = 0.0f;
                    }
                }
            };
            if (info_.expert_count > 0 && layer.ffn_gate_inp.present()) {
                const uint32_t n_exp = info_.expert_count;
                const uint32_t k_exp = std::max<uint32_t>(1, std::min(n_exp, info_.expert_used_count));
                const uint32_t ff_w = info_.n_ff_exp;
                matvec(layer.ffn_gate_inp, hb_.data(), moe_router_logits_.data(), "ffn_gate_inp", l);
                softmax_inplace(moe_router_logits_.data(), n_exp);

                // Select top-k experts without dynamic allocation
                uint32_t top_idx[32];
                float top_w[32];
                const uint32_t k_clamped = std::min<uint32_t>(k_exp, 32u);
                // Reused scratch: the decode loop must not allocate per token.
                if (moe_used_.size() < n_exp) {
                    moe_used_.assign(n_exp, 0);
                    ++hot_path_allocations_;
                }
                std::fill(moe_used_.begin(), moe_used_.end(), 0);
                std::vector<uint8_t>& used = moe_used_;
                double wsum = 0.0;
                for (uint32_t sel = 0; sel < k_clamped; ++sel) {
                    uint32_t best = 0;
                    float best_val = -1e30f;
                    for (uint32_t e = 0; e < n_exp; ++e) {
                        if (!used[e] && moe_router_logits_[e] > best_val) {
                            best_val = moe_router_logits_[e];
                            best = e;
                        }
                    }
                    used[best] = 1;
                    top_idx[sel] = best;
                    top_w[sel] = std::max(0.0f, best_val);
                    wsum += top_w[sel];
                }
                const float inv_w = wsum > 0.0 ? static_cast<float>(1.0 / wsum) : 1.0f;
                for (uint32_t sel = 0; sel < k_clamped; ++sel) top_w[sel] *= inv_w;

                std::fill(moe_acc_.begin(), moe_acc_.end(), 0.0f);
                auto slice_exp = [](const TensorRef& exps, uint32_t e) -> TensorRef {
                    const uint64_t rb = quant::row_bytes(exps.type, exps.cols);
                    const uint64_t off = static_cast<uint64_t>(e) * exps.rows * rb;
                    return TensorRef{exps.data + off, exps.type, exps.rows, exps.cols};
                };
                for (uint32_t sel = 0; sel < k_clamped; ++sel) {
                    const uint32_t e = top_idx[sel];
                    const float weight = top_w[sel];
                    if (weight <= 0.0f) continue;
                    const TensorRef eg = layer.ffn_gate_exps.present() ? slice_exp(layer.ffn_gate_exps, e) : layer.ffn_gate_exp_list[e];
                    const TensorRef eu = layer.ffn_up_exps.present() ? slice_exp(layer.ffn_up_exps, e) : layer.ffn_up_exp_list[e];
                    const TensorRef ed = layer.ffn_down_exps.present() ? slice_exp(layer.ffn_down_exps, e) : layer.ffn_down_exp_list[e];
                    matvec(eg, hb_.data(), gate_.data(), "ffn_gate_exp", l);
                    matvec(eu, hb_.data(), up_.data(), "ffn_up_exp", l);
                    activate_ffn(ff_w);
                    matvec(ed, ff_.data(), moe_sub_.data(), "ffn_down_exp", l);
                    for (uint32_t i = 0; i < n_embd; ++i) moe_acc_[i] += weight * moe_sub_[i];
                }
                if (layer.ffn_gate_shexp.present() && layer.ffn_up_shexp.present() && layer.ffn_down_shexp.present()) {
                    const uint32_t sh_w = info_.n_ff_shexp ? info_.n_ff_shexp : ff_w;
                    matvec(layer.ffn_gate_shexp, hb_.data(), gate_.data(), "ffn_gate_shexp", l);
                    matvec(layer.ffn_up_shexp, hb_.data(), up_.data(), "ffn_up_shexp", l);
                    activate_ffn(sh_w);
                    matvec(layer.ffn_down_shexp, ff_.data(), moe_sub_.data(), "ffn_down_shexp", l);
                    float sh_gate = 1.0f;
                    if (layer.ffn_gate_inp_shexp.present()) {
                        float gval = 0.0f;
                        matvec(layer.ffn_gate_inp_shexp, hb_.data(), &gval, "ffn_gate_inp_shexp", l);
                        sh_gate = sigmoid_f32(gval);
                    }
                    for (uint32_t i = 0; i < n_embd; ++i) moe_acc_[i] += sh_gate * moe_sub_[i];
                }
                std::memcpy(hb2_.data(), moe_acc_.data(), sizeof(float) * n_embd);
            } else if (layer.ffn_gate.present()) {
                matvec(layer.ffn_gate, hb_.data(), gate_.data(), "ffn_gate", l);
                matvec(layer.ffn_up, hb_.data(), up_.data(), "ffn_up", l);
                activate_ffn(info_.n_ff);
                matvec(layer.ffn_down, ff_.data(), hb2_.data(), "ffn_down", l);
            } else {
                // Phi-3 fused gate+up projection
                matvec(layer.ffn_up, hb_.data(), ffn_gate_up_buf_.data(), "ffn_gate_up", l);
                std::memcpy(gate_.data(), ffn_gate_up_buf_.data(), sizeof(float) * info_.n_ff);
                std::memcpy(up_.data(), ffn_gate_up_buf_.data() + info_.n_ff, sizeof(float) * info_.n_ff);
                activate_ffn(info_.n_ff);
                matvec(layer.ffn_down, ff_.data(), hb2_.data(), "ffn_down", l);
            }
            if (layer.post_ffn_norm.present()) {
                rmsnorm(hb2_.data(), reinterpret_cast<const float*>(layer.post_ffn_norm.data), hb2_.data(), n_embd);
            }
            for (uint32_t i = 0; i < n_embd; ++i) x_[i] += hb2_[i];
        }
        // --- final norm + output projection (only for the last token of a batch)
        if (final_token) {
            rmsnorm(x_.data(), reinterpret_cast<const float*>(out_norm_.data), hb_.data(), n_embd);
            matvec(out_weight_, hb_.data(), logits_.data(), "output");
            if (info_.final_logit_softcap > 0.0f) {
                const float cap = info_.final_logit_softcap;
                for (uint32_t v = 0; v < info_.n_vocab; ++v) logits_[v] = cap * std::tanh(logits_[v] / cap);
            }
        }
    }
    return ok();
}

VoidResult Engine::eval_tile(const int32_t* tokens, uint32_t start_pos, uint32_t count, const CancelFn& should_cancel,
                             bool final_token) {
    const uint32_t n_embd = info_.n_embd;
    const uint32_t hd = info_.head_dim;
    const uint32_t qd = info_.n_head * hd;
    const uint32_t kd = info_.n_head_kv * hd;
    const uint32_t ff_w = info_.n_ff;
    for (uint32_t t = 0; t < count; ++t) {
        auto st = embed_row(tokens[t], pb_x_.data() + static_cast<uint64_t>(t) * n_embd);
        if (!st.ok()) return VoidResult::failure(st.status);
        if (info_.embd_scale != 1.0f) {
            float* xt = pb_x_.data() + static_cast<uint64_t>(t) * n_embd;
            for (uint32_t i = 0; i < n_embd; ++i) xt[i] *= info_.embd_scale;
        }
    }
    for (uint32_t l = 0; l < info_.n_layer; ++l) {
        if (cancel_.load(std::memory_order_relaxed) || (should_cancel && should_cancel())) {
            return fail(Code::Cancelled, "generation cancelled during prompt processing");
        }
        const Layer* lp = resolve_layer(l);
        if (!lp) return fail(Code::IoError, "failed to load transformer layer " + std::to_string(l));
        const Layer& layer = *lp;
        for (uint32_t t = 0; t < count; ++t) {
            rmsnorm(pb_x_.data() + static_cast<uint64_t>(t) * n_embd,
                    reinterpret_cast<const float*>(layer.attn_norm.data),
                    pb_n_.data() + static_cast<uint64_t>(t) * n_embd, n_embd);
        }
        if (!quant::matmul_parallel(pool_, layer.attn_q.type, layer.attn_q.data, pb_n_.data(), pb_q_.data(), qd,
                                    n_embd, count, n_embd, qd) ||
            !quant::matmul_parallel(pool_, layer.attn_k.type, layer.attn_k.data, pb_n_.data(), pb_k_.data(), kd,
                                    n_embd, count, n_embd, kd) ||
            !quant::matmul_parallel(pool_, layer.attn_v.type, layer.attn_v.data, pb_n_.data(), pb_v_.data(), kd,
                                    n_embd, count, n_embd, kd)) {
            return fail(Code::Unsupported, "batched prefill attention projection failed");
        }
        for (uint32_t t = 0; t < count; ++t) {
            const uint64_t to = static_cast<uint64_t>(t);
            float* q = pb_q_.data() + to * qd;
            float* k = pb_k_.data() + to * kd;
            float* v = pb_v_.data() + to * kd;
            if (layer.attn_q_bias.present()) {
                const float* b = reinterpret_cast<const float*>(layer.attn_q_bias.data);
                for (uint32_t i = 0; i < qd; ++i) q[i] += b[i];
            }
            if (layer.attn_k_bias.present()) {
                const float* b = reinterpret_cast<const float*>(layer.attn_k_bias.data);
                for (uint32_t i = 0; i < kd; ++i) k[i] += b[i];
            }
            if (layer.attn_v_bias.present()) {
                const float* b = reinterpret_cast<const float*>(layer.attn_v_bias.data);
                for (uint32_t i = 0; i < kd; ++i) v[i] += b[i];
            }
            if (layer.q_norm.present()) {
                const float* w = reinterpret_cast<const float*>(layer.q_norm.data);
                for (uint32_t h = 0; h < info_.n_head; ++h) rmsnorm(q + h * hd, w, q + h * hd, hd);
            }
            if (layer.k_norm.present()) {
                const float* w = reinterpret_cast<const float*>(layer.k_norm.data);
                for (uint32_t h = 0; h < info_.n_head_kv; ++h) rmsnorm(k + h * hd, w, k + h * hd, hd);
            }
            rope(q, k, start_pos + t);
            store_kv(l, start_pos + t, k, v);
            attention(l, q, pb_attn_.data() + to * qd, start_pos + t);
        }
        if (!quant::matmul_parallel(pool_, layer.attn_out.type, layer.attn_out.data, pb_attn_.data(), pb_n_.data(),
                                    n_embd, qd, count, qd, n_embd)) {
            return fail(Code::Unsupported, "batched prefill attention output failed");
        }
        for (uint32_t t = 0; t < count; ++t) {
            const uint64_t to = static_cast<uint64_t>(t);
            float* nrow = pb_n_.data() + to * n_embd;
            float* xrow = pb_x_.data() + to * n_embd;
            if (layer.post_attn_norm.present()) {
                rmsnorm(nrow, reinterpret_cast<const float*>(layer.post_attn_norm.data), nrow, n_embd);
            }
            for (uint32_t i = 0; i < n_embd; ++i) xrow[i] += nrow[i];
            rmsnorm(xrow, reinterpret_cast<const float*>(layer.ffn_norm.data), nrow, n_embd);
        }
        if (!quant::matmul_parallel(pool_, layer.ffn_gate.type, layer.ffn_gate.data, pb_n_.data(), pb_gate_.data(),
                                    ff_w, n_embd, count, n_embd, ff_w) ||
            !quant::matmul_parallel(pool_, layer.ffn_up.type, layer.ffn_up.data, pb_n_.data(), pb_up_.data(), ff_w,
                                    n_embd, count, n_embd, ff_w)) {
            return fail(Code::Unsupported, "batched prefill FFN projection failed");
        }
        for (uint32_t t = 0; t < count; ++t) {
            const uint64_t to = static_cast<uint64_t>(t);
            float* g = pb_gate_.data() + to * ff_w;
            float* u = pb_up_.data() + to * ff_w;
            float* f = pb_ff_.data() + to * ff_w;
            if (info_.use_gelu) {
                for (uint32_t i = 0; i < ff_w; ++i) {
                    const float act = gelu_tanh(g[i]) * u[i];
                    f[i] = (ffn_sparsity_threshold_ > 0.0f && std::fabs(act) < ffn_sparsity_threshold_) ? 0.0f : act;
                }
            } else {
                quant::swiglu_f32(g, u, f, ff_w);
                if (ffn_sparsity_threshold_ > 0.0f) {
                    for (uint32_t i = 0; i < ff_w; ++i) {
                        if (std::fabs(f[i]) < ffn_sparsity_threshold_) f[i] = 0.0f;
                    }
                }
            }
        }
        if (!quant::matmul_parallel(pool_, layer.ffn_down.type, layer.ffn_down.data, pb_ff_.data(), pb_n_.data(),
                                    n_embd, ff_w, count, ff_w, n_embd)) {
            return fail(Code::Unsupported, "batched prefill FFN output failed");
        }
        for (uint32_t t = 0; t < count; ++t) {
            const uint64_t to = static_cast<uint64_t>(t);
            float* nrow = pb_n_.data() + to * n_embd;
            float* xrow = pb_x_.data() + to * n_embd;
            if (layer.post_ffn_norm.present()) {
                rmsnorm(nrow, reinterpret_cast<const float*>(layer.post_ffn_norm.data), nrow, n_embd);
            }
            for (uint32_t i = 0; i < n_embd; ++i) xrow[i] += nrow[i];
        }
    }
    if (final_token && count > 0) {
        std::memcpy(x_.data(), pb_x_.data() + static_cast<uint64_t>(count - 1) * n_embd,
                    sizeof(float) * n_embd);
        rmsnorm(x_.data(), reinterpret_cast<const float*>(out_norm_.data), hb_.data(), n_embd);
        matvec(out_weight_, hb_.data(), logits_.data(), "output");
        if (info_.final_logit_softcap > 0.0f) {
            const float cap = info_.final_logit_softcap;
            for (uint32_t v = 0; v < info_.n_vocab; ++v) logits_[v] = cap * std::tanh(logits_[v] / cap);
        }
    }
    return ok();
}

VoidResult Engine::eval(const std::vector<int32_t>& tokens, uint32_t start_pos, const CancelFn& should_cancel) {
    if (tokens.empty()) return fail(Code::InvalidArgument, "empty token batch");
    if (start_pos + tokens.size() > info_.n_ctx_configured) {
        return fail(Code::Exhausted, "context window full");
    }
    const bool use_tiles = batched_prefill_ok_ && prefill_batch_ > 1 && tokens.size() > 1;
    size_t i = 0;
    while (i < tokens.size()) {
        const size_t left = tokens.size() - i;
        const uint32_t count = use_tiles ? static_cast<uint32_t>(std::min<size_t>(prefill_batch_, left)) : 1u;
        const bool final_token = (i + count == tokens.size());
        auto st = count > 1
                      ? eval_tile(tokens.data() + i, start_pos + static_cast<uint32_t>(i), count, should_cancel,
                                  final_token)
                      : eval_one(tokens[i], start_pos + static_cast<uint32_t>(i), should_cancel, final_token);
        if (!st.ok()) return st;
        i += count;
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
    std::vector<float>& scores = sample_scores_;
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

    // top-k. The index scratch is sized once at load; `count` replaces resize().
    std::vector<uint32_t>& idx = sample_idx_;
    for (uint32_t i = 0; i < n; ++i) idx[i] = i;
    size_t count = n;
    int32_t k = params.top_k > 0 ? params.top_k : 64;
    if (static_cast<uint32_t>(k) < n) {
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](uint32_t a, uint32_t b) { return scores[a] > scores[b]; });
        count = static_cast<size_t>(k);
    }
    // min-p
    if (params.min_p > 0.0f) {
        const float threshold = scores[idx[0]] * params.min_p;
        size_t keep = 0;
        while (keep < count && scores[idx[keep]] >= threshold) ++keep;
        count = std::max<size_t>(keep, 1);
    }
    // top-p
    if (params.top_p > 0.0f && params.top_p < 1.0f) {
        double cumulative = 0.0;
        size_t keep = 0;
        for (; keep < count; ++keep) {
            cumulative += scores[idx[keep]];
            if (cumulative >= params.top_p) {
                ++keep;
                break;
            }
        }
        count = std::max<size_t>(keep, 1);
    }
    double total = 0.0;
    for (size_t i = 0; i < count; ++i) total += scores[idx[i]];
    if (total <= 0.0) return static_cast<int32_t>(idx[0]);
    std::uniform_real_distribution<double> dist(0.0, total);
    double pick = dist(rng_);
    for (size_t i = 0; i < count; ++i) {
        pick -= scores[idx[i]];
        if (pick <= 0.0) return static_cast<int32_t>(idx[i]);
    }
    return static_cast<int32_t>(idx[count - 1]);
}

Result<GenerationStats> Engine::generate_ids(const std::vector<int32_t>& prompt, const GenerationParams& params,
                                             const TokenCallback& on_token, const CancelFn& should_cancel) {
    // One KV cache and one streaming buffer: only one completion may run.
    std::lock_guard<std::mutex> lock(generate_mutex_);
    GenerationStats stats;
    stats.peak_memory_bytes = memory_bytes();
    if (prompt.empty()) return Result<GenerationStats>::failure(Code::InvalidArgument, "empty prompt");
    if (prompt.size() >= info_.n_ctx_configured) {
        return Result<GenerationStats>::failure(Code::Exhausted,
                                                "prompt does not fit into the configured context window");
    }
    reset();
    gpu_matvec_calls_.store(0, std::memory_order_relaxed);
    cpu_matvec_calls_.store(0, std::memory_order_relaxed);
    eval_layers_streamed_ = 0;
    eval_streamed_bytes_ = 0;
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
        stats.layers_streamed = eval_layers_streamed_;
        stats.streamed_bytes = eval_streamed_bytes_;
        stats.gpu_matvec_calls = gpu_matvec_calls_.load(std::memory_order_relaxed);
        stats.cpu_matvec_calls = cpu_matvec_calls_.load(std::memory_order_relaxed);
        return Result<GenerationStats>::success(stats);
    }
    if (!st.ok()) return Result<GenerationStats>::failure(st.status);
    const double t1 = Clock::monotonic_s();
    stats.prompt_tokens = static_cast<uint32_t>(prompt.size());
    stats.pp_time_s = t1 - t0;
    recent.insert(recent.end(), prompt.begin(), prompt.end());

    // Prompt-lookup draft predictor (greedy lossless lookahead from n-gram suffix matches)
    int32_t lookup_candidate = -1;
    auto find_lookup_draft = [&]() -> int32_t {
        if (!params.speculative_lookup || params.temperature > 0.0f || recent.size() < 4) return -1;
        const int32_t a = recent[recent.size() - 2];
        const int32_t b = recent[recent.size() - 1];
        for (size_t i = recent.size() - 3; i >= 1; --i) {
            if (recent[i - 1] == a && recent[i] == b && i + 1 < recent.size() - 2) {
                return recent[i + 1];
            }
            if (i == 1) break;
        }
        return -1;
    };

    std::string pending_text;
    int32_t next = -1;
    for (int32_t produced = 0; produced < params.max_tokens; ++produced) {
        if (cancel_.load(std::memory_order_relaxed) || (should_cancel && should_cancel())) {
            stats.cancelled = true;
            clear_cancel();
            break;
        }
        lookup_candidate = find_lookup_draft();
        next = select_token(params, recent);
        if (next < 0) break;
        if (lookup_candidate >= 0 && next == lookup_candidate) {
            ++stats.speculative_accepted;
        }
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
    stats.layers_streamed = eval_layers_streamed_;
    stats.streamed_bytes = eval_streamed_bytes_;
    stats.gpu_matvec_calls = gpu_matvec_calls_.load(std::memory_order_relaxed);
    stats.cpu_matvec_calls = cpu_matvec_calls_.load(std::memory_order_relaxed);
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
