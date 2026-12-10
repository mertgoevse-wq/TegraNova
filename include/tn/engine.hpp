// CPU/Hybrid transformer inference engine (Llama, Qwen2/3, Mistral, Gemma/2, Phi-3, InternLM2, Granite, MoE).
//
// Design notes:
//  * Weights stay quantised in one contiguous, 64-byte aligned blob (or streamed layer-by-layer).
//  * Activations are fp32; quantised matvec fuses dequantisation with the dot product.
//  * KV cache supports fp32, fp16, or q8_0, laid out [layer][position][kv_head][head_dim].
//  * Sparse MoE executes only the top-k active router experts per token.
//  * Everything is exception-free and allocation-free after load.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "tn/gguf.hpp"
#include "tn/json.hpp"
#include "tn/platform.hpp"
#include "tn/status.hpp"
#include "tn/thread_pool.hpp"
#include "tn/tokenizer.hpp"

namespace tn {

enum class KvQuant {
    Fp32,
    Fp16,
    Q8_0,
    Q4_0,
};

const char* kv_quant_name(KvQuant q);
KvQuant parse_kv_quant(const std::string& s);
bool is_supported_llm_arch(const std::string& arch);

struct ModelInfo {
    std::string arch;
    std::string name;
    std::string path;
    uint32_t n_layer = 0;
    uint32_t n_embd = 0;
    uint32_t n_head = 0;
    uint32_t n_head_kv = 0;
    uint32_t n_ff = 0;
    uint32_t n_vocab = 0;
    uint32_t n_ctx_train = 0;
    uint32_t head_dim = 0;
    uint32_t n_rot = 0;
    double rope_theta = 10000.0;
    double rms_eps = 1e-5;
    std::string rope_scaling = "none";
    double rope_factor = 1.0;
    double rope_low_freq = 1.0;
    double rope_high_freq = 4.0;
    uint32_t rope_orig_ctx = 0;
    bool tied_output = true;
    bool qk_norm = false;
    bool has_attention_bias = false;
    uint64_t weight_bytes = 0;
    uint64_t tensor_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t scratch_bytes = 0;
    double bits_per_weight = 0.0;
    std::string quantization;
    std::string chat_format;
    std::string lora_path;
    std::string lora_name;
    uint32_t lora_tensors = 0;
    uint64_t lora_bytes = 0;
    uint32_t n_ctx_configured = 0;
    KvQuant kv_quant = KvQuant::Fp32;
    uint32_t resident_layers = 0;
    uint32_t streamed_layers = 0;
    uint64_t stream_buffer_bytes = 0;
    uint32_t expert_count = 0;
    uint32_t expert_used_count = 0;
    uint32_t n_ff_exp = 0;
    uint32_t n_ff_shexp = 0;
    float attn_logit_softcap = 0.0f;
    float final_logit_softcap = 0.0f;
    float embd_scale = 1.0f;
    bool norm_add_one = false;
    bool use_gelu = false;
    std::vector<std::string> warnings;

    Json to_json() const;
};

struct GenerationParams {
    int32_t max_tokens = 128;
    float temperature = 0.7f;
    float top_p = 0.95f;
    float min_p = 0.0f;
    int32_t top_k = 40;
    float repeat_penalty = 1.0f;  // llama.cpp completion default; chat sets ~1.1
    int32_t repeat_last_n = 64;
    uint64_t seed = 0;  // 0 = derive from time
    bool speculative_lookup = false;
    std::vector<std::string> stop_strings;
};

struct GenerationStats {
    uint32_t prompt_tokens = 0;
    uint32_t generated_tokens = 0;
    double load_time_s = 0.0;
    double pp_time_s = 0.0;
    double tg_time_s = 0.0;
    uint64_t peak_memory_bytes = 0;
    uint64_t layers_streamed = 0;
    uint64_t streamed_bytes = 0;
    uint64_t gpu_matvec_calls = 0;
    uint64_t cpu_matvec_calls = 0;
    uint32_t speculative_accepted = 0;
    bool context_full = false;
    bool cancelled = false;

    double prompt_tokens_per_s() const { return pp_time_s > 0 ? prompt_tokens / pp_time_s : 0.0; }
    double gen_tokens_per_s() const { return tg_time_s > 0 ? generated_tokens / tg_time_s : 0.0; }
    Json to_json() const;
};

// Called for every generated token; return false to stop generation.
using TokenCallback = std::function<bool(int32_t id, const std::string& text)>;
using CancelFn = std::function<bool()>;
// Optional per-operator accelerator hook (returns true if handled; false falls back to CPU).
using MatvecAccelerator = std::function<bool(uint32_t layer_index, const char* op_name, gguf::TensorType type,
                                             const uint8_t* weights, uint64_t rows, uint64_t cols, const float* x,
                                             float* y)>;

class Engine {
public:
    struct Options {
        uint32_t n_threads = 0;   // 0 = auto
        uint32_t n_helper_threads = 0;  // 0 = auto (one per usable slow core)
        uint32_t n_ctx = 0;       // 0 = min(n_ctx_train, 2048)
        bool keep_file_open = false;
        bool verbose = false;
        // CPU LoRA application; empty path = no adapter.
        std::string lora_path;
        float lora_strength = 1.0f;
        // Optional hybrid/GPU matvec offload (0 = pure CPU).
        uint32_t gpu_layers = 0;
        MatvecAccelerator matvec_accelerator;
        // Low-hardware optimizations: quantized KV cache, AirLLM/FlexGen layer streaming,
        // cooperative CPU/GPU intra-layer row splitting, and PowerInfer FFN sparsity gating.
        KvQuant kv_quant = KvQuant::Fp32;
        bool allow_layer_streaming = false;
        uint32_t max_resident_layers = 0;  // 0 = auto from hardware profile budget
        float hybrid_gpu_split = 1.0f;     // (0,1) splits each GPU layer rows between GPU and CPU pool
        float ffn_sparsity_threshold = 0.0f;
        // Online int8 activation quantisation for Q8_0/Q4_0/Q4_K rows. Opt-in:
        // llama.cpp ships this as the standard fast path, but it changes logits
        // slightly, so a caller must ask for it explicitly.
        bool int8_activations = false;
        // Prompt tokens projected together per weight pass. 1 = token-serial.
        // Dense Llama/Qwen-style layers only; MoE and fused-QKV models fall back.
        uint32_t prefill_batch = 4;
    };

    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    static Result<std::unique_ptr<Engine>> load(const std::string& path, const Options& options,
                                                const HardwareProfile* hw = nullptr);

    const ModelInfo& info() const { return info_; }
    const Tokenizer& tokenizer() const { return tokenizer_; }
    const ChatTemplate& chat_template() const { return chat_template_; }
    uint32_t n_ctx() const { return info_.n_ctx_configured; }
    uint32_t thread_count() const { return pool_.concurrency(); }
    uint32_t position() const { return pos_; }
    uint64_t memory_bytes() const;
    // Number of matvec calls served by the int8 activation kernels since load.
    uint64_t int8_matvec_calls() const { return int8_matvec_calls_; }
    // Allocations made inside the eval/sample token loop. Should stay 0.
    uint64_t hot_path_allocations() const { return hot_path_allocations_; }

    void reset();
    void cancel();
    bool cancelled() const { return cancel_.load(std::memory_order_relaxed); }
    void clear_cancel() { cancel_.store(false); }

    // Evaluates tokens at start_pos (KV cache must already contain [0,start_pos)).
    VoidResult eval(const std::vector<int32_t>& tokens, uint32_t start_pos,
                    const CancelFn& should_cancel = nullptr);
    const std::vector<float>& logits() const { return logits_; }

    // Streams a completion for already-tokenised prompt ids.
    Result<GenerationStats> generate_ids(const std::vector<int32_t>& prompt, const GenerationParams& params,
                                         const TokenCallback& on_token, const CancelFn& should_cancel = nullptr);
    Result<GenerationStats> generate_text(const std::string& prompt, const GenerationParams& params,
                                          const TokenCallback& on_token, bool add_special = true,
                                          const CancelFn& should_cancel = nullptr);

    // Picks the next token from the current logits (exposed for tests/benchmarks).
    int32_t sample(const GenerationParams& params, const std::vector<int32_t>& recent) const;

    // Reference logits for a fixed prompt without sampling (test/verification).
    Result<std::vector<float>> logits_for(const std::vector<int32_t>& tokens);

private:
    Engine() = default;
    struct TensorRef {
        const uint8_t* data = nullptr;
        gguf::TensorType type = gguf::TensorType::F32;
        uint64_t rows = 0;
        uint64_t cols = 0;
        bool present() const { return data != nullptr; }
    };
    struct Layer {
        TensorRef attn_norm, attn_q, attn_k, attn_v, attn_qkv, attn_out;
        TensorRef post_attn_norm, ffn_norm, post_ffn_norm;
        TensorRef ffn_gate, ffn_up, ffn_down;
        TensorRef attn_q_bias, attn_k_bias, attn_v_bias, attn_qkv_bias;
        TensorRef q_norm, k_norm;
        // Sparse MoE (Qwen2MoE / Qwen3MoE / Mixtral)
        TensorRef ffn_gate_inp, ffn_gate_exps, ffn_up_exps, ffn_down_exps;
        TensorRef ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp, ffn_gate_inp_shexp;
        std::vector<TensorRef> ffn_gate_exp_list, ffn_up_exp_list, ffn_down_exp_list;
    };

    Status bind_tensors();
    TensorRef bind(const std::string& name, uint64_t rows, uint64_t cols, bool required);
    TensorRef bind_exps(const std::string& name, uint32_t n_exp, uint64_t rows, uint64_t cols);
    const Layer* resolve_layer(uint32_t layer) const;
    void store_kv(uint32_t layer, uint32_t pos, const float* k, const float* v);
    VoidResult embed_row(int32_t token, float* out) const;
    void rmsnorm(const float* x, const float* w, float* out, uint32_t n) const;
    void rope(float* q, float* k, uint32_t pos) const;
    void attention(uint32_t layer, const float* q, float* out, uint32_t n_past) const;
    VoidResult eval_one(int32_t token, uint32_t pos, const CancelFn& should_cancel, bool final_token);
    VoidResult eval_tile(const int32_t* tokens, uint32_t start_pos, uint32_t count, const CancelFn& should_cancel,
                         bool final_token);
    void matvec(const TensorRef& w, const float* x, float* y, const char* what,
                uint32_t layer_index = UINT32_MAX) const;
    int32_t select_token(const GenerationParams& params, const std::vector<int32_t>& recent) const;

    gguf::File file_;
    Tokenizer tokenizer_;
    ChatTemplate chat_template_;
    ModelInfo info_;

    std::vector<uint8_t> blob_;
    std::vector<uint64_t> tensor_offsets_;
    std::vector<uint8_t> tensor_resident_;
    std::vector<std::vector<size_t>> layer_tensor_indices_;
    bool layer_streaming_ = false;
    uint32_t resident_layers_ = 0;
    mutable int32_t streamed_layer_loaded_ = -1;
    mutable std::vector<uint8_t> stream_layer_buf_;
    mutable Layer streamed_layer_refs_;
    // F32 replacements for tensors modified by a LoRA adapter.
    std::map<std::string, std::vector<float>> lora_overrides_;
    std::vector<Layer> layers_;
    TensorRef tok_embd_, out_norm_, out_weight_;
    bool split_rope_pairs_ = false;
    std::vector<float> rope_inv_freq_;
    std::vector<float> rope_attn_factor_;

    mutable ThreadPool pool_{1};
    std::vector<float> x_, hb_, hb2_, q_, k_, v_, qkv_buf_, attn_out_, gate_, up_, ffn_gate_up_buf_, ff_, logits_;
    std::vector<float> moe_router_logits_, moe_acc_, moe_sub_;
    mutable std::vector<uint8_t> moe_used_;
    // Prefill scratch: one row per token in the current tile.
    uint32_t prefill_batch_ = 1;
    bool batched_prefill_ok_ = false;
    std::vector<float> pb_x_, pb_n_, pb_q_, pb_k_, pb_v_, pb_attn_, pb_gate_, pb_up_, pb_ff_;
    // Sampling scratch, sized at load so select_token does not allocate.
    mutable std::vector<float> sample_scores_;
    mutable std::vector<uint32_t> sample_idx_;
    mutable uint64_t hot_path_allocations_ = 0;
    KvQuant kv_quant_ = KvQuant::Fp32;
    std::vector<float> k_cache_, v_cache_;
    std::vector<uint16_t> k_cache_f16_, v_cache_f16_;
    std::vector<int8_t> k_cache_q8_, v_cache_q8_;
    std::vector<float> k_scale_q8_, v_scale_q8_;
    std::vector<uint8_t> k_cache_q4_, v_cache_q4_;
    std::vector<float> k_scale_q4_, v_scale_q4_;
    uint32_t pos_ = 0;
    std::atomic<bool> cancel_{false};
    mutable std::mt19937_64 rng_{std::random_device{}()};
    // Serialises generation: one KV cache, one streaming buffer.
    mutable std::mutex generate_mutex_;
    bool bind_error_ = false;
    std::string bind_error_message_;
    uint32_t gpu_layers_ = 0;
    float hybrid_gpu_split_ = 1.0f;
    float ffn_sparsity_threshold_ = 0.0f;
    bool int8_activations_ = false;
    mutable std::vector<int8_t> act_q8_;
    mutable std::vector<float> act_q8_scale_;
    mutable uint64_t int8_matvec_calls_ = 0;
    MatvecAccelerator matvec_accelerator_;
    mutable std::atomic<uint64_t> gpu_matvec_calls_{0};
    mutable std::atomic<uint64_t> cpu_matvec_calls_{0};
    mutable uint64_t eval_layers_streamed_ = 0;
    mutable uint64_t eval_streamed_bytes_ = 0;
};

}  // namespace tn
