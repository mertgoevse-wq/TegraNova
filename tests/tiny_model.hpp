// Generates a tiny valid llama GGUF model for loader/LoRA integration tests.
// No downloaded weights, no testdata dependency: the test is reproducible in
// any checkout. F32 tensors, one layer, 256-token byte-level vocabulary (the
// GPT-2 byte alphabet, so ASCII prompts tokenise instead of collapsing to nothing).
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "tn/fs.hpp"

namespace tn_test {

inline void tm_u32(std::string& b, uint32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); }
inline void tm_u64(std::string& b, uint64_t v) { b.append(reinterpret_cast<const char*>(&v), 8); }
inline void tm_i32(std::string& b, int32_t v) { b.append(reinterpret_cast<const char*>(&v), 4); }
inline void tm_f32(std::string& b, float v) { b.append(reinterpret_cast<const char*>(&v), 4); }
inline void tm_str(std::string& b, const std::string& s) {
    tm_u64(b, s.size());
    b.append(s);
}
inline void tm_array_str(std::string& b, const std::vector<std::string>& vs) {
    tm_u32(b, 9);
    tm_u32(b, 8);
    tm_u64(b, vs.size());
    for (const auto& s : vs) tm_str(b, s);
}
inline void tm_array_i32(std::string& b, const std::vector<int32_t>& vs) {
    tm_u32(b, 9);
    tm_u32(b, 5);
    tm_u64(b, vs.size());
    for (int32_t v : vs) tm_i32(b, v);
}

struct TmTensor {
    std::string name;
    std::vector<uint64_t> dims;
    std::vector<float> data;
};

// UTF-8 encoding of one code point, used to spell the GPT-2 byte alphabet.
inline std::string tm_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return out;
}

// Token spelling of every byte in the GPT-2 byte-level BPE scheme.
inline std::vector<std::string> tm_byte_level_tokens() {
    std::vector<uint32_t> bs;
    for (uint32_t b = 33; b <= 126; ++b) bs.push_back(b);
    for (uint32_t b = 161; b <= 172; ++b) bs.push_back(b);
    for (uint32_t b = 174; b <= 255; ++b) bs.push_back(b);
    std::vector<uint32_t> cs = bs;
    uint32_t extra = 0;
    for (uint32_t b = 0; b < 256; ++b) {
        bool listed = false;
        for (uint32_t x : bs) listed = listed || x == b;
        if (!listed) {
            bs.push_back(b);
            cs.push_back(256 + extra++);
        }
    }
    std::vector<std::string> spelled(256);
    for (size_t i = 0; i < bs.size(); ++i) spelled[bs[i]] = tm_utf8(cs[i]);
    return spelled;
}

// qk_norm adds per-head Q/K RMSNorm tensors (the Qwen3 layout).
inline bool write_tiny_llama_model(const std::string& path, const std::string& arch = "llama",
                                   bool qk_norm = false, uint32_t head_dim = 4) {
    constexpr uint32_t kVocab = 256;
    constexpr uint32_t kEmbd = 8;
    constexpr uint32_t kHead = 2;
    const uint32_t attention_width = kHead * head_dim;
    constexpr uint32_t kFF = 16;
    constexpr uint32_t kCtx = 32;

    std::vector<TmTensor> tensors;
    auto add = [&](const char* name, std::vector<uint64_t> dims, float scale) {
        TmTensor t;
        t.name = name;
        t.dims = std::move(dims);
        uint64_t n = 1;
        for (uint64_t d : t.dims) n *= d;
        t.data.resize(static_cast<size_t>(n));
        for (size_t i = 0; i < t.data.size(); ++i) {
            t.data[i] = scale * std::sin(0.37f * static_cast<float>(i) + 0.11f * static_cast<float>(t.name.size()));
        }
        tensors.push_back(std::move(t));
    };
    add("token_embd.weight", {kEmbd, kVocab}, 0.2f);
    add("output_norm.weight", {kEmbd}, 1.0f);
    add("blk.0.attn_norm.weight", {kEmbd}, 1.0f);
    add("blk.0.attn_q.weight", {kEmbd, attention_width}, 0.2f);
    add("blk.0.attn_k.weight", {kEmbd, attention_width}, 0.2f);
    add("blk.0.attn_v.weight", {kEmbd, attention_width}, 0.2f);
    add("blk.0.attn_output.weight", {attention_width, kEmbd}, 0.2f);
    add("blk.0.ffn_norm.weight", {kEmbd}, 1.0f);
    add("blk.0.ffn_gate.weight", {kEmbd, kFF}, 0.2f);
    add("blk.0.ffn_up.weight", {kEmbd, kFF}, 0.2f);
    add("blk.0.ffn_down.weight", {kFF, kEmbd}, 0.2f);
    if (qk_norm) {
        add("blk.0.attn_q_norm.weight", {head_dim}, 1.0f);
        add("blk.0.attn_k_norm.weight", {head_dim}, 1.0f);
    }

    std::string meta;
    uint64_t kv_count = 0;
    const std::string p = arch + ".";
    auto key = [&](const char* k) {
        ++kv_count;
        tm_str(meta, k);
    };
    key("general.architecture"); tm_u32(meta, 8); tm_str(meta, arch);
    auto akey = [&](const char* suffix, uint32_t type) {
        ++kv_count;
        tm_str(meta, p + suffix);
        tm_u32(meta, type);
    };
    akey("block_count", 4); tm_u32(meta, 1);
    akey("embedding_length", 4); tm_u32(meta, kEmbd);
    akey("attention.head_count", 4); tm_u32(meta, kHead);
    akey("attention.head_count_kv", 4); tm_u32(meta, kHead);
    akey("feed_forward_length", 4); tm_u32(meta, kFF);
    akey("context_length", 4); tm_u32(meta, kCtx);
    akey("vocab_size", 4); tm_u32(meta, kVocab);
    akey("attention.key_length", 4); tm_u32(meta, head_dim);
    akey("rope.dimension_count", 4); tm_u32(meta, head_dim);
    akey("attention.layer_norm_rms_epsilon", 6); tm_f32(meta, 1e-5f);
    key("tokenizer.ggml.model"); tm_u32(meta, 8); tm_str(meta, "gpt2");
    std::vector<std::string> tokens = tm_byte_level_tokens();
    key("tokenizer.ggml.tokens"); tm_array_str(meta, tokens);
    key("tokenizer.ggml.token_type"); tm_array_i32(meta, std::vector<int32_t>(kVocab, 1));
    key("tokenizer.ggml.bos_token_id"); tm_u32(meta, 4); tm_u32(meta, 1);
    key("tokenizer.ggml.eos_token_id"); tm_u32(meta, 4); tm_u32(meta, 2);
    key("tokenizer.ggml.add_bos_token"); tm_u32(meta, 7); meta.push_back('\0');

    std::string out;
    tm_u32(out, 0x46554747u);
    tm_u32(out, 3);
    tm_u64(out, tensors.size());
    tm_u64(out, kv_count);
    out += meta;
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        tm_str(out, t.name);
        tm_u32(out, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) tm_u64(out, d);
        tm_u32(out, 0);  // F32
        tm_u64(out, offset);
        offset += t.data.size() * 4;
    }
    while (out.size() % 32 != 0) out.push_back('\0');
    for (const auto& t : tensors) {
        out.append(reinterpret_cast<const char*>(t.data.data()), t.data.size() * 4);
    }
    return tn::fs::write_file(path, out).ok();
}

}  // namespace tn_test
