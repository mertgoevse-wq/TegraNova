// Generates a tiny valid llama GGUF model for loader/LoRA integration tests.
// No downloaded weights, no testdata dependency: the test is reproducible in
// any checkout. F32 tensors, one layer, 256-token byte-level vocabulary (the
// GPT-2 byte alphabet, so ASCII prompts tokenise instead of collapsing to nothing).
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "tn/fs.hpp"
#include "tn/quant.hpp"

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
// q8 stores every 2-D tensor as Q8_0; 1-D norms stay F32 because the engine
// reads them as plain floats. Row widths must be a multiple of 32.
inline bool write_tiny_model(const std::string& path, const std::string& arch, bool qk_norm, uint32_t head_dim,
                             uint32_t n_embd, uint32_t n_ff, uint32_t n_head, bool q8, uint32_t ctx = 32) {
    constexpr uint32_t kVocab = 256;
    const uint32_t kCtx = ctx;
    const uint32_t kEmbd = n_embd;
    const uint32_t kHead = n_head;
    const uint32_t attention_width = kHead * head_dim;
    const uint32_t kFF = n_ff;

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

    struct PackedTensor {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type = 0;
        uint64_t offset = 0;
        std::string bytes;
    };
    std::vector<PackedTensor> packed;
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        PackedTensor p;
        p.name = t.name;
        p.dims = t.dims;
        const bool quantise = q8 && t.dims.size() == 2 && (t.dims[0] % 32) == 0;
        if (quantise) {
            p.type = 8;  // Q8_0
            const uint64_t cols = t.dims[0];
            const uint64_t rows = t.dims[1];
            for (uint64_t r = 0; r < rows; ++r) {
                const float* src = t.data.data() + r * cols;
                for (uint64_t b = 0; b < cols / 32; ++b) {
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(src[b * 32 + j]));
                    const float d = amax > 0.0f ? amax / 127.0f : 1.0f;
                    const uint16_t h = tn::fp32_to_fp16(d);
                    p.bytes.append(reinterpret_cast<const char*>(&h), 2);
                    for (int j = 0; j < 32; ++j) {
                        const long q = std::lround(src[b * 32 + j] / d);
                        const int clamped = static_cast<int>(q > 127 ? 127 : (q < -127 ? -127 : q));
                        p.bytes.push_back(static_cast<char>(static_cast<int8_t>(clamped)));
                    }
                }
            }
        } else {
            p.bytes.assign(reinterpret_cast<const char*>(t.data.data()), t.data.size() * 4);
        }
        p.offset = offset;
        offset += p.bytes.size();
        offset = (offset + 31) / 32 * 32;
        packed.push_back(std::move(p));
    }

    std::string out;
    tm_u32(out, 0x46554747u);
    tm_u32(out, 3);
    tm_u64(out, packed.size());
    tm_u64(out, kv_count);
    out += meta;
    for (const auto& p : packed) {
        tm_str(out, p.name);
        tm_u32(out, static_cast<uint32_t>(p.dims.size()));
        for (uint64_t d : p.dims) tm_u64(out, d);
        tm_u32(out, p.type);
        tm_u64(out, p.offset);
    }
    while (out.size() % 32 != 0) out.push_back('\0');
    const size_t data_start = out.size();
    out.resize(data_start + static_cast<size_t>(offset), '\0');
    for (const auto& p : packed) {
        if (!p.bytes.empty()) std::memcpy(&out[data_start + static_cast<size_t>(p.offset)], p.bytes.data(), p.bytes.size());
    }
    return tn::fs::write_file(path, out).ok();
}

inline bool write_tiny_llama_model(const std::string& path, const std::string& arch = "llama",
                                   bool qk_norm = false, uint32_t head_dim = 4, uint32_t ctx = 32) {
    return write_tiny_model(path, arch, qk_norm, head_dim, 8, 16, 2, false, ctx);
}

}  // namespace tn_test
