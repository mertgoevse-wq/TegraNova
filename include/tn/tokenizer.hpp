// Tokenizer: GPT-2 byte-level BPE and llama/SentencePiece BPE as stored in
// GGUF metadata. Chat templates are detected from tokenizer.chat_template.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "tn/gguf.hpp"
#include "tn/status.hpp"

namespace tn {

enum class TokenType : int32_t {
    Undefined = 0,
    Normal = 1,
    Unknown = 2,
    Control = 3,
    UserDefined = 4,
    Unused = 5,
    Byte = 6,
};

struct TokenizerConfig {
    std::string model;  // "gpt2", "llama", "spm", ...
    std::vector<std::string> tokens;
    std::vector<float> scores;
    std::vector<int32_t> types;
    std::vector<std::string> merges;
    int32_t bos_id = -1;
    int32_t eos_id = -1;
    int32_t unk_id = -1;
    int32_t pad_id = -1;
    int32_t nl_id = -1;
    bool add_bos = true;
    bool add_space_prefix = false;
    std::string chat_template;
};

class Tokenizer {
public:
    Tokenizer() = default;
    static Result<Tokenizer> from_gguf(const gguf::File& file);

    bool valid() const { return !id_to_token_.empty(); }
    const std::string& model() const { return model_; }
    const std::string& chat_template_source() const { return chat_template_source_; }
    size_t vocab_size() const { return id_to_token_.size(); }
    const std::string& token(int32_t id) const;
    bool has_token(const std::string& text) const;
    int32_t token_id(const std::string& text) const;  // -1 if absent
    bool is_control(int32_t id) const;
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t nl_id() const { return nl_id_; }

    // Encodes text. Special tokens embedded in the text (chat markup) become
    // their single token ids instead of being spelled out.
    std::vector<int32_t> encode(const std::string& text, bool add_special = true) const;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const;
    std::string decode(int32_t id) const;

private:
    void encode_plain(const std::string& text, std::vector<int32_t>& out) const;
    void encode_gpt2(const std::string& text, std::vector<int32_t>& out) const;
    void encode_spm(const std::string& text, std::vector<int32_t>& out) const;
    void emit_bytes(const std::string& bytes, std::vector<int32_t>& out) const;

    std::string model_;
    std::vector<std::string> id_to_token_;
    std::vector<float> scores_;
    std::vector<int32_t> types_;
    std::unordered_map<std::string, int32_t> token_to_id_;
    std::unordered_map<std::string, int32_t> merge_rank_;
    std::vector<std::pair<std::string, int32_t>> specials_;  // longest first
    int32_t bos_id_ = -1, eos_id_ = -1, unk_id_ = -1, nl_id_ = -1;
    bool add_bos_ = true;
    bool add_space_prefix_ = false;
    std::string chat_template_source_;
};

enum class ChatFormat { Plain, ChatML, Llama3, Llama2, Gemma, Phi3, Qwen, Zephyr };

struct ChatMessage {
    std::string role;     // "system", "user", "assistant"
    std::string content;
};

struct ChatTemplate {
    ChatFormat kind = ChatFormat::Plain;
    std::string name;
    std::vector<int32_t> stop_tokens;  // token ids that end an assistant turn

    // Formats a conversation and appends the assistant prefix.
    std::string format(const std::vector<ChatMessage>& messages) const;
    static ChatTemplate detect(const Tokenizer& tokenizer, const std::string& gguf_template);
};

}  // namespace tn
