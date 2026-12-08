// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/tokenizer.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

#include "tn/log.hpp"

namespace tn {
namespace {

const char* kSpaceMark = "\xE2\x96\x81";  // U+2581 LOWER ONE EIGHTH BLOCK

// UTF-8 decoding that never reads past `end`. Invalid bytes decode as 0xFFFD.
uint32_t utf8_next(const std::string& s, size_t& i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) {
        ++i;
        return c;
    }
    uint32_t cp = 0;
    int extra = 0;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
    else { ++i; return 0xFFFD; }
    if (i + static_cast<size_t>(extra) >= s.size()) { i = s.size(); return 0xFFFD; }
    for (int k = 1; k <= extra; ++k) {
        const unsigned char cc = static_cast<unsigned char>(s[i + static_cast<size_t>(k)]);
        if ((cc & 0xC0) != 0x80) { ++i; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    i += static_cast<size_t>(extra) + 1;
    return cp;
}

void utf8_append(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool is_space_cp(uint32_t cp) { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C; }
bool is_digit_cp(uint32_t cp) { return cp >= '0' && cp <= '9'; }
// GPT-2's \p{L} and \p{N} approximations: ASCII letters/digits plus any
// non-ASCII codepoint, which keeps German/French/CJK text in one chunk.
bool is_letter_cp(uint32_t cp) {
    if (cp < 0x80) return (cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z');
    if (cp == 0xFFFD) return false;
    return true;
}
bool is_symbol_cp(uint32_t cp) { return !is_space_cp(cp) && !is_digit_cp(cp) && !is_letter_cp(cp); }

// GPT-2 byte <-> unicode mapping (the "bytes_to_unicode" table).
struct ByteUnicode {
    std::unordered_map<unsigned, uint32_t> byte_to_cp;
    std::unordered_map<uint32_t, unsigned> cp_to_byte;

    ByteUnicode() {
        std::vector<int> bs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            byte_to_cp[static_cast<unsigned>(bs[i])] = static_cast<uint32_t>(cs[i]);
            cp_to_byte[static_cast<uint32_t>(cs[i])] = static_cast<unsigned>(bs[i]);
        }
    }
};

const ByteUnicode& byte_unicode() {
    static ByteUnicode table;
    return table;
}

std::string byte_encode(const std::string& text) {
    const ByteUnicode& t = byte_unicode();
    std::string out;
    out.reserve(text.size() + text.size() / 2);
    for (unsigned char c : text) utf8_append(out, t.byte_to_cp.at(c));
    return out;
}

std::string byte_decode(const std::string& text) {
    const ByteUnicode& t = byte_unicode();
    std::string out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        uint32_t cp = utf8_next(text, i);
        auto it = t.cp_to_byte.find(cp);
        if (it != t.cp_to_byte.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            utf8_append(out, cp);
        }
    }
    return out;
}

// GPT-2 pre-tokenisation:
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// Every branch advances `i`, which is what keeps this loop O(n) per call.
void pretokenize_gpt2(const std::string& text, std::vector<std::string>& out) {
    size_t i = 0;
    const size_t n = text.size();
    while (i < n) {
        const size_t start = i;
        size_t after = i;
        const uint32_t cp = utf8_next(text, after);

        if (cp == '\'') {
            static const char* contractions[] = {"s", "t", "re", "ve", "m", "ll", "d"};
            bool matched = false;
            for (const char* c : contractions) {
                const size_t len = std::strlen(c);
                if (after + len <= n && text.compare(after, len, c) == 0) {
                    out.emplace_back(text, start, after + len - start);
                    i = after + len;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }

        if (is_space_cp(cp)) {
            size_t run_end = after;
            while (run_end < n) {
                size_t probe = run_end;
                if (!is_space_cp(utf8_next(text, probe))) break;
                run_end = probe;
            }
            if (run_end == n) {
                out.emplace_back(text, start, run_end - start);
                i = run_end;
                continue;
            }
            if (run_end - start == 1) {
                // A single space binds to the following word/number/symbol run.
                size_t k = run_end;
                size_t probe = run_end;
                const uint32_t c2 = utf8_next(text, probe);
                auto consume = [&](bool (*pred)(uint32_t)) {
                    size_t cur = run_end;
                    while (cur < n) {
                        size_t next = cur;
                        if (!pred(utf8_next(text, next))) break;
                        cur = next;
                    }
                    return cur;
                };
                if (is_letter_cp(c2)) k = consume(is_letter_cp);
                else if (is_digit_cp(c2)) k = consume(is_digit_cp);
                else if (is_symbol_cp(c2)) k = consume(is_symbol_cp);
                if (k <= run_end) k = run_end + (after - run_end);  // at least the codepoint
                out.emplace_back(text, start, k - start);
                i = k;
                continue;
            }
            // Whitespace-only chunk: everything except the last space, which is
            // picked up by the next iteration together with the following word.
            out.emplace_back(text, start, run_end - start - 1);
            i = run_end - 1;
            continue;
        }

        bool (*pred)(uint32_t) = nullptr;
        if (is_letter_cp(cp)) pred = is_letter_cp;
        else if (is_digit_cp(cp)) pred = is_digit_cp;
        else if (is_symbol_cp(cp)) pred = is_symbol_cp;
        if (pred) {
            size_t cur = after;
            while (cur < n) {
                size_t probe = cur;
                if (!pred(utf8_next(text, probe))) break;
                cur = probe;
            }
            out.emplace_back(text, start, cur - start);
            i = cur;
            continue;
        }
        // Fallback: exactly one codepoint.
        i = after;
        out.emplace_back(text, start, i - start);
    }
}

}  // namespace

const std::string& Tokenizer::token(int32_t id) const {
    static const std::string empty;
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return empty;
    return id_to_token_[static_cast<size_t>(id)];
}

bool Tokenizer::has_token(const std::string& text) const { return token_to_id_.count(text) != 0; }

int32_t Tokenizer::token_id(const std::string& text) const {
    auto it = token_to_id_.find(text);
    return it == token_to_id_.end() ? -1 : it->second;
}

bool Tokenizer::is_control(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= types_.size()) return false;
    const int32_t t = types_[static_cast<size_t>(id)];
    return t == static_cast<int32_t>(TokenType::Control) || t == static_cast<int32_t>(TokenType::UserDefined);
}

Result<Tokenizer> Tokenizer::from_gguf(const gguf::File& file) {
    Tokenizer t;
    if (!file.get_string("tokenizer.ggml.model", t.model_)) {
        return Result<Tokenizer>::failure(Code::ParseError, "gguf: tokenizer.ggml.model missing");
    }
    if (!file.get_string_array("tokenizer.ggml.tokens", t.id_to_token_)) {
        return Result<Tokenizer>::failure(Code::ParseError, "gguf: tokenizer.ggml.tokens missing");
    }
    if (t.id_to_token_.empty()) return Result<Tokenizer>::failure(Code::ParseError, "gguf: empty vocabulary");
    {
        std::vector<double> scores;
        file.get_float_array("tokenizer.ggml.scores", scores);
        t.scores_.assign(scores.begin(), scores.end());
    }
    if (t.scores_.size() < t.id_to_token_.size()) t.scores_.resize(t.id_to_token_.size(), 0.0f);

    if (const gguf::Value* types = file.find("tokenizer.ggml.token_type")) {
        if (types->type == gguf::ValueType::Array) {
            t.types_.reserve(types->arr.size());
            for (const auto& v : types->arr) t.types_.push_back(static_cast<int32_t>(v.as_int()));
        }
    }
    if (t.types_.size() < t.id_to_token_.size()) t.types_.resize(t.id_to_token_.size(), 1);
    std::vector<std::string> merges;
    file.get_string_array("tokenizer.ggml.merges", merges);
    int64_t id64 = 0;
    if (file.get_int("tokenizer.ggml.bos_token_id", id64)) t.bos_id_ = static_cast<int32_t>(id64);
    if (file.get_int("tokenizer.ggml.eos_token_id", id64)) t.eos_id_ = static_cast<int32_t>(id64);
    if (file.get_int("tokenizer.ggml.unknown_token_id", id64)) t.unk_id_ = static_cast<int32_t>(id64);
    bool add_bos = true;
    file.get_bool("tokenizer.ggml.add_bos_token", add_bos);
    t.add_bos_ = add_bos;
    bool add_space = false;
    file.get_bool("tokenizer.ggml.add_space_prefix", add_space);
    t.add_space_prefix_ = add_space;
    file.get_string("tokenizer.chat_template", t.chat_template_source_);

    for (size_t id = 0; id < t.id_to_token_.size(); ++id) {
        t.token_to_id_.emplace(t.id_to_token_[id], static_cast<int32_t>(id));
    }
    for (size_t i = 0; i < merges.size(); ++i) {
        t.merge_rank_.emplace(merges[i], static_cast<int32_t>(i));
    }
    // Special tokens that must survive literal encoding (chat markup).
    for (size_t id = 0; id < t.id_to_token_.size(); ++id) {
        const int32_t type = t.types_[id];
        if (type == static_cast<int32_t>(TokenType::Control) ||
            type == static_cast<int32_t>(TokenType::UserDefined)) {
            const std::string& s = t.id_to_token_[id];
            if (!s.empty()) t.specials_.emplace_back(s, static_cast<int32_t>(id));
        }
    }
    std::sort(t.specials_.begin(), t.specials_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    t.nl_id_ = t.token_id("\n");
    if (t.bos_id_ < 0 && !t.id_to_token_.empty()) t.bos_id_ = 0;
    TN_INFO("tokenizer", "%s vocab=%zu merges=%zu specials=%zu bos=%d eos=%d", t.model_.c_str(), t.id_to_token_.size(),
            merges.size(), t.specials_.size(), t.bos_id_, t.eos_id_);
    return Result<Tokenizer>::success(std::move(t));
}

void Tokenizer::emit_bytes(const std::string& bytes, std::vector<int32_t>& out) const {
    for (unsigned char c : bytes) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", c);
        auto it = token_to_id_.find(name);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
        } else if (unk_id_ >= 0) {
            out.push_back(unk_id_);
        }
    }
}

void Tokenizer::encode_gpt2(const std::string& text, std::vector<int32_t>& out) const {
    std::vector<std::string> chunks;
    pretokenize_gpt2(text, chunks);
    for (const std::string& chunk : chunks) {
        std::string encoded = byte_encode(chunk);
        // Split into UTF-8 codepoints (each encoded symbol is one token char)
        std::vector<std::string> symbols;
        size_t i = 0;
        while (i < encoded.size()) {
            const size_t start = i;
            utf8_next(encoded, i);
            symbols.emplace_back(encoded, start, i - start);
        }
        while (symbols.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = SIZE_MAX;
            for (size_t k = 0; k + 1 < symbols.size(); ++k) {
                const std::string key = symbols[k] + " " + symbols[k + 1];
                auto it = merge_rank_.find(key);
                if (it != merge_rank_.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = k;
                }
            }
            if (best_idx == SIZE_MAX) break;
            symbols[best_idx] += symbols[best_idx + 1];
            symbols.erase(symbols.begin() + static_cast<long>(best_idx) + 1);
        }
        bool all_known = true;
        for (const auto& s : symbols) {
            if (token_to_id_.find(s) == token_to_id_.end()) {
                all_known = false;
                break;
            }
        }
        if (all_known) {
            for (const auto& s : symbols) out.push_back(token_to_id_.at(s));
        } else {
            emit_bytes(chunk, out);
        }
    }
}

void Tokenizer::encode_spm(const std::string& text, std::vector<int32_t>& out) const {
    std::string escaped;
    escaped.reserve(text.size() + 4);
    const bool starts_with_space = !text.empty() && text.front() == ' ';
    if (!starts_with_space) escaped += kSpaceMark;
    for (char c : text) {
        if (c == ' ') {
            escaped += kSpaceMark;
        } else {
            escaped.push_back(c);
        }
    }
    // Split into codepoint symbols.
    std::vector<std::string> symbols;
    size_t i = 0;
    while (i < escaped.size()) {
        const size_t start = i;
        utf8_next(escaped, i);
        symbols.emplace_back(escaped, start, i - start);
    }
    // Greedy score-based merging (SentencePiece BPE).
    while (symbols.size() > 1) {
        float best_score = -std::numeric_limits<float>::infinity();
        size_t best_idx = SIZE_MAX;
        for (size_t k = 0; k + 1 < symbols.size(); ++k) {
            const std::string merged = symbols[k] + symbols[k + 1];
            auto it = token_to_id_.find(merged);
            if (it == token_to_id_.end()) continue;
            const float score = scores_[static_cast<size_t>(it->second)];
            if (score > best_score) {
                best_score = score;
                best_idx = k;
            }
        }
        if (best_idx == SIZE_MAX) break;
        symbols[best_idx] += symbols[best_idx + 1];
        symbols.erase(symbols.begin() + static_cast<long>(best_idx) + 1);
    }
    for (const auto& s : symbols) {
        auto it = token_to_id_.find(s);
        if (it != token_to_id_.end()) {
            out.push_back(it->second);
            continue;
        }
        // Byte fallback for unknown symbols (SentencePiece byte tokens).
        const std::string raw = s == kSpaceMark ? " " : s;
        emit_bytes(raw, out);
    }
}

void Tokenizer::encode_plain(const std::string& text, std::vector<int32_t>& out) const {
    if (model_ == "gpt2" || model_ == "qwen2" || model_ == "phi3") {
        encode_gpt2(text, out);
    } else {
        encode_spm(text, out);
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool add_special) const {
    std::vector<int32_t> out;
    if (!valid()) return out;
    if (add_special && add_bos_ && bos_id_ >= 0) out.push_back(bos_id_);
    size_t pos = 0;
    while (pos < text.size()) {
        // Longest special-token match at the current position.
        int32_t special = -1;
        size_t special_len = 0;
        for (const auto& sp : specials_) {
            if (sp.first.size() <= text.size() - pos && text.compare(pos, sp.first.size(), sp.first) == 0) {
                special = sp.second;
                special_len = sp.first.size();
                break;
            }
        }
        if (special >= 0) {
            out.push_back(special);
            pos += special_len;
            continue;
        }
        // Find the next special token start.
        size_t next = text.size();
        for (size_t p = pos + 1; p < text.size(); ++p) {
            for (const auto& sp : specials_) {
                if (sp.first.size() <= text.size() - p && text.compare(p, sp.first.size(), sp.first) == 0) {
                    next = p;
                    goto found;
                }
            }
        }
    found:
        encode_plain(text.substr(pos, next - pos), out);
        pos = next;
    }
    return out;
}

std::string Tokenizer::decode(int32_t id) const {
    if (id < 0 || static_cast<size_t>(id) >= id_to_token_.size()) return "";
    const std::string& s = id_to_token_[static_cast<size_t>(id)];
    const int32_t type = types_[static_cast<size_t>(id)];
    if (type == static_cast<int32_t>(TokenType::Byte) || (s.size() == 6 && s.rfind("<0x", 0) == 0 && s.back() == '>')) {
        // <0xXX> byte token
        if (s.size() == 6) {
            const char* hex = s.c_str() + 3;
            char* end = nullptr;
            const long v = std::strtol(hex, &end, 16);
            if (end && *end == '>') return std::string(1, static_cast<char>(v));
        }
    }
    if (model_ == "gpt2" || model_ == "qwen2" || model_ == "phi3") {
        return byte_decode(s);
    }
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 3, kSpaceMark) == 0) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(s[i]);
            ++i;
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids, bool skip_special) const {
    std::string out;
    out.reserve(ids.size() * 2);
    for (int32_t id : ids) {
        if (skip_special && is_control(id)) continue;
        out += decode(id);
    }
    return out;
}

std::string ChatTemplate::format(const std::vector<ChatMessage>& messages) const {
    std::string out;
    switch (kind) {
        case ChatFormat::ChatML:
            for (const auto& m : messages) {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            }
            out += "<|im_start|>assistant\n";
            break;
        case ChatFormat::Llama3:
            out += "<|begin_of_text|>";
            for (const auto& m : messages) {
                out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
            }
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
            break;
        case ChatFormat::Llama2:
            for (const auto& m : messages) {
                if (m.role == "system") {
                    out += "[INST] <<SYS>>\n" + m.content + "\n<</SYS>>\n\n";
                } else if (m.role == "user") {
                    out += m.content + " [/INST]";
                } else {
                    out += m.content + "</s>";
                }
            }
            break;
        case ChatFormat::Gemma:
            for (const auto& m : messages) {
                const std::string role = (m.role == "assistant") ? "model" : "user";
                out += "<start_of_turn>" + role + "\n" + m.content + "<end_of_turn>\n";
            }
            out += "<start_of_turn>model\n";
            break;
        case ChatFormat::Phi3:
            for (const auto& m : messages) {
                out += "<|" + m.role + "|>\n" + m.content + "<|end|>\n";
            }
            out += "<|assistant|>\n";
            break;
        case ChatFormat::Zephyr:
            for (const auto& m : messages) {
                out += "<|" + m.role + "|>\n" + m.content + "</s>\n";
            }
            out += "<|assistant|>\n";
            break;
        case ChatFormat::Qwen:
            for (const auto& m : messages) {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            }
            out += "<|im_start|>assistant\n";
            break;
        case ChatFormat::Plain:
        default:
            for (const auto& m : messages) {
                if (m.role == "system") {
                    out += m.content + "\n\n";
                } else if (m.role == "user") {
                    out += "User: " + m.content + "\n";
                } else {
                    out += "Assistant: " + m.content + "\n";
                }
            }
            out += "Assistant:";
            break;
    }
    return out;
}

ChatTemplate ChatTemplate::detect(const Tokenizer& tokenizer, const std::string& gguf_template) {
    ChatTemplate t;
    const std::string& s = gguf_template;
    auto contains = [&](const char* needle) { return s.find(needle) != std::string::npos; };
    auto add_stop = [&](const char* tok) {
        const int32_t id = tokenizer.token_id(tok);
        if (id >= 0) t.stop_tokens.push_back(id);
    };
    if (contains("<|im_start|>")) {
        t.kind = ChatFormat::ChatML;
        t.name = "chatml";
        add_stop("<|im_end|>");
        add_stop("<|im_start|>");
    } else if (contains("<|start_header_id|>")) {
        t.kind = ChatFormat::Llama3;
        t.name = "llama3";
        add_stop("<|eot_id|>");
        add_stop("<|end_of_text|>");
    } else if (contains("<start_of_turn>")) {
        t.kind = ChatFormat::Gemma;
        t.name = "gemma";
        add_stop("<end_of_turn>");
    } else if (contains("<|end|>")) {
        t.kind = ChatFormat::Phi3;
        t.name = "phi3";
        add_stop("<|end|>");
    } else if (contains("<|user|>") && contains("<|assistant|>") && contains("eos_token")) {
        t.kind = ChatFormat::Zephyr;
        t.name = "zephyr";
        add_stop("</s>");
    } else if (contains("[INST]")) {
        t.kind = ChatFormat::Llama2;
        t.name = "llama2";
        add_stop("</s>");
    } else {
        t.kind = ChatFormat::Plain;
        t.name = "plain";
        if (tokenizer.eos_id() >= 0) t.stop_tokens.push_back(tokenizer.eos_id());
    }
    // EOS always terminates a turn.
    if (tokenizer.eos_id() >= 0 &&
        std::find(t.stop_tokens.begin(), t.stop_tokens.end(), tokenizer.eos_id()) == t.stop_tokens.end()) {
        t.stop_tokens.push_back(tokenizer.eos_id());
    }
    return t;
}

}  // namespace tn
