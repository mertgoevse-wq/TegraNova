// Chat sessions: history, prompt building, persistence and streaming turns.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <vector>

#include "tn/engine.hpp"
#include "tn/json.hpp"
#include "tn/status.hpp"

namespace tn {

struct ChatEntry {
    std::string role;  // "system" | "user" | "assistant"
    std::string content;
    std::string created_at;
    Json stats;  // generation stats for assistant turns (may be null)
};

class ChatSession {
public:
    ChatSession() = default;

    static ChatSession create(const std::string& model_path, const std::string& system_prompt = "");
    static Result<ChatSession> load(const std::string& path);

    Status save(const std::string& path) const;
    Status save_to_dir(const std::string& dir) const;

    const std::string& id() const { return id_; }
    const std::string& title() const { return title_; }
    const std::string& model_path() const { return model_path_; }
    void set_model_path(const std::string& path) { model_path_ = path; }
    const std::vector<ChatEntry>& history() const { return history_; }
    void set_system_prompt(const std::string& prompt);
    std::string system_prompt() const;
    void clear();

    void add(const std::string& role, const std::string& content);
    Json to_json() const;
    static Result<ChatSession> from_json(const Json& j);

    // Builds the templated prompt for the next assistant turn. If the prompt
    // would overflow the context window, the oldest user/assistant pair is
    // dropped and a note is added to the returned report.
    std::string build_prompt(const ChatTemplate& tmpl, const Tokenizer& tok, uint32_t n_ctx, bool* trimmed = nullptr) const;

    // Runs one user turn: appends the user message, generates, appends the
    // assistant reply. on_token may be empty. The engine is reset per turn.
    Result<GenerationStats> run_turn(Engine& engine, const std::string& user_text, const GenerationParams& params,
                                     const TokenCallback& on_token, const CancelFn& should_cancel = nullptr);

private:
    friend class ChatArchive;
    std::string id_;
    std::string title_;
    std::string model_path_;
    std::string created_at_;
    std::string updated_at_;
    std::vector<ChatEntry> history_;
};

struct ChatSummary {
    std::string file;
    std::string id;
    std::string title;
    std::string model_path;
    std::string updated_at;
    size_t message_count = 0;
};

class ChatArchive {
public:
    explicit ChatArchive(std::string dir) : dir_(std::move(dir)) {}
    Result<ChatSession> restore() const;
    Result<std::vector<std::string>> list() const;
    Result<std::vector<ChatSummary>> summaries() const;
    std::vector<ChatSummary> search(const std::string& query, size_t max_hits = 10) const;
    Result<ChatSession> open(const std::string& file) const;
    Status save(const ChatSession& chat) const;
    Status remove(const std::string& id_or_file) const;

private:
    std::string dir_;
};

}  // namespace tn
