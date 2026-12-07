// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/chat.hpp"

#include <cstdio>
#include <random>

#include "tn/fs.hpp"
#include "tn/log.hpp"

namespace tn {
namespace {

std::string make_id() {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "chat-%08llx", static_cast<unsigned long long>(Clock::monotonic_ns() & 0xFFFFFFFFull));
    return buf;
}

std::string short_title(const std::string& text) {
    std::string t = text;
    for (auto& c : t) {
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    }
    if (t.size() > 64) {
        t.resize(61);
        t += "...";
    }
    return t.empty() ? "Untitled" : t;
}

}  // namespace

ChatSession ChatSession::create(const std::string& model_path, const std::string& system_prompt) {
    ChatSession s;
    s.id_ = make_id();
    s.title_ = "New chat";
    s.model_path_ = model_path;
    s.created_at_ = Clock::iso8601_now();
    s.updated_at_ = s.created_at_;
    if (!system_prompt.empty()) s.add("system", system_prompt);
    return s;
}

Result<ChatSession> ChatSession::load(const std::string& path) {
    auto text = fs::read_file(path);
    if (!text.ok()) return Result<ChatSession>::failure(text.status);
    auto j = Json::parse(*text);
    if (!j.ok()) return Result<ChatSession>::failure(j.status);
    return from_json(*j);
}

Json ChatSession::to_json() const {
    Json j = Json::object();
    j["id"] = id_;
    j["title"] = title_;
    j["model_path"] = model_path_;
    j["created_at"] = created_at_;
    j["updated_at"] = updated_at_;
    Json msgs = Json::array();
    for (const auto& e : history_) {
        Json m = Json::object();
        m["role"] = e.role;
        m["content"] = e.content;
        m["created_at"] = e.created_at;
        m["stats"] = e.stats;
        msgs.push_back(m);
    }
    j["messages"] = msgs;
    return j;
}

Result<ChatSession> ChatSession::from_json(const Json& j) {
    ChatSession s;
    s.id_ = j["id"].as_string(make_id());
    s.title_ = j["title"].as_string("Untitled");
    s.model_path_ = j["model_path"].as_string("");
    s.created_at_ = j["created_at"].as_string(Clock::iso8601_now());
    s.updated_at_ = j["updated_at"].as_string(s.created_at_);
    const Json& msgs = j["messages"];
    for (size_t i = 0; i < msgs.size(); ++i) {
        ChatEntry e;
        e.role = msgs[i]["role"].as_string("user");
        e.content = msgs[i]["content"].as_string("");
        e.created_at = msgs[i]["created_at"].as_string("");
        e.stats = msgs[i]["stats"];
        s.history_.push_back(std::move(e));
    }
    return Result<ChatSession>::success(std::move(s));
}

Status ChatSession::save(const std::string& path) const {
    Status st = fs::ensure_dirs(fs::dirname(path));
    if (!st.ok()) return st;
    return to_json().write_file(path, 2);
}

Status ChatSession::save_to_dir(const std::string& dir) const {
    return save(fs::join(dir, id_ + ".json"));
}

void ChatSession::set_system_prompt(const std::string& prompt) {
    if (!history_.empty() && history_.front().role == "system") {
        if (prompt.empty()) {
            history_.erase(history_.begin());
        } else {
            history_.front().content = prompt;
        }
        return;
    }
    if (!prompt.empty()) history_.insert(history_.begin(), ChatEntry{"system", prompt, Clock::iso8601_now(), Json()});
}

std::string ChatSession::system_prompt() const {
    if (!history_.empty() && history_.front().role == "system") return history_.front().content;
    return "";
}

void ChatSession::clear() {
    const std::string sys = system_prompt();
    history_.clear();
    if (!sys.empty()) history_.insert(history_.begin(), ChatEntry{"system", sys, Clock::iso8601_now(), Json()});
    updated_at_ = Clock::iso8601_now();
}

void ChatSession::add(const std::string& role, const std::string& content) {
    history_.push_back(ChatEntry{role, content, Clock::iso8601_now(), Json()});
    if (title_ == "New chat" && role == "user") title_ = short_title(content);
    updated_at_ = Clock::iso8601_now();
}

std::string ChatSession::build_prompt(const ChatTemplate& tmpl, const Tokenizer& tok, uint32_t n_ctx,
                                      bool* trimmed) const {
    if (trimmed) *trimmed = false;
    std::vector<ChatMessage> messages;
    for (const auto& e : history_) messages.push_back(ChatMessage{e.role, e.content});
    std::string prompt = tmpl.format(messages);
    // Drop the oldest exchange until it fits (system message is preserved).
    size_t drop_from = (!messages.empty() && messages.front().role == "system") ? 1 : 0;
    while (tok.encode(prompt, true).size() + 64 >= n_ctx && messages.size() > drop_from + 2) {
        messages.erase(messages.begin() + static_cast<long>(drop_from));
        if (drop_from + 2 <= messages.size()) messages.erase(messages.begin() + static_cast<long>(drop_from));
        prompt = tmpl.format(messages);
        if (trimmed) *trimmed = true;
    }
    return prompt;
}

Result<GenerationStats> ChatSession::run_turn(Engine& engine, const std::string& user_text,
                                              const GenerationParams& params, const TokenCallback& on_token,
                                              const CancelFn& should_cancel) {
    add("user", user_text);
    bool trimmed = false;
    const std::string prompt = build_prompt(engine.chat_template(), engine.tokenizer(), engine.n_ctx(), &trimmed);
    if (trimmed) TN_WARN("chat", "history trimmed to fit the context window");
    std::string reply;
    auto stats = engine.generate_text(
        prompt, params,
        [&](int32_t id, const std::string& piece) {
            reply += piece;
            if (on_token) return on_token(id, piece);
            return true;
        },
        true, should_cancel);
    if (!stats.ok()) {
        // Keep the user message so nothing is silently lost.
        return Result<GenerationStats>::failure(stats.status);
    }
    ChatEntry e{"assistant", reply, Clock::iso8601_now(), stats->to_json()};
    history_.push_back(std::move(e));
    updated_at_ = Clock::iso8601_now();
    return stats;
}

}  // namespace tn
