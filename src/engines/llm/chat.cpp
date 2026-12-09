// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/chat.hpp"

#include <algorithm>
#include <cstdio>
#include <random>

#include "tn/fs.hpp"
#include "tn/log.hpp"

namespace tn {
namespace {

std::string make_id() {
    std::string stamp = Clock::iso8601_now();
    stamp.erase(std::remove_if(stamp.begin(), stamp.end(), [](char ch) { return ch < '0' || ch > '9'; }), stamp.end());
    char buf[48];
    std::snprintf(buf, sizeof(buf), "chat-%s-%016llx", stamp.c_str(),
                  static_cast<unsigned long long>(Clock::monotonic_ns()));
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
    if (!j.is_object() || !j["messages"].is_array())
        return Result<ChatSession>::failure(Code::ParseError, "Invalid chat transcript");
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

namespace {
bool chat_file(const std::string& name) {
    return name.size() > 10 && name.compare(0, 5, "chat-") == 0 &&
           name.compare(name.size() - 5, 5, ".json") == 0 &&
           name.find_first_not_of("0123456789abcdef-", 5) == name.size() - 5;
}

// Preserve the last complete generation across a rename failure or power loss.
// Horizon's SD filesystem may refuse to rename over an existing entry.
Status save_archive_file(const std::string& path, const std::string& data) {
    const auto backup = path + ".bak";
    if (fs::exists(path)) {
        if (fs::exists(backup)) {
            const auto removed = fs::remove_file(backup);
            if (!removed.ok()) return removed;
        }
        const auto rotated = fs::rename(path, backup);
        if (!rotated.ok()) return rotated;
    }
    const auto written = fs::write_file_atomic(path, data);
    if (!written.ok()) {
        if (fs::exists(backup) && !fs::exists(path)) fs::rename(backup, path);
        return written;
    }
    if (fs::exists(backup)) fs::remove_file(backup);
    return Status::success();
}
}  // namespace

Status ChatSession::save_to_dir(const std::string& dir) const {
    const std::string file = id_ + ".json";
    if (!chat_file(file)) return Status::error(Code::InvalidArgument, "Invalid chat ID");
    return save(fs::join(dir, file));
}

Result<std::vector<std::string>> ChatArchive::list() const {
    auto files = fs::list_dir(dir_);
    if (!files.ok()) return files;
    for (auto& file : *files) {
        if (file.size() > 4 && file.compare(file.size() - 4, 4, ".bak") == 0) file.resize(file.size() - 4);
    }
    files->erase(std::remove_if(files->begin(), files->end(), [](const auto& file) { return !chat_file(file); }),
                 files->end());
    std::sort(files->rbegin(), files->rend());
    files->erase(std::unique(files->begin(), files->end()), files->end());
    return files;
}

Result<ChatSession> ChatArchive::open(const std::string& file) const {
    if (!chat_file(file)) return Result<ChatSession>::failure(Code::InvalidArgument, "Invalid archive file");
    const auto path = fs::join(dir_, file);
    auto chat = ChatSession::load(fs::exists(path) ? path : path + ".bak");
    if (chat.ok() && chat->id() + ".json" != file)
        return Result<ChatSession>::failure(Code::ParseError, "Chat ID does not match archive file");
    return chat;
}

Status ChatArchive::save(const ChatSession& chat) const {
    const auto file = chat.id() + ".json";
    if (!chat_file(file)) return Status::error(Code::InvalidArgument, "Invalid chat ID");
    const auto directory = fs::ensure_dirs(dir_);
    if (!directory.ok()) return directory;
    const auto saved = save_archive_file(fs::join(dir_, file), chat.to_json().dump(2));
    if (!saved.ok()) return saved;
    return save_archive_file(fs::join(dir_, "active.txt"), file);
}

Status ChatArchive::remove(const std::string& id_or_file) const {
    std::string file = id_or_file;
    if (file.size() < 5 || file.compare(file.size() - 5, 5, ".json") != 0) file += ".json";
    if (!chat_file(file)) return Status::error(Code::InvalidArgument, "Invalid chat archive identifier");
    const std::string path = fs::join(dir_, file);
    const std::string bak = path + ".bak";
    if (!fs::exists(path) && !fs::exists(bak)) {
        return Status::error(Code::NotFound, "Archived chat not found: " + file);
    }
    if (fs::exists(path)) {
        const auto rm = fs::remove_file(path);
        if (!rm.ok()) return rm;
    }
    if (fs::exists(bak)) {
        const auto rm = fs::remove_file(bak);
        if (!rm.ok()) return rm;
    }
    const std::string active_path = fs::join(dir_, "active.txt");
    const auto active = fs::read_file(fs::exists(active_path) ? active_path : active_path + ".bak");
    if (active.ok() && *active == file) {
        const auto remaining = list();
        if (remaining.ok() && !remaining->empty()) {
            const auto st = save_archive_file(active_path, remaining->front());
            if (!st.ok()) return st;
        } else {
            if (fs::exists(active_path)) fs::remove_file(active_path);
            if (fs::exists(active_path + ".bak")) fs::remove_file(active_path + ".bak");
        }
    }
    return Status::success();
}

Result<std::vector<ChatSummary>> ChatArchive::summaries() const {
    auto files = list();
    if (!files.ok()) return Result<std::vector<ChatSummary>>::failure(files.status);
    std::vector<ChatSummary> out;
    for (const auto& file : *files) {
        auto chat = open(file);
        if (!chat.ok()) continue;
        ChatSummary s;
        s.file = file;
        s.id = chat->id();
        s.title = chat->title();
        s.model_path = chat->model_path();
        s.updated_at = chat->updated_at_;
        s.message_count = chat->history().size();
        out.push_back(std::move(s));
    }
    return Result<std::vector<ChatSummary>>::success(std::move(out));
}

std::vector<ChatSummary> ChatArchive::search(const std::string& query, size_t max_hits) const {
    std::vector<ChatSummary> out;
    if (query.empty() || max_hits == 0) return out;
    auto low = [](std::string s) {
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        return s;
    };
    const std::string needle = low(query);
    auto files = list();
    if (!files.ok()) return out;
    for (const auto& file : *files) {
        if (out.size() >= max_hits) break;
        auto chat = open(file);
        if (!chat.ok()) continue;
        bool matched = low(chat->title()).find(needle) != std::string::npos ||
                       low(chat->model_path()).find(needle) != std::string::npos;
        if (!matched) {
            for (const auto& e : chat->history()) {
                if (low(e.content).find(needle) != std::string::npos) {
                    matched = true;
                    break;
                }
            }
        }
        if (matched) {
            ChatSummary s;
            s.file = file;
            s.id = chat->id();
            s.title = chat->title();
            s.model_path = chat->model_path();
            s.updated_at = chat->updated_at_;
            s.message_count = chat->history().size();
            out.push_back(std::move(s));
        }
    }
    return out;
}

Result<ChatSession> ChatArchive::restore() const {
    const auto active_path = fs::join(dir_, "active.txt");
    const auto active = fs::read_file(fs::exists(active_path) ? active_path : active_path + ".bak");
    if (active.ok()) {
        auto chat = open(*active);
        if (chat.ok()) return chat;
    }
    const auto files = list();
    if (!files.ok()) return Result<ChatSession>::failure(files.status);
    for (const auto& file : *files) {
        auto chat = open(file);
        if (chat.ok()) return chat;
    }
    const auto legacy = fs::join(dir_, "session.json");
    if (!files->empty() || !fs::exists(legacy))
        return Result<ChatSession>::failure(Code::NotFound, "No readable archived chat");
    const auto old = ChatSession::load(legacy);
    if (!old.ok()) return old;
    ChatSession imported = *old;
    imported.id_ = make_id();
    if (imported.title_ == "Untitled") {
        const auto first_user = std::find_if(imported.history_.begin(), imported.history_.end(),
                                             [](const auto& entry) { return entry.role == "user"; });
        if (first_user != imported.history_.end()) imported.title_ = short_title(first_user->content);
    }
    const auto status = save(imported);
    if (!status.ok()) return Result<ChatSession>::failure(status);
    return Result<ChatSession>::success(std::move(imported));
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
