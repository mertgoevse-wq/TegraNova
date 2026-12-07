// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/cloud_chat.hpp"

#include <algorithm>

#include "tn/json.hpp"

namespace tn {
namespace {

constexpr CloudProvider providers[] = {
    {"kilo", "https://ai-gateway.kilo.ai/api/v1/chat/completions", "KILO_API_KEY", "kilo-auto/free"},
    {"nim", "https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY", "stepfun-ai/step-5-preview"},
    {"groq", "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "openai/gpt-oss-20b"},
    {"tryflama", "https://ai.tryflama.com/v1/chat/completions", "TRYFLAMA_API_KEY", "qwen3.8-27b"},
    {"local-api", "http://127.0.0.1:11434/v1/chat/completions", "TEGRANOVA_API_KEY", "tegranova"},
    {"ollama", "http://127.0.0.1:11434/v1/chat/completions", "", "qwen2.5:0.5b"},
    {"openrouter", "https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", "openrouter/free"},
};

}  // namespace

const CloudProvider* find_cloud_provider(const std::string& id) {
    for (const auto& provider : providers)
        if (id == provider.id) return &provider;
    return nullptr;
}

Result<std::string> cloud_chat(HttpTransport& transport, const CloudProvider& provider, const std::string& model,
                               const std::string& key, const std::vector<ChatMessage>& messages, int max_tokens) {
    using Reply = Result<std::string>;
    const bool ollama = std::string(provider.id) == "ollama";
    const bool local = ollama || std::string(provider.id) == "local-api";
    if (!local && !transport.supports_tls()) return Reply::failure(Code::Unsupported, "Hosted chat requires a TLS-enabled build.");
    if (model.empty() || messages.empty() || max_tokens < 1 || max_tokens > 8192)
        return Reply::failure(Code::InvalidArgument, "Specify a model, a prompt and a limit of 1-8192 output tokens.");
    if (std::any_of(key.begin(), key.end(), [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        return Reply::failure(Code::InvalidArgument, "The provider key contains invalid characters.");
    const bool kilo_free = std::string(provider.id) == "kilo" &&
        (model == "kilo-auto/free" || (model.size() > 5 && model.compare(model.size() - 5, 5, ":free") == 0));
    if (key.empty() && !kilo_free && !ollama)
        return Reply::failure(Code::Auth, std::string("Set ") + provider.key_env + " for this provider and model.");

    Json payload = Json::object();
    payload["model"] = model;
    payload["max_tokens"] = max_tokens;
    payload["stream"] = false;
    Json history = Json::array();
    size_t input_bytes = 0;
    for (const auto& message : messages) {
        if (message.role != "user" && message.role != "assistant" && message.role != "system")
            return Reply::failure(Code::InvalidArgument, "Invalid hosted chat role.");
        if (message.content.size() > 65536 - input_bytes)
            return Reply::failure(Code::Exhausted, "Hosted chat history exceeds 64 KiB. Clear it or shorten the prompt.");
        input_bytes += message.content.size();
        Json entry = Json::object();
        entry["role"] = message.role;
        entry["content"] = message.content;
        history.push_back(std::move(entry));
    }
    payload["messages"] = std::move(history);
    HttpRequest req;
    req.method = "POST";
    req.url = provider.endpoint;
    req.content_type = "application/json";
    if (!ollama && !key.empty()) req.headers.emplace_back("Authorization", "Bearer " + key);
    req.body = payload.dump();

    HttpOptions options;
    options.follow_redirects = false;
    options.timeout_ms = 90000;
    options.max_body_bytes = 1024 * 1024;
    auto response = transport.request(req, options);
    if (!response.ok()) return Reply::failure(response.status.code, local ? "The inference server is unavailable on localhost." : "Could not complete the HTTPS request.");
    if (!response->ok()) {
        const int status = response->status;
        const auto code = status == 401 || status == 403 ? Code::Auth :
                          status == 429 || status == 402 ? Code::Exhausted : Code::Network;
        return Reply::failure(code, std::string(provider.id) + " returned HTTP " + std::to_string(status) + ".");
    }
    if (response->truncated) return Reply::failure(Code::Exhausted, "Hosted chat response exceeded 1 MiB.");
    const auto parsed = Json::parse(response->body);
    if (!parsed.ok()) return Reply::failure(Code::ParseError, "Provider response was invalid JSON.");
    const auto& content = (*parsed)["choices"][size_t{0}]["message"]["content"].as_string();
    if (content.empty()) return Reply::failure(Code::ParseError, "Provider response contained no assistant text.");
    return Reply::success(content);
}

}  // namespace tn
