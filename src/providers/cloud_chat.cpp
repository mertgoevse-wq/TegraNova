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
    {"llamacpp", "http://127.0.0.1:8080/v1/chat/completions", "LLAMACPP_API_KEY", "local-model"},
    {"openrouter", "https://openrouter.ai/api/v1/chat/completions", "OPENROUTER_API_KEY", "openrouter/free"},
    {"openai", "https://api.openai.com/v1/chat/completions", "OPENAI_API_KEY", "gpt-4o-mini"},
};

bool uses_max_completion_tokens(const std::string& model) {
    return model.rfind("o1", 0) == 0 || model.rfind("o3", 0) == 0 || model.rfind("o4", 0) == 0 ||
           model.rfind("gpt-5", 0) == 0;
}

}  // namespace

const CloudProvider* find_cloud_provider(const std::string& id) {
    for (const auto& provider : providers)
        if (id == provider.id) return &provider;
    return nullptr;
}

const CloudProvider& studio_cloud_provider(size_t selection) {
    constexpr size_t hosted[] = {0, 1, 2, 3, 7, 8};
    static_assert(sizeof(hosted) / sizeof(hosted[0]) == kStudioCloudProviders);
    return providers[hosted[selection % kStudioCloudProviders]];
}

bool is_kilo_free_model(const std::string& model) {
    return model == "kilo-auto/free" ||
           (model.size() > 5 && model.compare(model.size() - 5, 5, ":free") == 0);
}

Result<std::string> cloud_chat(HttpTransport& transport, const CloudProvider& provider, const std::string& model,
                               const std::string& key, const std::vector<ChatMessage>& messages, int max_tokens,
                               bool enable_tools) {
    using Reply = Result<std::string>;
    const bool ollama = std::string(provider.id) == "ollama";
    const bool llamacpp = std::string(provider.id) == "llamacpp";
    const bool local = ollama || llamacpp || std::string(provider.id) == "local-api";
    if (!local && !transport.supports_tls()) return Reply::failure(Code::Unsupported, "Hosted chat requires a TLS-enabled build.");
    if (model.empty() || messages.empty() || max_tokens < 1 || max_tokens > 8192)
        return Reply::failure(Code::InvalidArgument, "Specify a model, a prompt and a limit of 1-8192 output tokens.");
    if (std::any_of(key.begin(), key.end(), [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        return Reply::failure(Code::InvalidArgument, "The provider key contains invalid characters.");
    const bool kilo_free = std::string(provider.id) == "kilo" && is_kilo_free_model(model);
    if (key.empty() && !kilo_free && !ollama && !llamacpp)
        return Reply::failure(Code::Auth, std::string("Set ") + provider.key_env + " for this provider and model.");

    Json payload = Json::object();
    payload["model"] = model;
    if (uses_max_completion_tokens(model)) {
        payload["max_completion_tokens"] = max_tokens;
    } else {
        payload["max_tokens"] = max_tokens;
    }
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
    if (enable_tools) {
        Json parameters = Json::object();
        parameters["type"] = "object";
        parameters["properties"] = Json::object();
        parameters["additionalProperties"] = false;

        Json function = Json::object();
        function["name"] = "chat_message_count";
        function["description"] = "Count messages provided in this chat request, including the current user message.";
        function["parameters"] = std::move(parameters);
        Json tool = Json::object();
        tool["type"] = "function";
        tool["function"] = std::move(function);
        Json tools = Json::array();
        tools.push_back(std::move(tool));
        payload["tools"] = std::move(tools);
        payload["tool_choice"] = "auto";
    }
    payload["messages"] = std::move(history);
    HttpRequest req;
    req.method = "POST";
    req.url = provider.endpoint;
    req.content_type = "application/json";
    if (!ollama && !key.empty()) req.headers.emplace_back("Authorization", "Bearer " + key);
    HttpOptions options;
    options.follow_redirects = false;
    options.timeout_ms = 90000;
    options.max_body_bytes = 1024 * 1024;
    auto request_message = [&]() -> Result<Json> {
        req.body = payload.dump();
        auto response = transport.request(req, options);
        if (!response.ok())
            return Result<Json>::failure(response.status.code, local ?
                "The inference server is unavailable on localhost." : "Could not complete the HTTPS request.");
        if (!response->ok()) {
            const int status = response->status;
            const auto code = status == 401 || status == 403 ? Code::Auth :
                              status == 429 || status == 402 ? Code::Exhausted : Code::Network;
            return Result<Json>::failure(code, std::string(provider.id) + " returned HTTP " + std::to_string(status) + ".");
        }
        if (response->truncated) return Result<Json>::failure(Code::Exhausted, "Hosted chat response exceeded 1 MiB.");
        const auto parsed = Json::parse(response->body);
        if (!parsed.ok()) return Result<Json>::failure(Code::ParseError, "Provider response was invalid JSON.");
        const auto& message = (*parsed)["choices"][size_t{0}]["message"];
        if (!message.is_object())
            return Result<Json>::failure(Code::ParseError, "Provider response contained no assistant message.");
        return Result<Json>::success(message);
    };

    auto reply = request_message();
    if (!reply.ok()) return Reply::failure(reply.status);
    const auto& calls = (*reply)["tool_calls"];
    if (calls.is_array() && calls.size() != 0) {
        if (!enable_tools || calls.size() != 1)
            return Reply::failure(Code::Unsupported, "Only one explicitly enabled tool call is supported.");
        const auto& call = calls[size_t{0}];
        const auto id = call["id"].as_string();
        const auto& function = call["function"];
        const auto arguments = Json::parse(function["arguments"].as_string());
        if (id.empty() || id.size() > 128 || call["type"].as_string() != "function" ||
            function["name"].as_string() != "chat_message_count" ||
            !arguments.ok() || !arguments->is_object() || !arguments->members().empty())
            return Reply::failure(Code::Unsupported, "Provider returned an unknown or invalid tool call.");

        Json assistant = Json::object();
        assistant["role"] = "assistant";
        assistant["content"] = (*reply)["content"].as_string();
        assistant["tool_calls"] = (*reply)["tool_calls"];
        payload["messages"].push_back(std::move(assistant));
        Json output = Json::object();
        output["role"] = "tool";
        output["tool_call_id"] = id;
        output["content"] = std::to_string(messages.size());
        payload["messages"].push_back(std::move(output));
        payload["tool_choice"] = "none";
        reply = request_message();
        if (!reply.ok()) return Reply::failure(reply.status);
        if ((*reply)["tool_calls"].size() != 0)
            return Reply::failure(Code::Unsupported, "Provider tried to run another tool in this turn.");
    }

    const auto content = (*reply)["content"].as_string();
    if (content.empty()) return Reply::failure(Code::ParseError, "Provider response contained no assistant text.");
    return Reply::success(content);
}

Result<std::string> cloud_chat_agent(HttpTransport& transport, const CloudProvider& provider, const std::string& model,
                                     const std::string& key, const std::vector<ChatMessage>& messages, int max_tokens,
                                     ToolRegistry& registry, std::vector<ToolExecution>* log_out, int max_steps) {
    using Reply = Result<std::string>;
    const bool ollama = std::string(provider.id) == "ollama";
    const bool llamacpp = std::string(provider.id) == "llamacpp";
    const bool local = ollama || llamacpp || std::string(provider.id) == "local-api";
    if (!local && !transport.supports_tls())
        return Reply::failure(Code::Unsupported, "Hosted chat requires a TLS-enabled build.");
    if (model.empty() || messages.empty() || max_tokens < 1 || max_tokens > 8192)
        return Reply::failure(Code::InvalidArgument, "Specify a model, a prompt and a limit of 1-8192 output tokens.");
    if (std::any_of(key.begin(), key.end(), [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        return Reply::failure(Code::InvalidArgument, "The provider key contains invalid characters.");
    const bool kilo_free = std::string(provider.id) == "kilo" && is_kilo_free_model(model);
    if (key.empty() && !kilo_free && !ollama && !llamacpp)
        return Reply::failure(Code::Auth, std::string("Set ") + provider.key_env + " for this provider and model.");

    Json payload = Json::object();
    payload["model"] = model;
    if (uses_max_completion_tokens(model)) {
        payload["max_completion_tokens"] = max_tokens;
    } else {
        payload["max_tokens"] = max_tokens;
    }
    payload["stream"] = false;
    Json history = Json::array();
    size_t input_bytes = 0;
    for (const auto& message : messages) {
        if (message.role != "user" && message.role != "assistant" && message.role != "system")
            return Reply::failure(Code::InvalidArgument, "Invalid hosted chat role.");
        if (message.content.size() > 65536 - input_bytes)
            return Reply::failure(Code::Exhausted, "Hosted chat history exceeds 64 KiB.");
        input_bytes += message.content.size();
        Json entry = Json::object();
        entry["role"] = message.role;
        entry["content"] = message.content;
        history.push_back(std::move(entry));
    }
    payload["messages"] = std::move(history);
    payload["tools"] = registry.openai_tools_schema();
    payload["tool_choice"] = "auto";

    HttpRequest req;
    req.method = "POST";
    req.url = provider.endpoint;
    req.content_type = "application/json";
    if (!ollama && !key.empty()) req.headers.emplace_back("Authorization", "Bearer " + key);
    HttpOptions options;
    options.follow_redirects = false;
    options.timeout_ms = 90000;
    options.max_body_bytes = 1024 * 1024;

    const int steps = std::clamp(max_steps, 1, 10);
    for (int step = 0; step <= steps; ++step) {
        if (step == steps) payload["tool_choice"] = "none";
        req.body = payload.dump();
        auto response = transport.request(req, options);
        if (!response.ok()) {
            return Reply::failure(response.status.code, local ? "The inference server is unavailable on localhost."
                                                               : "Could not complete the HTTPS request.");
        }
        if (!response->ok()) {
            const int status = response->status;
            const auto code = status == 401 || status == 403 ? Code::Auth :
                              status == 429 || status == 402 ? Code::Exhausted : Code::Network;
            return Reply::failure(code, std::string(provider.id) + " returned HTTP " + std::to_string(status) + ".");
        }
        if (response->truncated) return Reply::failure(Code::Exhausted, "Hosted chat response exceeded 1 MiB.");
        const auto parsed = Json::parse(response->body);
        if (!parsed.ok()) return Reply::failure(Code::ParseError, "Provider response was invalid JSON.");
        const auto& message = (*parsed)["choices"][size_t{0}]["message"];
        if (!message.is_object())
            return Reply::failure(Code::ParseError, "Provider response contained no assistant message.");

        const auto& calls = message["tool_calls"];
        if (!calls.is_array() || calls.size() == 0) {
            const auto content = message["content"].as_string();
            if (content.empty())
                return Reply::failure(Code::ParseError, "Provider response contained no assistant text.");
            return Reply::success(content);
        }
        if (step == steps)
            return Reply::failure(Code::Unsupported, "Provider exceeded maximum tool execution steps.");

        Json assistant = Json::object();
        assistant["role"] = "assistant";
        assistant["content"] = message["content"].as_string();
        assistant["tool_calls"] = calls;
        payload["messages"].push_back(std::move(assistant));

        for (size_t ci = 0; ci < calls.size() && ci < 4; ++ci) {
            const auto& call = calls[ci];
            const std::string call_id = call["id"].as_string();
            const std::string fn_name = call["function"]["name"].as_string();
            const std::string raw_args = call["function"]["arguments"].as_string("{}");
            if (call_id.empty() || call_id.size() > 128 || call["type"].as_string() != "function" ||
                !registry.has_tool(fn_name)) {
                return Reply::failure(Code::Unsupported, "Provider returned an unknown or invalid tool call.");
            }
            const auto parsed_args = Json::parse(raw_args.empty() ? std::string("{}") : raw_args);
            const Json tool_args = (parsed_args.ok() && parsed_args->is_object()) ? *parsed_args : Json::object();
            ToolExecution exec = registry.execute(fn_name, tool_args, messages.size());
            if (log_out) log_out->push_back(exec);

            Json tool_msg = Json::object();
            tool_msg["role"] = "tool";
            tool_msg["tool_call_id"] = call_id;
            tool_msg["content"] = exec.ok ? exec.output : ("Error: " + exec.output);
            payload["messages"].push_back(std::move(tool_msg));
        }
    }
    return Reply::failure(Code::Internal, "Tool loop finished without response.");
}

}  // namespace tn
