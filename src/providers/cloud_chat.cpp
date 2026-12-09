// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/cloud_chat.hpp"

#include <algorithm>
#include <cctype>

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

std::string lower_ascii(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string extract_assistant_text(const Json& msg) {
    const std::string c = msg["content"].as_string();
    if (!c.empty()) return c;
    return msg["reasoning_content"].as_string();
}

struct SseAccumulator {
    const CloudDeltaFn& on_delta;
    std::string pending_line;
    std::string event_data;
    std::string answer;
    Status status = Status::success();
    size_t stream_bytes = 0;
    bool first_line = true;
    bool has_data_field = false;
    bool saw_event = false;
    bool saw_done = false;
    bool done = false;

    bool dispatch_event() {
        if (!has_data_field) return true;
        saw_event = true;
        has_data_field = false;
        if (event_data == "[DONE]") {
            saw_done = true;
            done = true;
            event_data.clear();
            return true;
        }
        const auto parsed = Json::parse(event_data);
        event_data.clear();
        if (!parsed.ok() || !parsed->is_object()) {
            status = Status(Code::ParseError, "Provider sent an invalid streaming event.");
            return false;
        }
        if ((*parsed)["error"].is_object()) {
            status = Status(Code::Network, "Provider stream returned an error.");
            return false;
        }
        const auto& choices = (*parsed)["choices"];
        if (!choices.is_array() || choices.size() == 0) return true;
        const auto& choice = choices[size_t{0}];
        std::string text = choice["delta"]["content"].as_string();
        if (text.empty()) text = choice["text"].as_string();
        if (text.empty()) return true;
        constexpr size_t kMaxAnswerBytes = 1024 * 1024;
        if (text.size() > kMaxAnswerBytes - answer.size()) {
            status = Status(Code::Exhausted, "Hosted chat response exceeded 1 MiB.");
            return false;
        }
        answer += text;
        if (on_delta && !on_delta(text)) {
            status = Status(Code::Cancelled, "Hosted chat stream cancelled.");
            return false;
        }
        return true;
    }

    bool process_line(std::string line) {
        if (done) return true;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (first_line) {
            first_line = false;
            if (line.size() >= 3 && static_cast<unsigned char>(line[0]) == 0xEF &&
                static_cast<unsigned char>(line[1]) == 0xBB && static_cast<unsigned char>(line[2]) == 0xBF)
                line.erase(0, 3);
        }
        if (line.empty()) return dispatch_event();
        if (line[0] == ':') return true;
        const size_t colon = line.find(':');
        const std::string_view field(line.data(), colon == std::string::npos ? line.size() : colon);
        if (field != "data") return true;
        size_t start = colon == std::string::npos ? line.size() : colon + 1;
        if (start < line.size() && line[start] == ' ') ++start;
        constexpr size_t kMaxEventBytes = 64 * 1024;
        const size_t separator = has_data_field ? 1 : 0;
        if (line.size() - start > kMaxEventBytes - event_data.size() - separator) {
            status = Status(Code::Exhausted, "Hosted chat stream event exceeded 64 KiB.");
            return false;
        }
        if (separator) event_data.push_back('\n');
        event_data.append(line.data() + start, line.size() - start);
        has_data_field = true;
        return true;
    }

    bool feed(const void* bytes, size_t size) {
        if (!status.ok()) return false;
        if (done) return true;
        constexpr size_t kMaxStreamBytes = 2 * 1024 * 1024;
        if (size > kMaxStreamBytes - stream_bytes) {
            status = Status(Code::Exhausted, "Hosted chat stream exceeded 2 MiB.");
            return false;
        }
        stream_bytes += size;
        pending_line.append(static_cast<const char*>(bytes), size);
        constexpr size_t kMaxEventBytes = 64 * 1024;
        while (true) {
            const size_t separator = pending_line.find_first_of("\r\n");
            if (separator == std::string::npos ||
                (pending_line[separator] == '\r' && separator + 1 == pending_line.size())) {
                if (pending_line.size() > kMaxEventBytes) {
                    status = Status(Code::Exhausted, "Hosted chat stream line exceeded 64 KiB.");
                    return false;
                }
                return true;
            }
            const size_t terminator = pending_line[separator] == '\r' && pending_line[separator + 1] == '\n' ? 2 : 1;
            std::string line = pending_line.substr(0, separator);
            pending_line.erase(0, separator + terminator);
            if (!process_line(std::move(line))) return false;
            if (done) return true;
        }
    }

    bool finish() {
        if (!status.ok()) return false;
        if (!pending_line.empty()) {
            status = Status(Code::ParseError, "Provider stream ended before the final SSE event delimiter.");
            return false;
        }
        if (!saw_done) {
            status = Status(Code::ParseError, "Provider stream ended without a [DONE] event.");
            return false;
        }
        return true;
    }
};

}  // namespace

const CloudProvider* find_cloud_provider(const std::string& id) {
    const std::string low = lower_ascii(id);
    if (low == "nvidia" || low == "nvidia-nim" || low == "nvidia_nim") return &providers[1];
    if (low == "chatgpt" || low == "openai-chatgpt") return &providers[8];
    for (const auto& provider : providers)
        if (low == provider.id) return &provider;
    return nullptr;
}

std::string cloud_provider_display_name(const std::string& id) {
    const auto* p = find_cloud_provider(id);
    const std::string canonical = p ? std::string(p->id) : lower_ascii(id);
    if (canonical == "nim") return "NVIDIA NIM";
    if (canonical == "kilo") return "Kilo Gateway";
    if (canonical == "groq") return "Groq";
    if (canonical == "tryflama") return "Tryflama";
    if (canonical == "openrouter") return "OpenRouter";
    if (canonical == "openai") return "OpenAI";
    if (canonical == "ollama") return "Ollama";
    if (canonical == "llamacpp") return "llama.cpp";
    if (canonical == "local-api") return "Local API";
    return id;
}

std::vector<std::string> cloud_provider_presets(const std::string& provider_id) {
    const auto* p = find_cloud_provider(provider_id);
    const std::string id = p ? std::string(p->id) : lower_ascii(provider_id);
    if (id == "nim") {
        return {
            "stepfun-ai/step-5-preview",
            "meta/llama-3.3-70b-instruct",
            "qwen/qwen2.5-coder-32b-instruct",
            "nvidia/llama-3.1-nemotron-70b-instruct",
            "deepseek-ai/deepseek-r1",
            "qwen/qwq-32b",
            "mistralai/mistral-large-2-instruct",
        };
    }
    if (id == "kilo") return {"kilo-auto/free", "qwen/qwen-2.5-72b-instruct:free", "deepseek/deepseek-r1:free"};
    if (id == "groq") return {"openai/gpt-oss-20b", "llama-3.3-70b-versatile", "qwen-qwq-32b"};
    if (id == "tryflama") return {"qwen3.8-27b", "qwen3-coder-30b"};
    if (id == "openrouter") return {"openrouter/free", "qwen/qwen-2.5-coder-32b-instruct:free", "deepseek/deepseek-chat-v3:free"};
    if (id == "openai") return {"gpt-4o-mini", "gpt-4.1-mini", "o4-mini"};
    return p ? std::vector<std::string>{p->default_model} : std::vector<std::string>{};
}

std::string next_cloud_model_preset(const std::string& provider_id, const std::string& current_model) {
    const auto list = cloud_provider_presets(provider_id);
    if (list.empty()) return current_model;
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i] == current_model) return list[(i + 1) % list.size()];
    }
    return list.front();
}

Result<std::vector<std::string>> fetch_cloud_models(HttpTransport& transport, const CloudProvider& provider,
                                                    const std::string& key) {
    const bool ollama = std::string(provider.id) == "ollama";
    const bool llamacpp = std::string(provider.id) == "llamacpp";
    const bool local = ollama || llamacpp || std::string(provider.id) == "local-api";
    if (!local && !transport.supports_tls())
        return Result<std::vector<std::string>>::failure(Code::Unsupported, "Hosted models require TLS.");
    if (std::any_of(key.begin(), key.end(), [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        return Result<std::vector<std::string>>::failure(Code::InvalidArgument, "The provider key contains invalid characters.");

    std::string url = provider.endpoint;
    const std::string suffix = "/chat/completions";
    if (url.size() > suffix.size() && url.compare(url.size() - suffix.size(), suffix.size(), suffix) == 0) {
        url.replace(url.size() - suffix.size(), suffix.size(), "/models");
    } else {
        return Result<std::vector<std::string>>::failure(Code::Unsupported, "Provider endpoint does not expose /models.");
    }

    HttpRequest req;
    req.method = "GET";
    req.url = url;
    if (!ollama && !key.empty()) req.headers.emplace_back("Authorization", "Bearer " + key);
    HttpOptions opts;
    opts.timeout_ms = 20000;
    opts.max_body_bytes = 512 * 1024;
    auto resp = transport.request(req, opts);
    if (!resp.ok()) {
        return Result<std::vector<std::string>>::failure(resp.status.code, "Could not query cloud models endpoint.");
    }
    if (!resp->ok()) {
        const auto code = resp->status == 401 || resp->status == 403 ? Code::Auth : Code::Network;
        return Result<std::vector<std::string>>::failure(
            code, std::string(provider.id) + " /models returned HTTP " + std::to_string(resp->status) + ".");
    }
    auto parsed = Json::parse(resp->body);
    if (!parsed.ok() || !parsed->is_object()) {
        return Result<std::vector<std::string>>::failure(Code::ParseError, "Invalid /models JSON response.");
    }
    std::vector<std::string> ids;
    const auto& data = (*parsed)["data"];
    if (data.is_array()) {
        for (size_t i = 0; i < data.size() && ids.size() < 48; ++i) {
            const std::string mid = data[i]["id"].as_string();
            if (!mid.empty()) ids.push_back(mid);
        }
    }
    return Result<std::vector<std::string>>::success(std::move(ids));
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
                               bool enable_tools, const CloudDeltaFn& on_delta) {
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
    payload["stream"] = static_cast<bool>(on_delta);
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
    if (enable_tools && on_delta)
        return Reply::failure(Code::InvalidArgument, "Streaming is not supported when hosted tools are enabled.");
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
    if (on_delta) req.headers.emplace_back("Accept", "text/event-stream");
    HttpOptions options;
    options.follow_redirects = false;
    options.timeout_ms = 90000;
    options.max_body_bytes = 2 * 1024 * 1024;
    auto request_message = [&]() -> Result<Json> {
        req.body = payload.dump();
        Result<HttpResponse> response = Result<HttpResponse>::failure(Code::Network, "uninitialized");
        for (int attempt = 0; attempt < 2; ++attempt) {
            response = transport.request(req, options);
            const bool retry_net = !response.ok() && response.status.code == Code::Network;
            const bool retry_http = response.ok() && (response->status == 502 || response->status == 503);
            if (!(retry_net || retry_http) || attempt == 1) break;
        }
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

    if (on_delta) {
        SseAccumulator stream{on_delta};
        req.body = payload.dump();
        const auto response = transport.request(req, options, [&](const void* data, size_t size) {
            return stream.feed(data, size);
        });
        if (!response.ok()) {
            if (!stream.status.ok()) return Reply::failure(stream.status);
            return Reply::failure(response.status.code, local ?
                "The inference server is unavailable on localhost." : "Could not complete the HTTPS stream.");
        }
        if (!response->ok()) {
            const int status = response->status;
            const auto code = status == 401 || status == 403 ? Code::Auth :
                              status == 429 || status == 402 ? Code::Exhausted : Code::Network;
            return Reply::failure(code, std::string(provider.id) + " returned HTTP " + std::to_string(status) + ".");
        }
        if (response->truncated) return Reply::failure(Code::Exhausted, "Hosted chat response exceeded 1 MiB.");
        if (!stream.finish()) return Reply::failure(stream.status);
        if (!stream.saw_event || stream.answer.empty())
            return Reply::failure(Code::ParseError, "Provider stream contained no assistant text.");
        return Reply::success(std::move(stream.answer));
    }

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

    const auto content = extract_assistant_text(*reply);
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
        Result<HttpResponse> response = Result<HttpResponse>::failure(Code::Network, "uninitialized");
        for (int attempt = 0; attempt < 2; ++attempt) {
            response = transport.request(req, options);
            const bool retry_net = !response.ok() && response.status.code == Code::Network;
            const bool retry_http = response.ok() && (response->status == 502 || response->status == 503);
            if (!(retry_net || retry_http) || attempt == 1) break;
        }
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
            const auto content = extract_assistant_text(message);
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
