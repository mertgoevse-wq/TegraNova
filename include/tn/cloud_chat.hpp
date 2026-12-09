// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <functional>

#include "tn/http.hpp"
#include "tn/tokenizer.hpp"
#include "tn/tools.hpp"

namespace tn {

struct CloudProvider {
    const char* id;
    const char* endpoint;
    const char* key_env;
    const char* default_model;
};

const CloudProvider* find_cloud_provider(const std::string& id);
constexpr size_t kStudioCloudProviders = 6;
const CloudProvider& studio_cloud_provider(size_t selection);
bool is_kilo_free_model(const std::string& model);
std::string cloud_provider_display_name(const std::string& id);
std::vector<std::string> cloud_provider_presets(const std::string& provider_id);
std::string next_cloud_model_preset(const std::string& provider_id, const std::string& current_model);
Result<std::vector<std::string>> fetch_cloud_models(HttpTransport& transport, const CloudProvider& provider,
                                                    const std::string& key);
using CloudDeltaFn = std::function<bool(const std::string&)>;

Result<std::string> cloud_chat(HttpTransport& transport, const CloudProvider& provider, const std::string& model,
                               const std::string& key, const std::vector<ChatMessage>& messages, int max_tokens,
                               bool enable_tools = false, const CloudDeltaFn& on_delta = nullptr);
Result<std::string> cloud_chat_agent(HttpTransport& transport, const CloudProvider& provider, const std::string& model,
                                     const std::string& key, const std::vector<ChatMessage>& messages, int max_tokens,
                                     ToolRegistry& registry, std::vector<ToolExecution>* log_out = nullptr,
                                     int max_steps = 4);

}  // namespace tn
