// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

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
constexpr size_t kStudioCloudProviders = 5;
const CloudProvider& studio_cloud_provider(size_t selection);
bool is_kilo_free_model(const std::string& model);
Result<std::string> cloud_chat(HttpTransport& transport, const CloudProvider& provider, const std::string& model,
                               const std::string& key, const std::vector<ChatMessage>& messages, int max_tokens, bool enable_tools = false);
Result<std::string> cloud_chat_agent(HttpTransport& transport, const CloudProvider& provider, const std::string& model,
                                     const std::string& key, const std::vector<ChatMessage>& messages, int max_tokens,
                                     ToolRegistry& registry, std::vector<ToolExecution>* log_out = nullptr,
                                     int max_steps = 4);

}  // namespace tn
