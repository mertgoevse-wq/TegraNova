// Unified sandboxed tool registry for local and cloud AI agents.
// All file operations are strictly confined to <root>/workspace/ or <root>/outputs/.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "tn/config.hpp"
#include "tn/json.hpp"
#include "tn/memory_store.hpp"
#include "tn/status.hpp"

namespace tn {

class HttpTransport;
class McpManager;
struct Credentials;

// Validates that `relative` is a safe relative path (no '..', no leading slash,
// no drive colon, no control chars, <= 180 chars) and resolves it under `base_dir`.
Result<std::string> resolve_sandbox_path(const std::string& base_dir, const std::string& relative);

// Evaluates a mathematical expression (+ - * / ^ % () sin cos tan sqrt log ln abs floor ceil min max pi e).
Result<double> evaluate_math_expression(const std::string& expr);

struct ToolSpec {
    std::string name;
    std::string description;
    Json parameters_schema;
};

struct ToolExecution {
    std::string name;
    std::string output;
    Json data = Json::object();
    std::string created_file;
    bool ok = true;
};

class ToolRegistry {
public:
    ToolRegistry(const Paths& paths, MemoryStore* memory = nullptr);

    void set_mcp(McpManager* mcp, HttpTransport* http = nullptr, const Credentials* creds = nullptr);
    void refresh_mcp_specs();
    McpManager* mcp() const { return mcp_; }
    HttpTransport* mcp_http() const { return mcp_http_; }
    const Credentials* mcp_creds() const { return mcp_creds_; }

    const std::vector<ToolSpec>& specs() const { return specs_; }
    bool has_tool(const std::string& name) const;

    ToolExecution execute(const std::string& name, const Json& args, size_t chat_message_count = 0);

    // OpenAI-compatible function tool array for cloud providers.
    Json openai_tools_schema() const;

    // Ultra token-compact prompt reference for small local GGUF models.
    std::string compact_prompt_catalog() const;

private:
    void register_defaults();

    Paths paths_;
    MemoryStore* memory_ = nullptr;
    McpManager* mcp_ = nullptr;
    HttpTransport* mcp_http_ = nullptr;
    const Credentials* mcp_creds_ = nullptr;
    struct McpBinding {
        std::string full_name;
        std::string server_id;
        std::string tool_name;
    };
    std::vector<McpBinding> mcp_bindings_;
    std::vector<ToolSpec> specs_;
};

}  // namespace tn
