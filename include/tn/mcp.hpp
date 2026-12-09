// Model Context Protocol (MCP) Streamable-HTTP / JSON-RPC 2.0 connector client
// and registry for ChatGPT, YouTube, GitHub, Notion, Slack, Brave, LAN GPU bridges,
// and custom HTTP/HTTPS MCP servers.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <vector>

#include "tn/config.hpp"
#include "tn/http.hpp"
#include "tn/json.hpp"
#include "tn/status.hpp"
#include "tn/tools.hpp"

namespace tn {

struct McpPreset {
    std::string id;
    std::string name;
    std::string default_url;
    std::string auth_header;
    std::string auth_prefix;
    std::string description;
    bool requires_token = false;
};

const std::vector<McpPreset>& mcp_presets();
const McpPreset* find_mcp_preset(const std::string& id);

struct McpServerConfig {
    std::string id;
    std::string name;
    std::string url;
    std::string preset = "custom";
    std::string auth_header = "Authorization";
    std::string auth_prefix = "Bearer ";
    bool enabled = false;
    std::string notes;
    std::string session_id;  // ephemeral Mcp-Session-Id
    std::string last_status;
    std::vector<ToolSpec> cached_tools;
};

// Pure string helper for validating server URLs (HTTPS required for remote non-LAN hosts).
Status validate_mcp_server_config(const McpServerConfig& cfg);

// Extracts a YouTube 11-char video ID from youtube.com/watch?v=, youtu.be/, or /shorts/.
std::string extract_youtube_video_id(const std::string& url_or_id);

// Parses either application/json or text/event-stream ("data: {...}") MCP HTTP body into JSON-RPC object.
Result<Json> parse_mcp_http_body(const std::string& body, const std::string& content_type);

// Sanitizes a server/tool identifier segment into a safe tool suffix (`[a-z0-9_]`).
std::string sanitize_mcp_ident(const std::string& raw);

class McpManager {
public:
    Status load(const std::string& path);
    Status save(const std::string& path) const;

    const std::vector<McpServerConfig>& servers() const { return servers_; }
    McpServerConfig* find(const std::string& id);
    const McpServerConfig* find(const std::string& id) const;

    Status upsert_server(const McpServerConfig& cfg);
    bool remove_server(const std::string& id);
    Status set_enabled(const std::string& id, bool enabled);
    Status add_preset(const std::string& preset_id, const std::string& custom_url = "");

    // Initializes a JSON-RPC 2.0 MCP session (`initialize` + `notifications/initialized`).
    Status initialize_server(const std::string& id, HttpTransport& http, const Credentials& creds);

    // Discovers tools via `tools/list` and updates cached_tools on the matching server.
    Result<std::vector<ToolSpec>> sync_tools(const std::string& id, HttpTransport& http, const Credentials& creds);

    // Synchronizes all enabled MCP servers cleanly and returns per-server status.
    std::vector<std::pair<std::string, Status>> sync_all_enabled(HttpTransport& http, const Credentials& creds);

    // Invokes `tools/call` on an enabled MCP server and returns combined text/resource output.
    Result<std::string> call_tool(const std::string& id, const std::string& tool_name, const Json& arguments,
                                  HttpTransport& http, const Credentials& creds);

    // Lists active enabled servers + cached tools summary (tokens are never included).
    std::string summary() const;
    const std::string& loaded_path() const { return path_; }

private:
    void seed_defaults();
    Result<Json> rpc_post(McpServerConfig& srv, const std::string& method, const Json& params, HttpTransport& http,
                          const Credentials& creds, bool expect_response);

    std::string path_;
    std::vector<McpServerConfig> servers_;
    uint64_t next_rpc_id_ = 1;
};

}  // namespace tn
