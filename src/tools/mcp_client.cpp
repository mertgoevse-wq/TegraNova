// Model Context Protocol (MCP) Streamable-HTTP / JSON-RPC 2.0 connector client
// and registry. Supports application/json and text/event-stream SSE responses.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/mcp.hpp"

#include <algorithm>
#include <cctype>
#include <string>
#include <vector>

#include "tn/fs.hpp"

namespace tn {
namespace {

std::string trim_copy(std::string s) {
    auto is_sp = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::string to_lower_copy(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

bool has_control_chars(const std::string& s) {
    for (unsigned char ch : s) {
        if (ch < 0x20 || ch == 0x7F) return true;
    }
    return false;
}

bool is_lan_or_local_host(const std::string& host_raw) {
    const std::string h = to_lower_copy(host_raw);
    if (h == "localhost" || h == "127.0.0.1" || h == "::1") return true;
    if (h.rfind("10.", 0) == 0 || h.rfind("192.168.", 0) == 0) return true;
    if (h.size() >= 6 && h.substr(h.size() - 6) == ".local") return true;
    if (h.rfind("172.", 0) == 0) {
        const size_t dot = h.find('.', 4);
        if (dot != std::string::npos) {
            const int second = std::atoi(h.substr(4, dot - 4).c_str());
            if (second >= 16 && second <= 31) return true;
        }
    }
    return false;
}

Json tool_spec_to_json(const ToolSpec& t) {
    Json j = Json::object();
    j["name"] = t.name;
    j["description"] = t.description;
    j["parameters_schema"] = t.parameters_schema.is_object() ? t.parameters_schema : Json::object();
    return j;
}

ToolSpec tool_spec_from_json(const Json& j) {
    ToolSpec t;
    t.name = j["name"].as_string("");
    t.description = j["description"].as_string("");
    const Json& schema = j.contains("inputSchema") ? j["inputSchema"] : j["parameters_schema"];
    if (schema.is_object()) {
        t.parameters_schema = schema;
    } else {
        Json fallback = Json::object();
        fallback["type"] = "object";
        fallback["properties"] = Json::object();
        t.parameters_schema = std::move(fallback);
    }
    return t;
}

Json server_to_json(const McpServerConfig& s) {
    Json j = Json::object();
    j["id"] = s.id;
    j["name"] = s.name;
    j["url"] = s.url;
    j["preset"] = s.preset;
    j["auth_header"] = s.auth_header;
    j["auth_prefix"] = s.auth_prefix;
    j["enabled"] = s.enabled;
    j["notes"] = s.notes;
    j["last_status"] = s.last_status;
    Json tools = Json::array();
    for (const auto& t : s.cached_tools) tools.push_back(tool_spec_to_json(t));
    j["cached_tools"] = std::move(tools);
    return j;
}

McpServerConfig server_from_json(const Json& j) {
    McpServerConfig s;
    s.id = sanitize_mcp_ident(j["id"].as_string(""));
    s.name = j["name"].as_string(s.id);
    s.url = j["url"].as_string("");
    s.preset = j["preset"].as_string("custom");
    s.auth_header = j["auth_header"].as_string("Authorization");
    s.auth_prefix = j["auth_prefix"].as_string("Bearer ");
    s.enabled = j["enabled"].as_bool(false);
    s.notes = j["notes"].as_string("");
    s.last_status = j["last_status"].as_string("");
    const Json& tools = j["cached_tools"];
    if (tools.is_array()) {
        for (size_t i = 0; i < tools.size(); ++i) {
            ToolSpec ts = tool_spec_from_json(tools[i]);
            if (!ts.name.empty()) s.cached_tools.push_back(std::move(ts));
        }
    }
    return s;
}

}  // namespace

const std::vector<McpPreset>& mcp_presets() {
    static const std::vector<McpPreset> kPresets = {
        {"chatgpt", "ChatGPT / OpenAI MCP", "http://192.168.1.10:3001/mcp", "Authorization", "Bearer ",
         "Bridge ChatGPT / OpenAI Assistants MCP server via LAN or remote HTTPS.", true},
        {"youtube", "YouTube MCP", "http://192.168.1.10:3002/mcp", "Authorization", "Bearer ",
         "YouTube search, captions, transcripts, and metadata via MCP server.", false},
        {"github", "GitHub MCP", "https://api.githubcopilot.com/mcp/", "Authorization", "Bearer ",
         "GitHub repositories, issues, PRs, and code search via remote MCP.", true},
        {"notion", "Notion MCP", "https://mcp.notion.com/mcp", "Authorization", "Bearer ",
         "Search and read/write Notion pages and databases via MCP.", true},
        {"slack", "Slack MCP", "https://mcp.slack.com/mcp", "Authorization", "Bearer ",
         "Slack channels and messages via Workspace MCP endpoint.", true},
        {"brave", "Brave Search MCP", "http://192.168.1.10:3003/mcp", "X-Subscription-Token", "",
         "Web and news search powered by Brave Search MCP.", true},
        {"higgsfield_lan", "Higgsfield / Wan2.1 LAN", "http://192.168.1.10:3000/mcp", "Authorization", "Bearer ",
         "Optional LAN PC GPU bridge for neural Higgsfield / Wan2.1 / ComfyUI jobs.", false},
        {"custom", "Custom HTTP/S MCP", "http://192.168.1.10:8080/mcp", "Authorization", "Bearer ",
         "Any custom Streamable-HTTP JSON-RPC 2.0 MCP server.", false},
    };
    return kPresets;
}

const McpPreset* find_mcp_preset(const std::string& id) {
    const std::string low = to_lower_copy(id);
    for (const auto& p : mcp_presets()) {
        if (p.id == low) return &p;
    }
    return nullptr;
}

std::string sanitize_mcp_ident(const std::string& raw) {
    std::string out;
    for (unsigned char ch : raw) {
        if (std::isalnum(ch)) {
            out.push_back(static_cast<char>(std::tolower(ch)));
        } else if (ch == '_' || ch == '-') {
            out.push_back(static_cast<char>(ch));
        }
    }
    if (out.size() > 48) out.resize(48);
    return out;
}

Status validate_mcp_server_config(const McpServerConfig& cfg) {
    if (cfg.id.empty() || cfg.id.size() > 48) {
        return Status(Code::InvalidArgument, "MCP server id must be 1-48 chars.");
    }
    for (unsigned char ch : cfg.id) {
        if (!std::isalnum(ch) && ch != '_' && ch != '-') {
            return Status(Code::InvalidArgument, "MCP server id may only contain [a-z0-9_-].");
        }
    }
    if (cfg.url.empty() || cfg.url.size() > 512 || has_control_chars(cfg.url)) {
        return Status(Code::InvalidArgument, "MCP server URL is empty, too long, or contains control chars.");
    }
    if (!cfg.auth_header.empty() && has_control_chars(cfg.auth_header)) {
        return Status(Code::InvalidArgument, "MCP auth_header contains invalid control chars.");
    }
    if (!cfg.auth_prefix.empty() && has_control_chars(cfg.auth_prefix)) {
        return Status(Code::InvalidArgument, "MCP auth_prefix contains invalid control chars.");
    }
    auto parsed = parse_url(cfg.url);
    if (!parsed.ok()) {
        return Status(Code::InvalidArgument, "Invalid MCP URL: " + parsed.status.message);
    }
    if (!parsed->tls && !is_lan_or_local_host(parsed->host)) {
        return Status(Code::Permission, "Remote non-LAN MCP endpoints must use https://.");
    }
    return Status::success();
}

std::string extract_youtube_video_id(const std::string& url_or_id) {
    const std::string s = trim_copy(url_or_id);
    if (s.size() == 11) {
        bool valid = true;
        for (unsigned char ch : s) {
            if (!std::isalnum(ch) && ch != '-' && ch != '_') {
                valid = false;
                break;
            }
        }
        if (valid) return s;
    }
    const auto slice_11 = [](const std::string& src, size_t start) -> std::string {
        std::string id;
        for (size_t i = start; i < src.size() && id.size() < 11; ++i) {
            const unsigned char ch = static_cast<unsigned char>(src[i]);
            if (std::isalnum(ch) || ch == '-' || ch == '_') id.push_back(static_cast<char>(ch));
            else break;
        }
        return id.size() == 11 ? id : std::string();
    };
    size_t pos = s.find("youtu.be/");
    if (pos != std::string::npos) return slice_11(s, pos + 9);
    pos = s.find("/shorts/");
    if (pos != std::string::npos) return slice_11(s, pos + 8);
    pos = s.find("v=");
    if (pos != std::string::npos) return slice_11(s, pos + 2);
    return "";
}

Result<Json> parse_mcp_http_body(const std::string& body, const std::string& content_type) {
    const std::string trimmed = trim_copy(body);
    if (trimmed.empty()) return Result<Json>::success(Json::object());

    const bool looks_sse = to_lower_copy(content_type).find("text/event-stream") != std::string::npos ||
                           trimmed.rfind("event:", 0) == 0 || trimmed.rfind("data:", 0) == 0;
    if (!looks_sse) {
        auto parsed = Json::parse(trimmed);
        if (!parsed.ok()) return Result<Json>::failure(Code::ParseError, "Invalid MCP JSON: " + parsed.status.message);
        return parsed;
    }

    Json last_valid = Json::object();
    bool found = false;
    size_t pos = 0;
    std::string current_data;
    auto flush_event = [&]() {
        const std::string candidate = trim_copy(current_data);
        current_data.clear();
        if (candidate.empty() || candidate == "[DONE]") return;
        auto parsed = Json::parse(candidate);
        if (parsed.ok() && parsed->is_object()) {
            last_valid = std::move(*parsed);
            found = true;
        }
    };

    while (pos <= trimmed.size()) {
        const size_t nl = trimmed.find('\n', pos);
        std::string line = (nl == std::string::npos) ? trimmed.substr(pos) : trimmed.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) {
            flush_event();
        } else if (line.rfind("data:", 0) == 0) {
            std::string chunk = trim_copy(line.substr(5));
            if (!current_data.empty()) current_data += "\n";
            current_data += chunk;
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    flush_event();

    if (!found) {
        return Result<Json>::failure(Code::ParseError, "SSE MCP stream contained no JSON-RPC payload.");
    }
    return Result<Json>::success(std::move(last_valid));
}

void McpManager::seed_defaults() {
    servers_.clear();
    const char* defaults[] = {"chatgpt", "youtube", "github", "notion", "higgsfield_lan"};
    for (const char* pid : defaults) {
        const McpPreset* p = find_mcp_preset(pid);
        if (!p) continue;
        McpServerConfig cfg;
        cfg.id = p->id;
        cfg.name = p->name;
        cfg.url = p->default_url;
        cfg.preset = p->id;
        cfg.auth_header = p->auth_header;
        cfg.auth_prefix = p->auth_prefix;
        cfg.enabled = false;
        cfg.notes = p->description;
        cfg.last_status = "Disabled (configure URL/token & enable)";
        servers_.push_back(std::move(cfg));
    }
}

Status McpManager::load(const std::string& path) {
    path_ = path;
    if (!fs::exists(path)) {
        seed_defaults();
        return Status::success();
    }
    auto raw = fs::read_file(path);
    if (!raw.ok()) return raw.status;
    auto parsed = Json::parse(*raw);
    if (!parsed.ok()) return Status(Code::ParseError, "mcp_servers.json: " + parsed.status.message);

    servers_.clear();
    const Json& arr = (*parsed)["servers"];
    if (arr.is_array()) {
        for (size_t i = 0; i < arr.size(); ++i) {
            McpServerConfig s = server_from_json(arr[i]);
            if (!s.id.empty()) servers_.push_back(std::move(s));
        }
    }
    if (servers_.empty()) seed_defaults();
    return Status::success();
}

Status McpManager::save(const std::string& path) const {
    const std::string target = path.empty() ? path_ : path;
    if (target.empty()) return Status(Code::InvalidArgument, "No path configured for mcp_servers.json.");
    Status st = fs::ensure_dirs(fs::dirname(target));
    if (!st.ok()) return st;

    Json root = Json::object();
    root["schema"] = 1;
    Json arr = Json::array();
    for (const auto& s : servers_) arr.push_back(server_to_json(s));
    root["servers"] = std::move(arr);
    return fs::write_file_atomic(target, root.dump(2));
}

McpServerConfig* McpManager::find(const std::string& id) {
    const std::string key = to_lower_copy(id);
    for (auto& s : servers_) {
        if (to_lower_copy(s.id) == key) return &s;
    }
    return nullptr;
}

const McpServerConfig* McpManager::find(const std::string& id) const {
    const std::string key = to_lower_copy(id);
    for (const auto& s : servers_) {
        if (to_lower_copy(s.id) == key) return &s;
    }
    return nullptr;
}

Status McpManager::upsert_server(const McpServerConfig& cfg) {
    McpServerConfig clean = cfg;
    clean.id = sanitize_mcp_ident(cfg.id);
    if (clean.name.empty()) clean.name = clean.id;
    const Status v = validate_mcp_server_config(clean);
    if (!v.ok()) return v;

    if (auto* existing = find(clean.id)) {
        const std::string keep_session = existing->session_id;
        *existing = std::move(clean);
        if (existing->session_id.empty()) existing->session_id = keep_session;
    } else {
        servers_.push_back(std::move(clean));
    }
    if (!path_.empty()) return save(path_);
    return Status::success();
}

bool McpManager::remove_server(const std::string& id) {
    const std::string key = to_lower_copy(id);
    for (size_t i = 0; i < servers_.size(); ++i) {
        if (to_lower_copy(servers_[i].id) == key) {
            servers_.erase(servers_.begin() + static_cast<std::ptrdiff_t>(i));
            if (!path_.empty()) save(path_);
            return true;
        }
    }
    return false;
}

Status McpManager::set_enabled(const std::string& id, bool enabled) {
    auto* srv = find(id);
    if (!srv) return Status(Code::NotFound, "MCP server not found: " + id);
    if (enabled) {
        const Status v = validate_mcp_server_config(*srv);
        if (!v.ok()) return v;
    }
    srv->enabled = enabled;
    srv->last_status = enabled ? "Enabled (ready to sync)" : "Disabled";
    if (!path_.empty()) return save(path_);
    return Status::success();
}

Status McpManager::add_preset(const std::string& preset_id, const std::string& custom_url) {
    const McpPreset* p = find_mcp_preset(preset_id);
    if (!p) return Status(Code::NotFound, "Unknown MCP preset: " + preset_id);
    McpServerConfig cfg;
    cfg.id = p->id;
    int suffix = 1;
    while (find(cfg.id) != nullptr && cfg.id == "custom") {
        cfg.id = "custom_" + std::to_string(++suffix);
    }
    cfg.name = p->name;
    cfg.url = custom_url.empty() ? p->default_url : custom_url;
    cfg.preset = p->id;
    cfg.auth_header = p->auth_header;
    cfg.auth_prefix = p->auth_prefix;
    cfg.enabled = false;
    cfg.notes = p->description;
    cfg.last_status = "Added from preset";
    return upsert_server(cfg);
}

Result<Json> McpManager::rpc_post(McpServerConfig& srv, const std::string& method, const Json& params,
                                  HttpTransport& http, const Credentials& creds, bool expect_response) {
    using Out = Result<Json>;
    const Status v = validate_mcp_server_config(srv);
    if (!v.ok()) return Out::failure(v);

    auto url = parse_url(srv.url);
    if (url.ok() && url->tls && !http.supports_tls()) {
        return Out::failure(Code::Unsupported, "HTTP transport lacks TLS support for " + srv.url);
    }

    Json payload = Json::object();
    payload["jsonrpc"] = "2.0";
    if (expect_response) payload["id"] = next_rpc_id_++;
    payload["method"] = method;
    payload["params"] = params.is_null() ? Json::object() : params;

    HttpRequest req;
    req.method = "POST";
    req.url = srv.url;
    req.content_type = "application/json";
    req.body = payload.dump();
    req.headers.push_back({"Accept", "application/json, text/event-stream"});
    if (!srv.session_id.empty()) {
        req.headers.push_back({"Mcp-Session-Id", srv.session_id});
    }
    if (creds.mcp_tokens.is_object() && creds.mcp_tokens.contains(srv.id)) {
        const std::string tok = creds.mcp_tokens[srv.id].as_string("");
        if (!tok.empty() && !srv.auth_header.empty()) {
            req.headers.push_back({srv.auth_header, srv.auth_prefix + tok});
        }
    }

    HttpOptions opts;
    opts.timeout_ms = 20000;
    opts.max_body_bytes = 1024ull * 1024ull;  // 1 MiB MCP response cap for Switch safety
    auto resp = http.request(req, opts);
    if (!resp.ok()) {
        srv.last_status = "HTTP error: " + resp.status.message;
        return Out::failure(resp.status);
    }

    const std::string new_sid = resp->header("Mcp-Session-Id");
    if (!new_sid.empty()) srv.session_id = new_sid;

    if (!resp->ok()) {
        srv.last_status = "HTTP " + std::to_string(resp->status);
        return Out::failure(Code::Network, "MCP HTTP " + std::to_string(resp->status));
    }
    if (!expect_response) {
        return Out::success(Json::object());
    }

    auto parsed = parse_mcp_http_body(resp->body, resp->header("Content-Type"));
    if (!parsed.ok()) {
        srv.last_status = parsed.status.message;
        return parsed;
    }
    if ((*parsed).contains("error") && (*parsed)["error"].is_object()) {
        const std::string msg = (*parsed)["error"]["message"].as_string("MCP RPC error");
        srv.last_status = "RPC error: " + msg;
        return Out::failure(Code::Internal, msg);
    }
    return Out::success(std::move(*parsed));
}

Status McpManager::initialize_server(const std::string& id, HttpTransport& http, const Credentials& creds) {
    auto* srv = find(id);
    if (!srv) return Status(Code::NotFound, "MCP server not found: " + id);

    Json params = Json::object();
    params["protocolVersion"] = "2025-03-26";
    params["capabilities"] = Json::object();
    Json info = Json::object();
    info["name"] = "TegraNova";
    info["version"] = "0.1.0";
    params["clientInfo"] = std::move(info);

    auto init_res = rpc_post(*srv, "initialize", params, http, creds, true);
    if (!init_res.ok()) return init_res.status;

    (void)rpc_post(*srv, "notifications/initialized", Json::object(), http, creds, false);
    srv->last_status = "Initialized";
    return Status::success();
}

Result<std::vector<ToolSpec>> McpManager::sync_tools(const std::string& id, HttpTransport& http,
                                                     const Credentials& creds) {
    using Out = Result<std::vector<ToolSpec>>;
    auto* srv = find(id);
    if (!srv) return Out::failure(Code::NotFound, "MCP server not found: " + id);

    if (srv->session_id.empty()) {
        const Status st = initialize_server(srv->id, http, creds);
        if (!st.ok()) return Out::failure(st);
    }

    auto list_res = rpc_post(*srv, "tools/list", Json::object(), http, creds, true);
    if (!list_res.ok()) return Out::failure(list_res.status);

    std::vector<ToolSpec> discovered;
    const Json& result = (*list_res)["result"];
    const Json& tools = result["tools"];
    if (tools.is_array()) {
        for (size_t i = 0; i < tools.size(); ++i) {
            ToolSpec ts = tool_spec_from_json(tools[i]);
            if (!ts.name.empty()) discovered.push_back(std::move(ts));
        }
    }
    srv->cached_tools = discovered;
    srv->last_status = "Synced (" + std::to_string(discovered.size()) + " tools)";
    if (!path_.empty()) save(path_);
    return Out::success(std::move(discovered));
}

Result<std::string> McpManager::call_tool(const std::string& id, const std::string& tool_name, const Json& arguments,
                                          HttpTransport& http, const Credentials& creds) {
    using Out = Result<std::string>;
    auto* srv = find(id);
    if (!srv) return Out::failure(Code::NotFound, "MCP server not found: " + id);
    if (!srv->enabled) return Out::failure(Code::Permission, "MCP server '" + srv->id + "' is disabled.");

    if (srv->session_id.empty()) {
        const Status st = initialize_server(srv->id, http, creds);
        if (!st.ok()) return Out::failure(st);
    }

    Json params = Json::object();
    params["name"] = tool_name;
    params["arguments"] = arguments.is_object() ? arguments : Json::object();

    auto call_res = rpc_post(*srv, "tools/call", params, http, creds, true);
    if (!call_res.ok()) return Out::failure(call_res.status);

    const Json& result = (*call_res)["result"];
    const Json& content = result["content"];
    std::string out_text;
    if (content.is_array()) {
        for (size_t i = 0; i < content.size(); ++i) {
            const Json& item = content[i];
            if (!out_text.empty()) out_text += "\n";
            if (item.contains("text")) {
                out_text += item["text"].as_string("");
            } else if (item.contains("data")) {
                out_text += "[" + item["type"].as_string("data") + ": " +
                            std::to_string(item["data"].as_string("").size()) + " bytes]";
            } else {
                out_text += item.dump();
            }
        }
    } else if (result.is_object()) {
        out_text = result.dump(2);
    }
    if (out_text.empty()) out_text = "(MCP tool completed cleanly)";
    if (result["isError"].as_bool(false)) {
        return Out::failure(Code::Internal, out_text);
    }
    srv->last_status = "OK (" + tool_name + ")";
    return Out::success(std::move(out_text));
}

std::vector<std::pair<std::string, Status>> McpManager::sync_all_enabled(HttpTransport& http,
                                                                      const Credentials& creds) {
    std::vector<std::pair<std::string, Status>> results;
    std::vector<std::string> ids;
    for (const auto& s : servers_) {
        if (s.enabled) ids.push_back(s.id);
    }
    for (const auto& id : ids) {
        auto r = sync_tools(id, http, creds);
        results.emplace_back(id, r.status);
    }
    if (!path_.empty()) save(path_);
    return results;
}

std::string McpManager::summary() const {
    if (servers_.empty()) return "No MCP connectors configured.";
    std::string out = "MCP Connectors (" + std::to_string(servers_.size()) + "):\n";
    for (const auto& s : servers_) {
        out += "- " + s.id + " [" + std::string(s.enabled ? "ON" : "OFF") + "] " + s.url + " (" +
               std::to_string(s.cached_tools.size()) + " tools)";
        if (!s.last_status.empty()) out += " - " + s.last_status;
        out += "\n";
    }
    return out;
}

}  // namespace tn
