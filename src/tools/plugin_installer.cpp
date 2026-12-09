// GitHub MCP, Claude Code, and OpenAI Codex plugin auto-installer & registry.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/plugin_installer.hpp"

#include <algorithm>
#include <cctype>
#include <map>

#include "tn/fs.hpp"
#include "tn/json.hpp"
#include "tn/mcp.hpp"
#include "tn/rag.hpp"
#include "tn/tools.hpp"

namespace tn {
namespace {

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string to_lower_ascii(std::string s) {
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s;
}

bool has_ctrl_chars(const std::string& s) {
    for (unsigned char ch : s) {
        if (ch == '\r' || ch == '\n' || ch == 0) return true;
    }
    return false;
}

bool is_valid_github_segment(const std::string& seg) {
    if (seg.empty() || seg.size() > 100 || seg == "." || seg == ".." || seg[0] == '.') return false;
    for (unsigned char ch : seg) {
        if (!std::isalnum(ch) && ch != '-' && ch != '_' && ch != '.') return false;
    }
    return true;
}

std::string strip_trailing_punct(std::string s) {
    while (!s.empty()) {
        const char ch = s.back();
        if (ch == '.' || ch == ',' || ch == ';' || ch == ':' || ch == ')' || ch == ']' || ch == '>' ||
            ch == '"' || ch == '\'' || ch == '`' || ch == '!' || ch == '?') {
            s.pop_back();
        } else {
            break;
        }
    }
    return s;
}

std::string normalize_safe_relpath(const std::string& rel) {
    if (rel.empty() || rel.size() > 260) return "";
    if (rel.find('\0') != std::string::npos || rel.find(':') != std::string::npos) return "";
    std::string clean;
    clean.reserve(rel.size());
    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= rel.size()) {
        size_t sep = rel.find_first_of("/\\", start);
        const std::string part = (sep == std::string::npos) ? rel.substr(start) : rel.substr(start, sep - start);
        if (!part.empty()) {
            if (part == "." || part == "..") return "";
            parts.push_back(part);
        }
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    if (parts.empty()) return "";
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i > 0) clean.push_back('/');
        clean += parts[i];
    }
    return clean;
}

std::string join_relpath_fs(const std::string& base_dir, const std::string& rel_slash) {
    std::string out = base_dir;
    size_t start = 0;
    while (start < rel_slash.size()) {
        const size_t slash = rel_slash.find('/', start);
        const std::string seg =
            (slash == std::string::npos) ? rel_slash.substr(start) : rel_slash.substr(start, slash - start);
        if (!seg.empty()) out = fs::join(out, seg);
        if (slash == std::string::npos) break;
        start = slash + 1;
    }
    return out;
}

std::string clamp_id_48(std::string id, const std::string& fallback) {
    id = sanitize_mcp_ident(id);
    if (id.empty()) id = sanitize_mcp_ident(fallback);
    if (id.empty()) id = "plugin_item";
    if (id.size() > 48) id.resize(48);
    return id;
}

bool starts_with(const std::string& s, const std::string& prefix) { return s.rfind(prefix, 0) == 0; }

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool contains_any_keyword(const std::string& hay_lower, const char* const* needles, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        if (hay_lower.find(needles[i]) != std::string::npos) return true;
    }
    return false;
}

std::vector<std::pair<std::string, std::string>> github_headers(const Credentials& creds, bool json_api) {
    std::vector<std::pair<std::string, std::string>> hdrs;
    hdrs.emplace_back("User-Agent", "TegraNova-Studio");
    if (json_api) hdrs.emplace_back("Accept", "application/vnd.github+json");
    if (!creds.github_token.empty() && !has_ctrl_chars(creds.github_token)) {
        hdrs.emplace_back("Authorization", "Bearer " + creds.github_token);
    }
    return hdrs;
}

struct ParsedMcpSpec {
    std::string name;
    std::string url;
    std::string command;
    std::vector<std::string> args;
    std::map<std::string, std::string> env;
    std::string auth_header;
    std::string auth_prefix = "Bearer ";
    std::string bearer_env_var;
    bool enabled = true;
    std::string source_kind;  // claude-mcp | codex-toml
};

void parse_mcp_json_entry(const std::string& name, const Json& obj, const std::string& source_kind,
                          std::vector<ParsedMcpSpec>& out) {
    if (!obj.is_object()) return;
    ParsedMcpSpec spec;
    spec.name = obj["name"].as_string(name);
    spec.source_kind = source_kind;

    std::string url = obj["url"].as_string();
    if (url.empty()) url = obj["httpUrl"].as_string();
    if (url.empty()) url = obj["serverUrl"].as_string();
    if (url.empty()) url = obj["endpoint"].as_string();
    spec.url = trim_ws(url);
    spec.command = trim_ws(obj["command"].as_string());

    const auto& args_arr = obj["args"];
    if (args_arr.is_array()) {
        for (size_t i = 0; i < args_arr.size(); ++i) {
            const std::string a = args_arr[i].as_string();
            if (!a.empty()) spec.args.push_back(a);
        }
    }

    const auto& env_obj = obj["env"];
    if (env_obj.is_object()) {
        for (const auto& kv : env_obj.members()) {
            spec.env[kv.first] = kv.second.as_string();
        }
    }

    if (obj.contains("disabled") && obj["disabled"].is_bool()) {
        spec.enabled = !obj["disabled"].as_bool(false);
    } else if (obj.contains("enabled") && obj["enabled"].is_bool()) {
        spec.enabled = obj["enabled"].as_bool(true);
    }

    const auto& hdrs = obj["headers"];
    if (hdrs.is_object()) {
        for (const auto& kv : hdrs.members()) {
            if (to_lower_ascii(kv.first) == "authorization") {
                spec.auth_header = kv.first;
                const std::string v = kv.second.as_string();
                if (starts_with(v, "Bearer ")) spec.auth_prefix = "Bearer ";
            }
        }
    }

    if (!spec.url.empty() || !spec.command.empty()) {
        out.push_back(std::move(spec));
    }
}

void collect_mcp_json(const std::string& content, const std::string& source_kind, std::vector<ParsedMcpSpec>& out) {
    auto parsed = Json::parse(content);
    if (!parsed.ok()) return;
    if (parsed->is_object()) {
        if (parsed->contains("mcpServers") && (*parsed)["mcpServers"].is_object()) {
            for (const auto& kv : (*parsed)["mcpServers"].members()) {
                parse_mcp_json_entry(kv.first, kv.second, source_kind, out);
            }
            return;
        }
        if (parsed->contains("servers") && (*parsed)["servers"].is_object()) {
            for (const auto& kv : (*parsed)["servers"].members()) {
                parse_mcp_json_entry(kv.first, kv.second, source_kind, out);
            }
            return;
        }
        // Direct map { "server_name": { "url": ... } } or single server manifest
        if (parsed->contains("url") || parsed->contains("command")) {
            parse_mcp_json_entry((*parsed)["name"].as_string("mcp_server"), *parsed, source_kind, out);
            return;
        }
        for (const auto& kv : parsed->members()) {
            if (kv.second.is_object() &&
                (kv.second.contains("url") || kv.second.contains("httpUrl") || kv.second.contains("serverUrl") ||
                 kv.second.contains("command"))) {
                parse_mcp_json_entry(kv.first, kv.second, source_kind, out);
            }
        }
    } else if (parsed->is_array()) {
        for (size_t i = 0; i < parsed->size(); ++i) {
            const auto& item = (*parsed)[i];
            if (item.is_object()) {
                parse_mcp_json_entry(item["name"].as_string("mcp_" + std::to_string(i + 1)), item, source_kind, out);
            }
        }
    }
}

std::string strip_toml_comment(const std::string& line) {
    bool in_dq = false;
    bool in_sq = false;
    bool escaped = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (escaped) {
            escaped = false;
            continue;
        }
        if (in_dq && ch == '\\') {
            escaped = true;
            continue;
        }
        if (!in_sq && ch == '"') in_dq = !in_dq;
        else if (!in_dq && ch == '\'') in_sq = !in_sq;
        else if (!in_dq && !in_sq && ch == '#') return line.substr(0, i);
    }
    return line;
}

std::string unquote_toml_value(std::string v) {
    v = trim_ws(v);
    if (v.size() >= 2 && ((v.front() == '"' && v.back() == '"') || (v.front() == '\'' && v.back() == '\''))) {
        return v.substr(1, v.size() - 2);
    }
    return v;
}

std::vector<std::string> parse_toml_string_array(const std::string& raw) {
    std::vector<std::string> items;
    const size_t open = raw.find('[');
    const size_t close = raw.rfind(']');
    if (open == std::string::npos || close == std::string::npos || close <= open) return items;
    std::string inner = raw.substr(open + 1, close - open - 1);

    size_t i = 0;
    while (i < inner.size()) {
        while (i < inner.size() &&
               (std::isspace(static_cast<unsigned char>(inner[i])) || inner[i] == ',')) {
            ++i;
        }
        if (i >= inner.size()) break;
        const char quote = inner[i];
        if (quote == '"' || quote == '\'') {
            ++i;
            std::string item;
            while (i < inner.size()) {
                const char ch = inner[i++];
                if (quote == '"' && ch == '\\' && i < inner.size()) {
                    item.push_back(inner[i++]);
                } else if (ch == quote) {
                    break;
                } else {
                    item.push_back(ch);
                }
            }
            items.push_back(std::move(item));
        } else {
            size_t end = i;
            while (end < inner.size() && inner[end] != ',') ++end;
            const std::string tok = trim_ws(inner.substr(i, end - i));
            if (!tok.empty()) items.push_back(tok);
            i = end;
        }
    }
    return items;
}

void parse_toml_inline_table(const std::string& raw, std::map<std::string, std::string>& out) {
    const size_t open = raw.find('{');
    const size_t close = raw.rfind('}');
    if (open == std::string::npos || close == std::string::npos || close <= open) return;
    std::string inner = raw.substr(open + 1, close - open - 1);
    size_t pos = 0;
    while (pos < inner.size()) {
        size_t comma = std::string::npos;
        bool in_q = false;
        char qc = 0;
        for (size_t i = pos; i < inner.size(); ++i) {
            const char ch = inner[i];
            if (!in_q && (ch == '"' || ch == '\'')) {
                in_q = true;
                qc = ch;
            } else if (in_q && ch == qc) {
                in_q = false;
            } else if (!in_q && ch == ',') {
                comma = i;
                break;
            }
        }
        const std::string pair = trim_ws((comma == std::string::npos) ? inner.substr(pos) : inner.substr(pos, comma - pos));
        const size_t eq = pair.find('=');
        if (eq != std::string::npos) {
            const std::string k = unquote_toml_value(pair.substr(0, eq));
            const std::string v = unquote_toml_value(pair.substr(eq + 1));
            if (!k.empty()) out[k] = v;
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
}

void collect_codex_toml_mcp(const std::string& content, std::vector<ParsedMcpSpec>& out) {
    std::map<std::string, ParsedMcpSpec> specs;
    std::string current_server;
    std::string subtable;  // "", "env", "headers", "http_headers"

    std::vector<std::string> raw_lines;
    size_t pos = 0;
    while (pos <= content.size()) {
        const size_t nl = content.find('\n', pos);
        std::string line = (nl == std::string::npos) ? content.substr(pos) : content.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        raw_lines.push_back(strip_toml_comment(line));
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }

    for (size_t idx = 0; idx < raw_lines.size(); ++idx) {
        std::string line = trim_ws(raw_lines[idx]);
        if (line.empty()) continue;

        if (line.front() == '[' && line.back() == ']') {
            std::string sec = trim_ws(line.substr(1, line.size() - 2));
            current_server.clear();
            subtable.clear();
            if (starts_with(sec, "mcp_servers.")) {
                std::string rest = trim_ws(sec.substr(12));
                if (rest.empty()) continue;
                if (rest.front() == '"' || rest.front() == '\'') {
                    const char q = rest.front();
                    const size_t qend = rest.find(q, 1);
                    if (qend != std::string::npos) {
                        current_server = rest.substr(1, qend - 1);
                        if (qend + 1 < rest.size() && rest[qend + 1] == '.') {
                            subtable = trim_ws(rest.substr(qend + 2));
                        }
                    }
                } else {
                    const size_t dot = rest.find('.');
                    if (dot == std::string::npos) {
                        current_server = trim_ws(rest);
                    } else {
                        current_server = trim_ws(rest.substr(0, dot));
                        subtable = trim_ws(rest.substr(dot + 1));
                    }
                }
                if (!current_server.empty() && specs.find(current_server) == specs.end()) {
                    ParsedMcpSpec s;
                    s.name = current_server;
                    s.source_kind = "codex-toml";
                    specs[current_server] = std::move(s);
                }
            }
            continue;
        }

        if (current_server.empty()) continue;
        const size_t eq = line.find('=');
        if (eq == std::string::npos) continue;

        const std::string key = unquote_toml_value(line.substr(0, eq));
        std::string val = trim_ws(line.substr(eq + 1));

        // Handle multi-line [...] or {...} values cleanly
        if (!val.empty() && val.front() == '[' && val.find(']') == std::string::npos) {
            while (idx + 1 < raw_lines.size()) {
                ++idx;
                val += " " + trim_ws(raw_lines[idx]);
                if (val.find(']') != std::string::npos) break;
            }
        } else if (!val.empty() && val.front() == '{' && val.find('}') == std::string::npos) {
            while (idx + 1 < raw_lines.size()) {
                ++idx;
                val += " " + trim_ws(raw_lines[idx]);
                if (val.find('}') != std::string::npos) break;
            }
        }

        auto& spec = specs[current_server];
        if (subtable == "env") {
            spec.env[key] = unquote_toml_value(val);
            continue;
        }
        if (subtable == "headers" || subtable == "http_headers") {
            if (to_lower_ascii(key) == "authorization") {
                spec.auth_header = key;
            }
            continue;
        }
        if (!subtable.empty()) continue;

        if (key == "url" || key == "http_url" || key == "server_url") {
            spec.url = unquote_toml_value(val);
        } else if (key == "command") {
            spec.command = unquote_toml_value(val);
        } else if (key == "args") {
            spec.args = parse_toml_string_array(val);
        } else if (key == "bearer_token_env_var") {
            spec.bearer_env_var = unquote_toml_value(val);
            if (spec.auth_header.empty()) spec.auth_header = "Authorization";
        } else if (key == "enabled") {
            const std::string low = to_lower_ascii(trim_ws(val));
            spec.enabled = (low != "false");
        } else if (key == "env" && !val.empty() && val.front() == '{') {
            parse_toml_inline_table(val, spec.env);
        } else if ((key == "http_headers" || key == "headers") && !val.empty() && val.front() == '{') {
            std::map<std::string, std::string> hdrs;
            parse_toml_inline_table(val, hdrs);
            for (const auto& kv : hdrs) {
                if (to_lower_ascii(kv.first) == "authorization") spec.auth_header = kv.first;
            }
        }
    }

    for (auto& kv : specs) {
        if (!kv.second.url.empty() || !kv.second.command.empty()) {
            out.push_back(std::move(kv.second));
        }
    }
}

void extract_frontmatter(const std::string& md, std::string* out_name, std::string* out_desc, std::string* out_body) {
    if (out_name) out_name->clear();
    if (out_desc) out_desc->clear();
    if (out_body) *out_body = md;

    size_t pos = 0;
    if (starts_with(md, "\xEF\xBB\xBF")) pos = 3;
    const bool has_fm = (md.compare(pos, 4, "---\n") == 0 || md.compare(pos, 5, "---\r\n") == 0);
    if (has_fm) {
        size_t line_start = md.find('\n', pos);
        if (line_start != std::string::npos) {
            ++line_start;
            while (line_start < md.size()) {
                size_t nl = md.find('\n', line_start);
                std::string line = (nl == std::string::npos) ? md.substr(line_start)
                                                             : md.substr(line_start, nl - line_start);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                const std::string t = trim_ws(line);
                if (t == "---") {
                    if (out_body) {
                        *out_body = (nl == std::string::npos) ? std::string() : trim_ws(md.substr(nl + 1));
                    }
                    break;
                }
                const size_t colon = t.find(':');
                if (colon != std::string::npos) {
                    const std::string k = to_lower_ascii(trim_ws(t.substr(0, colon)));
                    const std::string v = unquote_toml_value(t.substr(colon + 1));
                    if (k == "name" && out_name) *out_name = v;
                    else if (k == "description" && out_desc) *out_desc = v;
                }
                if (nl == std::string::npos) break;
                line_start = nl + 1;
            }
        }
    }

    if (out_desc && out_desc->empty()) {
        // Fallback: first non-empty non-heading line
        const std::string& src = out_body ? *out_body : md;
        size_t p = 0;
        while (p < src.size()) {
            const size_t nl = src.find('\n', p);
            std::string l = (nl == std::string::npos) ? src.substr(p) : src.substr(p, nl - p);
            if (!l.empty() && l.back() == '\r') l.pop_back();
            l = trim_ws(l);
            if (!l.empty() && l[0] != '#' && l != "---") {
                if (l.size() > 140) l = l.substr(0, 137) + "...";
                *out_desc = l;
                break;
            }
            if (nl == std::string::npos) break;
            p = nl + 1;
        }
    }
}

bool should_fetch_repo_path(const std::string& rel_slash) {
    const std::string low = to_lower_ascii(rel_slash);
    if (starts_with(low, ".git/") || starts_with(low, "node_modules/") || starts_with(low, ".venv/") ||
        starts_with(low, "dist/") || starts_with(low, "build/") || starts_with(low, "target/") ||
        starts_with(low, "__pycache__/")) {
        return false;
    }

    const size_t slash = low.rfind('/');
    const std::string base = (slash == std::string::npos) ? low : low.substr(slash + 1);

    if (low == ".claude-plugin/plugin.json" || low == "plugin.json" || low == ".claude-plugin/marketplace.json" ||
        low == ".mcp.json" || low == "mcp.json" || low == ".claude/mcp.json" || low == ".codex/config.toml" ||
        low == "codex.toml" || low == "claude.md" || low == ".claude/claude.md" || low == "agents.md" ||
        low == ".codex/agents.md" || low == "readme.md" || base == "skill.md" || base == "claude.md" ||
        base == "agents.md" || base == ".mcp.json" || base == "mcp.json") {
        return true;
    }
    if ((starts_with(low, ".claude/skills/") || starts_with(low, ".agents/skills/") || starts_with(low, "skills/") ||
         starts_with(low, ".claude/commands/") || starts_with(low, "commands/") || starts_with(low, ".claude/agents/") ||
         starts_with(low, "agents/")) &&
        ends_with(low, ".md")) {
        return true;
    }
    if ((starts_with(low, "workflows/") || starts_with(low, ".tegranova/workflows/")) && ends_with(low, ".json")) {
        return true;
    }
    if (starts_with(low, "extensions/") && (ends_with(low, ".lua") || ends_with(low, ".txt"))) {
        return true;
    }
    return false;
}

std::string quote_shell_arg(const std::string& s) {
    std::string out = "\"";
    for (char ch : s) {
        if (ch == '"') out += "\\\"";
        else out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

void write_bridge_scripts(const std::string& plugin_dir, const std::vector<std::pair<ParsedMcpSpec, int>>& stdio_specs,
                          std::string* out_ps1, std::string* out_sh) {
    if (stdio_specs.empty()) return;

    std::string ps1 = "# TegraNova Desktop Companion MCP Stdio->HTTP Bridge\n";
    ps1 += "# Nintendo Switch Horizon OS cannot launch Node/Python directly; run this on your PC\n";
    ps1 += "# and enable the matching http://<PC-LAN-IP>:<PORT>/mcp server inside TegraNova -> Connectors.\n\n";

    std::string sh = "#!/usr/bin/env bash\n# TegraNova Desktop Companion MCP Stdio->HTTP Bridge\nset -e\n\n";

    for (const auto& entry : stdio_specs) {
        const auto& spec = entry.first;
        const int port = entry.second;
        std::string cmd_line = spec.command;
        for (const auto& a : spec.args) {
            cmd_line += " " + a;
        }
        ps1 += "Write-Host \"Starting MCP bridge for " + spec.name + " on port " + std::to_string(port) + "\"\n";
        sh += "echo \"Starting MCP bridge for " + spec.name + " on port " + std::to_string(port) + "\"\n";
        for (const auto& kv : spec.env) {
            ps1 += "$env:" + kv.first + " = " + quote_shell_arg(kv.second) + "\n";
            sh += "export " + kv.first + "=" + quote_shell_arg(kv.second) + "\n";
        }
        if (!spec.bearer_env_var.empty()) {
            ps1 += "# Ensure $env:" + spec.bearer_env_var + " is set before starting.\n";
            sh += "# Ensure $" + spec.bearer_env_var + " is exported before starting.\n";
        }
        const std::string sg =
            "npx -y supergateway --stdio " + quote_shell_arg(cmd_line) + " --port " + std::to_string(port);
        if (stdio_specs.size() > 1) {
            ps1 += "Start-Process powershell -ArgumentList '-NoExit','-Command','" + sg + "'\n\n";
            sh += sg + " &\n\n";
        } else {
            ps1 += sg + "\n";
            sh += sg + "\n";
        }
    }
    if (stdio_specs.size() > 1) {
        sh += "wait\n";
    }

    const std::string ps1_path = fs::join(plugin_dir, "run_mcp_bridge.ps1");
    const std::string sh_path = fs::join(plugin_dir, "run_mcp_bridge.sh");
    if (fs::write_file_atomic(ps1_path, ps1).ok()) *out_ps1 = ps1_path;
    if (fs::write_file_atomic(sh_path, sh).ok()) *out_sh = sh_path;
}

void cleanup_dir_recursive(const std::string& dir) {
    auto list = fs::list_dir(dir);
    if (!list.ok()) return;
    for (const auto& name : *list) {
        const std::string p = fs::join(dir, name);
        if (fs::is_dir(p)) cleanup_dir_recursive(p);
        else fs::remove_file(p);
    }
    fs::remove_file(dir);
}

Json skill_to_json(const InstalledSkill& s) {
    Json o = Json::object();
    o["id"] = s.id;
    o["plugin_id"] = s.plugin_id;
    o["name"] = s.name;
    o["description"] = s.description;
    o["source_kind"] = s.source_kind;
    o["local_path"] = s.local_path;
    return o;
}

InstalledSkill skill_from_json(const Json& o) {
    InstalledSkill s;
    s.id = o["id"].as_string();
    s.plugin_id = o["plugin_id"].as_string();
    s.name = o["name"].as_string();
    s.description = o["description"].as_string();
    s.source_kind = o["source_kind"].as_string();
    s.local_path = o["local_path"].as_string();
    return s;
}

Json string_vec_to_json(const std::vector<std::string>& v) {
    Json arr = Json::array();
    for (const auto& s : v) arr.push_back(s);
    return arr;
}

void json_to_string_vec(const Json& arr, std::vector<std::string>& out) {
    out.clear();
    if (!arr.is_array()) return;
    for (size_t i = 0; i < arr.size(); ++i) {
        const std::string v = arr[i].as_string();
        if (!v.empty()) out.push_back(v);
    }
}

}  // namespace

std::string GithubRepoRef::slug() const {
    return clamp_id_48(owner + "-" + repo, "github_plugin");
}

std::string GithubRepoRef::full_name() const { return owner + "/" + repo; }

std::string GithubRepoRef::html_url() const { return "https://github.com/" + owner + "/" + repo; }

Result<GithubRepoRef> parse_github_repo_ref(const std::string& input) {
    std::string s = strip_trailing_punct(trim_ws(input));
    if (s.empty() || has_ctrl_chars(s)) {
        return Result<GithubRepoRef>::failure(Code::InvalidArgument, "Empty or invalid GitHub repository reference.");
    }

    // Strip @branch for shorthand syntax later
    std::string at_branch;
    std::string body = s;

    if (starts_with(body, "https://github.com/")) {
        body = body.substr(19);
    } else if (starts_with(body, "http://github.com/")) {
        body = body.substr(18);
    } else if (starts_with(body, "github.com/")) {
        body = body.substr(11);
    } else if (starts_with(body, "github:")) {
        body = body.substr(7);
    } else if (body.find("://") != std::string::npos) {
        return Result<GithubRepoRef>::failure(Code::InvalidArgument, "Only github.com repositories are supported.");
    }

    // Strip query / hash fragment from URL
    const size_t qpos = body.find_first_of("?#");
    if (qpos != std::string::npos) body = body.substr(0, qpos);

    const size_t at = body.find('@');
    if (at != std::string::npos && body.find('/') < at) {
        at_branch = trim_ws(body.substr(at + 1));
        body = body.substr(0, at);
    }

    std::vector<std::string> parts;
    size_t start = 0;
    while (start <= body.size()) {
        const size_t slash = body.find('/', start);
        const std::string seg = (slash == std::string::npos) ? body.substr(start) : body.substr(start, slash - start);
        if (!seg.empty()) parts.push_back(seg);
        if (slash == std::string::npos) break;
        start = slash + 1;
    }

    if (parts.size() < 2) {
        return Result<GithubRepoRef>::failure(Code::InvalidArgument,
                                              "Expected GitHub URL or owner/repo (e.g. https://github.com/owner/repo).");
    }

    GithubRepoRef ref;
    ref.owner = parts[0];
    ref.repo = parts[1];
    if (ends_with(ref.repo, ".git")) ref.repo.resize(ref.repo.size() - 4);
    if (!is_valid_github_segment(ref.owner) || !is_valid_github_segment(ref.repo)) {
        return Result<GithubRepoRef>::failure(Code::InvalidArgument, "Invalid GitHub owner/repository name.");
    }

    if (parts.size() >= 4 && (parts[2] == "tree" || parts[2] == "blob")) {
        ref.branch = parts[3];
        for (size_t i = 4; i < parts.size(); ++i) {
            if (!ref.subpath.empty()) ref.subpath.push_back('/');
            ref.subpath += parts[i];
        }
    } else if (parts.size() > 2) {
        // Disallow ambiguous 3+ segment non-URL strings (like filesystem paths a/b/c)
        if (s.find("github.com") == std::string::npos && !starts_with(s, "github:")) {
            return Result<GithubRepoRef>::failure(Code::InvalidArgument, "Unrecognized repository path format.");
        }
    }

    if (!at_branch.empty() && ref.branch.empty()) ref.branch = at_branch;
    return Result<GithubRepoRef>::success(std::move(ref));
}

bool detect_github_install_intent(const std::string& prompt, GithubRepoRef* out_ref) {
    const std::string low = to_lower_ascii(prompt);
    static const char* const kIntentWords[] = {
        "install", "einricht", "richte", "hinzuf", "setup", "clon", "import", "integrier", "einbau",
    };
    if (!contains_any_keyword(low, kIntentWords, sizeof(kIntentWords) / sizeof(kIntentWords[0]))) {
        return false;
    }

    static const char* const kMarkers[] = {
        "https://github.com/", "http://github.com/", "github.com/", "github:",
    };
    for (const char* marker : kMarkers) {
        const size_t pos = low.find(marker);
        if (pos == std::string::npos) continue;
        size_t end = pos;
        while (end < prompt.size() && !std::isspace(static_cast<unsigned char>(prompt[end]))) {
            ++end;
        }
        const std::string candidate = prompt.substr(pos, end - pos);
        auto parsed = parse_github_repo_ref(candidate);
        if (parsed.ok()) {
            if (out_ref) *out_ref = std::move(*parsed);
            return true;
        }
    }
    return false;
}

PluginRegistry::PluginRegistry(std::string config_path) : config_path_(std::move(config_path)) {}

Status PluginRegistry::load() {
    plugins_.clear();
    if (config_path_.empty() || !fs::exists(config_path_)) return Status::success();
    auto raw = fs::read_file(config_path_);
    if (!raw.ok()) return raw.status;
    auto parsed = Json::parse(*raw);
    if (!parsed.ok() || !parsed->is_object()) {
        return Status(Code::ParseError, "Invalid plugins.json format.");
    }
    const auto& arr = (*parsed)["plugins"];
    if (!arr.is_array()) return Status::success();

    for (size_t i = 0; i < arr.size(); ++i) {
        const auto& p = arr[i];
        if (!p.is_object()) continue;
        InstalledPlugin item;
        item.id = p["id"].as_string();
        if (item.id.empty()) continue;
        item.repo = p["repo"].as_string();
        item.url = p["url"].as_string();
        item.branch = p["branch"].as_string("main");
        item.name = p["name"].as_string(item.id);
        item.description = p["description"].as_string();
        item.format = p["format"].as_string("generic");
        item.install_dir = p["install_dir"].as_string();
        item.bridge_ps1 = p["bridge_ps1"].as_string();
        item.bridge_sh = p["bridge_sh"].as_string();
        item.enabled = p["enabled"].as_bool(true);
        item.files_installed = static_cast<int>(p["files_installed"].as_int(0));
        json_to_string_vec(p["mcp_servers"], item.mcp_servers);
        json_to_string_vec(p["stdio_mcp_notes"], item.stdio_mcp_notes);
        json_to_string_vec(p["workflows"], item.workflows);
        json_to_string_vec(p["extensions"], item.extensions);
        json_to_string_vec(p["instructions"], item.instructions);
        const auto& sk_arr = p["skills"];
        if (sk_arr.is_array()) {
            for (size_t j = 0; j < sk_arr.size(); ++j) {
                if (sk_arr[j].is_object()) {
                    InstalledSkill sk = skill_from_json(sk_arr[j]);
                    if (sk.plugin_id.empty()) sk.plugin_id = item.id;
                    item.skills.push_back(std::move(sk));
                }
            }
        }
        plugins_.push_back(std::move(item));
    }
    return Status::success();
}

Status PluginRegistry::save() const {
    if (config_path_.empty()) return Status(Code::InvalidArgument, "Plugin registry path is empty.");
    auto dir_st = fs::ensure_dirs(fs::dirname(config_path_));
    if (!dir_st.ok()) return dir_st;

    Json root = Json::object();
    root["schema_version"] = int64_t{1};
    Json arr = Json::array();
    for (const auto& p : plugins_) {
        Json o = Json::object();
        o["id"] = p.id;
        o["repo"] = p.repo;
        o["url"] = p.url;
        o["branch"] = p.branch;
        o["name"] = p.name;
        o["description"] = p.description;
        o["format"] = p.format;
        o["install_dir"] = p.install_dir;
        o["bridge_ps1"] = p.bridge_ps1;
        o["bridge_sh"] = p.bridge_sh;
        o["enabled"] = p.enabled;
        o["files_installed"] = static_cast<int64_t>(p.files_installed);
        o["mcp_servers"] = string_vec_to_json(p.mcp_servers);
        o["stdio_mcp_notes"] = string_vec_to_json(p.stdio_mcp_notes);
        o["workflows"] = string_vec_to_json(p.workflows);
        o["extensions"] = string_vec_to_json(p.extensions);
        o["instructions"] = string_vec_to_json(p.instructions);
        Json sk_arr = Json::array();
        for (const auto& s : p.skills) sk_arr.push_back(skill_to_json(s));
        o["skills"] = std::move(sk_arr);
        arr.push_back(std::move(o));
    }
    root["plugins"] = std::move(arr);
    return fs::write_file_atomic(config_path_, root.dump(2));
}

const InstalledPlugin* PluginRegistry::find_plugin(const std::string& id) const {
    const std::string low = to_lower_ascii(trim_ws(id));
    for (const auto& p : plugins_) {
        if (to_lower_ascii(p.id) == low || to_lower_ascii(p.repo) == low) return &p;
    }
    return nullptr;
}

std::vector<InstalledSkill> PluginRegistry::all_skills() const {
    std::vector<InstalledSkill> out;
    for (const auto& p : plugins_) {
        if (!p.enabled) continue;
        for (const auto& s : p.skills) out.push_back(s);
    }
    return out;
}

const InstalledSkill* PluginRegistry::find_skill(const std::string& query) const {
    const std::string low = to_lower_ascii(trim_ws(query));
    if (low.empty()) return nullptr;
    for (const auto& p : plugins_) {
        if (!p.enabled) continue;
        for (const auto& s : p.skills) {
            if (to_lower_ascii(s.id) == low || to_lower_ascii(s.name) == low) return &s;
        }
    }
    for (const auto& p : plugins_) {
        if (!p.enabled) continue;
        for (const auto& s : p.skills) {
            if (to_lower_ascii(s.name).find(low) != std::string::npos ||
                to_lower_ascii(s.id).find(low) != std::string::npos) {
                return &s;
            }
        }
    }
    return nullptr;
}

Status PluginRegistry::upsert(InstalledPlugin plugin) {
    if (plugin.id.empty()) return Status(Code::InvalidArgument, "Plugin id cannot be empty.");
    for (auto& existing : plugins_) {
        if (existing.id == plugin.id) {
            existing = std::move(plugin);
            return Status::success();
        }
    }
    plugins_.push_back(std::move(plugin));
    return Status::success();
}

Status PluginRegistry::set_enabled(const std::string& id, bool enabled) {
    const std::string low = to_lower_ascii(trim_ws(id));
    for (auto& p : plugins_) {
        if (to_lower_ascii(p.id) == low || to_lower_ascii(p.repo) == low) {
            p.enabled = enabled;
            return Status::success();
        }
    }
    return Status(Code::NotFound, "Plugin not found: " + id);
}

Status PluginRegistry::remove(const std::string& id, McpManager* mcp, bool delete_files) {
    const std::string low = to_lower_ascii(trim_ws(id));
    for (size_t i = 0; i < plugins_.size(); ++i) {
        if (to_lower_ascii(plugins_[i].id) == low || to_lower_ascii(plugins_[i].repo) == low) {
            const InstalledPlugin removed = plugins_[i];
            if (mcp) {
                for (const auto& sid : removed.mcp_servers) {
                    mcp->remove_server(sid);
                }
                if (!mcp->loaded_path().empty()) mcp->save(mcp->loaded_path());
            }
            if (delete_files) {
                for (const auto& wf : removed.workflows) fs::remove_file(wf);
                for (const auto& ext : removed.extensions) fs::remove_file(ext);
                if (!removed.install_dir.empty() && fs::is_dir(removed.install_dir)) {
                    cleanup_dir_recursive(removed.install_dir);
                }
            }
            plugins_.erase(plugins_.begin() + static_cast<ptrdiff_t>(i));
            return config_path_.empty() ? Status::success() : save();
        }
    }
    return Status(Code::NotFound, "Plugin not found: " + id);
}

std::string PluginRegistry::active_instructions_prompt(size_t max_bytes) const {
    if (max_bytes < 120) return "";
    std::string out;
    for (const auto& p : plugins_) {
        if (!p.enabled) continue;
        if (p.instructions.empty() && p.skills.empty()) continue;

        std::string block = "\n[Plugin: " + p.name + " (" + p.format + ")]";
        for (const auto& ipath : p.instructions) {
            auto txt = fs::read_file(ipath);
            if (!txt.ok()) continue;
            std::string trimmed = trim_ws(*txt);
            if (trimmed.size() > 750) trimmed = trimmed.substr(0, 747) + "...";
            if (!trimmed.empty()) block += "\n" + trimmed;
            if (block.size() >= 1100) break;
        }
        if (!p.skills.empty()) {
            block += "\nSkills (/skill <name>): ";
            for (size_t i = 0; i < p.skills.size() && i < 8; ++i) {
                if (i > 0) block += ", ";
                block += p.skills[i].name;
            }
        }
        if (out.size() + block.size() > max_bytes) break;
        out += block + "\n";
    }
    return out;
}

Result<std::string> PluginRegistry::load_skill_body(const std::string& query, size_t max_bytes) const {
    const InstalledSkill* sk = find_skill(query);
    if (!sk) return Result<std::string>::failure(Code::NotFound, "Installed skill not found: " + query);
    auto raw = fs::read_file(sk->local_path);
    if (!raw.ok()) return raw;
    std::string body;
    extract_frontmatter(*raw, nullptr, nullptr, &body);
    if (body.size() > max_bytes) body = body.substr(0, max_bytes) + "\n...(truncated)";
    return Result<std::string>::success(std::move(body));
}

Result<PluginInstallReport> install_github_plugin(const Paths& paths, HttpTransport& transport,
                                                  const Credentials& creds, const std::string& repo_input,
                                                  PluginRegistry* registry_override, McpManager* mcp_override,
                                                  ToolRegistry* tools_override, bool sync_remote_mcp) {
    auto ref_res = parse_github_repo_ref(repo_input);
    if (!ref_res.ok()) return Result<PluginInstallReport>::failure(ref_res.status);
    GithubRepoRef ref = *ref_res;

    auto ensure_st = paths.ensure_all();
    if (!ensure_st.ok()) return Result<PluginInstallReport>::failure(ensure_st);
    const std::string plugins_root = fs::join(paths.root, "plugins");
    const std::string plugin_dir = fs::join(plugins_root, ref.slug());
    ensure_st = fs::ensure_dirs(plugin_dir);
    if (!ensure_st.ok()) return Result<PluginInstallReport>::failure(ensure_st);

    HttpOptions opts;
    opts.timeout_ms = 20000;
    opts.max_body_bytes = 2 * 1024 * 1024;
    const auto api_hdrs = github_headers(creds, true);
    const auto raw_hdrs = github_headers(creds, false);

    std::string repo_desc;
    if (ref.branch.empty()) {
        HttpRequest meta_req;
        meta_req.method = "GET";
        meta_req.url = "https://api.github.com/repos/" + ref.owner + "/" + ref.repo;
        meta_req.headers = api_hdrs;
        auto meta_resp = transport.request(meta_req, opts);
        if (meta_resp.ok() && meta_resp->ok()) {
            auto meta_json = Json::parse(meta_resp->body);
            if (meta_json.ok() && meta_json->is_object()) {
                ref.branch = (*meta_json)["default_branch"].as_string("main");
                repo_desc = (*meta_json)["description"].as_string();
            }
        }
        if (ref.branch.empty()) ref.branch = "main";
    }

    // Query recursive file tree from GitHub API
    std::vector<std::string> candidate_paths;
    {
        HttpRequest tree_req;
        tree_req.method = "GET";
        tree_req.url = "https://api.github.com/repos/" + ref.owner + "/" + ref.repo + "/git/trees/" + ref.branch +
                       "?recursive=1";
        tree_req.headers = api_hdrs;
        auto tree_resp = transport.request(tree_req, opts);
        if (tree_resp.ok() && tree_resp->ok()) {
            auto tj = Json::parse(tree_resp->body);
            if (tj.ok() && tj->is_object() && (*tj)["tree"].is_array()) {
                const auto& items = (*tj)["tree"];
                for (size_t i = 0; i < items.size() && candidate_paths.size() < 64; ++i) {
                    const auto& item = items[i];
                    if (item["type"].as_string() != "blob") continue;
                    const int64_t sz = item["size"].as_int(0);
                    if (sz <= 0 || sz > 512 * 1024) continue;
                    std::string p = item["path"].as_string();
                    if (!ref.subpath.empty()) {
                        if (!starts_with(p, ref.subpath + "/") && p != ref.subpath) continue;
                    }
                    if (normalize_safe_relpath(p).empty()) continue;
                    if (should_fetch_repo_path(p)) candidate_paths.push_back(std::move(p));
                }
            }
        }
    }

    // Fallback probe list if git/trees returned nothing (rate limit or tiny mock repo)
    if (candidate_paths.empty()) {
        static const char* const kProbePaths[] = {
            ".claude-plugin/plugin.json", "plugin.json", ".mcp.json",   "mcp.json",
            ".claude/mcp.json",           ".codex/config.toml",       "CLAUDE.md",
            ".claude/CLAUDE.md",          "AGENTS.md",                "README.md",
            "SKILL.md",
        };
        for (const char* p : kProbePaths) {
            candidate_paths.emplace_back(ref.subpath.empty() ? std::string(p) : (ref.subpath + "/" + p));
        }
    }

    struct DownloadedFile {
        std::string rel;
        std::string local_path;
        std::string content;
    };
    std::vector<DownloadedFile> downloaded;
    downloaded.reserve(candidate_paths.size());

    for (const auto& repo_rel : candidate_paths) {
        const std::string safe_rel = normalize_safe_relpath(repo_rel);
        if (safe_rel.empty()) continue;
        HttpRequest raw_req;
        raw_req.method = "GET";
        raw_req.url = "https://raw.githubusercontent.com/" + ref.owner + "/" + ref.repo + "/" + ref.branch + "/" +
                      safe_rel;
        raw_req.headers = raw_hdrs;
        auto raw_resp = transport.request(raw_req, opts);
        if (!raw_resp.ok() || !raw_resp->ok()) continue;
        const std::string local_path = join_relpath_fs(plugin_dir, safe_rel);
        auto dir_st = fs::ensure_dirs(fs::dirname(local_path));
        if (!dir_st.ok()) continue;
        if (!fs::write_file_atomic(local_path, raw_resp->body).ok()) continue;
        downloaded.push_back(DownloadedFile{safe_rel, local_path, raw_resp->body});
    }

    if (downloaded.empty()) {
        return Result<PluginInstallReport>::failure(
            Code::NotFound, "No compatible plugin files downloaded from " + ref.full_name() + " (" + ref.branch + ").");
    }

    InstalledPlugin plugin;
    plugin.id = ref.slug();
    plugin.repo = ref.full_name();
    plugin.url = ref.html_url();
    plugin.branch = ref.branch;
    plugin.name = ref.repo;
    plugin.description = repo_desc;
    plugin.install_dir = plugin_dir;
    plugin.enabled = true;
    plugin.files_installed = static_cast<int>(downloaded.size());

    bool saw_claude = false;
    bool saw_codex = false;
    bool saw_mcp = false;
    std::vector<ParsedMcpSpec> mcp_specs;

    for (const auto& df : downloaded) {
        const std::string low = to_lower_ascii(df.rel);
        const std::string base = to_lower_ascii(fs::basename(df.rel));

        if (low == ".claude-plugin/plugin.json" || low == "plugin.json") {
            saw_claude = true;
            auto pj = Json::parse(df.content);
            if (pj.ok() && pj->is_object()) {
                if (!(*pj)["name"].as_string().empty()) plugin.name = (*pj)["name"].as_string();
                if (!(*pj)["description"].as_string().empty()) plugin.description = (*pj)["description"].as_string();
                collect_mcp_json(df.content, "claude-mcp", mcp_specs);
            }
        } else if (base == ".mcp.json" || base == "mcp.json" || low == ".claude/mcp.json") {
            saw_mcp = true;
            if (low.find(".claude/") != std::string::npos) saw_claude = true;
            collect_mcp_json(df.content, "claude-mcp", mcp_specs);
        } else if (low == ".codex/config.toml" || base == "codex.toml" || base == "config.toml") {
            saw_codex = true;
            collect_codex_toml_mcp(df.content, mcp_specs);
        } else if (base == "claude.md") {
            saw_claude = true;
            plugin.instructions.push_back(df.local_path);
        } else if (base == "agents.md") {
            saw_codex = true;
            plugin.instructions.push_back(df.local_path);
        } else if (base == "readme.md" && plugin.description.empty()) {
            std::string desc;
            extract_frontmatter(df.content, nullptr, &desc, nullptr);
            if (!desc.empty()) plugin.description = desc;
        } else if (base == "skill.md" ||
                   ((starts_with(low, ".claude/skills/") || starts_with(low, ".agents/skills/") ||
                     starts_with(low, "skills/")) &&
                    ends_with(low, ".md"))) {
            const bool is_codex_skill = starts_with(low, ".agents/skills/");
            if (is_codex_skill) saw_codex = true;
            else saw_claude = true;

            InstalledSkill sk;
            sk.plugin_id = plugin.id;
            sk.source_kind = is_codex_skill ? "codex-skill" : "claude-skill";
            sk.local_path = df.local_path;
            extract_frontmatter(df.content, &sk.name, &sk.description, nullptr);
            if (sk.name.empty()) {
                const std::string parent = fs::basename(fs::dirname(df.rel));
                sk.name = (!parent.empty() && parent != "." && parent != "skills") ? parent : fs::stem(df.rel);
            }
            sk.id = clamp_id_48(sk.name, plugin.id + "_skill_" + std::to_string(plugin.skills.size() + 1));
            plugin.skills.push_back(std::move(sk));
        } else if ((starts_with(low, ".claude/commands/") || starts_with(low, "commands/") ||
                    starts_with(low, ".claude/agents/") || starts_with(low, "agents/")) &&
                   ends_with(low, ".md")) {
            saw_claude = true;
            InstalledSkill cmd_sk;
            cmd_sk.plugin_id = plugin.id;
            cmd_sk.source_kind = "claude-command";
            cmd_sk.local_path = df.local_path;
            extract_frontmatter(df.content, &cmd_sk.name, &cmd_sk.description, nullptr);
            if (cmd_sk.name.empty()) cmd_sk.name = fs::stem(df.rel);
            cmd_sk.id = clamp_id_48(cmd_sk.name, plugin.id + "_cmd_" + std::to_string(plugin.skills.size() + 1));
            plugin.skills.push_back(std::move(cmd_sk));
        } else if ((starts_with(low, "workflows/") || starts_with(low, ".tegranova/workflows/")) &&
                   ends_with(low, ".json")) {
            auto wj = Json::parse(df.content);
            if (wj.ok() && wj->is_object() && (wj->contains("steps") || wj->contains("nodes"))) {
                const std::string wf_dir = fs::join(paths.root, "workflows");
                fs::ensure_dirs(wf_dir);
                const std::string dst = fs::join(wf_dir, plugin.id + "_" + fs::basename(df.rel));
                if (fs::write_file_atomic(dst, df.content).ok()) plugin.workflows.push_back(dst);
            }
        } else if (starts_with(low, "extensions/") && (ends_with(low, ".lua") || ends_with(low, ".txt"))) {
            const std::string ext_dir = fs::join(paths.root, "extensions");
            fs::ensure_dirs(ext_dir);
            const std::string dst = fs::join(ext_dir, plugin.id + "_" + fs::basename(df.rel));
            if (fs::write_file_atomic(dst, df.content).ok()) plugin.extensions.push_back(dst);
        }
    }

    if (saw_claude && saw_codex) plugin.format = "claude+codex";
    else if (saw_codex) plugin.format = "codex";
    else if (saw_claude) plugin.format = "claude-code";
    else if (saw_mcp || !mcp_specs.empty()) plugin.format = "mcp";
    else plugin.format = "generic";

    McpManager local_mcp;
    McpManager* mcp = mcp_override;
    if (!mcp) {
        mcp = &local_mcp;
        mcp->load(fs::join(paths.config, "mcp_servers.json"));
    } else if (mcp->loaded_path().empty() && fs::exists(fs::join(paths.config, "mcp_servers.json"))) {
        mcp->load(fs::join(paths.config, "mcp_servers.json"));
    }

    PluginInstallReport report;
    std::vector<std::pair<ParsedMcpSpec, int>> stdio_specs;
    int next_bridge_port = 8788;

    for (size_t i = 0; i < mcp_specs.size(); ++i) {
        const auto& spec = mcp_specs[i];
        const std::string sid = clamp_id_48(spec.name, plugin.id + "_mcp_" + std::to_string(i + 1));

        McpServerConfig cfg;
        cfg.id = sid;
        cfg.name = spec.name;
        cfg.preset = (spec.source_kind == "codex-toml") ? "codex-mcp" : "claude-mcp";
        cfg.auth_header = spec.auth_header;
        cfg.auth_prefix = spec.auth_prefix;

        if (!spec.url.empty()) {
            cfg.url = spec.url;
            cfg.enabled = spec.enabled;
            if (!validate_mcp_server_config(cfg).ok()) continue;
            if (mcp->upsert_server(cfg).ok()) {
                plugin.mcp_servers.push_back(cfg.id);
                ++report.remote_mcp_registered;
                if (sync_remote_mcp && cfg.enabled) {
                    auto synced = mcp->sync_tools(cfg.id, transport, creds);
                    if (synced.ok()) ++report.remote_mcp_synced;
                }
            }
        } else if (!spec.command.empty()) {
            const int port = next_bridge_port++;
            cfg.name = spec.name + " (Bridge)";
            cfg.url = "http://127.0.0.1:" + std::to_string(port) + "/mcp/" + sid;
            cfg.preset = "stdio-bridge";
            cfg.enabled = false;
            if (mcp->upsert_server(cfg).ok()) {
                plugin.mcp_servers.push_back(cfg.id);
                ++report.stdio_mcp_registered;
                stdio_specs.emplace_back(spec, port);
                std::string note = spec.name + ": stdio ('" + spec.command;
                for (const auto& a : spec.args) note += " " + a;
                note += "') requires desktop companion bridge -> plugins/" + plugin.id + "/run_mcp_bridge.ps1";
                plugin.stdio_mcp_notes.push_back(std::move(note));
            }
        }
    }

    write_bridge_scripts(plugin_dir, stdio_specs, &plugin.bridge_ps1, &plugin.bridge_sh);

    const std::string mcp_cfg_path =
        mcp->loaded_path().empty() ? fs::join(paths.config, "mcp_servers.json") : mcp->loaded_path();
    mcp->save(mcp_cfg_path);

    if (tools_override) {
        tools_override->set_mcp(mcp, tools_override->mcp_http() ? tools_override->mcp_http() : &transport,
                                tools_override->mcp_creds() ? tools_override->mcp_creds() : &creds);
        tools_override->refresh_mcp_specs();
    }

    PluginRegistry local_reg(fs::join(paths.config, "plugins.json"));
    PluginRegistry* reg = registry_override ? registry_override : &local_reg;
    if (reg->config_path().empty()) {
        reg = &local_reg;
    }
    if (!registry_override) reg->load();

    report.workflows_installed = static_cast<int>(plugin.workflows.size());
    report.extensions_installed = static_cast<int>(plugin.extensions.size());
    report.skills_installed = static_cast<int>(plugin.skills.size());

    auto up_st = reg->upsert(plugin);
    if (!up_st.ok()) return Result<PluginInstallReport>::failure(up_st);
    auto save_st = reg->save();
    if (!save_st.ok()) return Result<PluginInstallReport>::failure(save_st);

    // Rebuild offline RAG knowledge index so installed skills, instructions & docs are immediately queryable
    RagIndex rag;
    RagStats rag_stats;
    if (rag.rebuild(paths, &rag_stats).ok()) {
        rag.save(fs::join(paths.cache, "rag_index.json"));
        report.rag_indexed_docs = static_cast<int>(rag_stats.documents);
    }

    std::string sum = "Installed GitHub plugin '" + plugin.name + "' (" + plugin.repo + ", format=" + plugin.format +
                      "): " + std::to_string(plugin.files_installed) + " file(s), " +
                      std::to_string(report.remote_mcp_registered) + " remote MCP (" +
                      std::to_string(report.remote_mcp_synced) + " synced), " +
                      std::to_string(report.stdio_mcp_registered) + " stdio bridge MCP, " +
                      std::to_string(report.skills_installed) + " skill(s)/command(s), " +
                      std::to_string(report.workflows_installed) + " workflow(s), " +
                      std::to_string(report.extensions_installed) + " extension(s), RAG=" +
                      std::to_string(report.rag_indexed_docs) + " doc(s).";
    for (const auto& note : plugin.stdio_mcp_notes) {
        sum += "\n[Bridge note] " + note;
    }

    report.plugin = std::move(plugin);
    report.summary = std::move(sum);
    return Result<PluginInstallReport>::success(std::move(report));
}

const std::vector<StarterPluginSpec>& starter_github_plugins() {
    static const std::vector<StarterPluginSpec> kCatalog = {
        {"mcp-servers", "Official MCP Servers", "https://github.com/modelcontextprotocol/servers", "mcp",
         "Reference Model Context Protocol servers (Filesystem, GitHub, Fetch, Memory)."},
        {"anthropics-skills", "Anthropic Claude Skills", "https://github.com/anthropics/skills", "claude-code",
         "Official Claude Code skill collection (SKILL.md workflows, PDF & docs helpers)."},
        {"openai-skills", "OpenAI Codex Skills", "https://github.com/openai/skills", "codex",
         "Curated OpenAI Codex .agents/skills packs & developer utilities."},
        {"superpowers", "Agentic Superpowers", "https://github.com/obra/superpowers", "claude+codex",
         "Structured planning, TDD & debugging skills compatible with Claude Code and Codex."},
    };
    return kCatalog;
}

Status export_plugin_bundle(const PluginRegistry& reg, const McpManager& mcp, const std::string& out_path) {
    if (out_path.empty()) return Status(Code::InvalidArgument, "Bundle output path is empty.");
    auto dir_st = fs::ensure_dirs(fs::dirname(out_path));
    if (!dir_st.ok()) return dir_st;

    Json root = Json::object();
    root["schema_version"] = int64_t{1};
    root["exported_at"] = Clock::iso8601_now();

    Json plugins_arr = Json::array();
    for (const auto& p : reg.plugins()) {
        Json po = Json::object();
        po["id"] = p.id;
        po["repo"] = p.repo;
        po["url"] = p.url;
        po["branch"] = p.branch;
        po["name"] = p.name;
        po["description"] = p.description;
        po["format"] = p.format;
        po["enabled"] = p.enabled;
        Json mcps = Json::array();
        for (const auto& m : p.mcp_servers) mcps.push_back(m);
        po["mcp_servers"] = std::move(mcps);
        plugins_arr.push_back(std::move(po));
    }
    root["plugins"] = std::move(plugins_arr);

    // Secrets / tokens are intentionally excluded from portable bundles.
    Json srv_arr = Json::array();
    for (const auto& s : mcp.servers()) {
        Json so = Json::object();
        so["id"] = s.id;
        so["name"] = s.name;
        so["url"] = s.url;
        so["preset"] = s.preset;
        so["auth_header"] = s.auth_header;
        so["auth_prefix"] = s.auth_prefix;
        so["enabled"] = s.enabled;
        srv_arr.push_back(std::move(so));
    }
    root["mcp_servers"] = std::move(srv_arr);
    return fs::write_file_atomic(out_path, root.dump(2));
}

Status import_plugin_bundle(const std::string& in_path, PluginRegistry& reg, McpManager& mcp) {
    auto raw = fs::read_file(in_path);
    if (!raw.ok()) return raw.status;
    auto parsed = Json::parse(*raw);
    if (!parsed.ok() || !parsed->is_object()) {
        return Status(Code::ParseError, "Invalid plugin bundle JSON.");
    }
    const auto& pa = (*parsed)["plugins"];
    if (pa.is_array()) {
        for (size_t i = 0; i < pa.size(); ++i) {
            const auto& item = pa[i];
            if (!item.is_object() || item["id"].as_string().empty()) continue;
            InstalledPlugin p;
            p.id = item["id"].as_string();
            p.repo = item["repo"].as_string();
            p.url = item["url"].as_string();
            p.branch = item["branch"].as_string("main");
            p.name = item["name"].as_string(p.id);
            p.description = item["description"].as_string();
            p.format = item["format"].as_string("generic");
            p.enabled = item["enabled"].as_bool(true);
            const auto& ms = item["mcp_servers"];
            if (ms.is_array()) {
                for (size_t j = 0; j < ms.size(); ++j) {
                    const std::string sid = ms[j].as_string();
                    if (!sid.empty()) p.mcp_servers.push_back(sid);
                }
            }
            reg.upsert(std::move(p));
        }
    }
    const auto& sa = (*parsed)["mcp_servers"];
    if (sa.is_array()) {
        for (size_t i = 0; i < sa.size(); ++i) {
            const auto& item = sa[i];
            if (!item.is_object() || item["id"].as_string().empty()) continue;
            McpServerConfig cfg;
            cfg.id = item["id"].as_string();
            cfg.name = item["name"].as_string(cfg.id);
            cfg.url = item["url"].as_string();
            cfg.preset = item["preset"].as_string("custom");
            cfg.auth_header = item["auth_header"].as_string();
            cfg.auth_prefix = item["auth_prefix"].as_string("Bearer ");
            cfg.enabled = item["enabled"].as_bool(false);
            if (validate_mcp_server_config(cfg).ok()) mcp.upsert_server(cfg);
        }
    }
    if (!reg.config_path().empty()) reg.save();
    if (!mcp.loaded_path().empty()) mcp.save(mcp.loaded_path());
    return Status::success();
}

}  // namespace tn
