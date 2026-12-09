// GitHub MCP, Claude Code, and OpenAI Codex plugin auto-installer & registry.
// Downloads GitHub plugin repositories (manifests, MCP JSON/TOML, CLAUDE.md,
// AGENTS.md, skills, commands, workflows, extensions), wires them into TegraNova,
// and generates honest desktop companion bridge scripts for stdio MCP servers.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "tn/config.hpp"
#include "tn/http.hpp"
#include "tn/status.hpp"

namespace tn {

class McpManager;
class ToolRegistry;

struct GithubRepoRef {
    std::string owner;
    std::string repo;
    std::string branch;
    std::string subpath;

    std::string slug() const;
    std::string full_name() const;
    std::string html_url() const;
};

struct InstalledSkill {
    std::string id;
    std::string plugin_id;
    std::string name;
    std::string description;
    std::string source_kind;  // claude-skill, claude-command, codex-skill, instruction, readme
    std::string local_path;
};

struct InstalledPlugin {
    std::string id;
    std::string repo;
    std::string url;
    std::string branch;
    std::string name;
    std::string description;
    std::string format;  // claude-code, codex, claude+codex, mcp, generic
    std::string install_dir;
    std::string bridge_ps1;
    std::string bridge_sh;
    bool enabled = true;
    int files_installed = 0;
    std::vector<std::string> mcp_servers;
    std::vector<std::string> stdio_mcp_notes;
    std::vector<std::string> workflows;
    std::vector<std::string> extensions;
    std::vector<std::string> instructions;
    std::vector<InstalledSkill> skills;
};

struct PluginInstallReport {
    InstalledPlugin plugin;
    int remote_mcp_registered = 0;
    int remote_mcp_synced = 0;
    int stdio_mcp_registered = 0;
    int workflows_installed = 0;
    int extensions_installed = 0;
    int skills_installed = 0;
    int rag_indexed_docs = 0;
    std::string summary;
};

// Parses `https://github.com/owner/repo[.git][/tree/branch[/sub]]`,
// `github:owner/repo[@branch]`, or strict `owner/repo[@branch]`.
Result<GithubRepoRef> parse_github_repo_ref(const std::string& input);

// Detects natural-language install prompts such as:
// "Installiere dieses Github Repository vollständig und richte es für TegraNova entsprechend hier ein: <url>".
bool detect_github_install_intent(const std::string& prompt, GithubRepoRef* out_ref = nullptr);

class PluginRegistry {
public:
    explicit PluginRegistry(std::string config_path = {});

    Status load();
    Status save() const;

    const std::vector<InstalledPlugin>& plugins() const { return plugins_; }
    const InstalledPlugin* find_plugin(const std::string& id) const;
    std::vector<InstalledSkill> all_skills() const;
    const InstalledSkill* find_skill(const std::string& query) const;

    Status upsert(InstalledPlugin plugin);
    Status set_enabled(const std::string& id, bool enabled);
    Status remove(const std::string& id, McpManager* mcp = nullptr, bool delete_files = true);

    std::string active_instructions_prompt(size_t max_bytes = 2800) const;
    Result<std::string> load_skill_body(const std::string& query, size_t max_bytes = 6000) const;

    const std::string& config_path() const { return config_path_; }

private:
    std::string config_path_;
    std::vector<InstalledPlugin> plugins_;
};

Result<PluginInstallReport> install_github_plugin(const Paths& paths, HttpTransport& transport,
                                                  const Credentials& creds, const std::string& repo_input,
                                                  PluginRegistry* registry_override = nullptr,
                                                  McpManager* mcp_override = nullptr,
                                                  ToolRegistry* tools_override = nullptr,
                                                  bool sync_remote_mcp = true);

struct StarterPluginSpec {
    std::string id;
    std::string name;
    std::string repo;
    std::string format;
    std::string summary;
};

const std::vector<StarterPluginSpec>& starter_github_plugins();
Status export_plugin_bundle(const PluginRegistry& reg, const McpManager& mcp, const std::string& out_path);
Status import_plugin_bundle(const std::string& in_path, PluginRegistry& reg, McpManager& mcp);

}  // namespace tn
