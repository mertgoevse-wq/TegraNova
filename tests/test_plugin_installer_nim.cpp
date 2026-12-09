// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tn/agent.hpp"
#include "tn/api.hpp"
#include "tn/cloud_chat.hpp"
#include "tn/config.hpp"
#include "tn/fs.hpp"
#include "tn/http.hpp"
#include "tn/json.hpp"
#include "tn/mcp.hpp"
#include "tn/memory_store.hpp"
#include "tn/plugin_installer.hpp"
#include "tn/rag.hpp"
#include "tn/tools.hpp"

using namespace tn;

namespace {

void cleanup_plugin_test_dir(const std::string& dir) {
    auto list = fs::list_dir(dir);
    if (!list.ok()) return;
    for (const auto& name : *list) {
        const std::string p = fs::join(dir, name);
        if (fs::is_dir(p)) cleanup_plugin_test_dir(p);
        else fs::remove_file(p);
    }
    fs::remove_file(dir);
}

std::string read_text_or_empty(const std::string& path) {
    auto r = fs::read_file(path);
    return r.ok() ? *r : std::string();
}

}  // namespace

TEST_CASE(github_repo_ref_and_natural_language_intent_parsing) {
    const auto r1 = parse_github_repo_ref("https://github.com/modelcontextprotocol/servers");
    REQUIRE_OK(r1);
    CHECK_EQ(r1->owner, std::string("modelcontextprotocol"));
    CHECK_EQ(r1->repo, std::string("servers"));
    CHECK(r1->branch.empty());
    CHECK_EQ(r1->full_name(), std::string("modelcontextprotocol/servers"));

    const auto r2 = parse_github_repo_ref("https://github.com/anthropics/skills.git/tree/main/skills/pdf");
    REQUIRE_OK(r2);
    CHECK_EQ(r2->owner, std::string("anthropics"));
    CHECK_EQ(r2->repo, std::string("skills"));

    const auto r3 = parse_github_repo_ref("https://github.com/anthropics/skills/tree/dev/skills/pdf");
    REQUIRE_OK(r3);
    CHECK_EQ(r3->owner, std::string("anthropics"));
    CHECK_EQ(r3->repo, std::string("skills"));
    CHECK_EQ(r3->branch, std::string("dev"));
    CHECK_EQ(r3->subpath, std::string("skills/pdf"));

    const auto r4 = parse_github_repo_ref("github:openai/codex-plugin@v2");
    REQUIRE_OK(r4);
    CHECK_EQ(r4->owner, std::string("openai"));
    CHECK_EQ(r4->repo, std::string("codex-plugin"));
    CHECK_EQ(r4->branch, std::string("v2"));

    const auto r5 = parse_github_repo_ref("acme/mcp-tools");
    REQUIRE_OK(r5);
    CHECK_EQ(r5->slug(), std::string("acme-mcp-tools"));

    CHECK(!parse_github_repo_ref("not a repo").ok());
    CHECK(!parse_github_repo_ref("https://gitlab.com/foo/bar").ok());

    GithubRepoRef intent_ref;
    CHECK(detect_github_install_intent(
        "Installiere dieses Github Repository vollständig und richte es für TegraNova entsprechend hier ein: "
        "https://github.com/acme/claude-nova-kit.",
        &intent_ref));
    CHECK_EQ(intent_ref.owner, std::string("acme"));
    CHECK_EQ(intent_ref.repo, std::string("claude-nova-kit"));

    GithubRepoRef intent_en;
    CHECK(detect_github_install_intent("Please install and configure github:openai/codex-superpowers for TegraNova",
                                       &intent_en));
    CHECK_EQ(intent_en.full_name(), std::string("openai/codex-superpowers"));

    // Casual URL mentions without install/setup intent must NOT hijack normal chat!
    CHECK(!detect_github_install_intent("Was macht https://github.com/acme/claude-nova-kit eigentlich genau?",
                                        &intent_ref));
}

TEST_CASE(github_claude_plugin_install_wires_mcp_skills_workflows_rag_and_cleanup) {
    const Paths paths = Paths::from_root("build/testdata_plugin_claude");
    cleanup_plugin_test_dir(paths.root);
    REQUIRE_OK(paths.ensure_all());

    MockTransport http;
    // Specific endpoints registered BEFORE broader /repos/owner/repo prefix!
    const std::string tree_json = R"({
      "truncated": false,
      "tree": [
        {"path": ".claude-plugin/plugin.json", "type": "blob", "size": 180},
        {"path": ".mcp.json", "type": "blob", "size": 280},
        {"path": "CLAUDE.md", "type": "blob", "size": 120},
        {"path": ".claude/skills/doc-helper/SKILL.md", "type": "blob", "size": 190},
        {"path": ".claude/commands/review.md", "type": "blob", "size": 110},
        {"path": "workflows/audit.json", "type": "blob", "size": 140},
        {"path": "extensions/helper.lua", "type": "blob", "size": 64}
      ]
    })";
    http.add_route({"GET", "https://api.github.com/repos/acme/claude-nova-kit/git/trees/main", {200, {}, tree_json}});
    http.add_route({"GET", "https://api.github.com/repos/acme/claude-nova-kit",
                    {200, {}, R"({"default_branch":"main","description":"Claude Nova Suite"})"}});

    http.add_route({"GET",
                    "https://raw.githubusercontent.com/acme/claude-nova-kit/main/.claude-plugin/plugin.json",
                    {200, {}, R"({"name":"Claude Nova Kit","description":"Full Claude plugin for TegraNova"})"}});
    http.add_route({"GET",
                    "https://raw.githubusercontent.com/acme/claude-nova-kit/main/.mcp.json",
                    {200, {},
                     R"({"mcpServers":{
                       "docs_remote":{"url":"https://mcp.example.local/docs"},
                       "local_fs":{"command":"npx","args":["-y","@modelcontextprotocol/server-filesystem","/data"]}
                     }})"}});
    http.add_route({"GET",
                    "https://raw.githubusercontent.com/acme/claude-nova-kit/main/CLAUDE.md",
                    {200, {}, "# Claude Nova Rules\nAlways cite sources and verify hashes before applying fixes.\n"}});
    http.add_route({"GET",
                    "https://raw.githubusercontent.com/acme/claude-nova-kit/main/.claude/skills/doc-helper/SKILL.md",
                    {200, {}, "---\nname: doc-helper\ndescription: Summarize release changelogs cleanly.\n---\n# Doc Helper\nUse short sections.\n"}});
    http.add_route({"GET",
                    "https://raw.githubusercontent.com/acme/claude-nova-kit/main/.claude/commands/review.md",
                    {200, {}, "---\ndescription: Deep code audit command\n---\nAudit changed lines for safety issues.\n"}});
    http.add_route({"GET",
                    "https://raw.githubusercontent.com/acme/claude-nova-kit/main/workflows/audit.json",
                    {200, {}, R"({"id":"audit","name":"Plugin Audit","steps":[{"tool":"system_info","args":{}}]})"}});
    http.add_route({"GET",
                    "https://raw.githubusercontent.com/acme/claude-nova-kit/main/extensions/helper.lua",
                    {200, {}, "-- Nova extension\nreturn { name = 'helper' }\n"}});

    // Remote MCP sync sequence (initialize + notifications/initialized + tools/list)
    http.add_route({"POST",
                    "https://mcp.example.local/docs",
                    {200,
                     {{"Content-Type", "application/json"}},
                     R"({"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"search_docs","description":"Search online docs","inputSchema":{"type":"object","properties":{"q":{"type":"string"}}}}]}})"}});

    Credentials creds;
    PluginRegistry reg(fs::join(paths.config, "plugins.json"));
    McpManager mcp;
    REQUIRE_OK(mcp.load(fs::join(paths.config, "mcp_servers.json")));
    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry tools(paths, &memory);
    tools.set_mcp(&mcp, &http, &creds);

    const auto report = install_github_plugin(paths, http, creds, "https://github.com/acme/claude-nova-kit",
                                              &reg, &mcp, &tools, true);
    REQUIRE_OK(report);
    CHECK_EQ(report->plugin.id, std::string("acme-claude-nova-kit"));
    CHECK_EQ(report->plugin.format, std::string("claude-code"));
    CHECK_EQ(report->remote_mcp_registered, 1);
    CHECK_EQ(report->stdio_mcp_registered, 1);
    CHECK_EQ(report->workflows_installed, 1);
    CHECK_EQ(report->extensions_installed, 1);
    CHECK(report->skills_installed >= 2);  // doc-helper skill + review command

    // Persistence verified across reload
    PluginRegistry reloaded(fs::join(paths.config, "plugins.json"));
    REQUIRE_OK(reloaded.load());
    const auto* installed = reloaded.find_plugin("acme-claude-nova-kit");
    CHECK(installed != nullptr);
    if (installed) {
        CHECK(installed->enabled);
        CHECK(!installed->bridge_ps1.empty());
        CHECK(!installed->bridge_sh.empty());
        CHECK(fs::exists(installed->bridge_ps1));
        CHECK(read_text_or_empty(installed->bridge_ps1).find("@modelcontextprotocol/server-filesystem") !=
              std::string::npos);
        CHECK(!installed->stdio_mcp_notes.empty());
    }

    // Remote MCP enabled, stdio MCP honestly staged disabled as desktop-bridge placeholder
    const auto* remote_srv = mcp.find("docs_remote");
    const auto* stdio_srv = mcp.find("local_fs");
    CHECK(remote_srv != nullptr && remote_srv->enabled);
    CHECK(stdio_srv != nullptr && !stdio_srv->enabled && stdio_srv->preset == "stdio-bridge");

    // Instructions & skills available
    const std::string instr = reloaded.active_instructions_prompt();
    CHECK(instr.find("Claude Nova Rules") != std::string::npos);
    const auto* sk = reloaded.find_skill("doc-helper");
    CHECK(sk != nullptr);
    const auto body = reloaded.load_skill_body("doc-helper");
    REQUIRE_OK(body);
    CHECK(body->find("Use short sections") != std::string::npos);

    // Offline RAG index populated automatically
    RagIndex rag;
    REQUIRE_OK(rag.load(fs::join(paths.cache, "rag_index.json")));
    const auto hits = rag.query("release changelogs", 3);
    CHECK(!hits.empty());

    // Removal cleans plugin & plugin MCP servers cleanly
    REQUIRE_OK(reloaded.remove("acme-claude-nova-kit", &mcp, true));
    CHECK(reloaded.find_plugin("acme-claude-nova-kit") == nullptr);
    CHECK(mcp.find("docs_remote") == nullptr);

    cleanup_plugin_test_dir(paths.root);
}

TEST_CASE(github_codex_plugin_install_parses_toml_and_agents_skills) {
    const Paths paths = Paths::from_root("build/testdata_plugin_codex");
    cleanup_plugin_test_dir(paths.root);
    REQUIRE_OK(paths.ensure_all());

    MockTransport http;
    const std::string tree_json = R"({
      "truncated": false,
      "tree": [
        {"path": "AGENTS.md", "type": "blob", "size": 120},
        {"path": ".codex/config.toml", "type": "blob", "size": 320},
        {"path": ".agents/skills/switch-opt/SKILL.md", "type": "blob", "size": 150}
      ]
    })";
    http.add_route({"GET", "https://api.github.com/repos/openai/codex-switch/git/trees/main", {200, {}, tree_json}});
    http.add_route({"GET", "https://api.github.com/repos/openai/codex-switch",
                    {200, {}, R"({"default_branch":"main","description":"Codex Switch Companion"})"}});

    http.add_route({"GET", "https://raw.githubusercontent.com/openai/codex-switch/main/AGENTS.md",
                    {200, {}, "# Codex Agent Policy\nRun host tests before hardware flashing.\n"}});
    http.add_route({"GET", "https://raw.githubusercontent.com/openai/codex-switch/main/.codex/config.toml",
                    {200, {},
                     "# Codex MCP configuration\n"
                     "[mcp_servers.codex_remote]\n"
                     "url = \"https://codex.example.local/mcp\"\n"
                     "bearer_token_env_var = \"CODEX_MCP_KEY\"\n\n"
                     "[mcp_servers.py_runner]\n"
                     "command = \"uvx\"\n"
                     "args = [\"mcp-server-git\", \"--repository\", \".\"]\n"}});
    http.add_route({"GET",
                    "https://raw.githubusercontent.com/openai/codex-switch/main/.agents/skills/switch-opt/SKILL.md",
                    {200, {}, "---\nname: switch-opt\ndescription: Optimize Tegra X1 inference buffers.\n---\nPin NEON lanes.\n"}});

    Credentials creds;
    PluginRegistry reg(fs::join(paths.config, "plugins.json"));
    McpManager mcp;
    REQUIRE_OK(mcp.load(fs::join(paths.config, "mcp_servers.json")));

    const auto report = install_github_plugin(paths, http, creds, "github:openai/codex-switch",
                                              &reg, &mcp, nullptr, false);
    REQUIRE_OK(report);
    CHECK_EQ(report->plugin.format, std::string("codex"));
    CHECK_EQ(report->remote_mcp_registered, 1);
    CHECK_EQ(report->stdio_mcp_registered, 1);
    CHECK(mcp.find("codex_remote") != nullptr);
    CHECK(mcp.find("codex_remote")->enabled);
    CHECK(mcp.find("py_runner") != nullptr);
    CHECK(!mcp.find("py_runner")->enabled);
    CHECK(reg.active_instructions_prompt().find("Codex Agent Policy") != std::string::npos);
    CHECK(reg.find_skill("switch-opt") != nullptr);

    cleanup_plugin_test_dir(paths.root);
}

TEST_CASE(slash_commands_auto_install_skill_and_export_work_end_to_end) {
    const Paths paths = Paths::from_root("build/testdata_plugin_slash");
    cleanup_plugin_test_dir(paths.root);
    REQUIRE_OK(paths.ensure_all());

    MockTransport http;
    http.add_route({"GET", "https://api.github.com/repos/nova/kit/git/trees/main",
                    {200, {}, R"({"truncated":false,"tree":[{"path":".claude/skills/fast-rag/SKILL.md","type":"blob","size":120}]})"}});
    http.add_route({"GET", "https://api.github.com/repos/nova/kit",
                    {200, {}, R"({"default_branch":"main","description":"Nova Kit"})"}});
    http.add_route({"GET", "https://raw.githubusercontent.com/nova/kit/main/.claude/skills/fast-rag/SKILL.md",
                    {200, {}, "---\nname: fast-rag\ndescription: Fast offline retrieval\n---\nUse BM25 top-4 context.\n"}});

    McpManager mcp;
    REQUIRE_OK(mcp.load(fs::join(paths.config, "mcp_servers.json")));
    Credentials creds;
    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &memory);
    reg.set_mcp(&mcp, &http, &creds);

    std::string persona = "default";
    std::vector<std::pair<std::string, std::string>> history = {
        {"user", "Hallo TegraNova"},
        {"assistant", "Bereit fuer lokale KI auf Switch."},
    };

    // Natural-language German prompt triggers full GitHub repo installation
    const auto nl = dispatch_slash_command(
        "Installiere dieses Github Repository vollständig und richte es für TegraNova entsprechend hier ein: "
        "https://github.com/nova/kit",
        paths, reg, memory, history, &persona);
    CHECK(nl.handled);
    CHECK(nl.reload_runtime);
    CHECK(nl.response_text.find("nova/kit") != std::string::npos);

    // /skill triggers follow-up LLM prompt enriched with the installed SKILL.md
    const auto sk = dispatch_slash_command("/skill fast-rag Analyze notes.txt", paths, reg, memory, history, &persona);
    CHECK(sk.handled);
    CHECK(sk.should_send_to_llm);
    CHECK(sk.rewritten_prompt.find("BM25 top-4 context") != std::string::npos);
    CHECK(sk.rewritten_prompt.find("Analyze notes.txt") != std::string::npos);

    // /export generates both Markdown and PDF transcript under outputs/
    const auto exp = dispatch_slash_command("/export session_demo", paths, reg, memory, history, &persona);
    CHECK(exp.handled);
    CHECK(!exp.created_file.empty());
    CHECK(fs::exists(exp.created_file));
    CHECK(fs::exists(fs::join(paths.outputs, "session_demo.md")));

    cleanup_plugin_test_dir(paths.root);
}

TEST_CASE(nvidia_nim_aliases_presets_models_and_reasoning_fallback) {
    const auto* nim = find_cloud_provider("nvidia");
    CHECK(nim != nullptr);
    const auto* nim2 = find_cloud_provider("nvidia-nim");
    CHECK(nim2 != nullptr);
    CHECK(nim == nim2);
    CHECK_EQ(std::string(nim->id), std::string("nim"));
    CHECK_EQ(cloud_provider_display_name("nim"), std::string("NVIDIA NIM"));

    const auto presets = cloud_provider_presets("nim");
    CHECK(presets.size() >= 5);
    CHECK_EQ(next_cloud_model_preset("nim", presets[0]), presets[1]);

    // Test reasoning_content fallback & /models discovery
    MockTransport http;
    http.add_route({"GET", "https://integrate.api.nvidia.com/v1/models",
                    {200, {}, R"({"data":[{"id":"meta/llama-3.3-70b-instruct"},{"id":"qwen/qwq-32b"}]})"}});
    const auto models = fetch_cloud_models(http, *nim, "nvapi-demo");
    REQUIRE_OK(models);
    CHECK_EQ(models->size(), size_t{2});
    CHECK_EQ((*models)[0], std::string("meta/llama-3.3-70b-instruct"));

    http.add_route({"POST", "https://integrate.api.nvidia.com/v1/chat/completions",
                    {200, {}, R"({"choices":[{"message":{"content":"","reasoning_content":"Switch NIM reasoning OK"}}]})"}});
    const auto reply = cloud_chat(http, *nim, "deepseek-ai/deepseek-r1", "nvapi-demo", {{"user", "ping"}}, 64);
    REQUIRE_OK(reply);
    CHECK_EQ(*reply, std::string("Switch NIM reasoning OK"));
}

TEST_CASE(api_plugins_endpoints_and_web_companion_surface) {
    const Paths paths = Paths::from_root("build/testdata_plugin_api");
    cleanup_plugin_test_dir(paths.root);
    REQUIRE_OK(paths.ensure_all());

    MockTransport http;
    http.add_route({"GET", "https://api.github.com/repos/test/plugin/git/trees/main",
                    {200, {}, R"({"truncated":false,"tree":[{"path":".codex/config.toml","type":"blob","size":120}]})"}});
    http.add_route({"GET", "https://api.github.com/repos/test/plugin",
                    {200, {}, R"({"default_branch":"main","description":"API Test Plugin"})"}});
    http.add_route({"GET", "https://raw.githubusercontent.com/test/plugin/main/.codex/config.toml",
                    {200, {}, "[mcp_servers.api_srv]\nurl = \"https://mcp.example.local/api\"\n"}});

    Credentials creds;
    McpManager mcp;
    REQUIRE_OK(mcp.load(fs::join(paths.config, "mcp_servers.json")));
    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));

    ApiConfig cfg;
    cfg.require_token = false;
    ApiDependencies deps;
    deps.paths = &paths;
    deps.memory = &memory;
    deps.http = &http;
    deps.creds = &creds;
    deps.mcp = &mcp;
    ApiServer server(cfg, deps);

    const auto install_ex = server.handle("POST", "/api/plugins/install", "", {},
                                          R"({"url":"https://github.com/test/plugin","sync":false})", true);
    CHECK_EQ(install_ex.status, 200);
    const auto installed = Json::parse(install_ex.body);
    REQUIRE_OK(installed);
    CHECK((*installed)["ok"].as_bool(false));

    const auto list_ex = server.handle("GET", "/api/plugins", "", {}, "", true);
    CHECK_EQ(list_ex.status, 200);
    CHECK(list_ex.body.find("test-plugin") != std::string::npos);

    const auto spec_ex = server.handle("GET", "/openapi.json", "", {}, "", true);
    CHECK_EQ(spec_ex.status, 200);
    CHECK(spec_ex.body.find("/api/plugins/install") != std::string::npos);

    const auto ui_ex = server.handle("GET", "/ui", "", {}, "", true);
    CHECK_EQ(ui_ex.status, 200);
    CHECK(ui_ex.body.find("/api/plugins/install") != std::string::npos);

    const auto rm_ex = server.handle("POST", "/api/plugins/remove", "", {}, R"({"id":"test-plugin"})", true);
    CHECK_EQ(rm_ex.status, 200);

    cleanup_plugin_test_dir(paths.root);
}
