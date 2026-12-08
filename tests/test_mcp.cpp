// Unit tests for MCP Connector client, JSON-RPC 2.0 / SSE parsing, validation,
// ToolRegistry bridging, and /mcp slash commands.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tn/agent.hpp"
#include "tn/config.hpp"
#include "tn/fs.hpp"
#include "tn/http.hpp"
#include "tn/mcp.hpp"
#include "tn/memory_store.hpp"
#include "tn/tools.hpp"

using namespace tn;

namespace {

void cleanup_mcp_dir(const std::string& dir) {
    auto list = fs::list_dir(dir);
    if (!list.ok()) return;
    for (const auto& name : *list) {
        const std::string p = fs::join(dir, name);
        if (fs::is_dir(p)) cleanup_mcp_dir(p);
        else fs::remove_file(p);
    }
}

class SequenceMcpTransport final : public HttpTransport {
public:
    Result<HttpResponse> request(const HttpRequest& req, const HttpOptions&, const ChunkSink&,
                                 const CancelFn&) override {
        requests.push_back(req);
        if (responses.empty()) {
            return Result<HttpResponse>::failure(Code::Network, "No queued mock MCP responses.");
        }
        const size_t idx = next < responses.size() ? next++ : responses.size() - 1;
        return Result<HttpResponse>::success(responses[idx]);
    }
    bool supports_tls() const override { return true; }
    std::string name() const override { return "mcp-mock"; }

    std::vector<HttpRequest> requests;
    std::vector<HttpResponse> responses;
    size_t next = 0;
};

}  // namespace

TEST_CASE(mcp_presets_and_validation) {
    const auto& presets = mcp_presets();
    CHECK(presets.size() >= 8);
    CHECK(find_mcp_preset("chatgpt") != nullptr);
    CHECK(find_mcp_preset("youtube") != nullptr);
    CHECK(find_mcp_preset("github") != nullptr);
    CHECK(find_mcp_preset("notion") != nullptr);
    CHECK(find_mcp_preset("slack") != nullptr);
    CHECK(find_mcp_preset("brave") != nullptr);
    CHECK(find_mcp_preset("higgsfield_lan") != nullptr);
    CHECK(find_mcp_preset("custom") != nullptr);

    // YouTube URL helper
    CHECK_EQ(extract_youtube_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=5s"),
             std::string("dQw4w9WgXcQ"));
    CHECK_EQ(extract_youtube_video_id("https://youtu.be/jNQXAC9IVRw?si=abc"), std::string("jNQXAC9IVRw"));
    CHECK_EQ(extract_youtube_video_id("https://www.youtube.com/shorts/9bZkp7q19f0"), std::string("9bZkp7q19f0"));

    // Validation rules: remote HTTPS ok, LAN HTTP ok, remote HTTP rejected, CRLF rejected
    McpServerConfig ok_remote{"github", "GitHub", "https://api.githubcopilot.com/mcp/", "github"};
    CHECK(validate_mcp_server_config(ok_remote).ok());

    McpServerConfig ok_lan{"higgsfield_lan", "Higgsfield LAN", "http://192.168.1.42:3000/mcp", "higgsfield_lan"};
    CHECK(validate_mcp_server_config(ok_lan).ok());

    McpServerConfig bad_remote_http{"evil", "Evil", "http://example.com/mcp", "custom"};
    CHECK(!validate_mcp_server_config(bad_remote_http).ok());

    McpServerConfig bad_crlf{"bad", "Bad", "https://example.com/mcp\r\nX-Inject: 1", "custom"};
    CHECK(!validate_mcp_server_config(bad_crlf).ok());

    McpServerConfig bad_hdr = ok_remote;
    bad_hdr.auth_header = "Authorization\r\nBad: 1";
    CHECK(!validate_mcp_server_config(bad_hdr).ok());
}

TEST_CASE(mcp_persistence_and_credentials_roundtrip) {
    const std::string dir = "build/testdata_mcp_cfg";
    REQUIRE_OK(fs::ensure_dirs(dir));
    cleanup_mcp_dir(dir);

    const std::string srv_path = fs::join(dir, "mcp_servers.json");
    const std::string cred_path = fs::join(dir, "credentials.json");

    McpManager mgr;
    REQUIRE_OK(mgr.load(srv_path));
    CHECK(mgr.servers().size() >= 5);  // seeded presets
    CHECK(mgr.find("chatgpt") != nullptr);
    CHECK(mgr.find("youtube") != nullptr);

    McpServerConfig yt;
    yt.id = "youtube";
    yt.name = "YouTube MCP";
    yt.url = "http://192.168.1.15:8787/mcp";
    yt.preset = "youtube";
    yt.enabled = true;
    ToolSpec ts;
    ts.name = "search_videos";
    ts.description = "Search YouTube videos";
    ts.parameters_schema = Json::object();
    yt.cached_tools.push_back(ts);
    REQUIRE_OK(mgr.upsert_server(yt));
    REQUIRE_OK(mgr.save(srv_path));

    Credentials creds;
    creds.mcp_tokens["youtube"] = "yt_secret_token_xyz";
    REQUIRE_OK(creds.save(cred_path));

    McpManager reloaded;
    REQUIRE_OK(reloaded.load(srv_path));
    const auto* r_yt = reloaded.find("youtube");
    CHECK(r_yt != nullptr);
    if (r_yt) {
        CHECK(r_yt->enabled);
        CHECK_EQ(r_yt->url, std::string("http://192.168.1.15:8787/mcp"));
        CHECK_EQ(r_yt->cached_tools.size(), static_cast<size_t>(1));
        CHECK_EQ(r_yt->cached_tools[0].name, std::string("search_videos"));
    }
    CHECK(reloaded.summary().find("yt_secret_token_xyz") == std::string::npos);

    Credentials rcreds;
    REQUIRE_OK(rcreds.load(cred_path));
    CHECK_EQ(rcreds.mcp_tokens["youtube"].as_string(), std::string("yt_secret_token_xyz"));

    cleanup_mcp_dir(dir);
}

TEST_CASE(mcp_jsonrpc_sse_sync_and_tool_bridge) {
    const Paths paths = Paths::from_root("build/testdata_mcp_rpc");
    REQUIRE_OK(paths.ensure_all());
    cleanup_mcp_dir(paths.root);

    // Direct SSE parser check
    const std::string sse_body =
        "event: message\n"
        "data: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"tools\":[{\"name\":\"ask_chatgpt\",\"description\":\"Ask ChatGPT via MCP\",\"inputSchema\":{\"type\":\"object\",\"properties\":{\"prompt\":{\"type\":\"string\"}},\"required\":[\"prompt\"]}}]}}\n\n";
    auto sse_parsed = parse_mcp_http_body(sse_body, "text/event-stream");
    REQUIRE_OK(sse_parsed);
    CHECK_EQ((*sse_parsed)["result"]["tools"].size(), static_cast<size_t>(1));

    McpManager mgr;
    REQUIRE_OK(mgr.load(fs::join(paths.config, "mcp_servers.json")));
    McpServerConfig cg;
    cg.id = "chatgpt";
    cg.name = "ChatGPT MCP";
    cg.url = "https://mcp.example.local/chatgpt";
    cg.preset = "chatgpt";
    cg.enabled = true;
    REQUIRE_OK(mgr.upsert_server(cg));

    Credentials creds;
    creds.mcp_tokens["chatgpt"] = "sk-mcp-demo";

    SequenceMcpTransport http;
    // 1. initialize response with Mcp-Session-Id header
    http.responses.push_back({200,
                              {{"Content-Type", "application/json"}, {"Mcp-Session-Id", "sess-991"}},
                              R"({"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2025-03-26","capabilities":{"tools":{}}}})"});
    // 2. notifications/initialized response (202 Accepted)
    http.responses.push_back({202, {}, ""});
    // 3. tools/list response via SSE
    http.responses.push_back({200, {{"Content-Type", "text/event-stream"}}, sse_body});
    // 4. tools/call response via plain JSON
    http.responses.push_back({200,
                              {{"Content-Type", "application/json"}},
                              R"({"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"ChatGPT MCP reply: Hallo Switch!"}]}})"});

    auto synced = mgr.sync_tools("chatgpt", http, creds);
    REQUIRE_OK(synced);
    CHECK_EQ(synced->size(), static_cast<size_t>(1));
    CHECK_EQ((*synced)[0].name, std::string("ask_chatgpt"));
    CHECK_EQ(mgr.find("chatgpt")->session_id, std::string("sess-991"));

    // Bridge into ToolRegistry
    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &memory);
    reg.set_mcp(&mgr, &http, &creds);

    CHECK(reg.has_tool("mcp_chatgpt_ask_chatgpt"));
    CHECK(reg.compact_prompt_catalog().find("mcp_chatgpt_ask_chatgpt") != std::string::npos);

    Json call_args = Json::object();
    call_args["prompt"] = "Sag Hallo";
    const auto exec = reg.execute("mcp_chatgpt_ask_chatgpt", call_args);
    CHECK(exec.ok);
    CHECK(exec.output.find("Hallo Switch!") != std::string::npos);

    // Verify Mcp-Session-Id & Authorization header were transmitted on tools/call
    CHECK(http.requests.size() >= 4);
    const auto& last_req = http.requests.back();
    bool saw_session = false;
    bool saw_auth = false;
    for (const auto& h : last_req.headers) {
        if (h.first == "Mcp-Session-Id" && h.second == "sess-991") saw_session = true;
        if (h.first == "Authorization" && h.second == "Bearer sk-mcp-demo") saw_auth = true;
    }
    CHECK(saw_session);
    CHECK(saw_auth);

    // Verify /mcp slash commands
    const auto list_cmd = dispatch_slash_command("/mcp list", paths, reg, memory, {});
    CHECK(list_cmd.handled);
    CHECK(list_cmd.response_text.find("chatgpt") != std::string::npos);

    const auto add_cmd = dispatch_slash_command("/mcp add localtest http://127.0.0.1:4000/mcp", paths, reg, memory, {});
    CHECK(add_cmd.handled);
    CHECK(mgr.find("localtest") != nullptr);

    const auto en_cmd = dispatch_slash_command("/mcp enable localtest", paths, reg, memory, {});
    CHECK(en_cmd.handled);
    CHECK(mgr.find("localtest")->enabled);

    cleanup_mcp_dir(paths.root);
}
