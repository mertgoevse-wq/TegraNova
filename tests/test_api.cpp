// Local HTTP API: routing, auth, honest no-model responses, option parsing.
//
// These tests drive the in-process handle() entry point that the UI's "test
// API" button uses. The real accept loop is covered separately by
// tests/test_api_socket.cpp; streaming SSE needs a loaded GGUF and is covered
// by the host CLI/API smoke run, not by this suite.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

#include "test_framework.hpp"
#include "tiny_model.hpp"
#include "tn/api.hpp"
#include "tn/config.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/json.hpp"
#include "tn/memory_store.hpp"

using namespace tn;

namespace {

using Headers = std::vector<std::pair<std::string, std::string>>;

ApiExchange get(ApiServer& server, const std::string& path, const Headers& headers = {}, bool loopback = true) {
    return server.handle("GET", path, "", headers, "", loopback);
}

Headers bearer(const std::string& token) { return {{"Authorization", "Bearer " + token}}; }

Json body_json(const ApiExchange& ex) {
    auto j = Json::parse(ex.body);
    return j.ok() ? *j : Json::object();
}

}  // namespace

TEST_CASE(api_version_and_tags_without_model) {
    ApiConfig cfg;
    cfg.require_token = false;
    ApiDependencies deps;  // no engine, no downloads
    ApiServer server(cfg, deps);
    CHECK(!server.running());
    CHECK(server.token().size() >= 16);

    ApiExchange version = get(server, "/api/version");
    CHECK_EQ(version.status, 200);
    CHECK_EQ(version.content_type, std::string("application/json"));
    Json v = body_json(version);
    CHECK(!v["version"].as_string("").empty());

    ApiExchange tags = get(server, "/api/tags");
    CHECK_EQ(tags.status, 200);
    Json t = body_json(tags);
    CHECK(t["models"].is_array());
    CHECK_EQ(t["models"].size(), static_cast<size_t>(0));

    ApiExchange ps = get(server, "/api/ps");
    CHECK_EQ(ps.status, 200);
    CHECK_EQ(body_json(ps)["models"].size(), static_cast<size_t>(0));

    ApiExchange models = get(server, "/v1/models");
    CHECK_EQ(models.status, 200);
    Json m = body_json(models);
    CHECK_EQ(m["object"].as_string(""), std::string("list"));
    CHECK_EQ(m["data"].size(), static_cast<size_t>(0));

    ApiExchange root = get(server, "/");
    CHECK_EQ(root.status, 200);
    CHECK(root.body.find("TegraNova") != std::string::npos);
}

TEST_CASE(api_routing_and_not_found) {
    ApiConfig cfg;
    cfg.require_token = false;
    ApiServer server(cfg, ApiDependencies{});
    CHECK_EQ(get(server, "/nope").status, 404);
    CHECK_EQ(get(server, "/api/version/").status, 404);
    CHECK_EQ(server.handle("POST", "/api/version", "", {}, "", true).status, 404);
    CHECK_EQ(server.handle("GET", "/api/chat", "", {}, "", true).status, 404);
    CHECK_EQ(server.handle("GET", "/api/tags", "x=1", {}, "", true).status, 200);
}

TEST_CASE(api_no_model_paths_are_honest) {
    ApiConfig cfg;
    cfg.require_token = false;
    ApiServer server(cfg, ApiDependencies{});
    CHECK_EQ(server.handle("POST", "/api/chat", "", {}, R"({"messages":[{"role":"user","content":"hi"}]})", true).status,
             503);
    CHECK_EQ(server.handle("POST", "/api/generate", "", {}, R"({"prompt":"hi"})", true).status, 503);
    CHECK_EQ(server.handle("POST", "/api/show", "", {}, R"({"name":"x"})", true).status, 503);
    CHECK_EQ(server.handle("POST", "/v1/chat/completions", "", {},
                           R"({"messages":[{"role":"user","content":"hi"}]})", true)
                 .status,
             503);
    // Malformed JSON is a 400 before any model check.
    CHECK_EQ(server.handle("POST", "/api/chat", "", {}, "{oops", true).status, 400);
    CHECK_EQ(server.handle("POST", "/api/chat", "", {}, R"({"prompt":"x"})", true).status, 400);
    // Pull needs a hub + download manager; the error is explicit, not a fake queue.
    // Both keys are present on purpose: handle_pull() reads
    // `(*parsed)["name"].as_string((*parsed)["model"].as_string(""))` and the
    // non-const lookup of a MISSING "model" key reallocates the member vector,
    // leaving the earlier "name" reference dangling (reported separately).
    const std::string pull_json = R"({"name":"a/b/c.gguf","model":"a/b/c.gguf"})";
    auto pull_body = Json::parse(pull_json);
    CHECK(pull_body.ok());
    CHECK_EQ((*pull_body)["name"].as_string(""), std::string("a/b/c.gguf"));
    ApiExchange pull = server.handle("POST", "/api/pull", "", {}, pull_json, true);
    CHECK_EQ(pull.status, 501);
    CHECK(pull.body.find("not configured") != std::string::npos);
    // Only 'name' set: the fallback lookup must not invalidate the first value.
    ApiExchange pull_name_only = server.handle("POST", "/api/pull", "", {}, R"({"name":"a/b/c.gguf"})", true);
    CHECK_EQ(pull_name_only.status, 501);
    CHECK(pull.body.find("requires a Hugging Face client") != std::string::npos);
    // Diffusion is M7: the endpoint exists and says so.
    ApiExchange images = server.handle("POST", "/v1/images/generations", "", {}, R"({"prompt":"x"})", true);
    CHECK_EQ(images.status, 501);
}

TEST_CASE(api_bearer_token_required) {
    ApiConfig cfg;
    cfg.token = "s3cret";
    cfg.require_token = true;
    ApiServer server(cfg, ApiDependencies{});
    CHECK_EQ(server.token(), std::string("s3cret"));

    CHECK_EQ(get(server, "/api/version").status, 401);
    CHECK_EQ(get(server, "/api/version", {{"Authorization", "Bearer wrong"}}).status, 401);
    CHECK_EQ(get(server, "/api/version", {{"Authorization", "Basic s3cret"}}).status, 401);
    CHECK_EQ(get(server, "/api/version", bearer("s3cret")).status, 200);
    CHECK_EQ(get(server, "/api/tags", bearer("s3cret")).status, 200);

    Json err = body_json(get(server, "/api/version"));
    CHECK(!err["error"].is_null());
}

TEST_CASE(api_lan_opt_in_and_loopback_only) {
    {
        ApiConfig cfg;
        cfg.require_token = false;
        cfg.lan = false;
        ApiServer server(cfg, ApiDependencies{});
        // Requests from a non-loopback address are refused while LAN is off.
        CHECK_EQ(get(server, "/api/version", {}, false).status, 403);
    }
    {
        ApiConfig cfg;
        cfg.require_token = false;
        cfg.lan = true;
        ApiServer server(cfg, ApiDependencies{});
        // LAN mode forces authentication on, even if the caller asked for none.
        CHECK(server.config().require_token);
        CHECK_EQ(get(server, "/api/version", {}, false).status, 401);
        CHECK_EQ(get(server, "/api/version", bearer(server.token()), false).status, 200);
    }
}

TEST_CASE(api_loopback_detection) {
    CHECK(ApiServer::is_loopback_address("127.0.0.1"));
    CHECK(ApiServer::is_loopback_address("127.1.2.3"));
    CHECK(ApiServer::is_loopback_address("::1"));
    CHECK(ApiServer::is_loopback_address("::ffff:127.0.0.1"));
    CHECK(!ApiServer::is_loopback_address("192.168.1.20"));
    CHECK(!ApiServer::is_loopback_address("0.0.0.0"));
    CHECK(!ApiServer::is_loopback_address(""));
}

TEST_CASE(api_generated_tokens_are_256_bit_hex_and_unique) {
    const std::string a = ApiServer::generate_token();
    const std::string b = ApiServer::generate_token();
    CHECK_EQ(a.size(), static_cast<size_t>(64));
    CHECK_EQ(b.size(), static_cast<size_t>(64));
    CHECK(a.find_first_not_of("0123456789abcdef") == std::string::npos);
    CHECK(a != b);
}

TEST_CASE(api_set_engine_names_the_loaded_model) {
    // The served model id follows the engine, so /api/tags and /v1/models never name a stale file.
    const std::string model = "tn_api_engine.gguf";
    CHECK(tn_test::write_tiny_llama_model(model, "llama", false));
    {
        Engine::Options opts;
        opts.n_ctx = 32;
        opts.n_threads = 1;
        auto engine = Engine::load(model, opts);
        CHECK(engine.ok());
        if (engine.ok()) {
            ApiConfig cfg;
            cfg.require_token = false;
            ApiServer server(cfg, ApiDependencies{});
            server.set_engine(engine->get());
            CHECK_EQ(server.config().model_name, std::string("tn_api_engine.gguf"));
            server.set_engine(nullptr);
            CHECK(server.config().model_name == "none");
        }
    }
    fs::remove_file(model);
}

TEST_CASE(api_params_from_json) {
    auto o = Json::parse(R"({
        "num_predict": 42, "temperature": 0.25, "top_p": 0.8, "top_k": 7,
        "min_p": 0.05, "seed": 123456, "repeat_penalty": 1.3, "repeat_last_n": 32,
        "stop": ["</s>", "\n\n"]
    })");
    REQUIRE_OK(o);
    GenerationParams defaults;
    defaults.max_tokens = 128;
    GenerationParams p = params_from_json(*o, defaults);
    CHECK_EQ(p.max_tokens, 42);
    CHECK_NEAR(p.temperature, 0.25, 1e-6);
    CHECK_NEAR(p.top_p, 0.8, 1e-6);
    CHECK_EQ(p.top_k, 7);
    CHECK_NEAR(p.min_p, 0.05, 1e-6);
    CHECK_EQ(p.seed, static_cast<uint64_t>(123456));
    CHECK_NEAR(p.repeat_penalty, 1.3, 1e-6);
    CHECK_EQ(p.repeat_last_n, 32);
    CHECK_EQ(p.stop_strings.size(), static_cast<size_t>(2));
    CHECK_EQ(p.stop_strings[0], std::string("</s>"));

    GenerationParams unchanged = params_from_json(Json(), defaults);
    CHECK_EQ(unchanged.max_tokens, 128);
    GenerationParams empty = params_from_json(Json::object(), defaults);
    CHECK_EQ(empty.top_k, defaults.top_k);
}

TEST_CASE(api_web_companion_ui_and_tools_rag_workflow_routes) {
    const std::string root = "build/testdata_api_companion";
    const Paths paths = Paths::from_root(root);
    REQUIRE_OK(paths.ensure_all());
    REQUIRE_OK(fs::ensure_dirs(fs::join(paths.root, "workspace")));
    REQUIRE_OK(fs::write_file_atomic(
        fs::join(paths.root, "workspace/companion_note.md"),
        "# TegraNova Companion\n\nOffline BM25 RAG endpoint verification on Switch.\n"));

    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));

    ApiConfig cfg;
    cfg.require_token = true;
    ApiDependencies deps;
    deps.paths = &paths;
    deps.memory = &memory;
    ApiServer server(cfg, deps);

    // Web companion HTML is intentionally served without Authorization so browsers can prompt for token.
    ApiExchange ui = get(server, "/ui");
    CHECK_EQ(ui.status, 200);
    CHECK(ui.content_type.find("text/html") != std::string::npos);
    CHECK(ui.body.find("TegraNova") != std::string::npos);
    CHECK(ui.body.find("/api/rag/query") != std::string::npos);
    CHECK(ui.body.find("/api/workflows/run") != std::string::npos);

    // /api/tools requires Bearer auth
    CHECK_EQ(get(server, "/api/tools").status, 401);

    const Headers auth = bearer(server.token());
    ApiExchange tools_list = get(server, "/api/tools", auth);
    CHECK_EQ(tools_list.status, 200);
    Json tj = body_json(tools_list);
    CHECK(tj["tools"].is_array());
    bool has_rag_query = false;
    bool has_run_wf = false;
    for (size_t i = 0; i < tj["tools"].size(); ++i) {
        const std::string n = tj["tools"][i]["name"].as_string();
        if (n == "rag_query") has_rag_query = true;
        if (n == "run_workflow") has_run_wf = true;
    }
    CHECK(has_rag_query);
    CHECK(has_run_wf);

    // Execute built-in tool
    ApiExchange tool_run = server.handle(
        "POST", "/api/tools/run", "", auth, R"({"name":"calculate","arguments":{"expression":"7 * 8"}})", true);
    CHECK_EQ(tool_run.status, 200);
    Json tr = body_json(tool_run);
    CHECK(tr["ok"].as_bool(false));
    CHECK(tr["output"].as_string().find("56") != std::string::npos);

    // Reindex and query RAG via HTTP API
    ApiExchange reidx = server.handle("POST", "/api/rag/reindex", "", auth, "{}", true);
    CHECK_EQ(reidx.status, 200);
    Json rj = body_json(reidx);
    CHECK(rj["documents"].as_int(0) >= 1);
    CHECK(rj["chunks"].as_int(0) >= 1);

    ApiExchange rquery =
        server.handle("POST", "/api/rag/query", "", auth, R"({"query":"BM25 RAG endpoint","top_k":3})", true);
    CHECK_EQ(rquery.status, 200);
    Json qj = body_json(rquery);
    CHECK(qj["hits"].is_array());
    CHECK(qj["hits"].size() >= static_cast<size_t>(1));
    CHECK(qj["hits"][static_cast<size_t>(0)]["source"].as_string().find("companion_note.md") != std::string::npos);

    // List and run workflows via HTTP API
    ApiExchange wf_list = get(server, "/api/workflows", auth);
    CHECK_EQ(wf_list.status, 200);
    Json wj = body_json(wf_list);
    CHECK(wj["workflows"].is_array());
    CHECK(wj["workflows"].size() >= static_cast<size_t>(5));

    ApiExchange wf_run = server.handle(
        "POST", "/api/workflows/run", "", auth, R"({"id":"research_report","input":"Companion Test"})", true);
    CHECK_EQ(wf_run.status, 200);
    Json wr = body_json(wf_run);
    CHECK(wr["ok"].as_bool(false));
    CHECK(wr["created_files"].is_array());
    CHECK(wr["created_files"].size() >= static_cast<size_t>(1));
    const std::string created = wr["created_files"][static_cast<size_t>(0)].as_string();
    CHECK(fs::exists(created));
    fs::remove_file(created);
}

TEST_CASE(api_anthropic_messages_endpoint_is_compatible) {
    const std::string model = "tn_api_anthropic.gguf";
    CHECK(tn_test::write_tiny_llama_model(model, "llama", false, 4, 256));
    {
        Engine::Options opts;
        opts.n_ctx = 64;
        opts.n_threads = 1;
        auto engine = Engine::load(model, opts);
        if (!engine.ok()) {
            tn_test::report_failure(__FILE__, __LINE__, "engine load failed: " + engine.status.message);
            return;
        }
        ApiConfig cfg;
        cfg.require_token = false;
        ApiServer server(cfg, ApiDependencies{});
        server.set_engine(engine->get());

        const std::string body =
            R"({"model":"claude-3-5-sonnet","max_tokens":8,"system":"You are terse.","messages":[
                {"role":"user","content":"hi"}]})";
        ApiExchange ex = server.handle("POST", "/v1/messages", "", {}, body, true);
        CHECK_EQ(ex.status, 200);
        Json j = body_json(ex);
        if (ex.status != 200) { tn_test::report_failure(__FILE__, __LINE__, "anthropic body: " + ex.body); }
        CHECK_EQ(j["type"].as_string(""), std::string("message"));
        CHECK_EQ(j["role"].as_string(""), std::string("assistant"));
        CHECK(j["content"].is_array());
        CHECK_EQ(j["content"].size(), static_cast<size_t>(1));
        CHECK_EQ(j["content"][0]["type"].as_string(""), std::string("text"));
        CHECK(j["usage"]["input_tokens"].as_int(0) >= 0);
        CHECK(j["usage"]["output_tokens"].as_int(0) >= 0);
        CHECK(!j["stop_reason"].as_string("").empty());

        // Content blocks instead of a plain string.
        const std::string blocks =
            R"({"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}]})";
        ApiExchange ex2 = server.handle("POST", "/v1/messages", "", {}, blocks, true);
        CHECK_EQ(ex2.status, 200);

        // Missing messages is an honest 400.
        ApiExchange bad = server.handle("POST", "/v1/messages", "", {}, "{}", true);
        CHECK_EQ(bad.status, 400);

        // count_tokens reports the prompt size.
        ApiExchange cnt = server.handle("POST", "/v1/messages/count_tokens", "", {}, body, true);
        CHECK_EQ(cnt.status, 200);
        CHECK(body_json(cnt)["input_tokens"].as_int(0) > 0);
    }
    fs::remove_file(model);
}

TEST_CASE(api_openai_completions_endpoint_is_compatible) {
    const std::string model = "tn_api_completions.gguf";
    CHECK(tn_test::write_tiny_llama_model(model, "llama", false, 4, 256));
    {
        Engine::Options opts;
        opts.n_ctx = 64;
        opts.n_threads = 1;
        auto engine = Engine::load(model, opts);
        if (!engine.ok()) {
            tn_test::report_failure(__FILE__, __LINE__, "engine load failed: " + engine.status.message);
            return;
        }
        ApiConfig cfg;
        cfg.require_token = false;
        ApiServer server(cfg, ApiDependencies{});
        server.set_engine(engine->get());

        ApiExchange ex = server.handle("POST", "/v1/completions", "", {}, R"({"prompt":"hello","max_tokens":4})", true);
        CHECK_EQ(ex.status, 200);
        Json j = body_json(ex);
        CHECK_EQ(j["object"].as_string(""), std::string("text_completion"));
        CHECK_EQ(j["choices"].size(), static_cast<size_t>(1));
        CHECK(j["choices"][0].is_object());
        CHECK(!j["choices"][0]["text"].as_string("").empty());
        CHECK(j["usage"]["total_tokens"].as_int(0) > 0);

        ApiExchange bad = server.handle("POST", "/v1/completions", "", {}, "{}", true);
        CHECK_EQ(bad.status, 400);
    }
    fs::remove_file(model);
}

TEST_CASE(api_root_lists_the_compatible_surfaces) {
    ApiConfig cfg;
    cfg.require_token = false;
    ApiServer server(cfg, ApiDependencies{});
    ApiExchange root = get(server, "/");
    CHECK_EQ(root.status, 200);
    Json j = body_json(root);
    CHECK(j["openai_compatible_endpoints"].is_array());
    CHECK(j["anthropic_compatible_endpoints"].is_array());
    CHECK(j["anthropic_compatible_endpoints"].size() >= 1u);
}
