// TDD tests for ChatGPT/OpenAI integration, permanent chat persistence + delete,
// AutoTuner, Switch Dev/GitHub tools, OpenAPI 3.1 endpoints, and unrestricted HF/Civitai libraries.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tn/api.hpp"
#include "tn/autotuner.hpp"
#include "tn/chat.hpp"
#include "tn/cloud_chat.hpp"
#include "tn/config.hpp"
#include "tn/dev_agent.hpp"
#include "tn/fs.hpp"
#include "tn/hub_search.hpp"
#include "tn/json.hpp"
#include "tn/library.hpp"
#include "tn/memory_store.hpp"
#include "tn/tools.hpp"

using namespace tn;

namespace {

void cleanup_dir(const std::string& dir) {
    auto entries = fs::list_dir(dir);
    if (!entries.ok()) return;
    for (const auto& name : *entries) {
        const std::string p = fs::join(dir, name);
        if (fs::is_dir(p)) {
            cleanup_dir(p);
        } else {
            fs::remove_file(p);
        }
    }
}

}  // namespace

TEST_CASE(openai_chatgpt_provider_supports_tools_and_reasoning_params) {
    const auto* openai = find_cloud_provider("openai");
    CHECK(openai != nullptr);
    if (!openai) return;
    CHECK_EQ(std::string(openai->endpoint), std::string("https://api.openai.com/v1/chat/completions"));
    CHECK_EQ(std::string(openai->key_env), std::string("OPENAI_API_KEY"));

    MockTransport transport;
    transport.add_route({"POST", openai->endpoint, {200, {}, R"({"choices":[{"message":{"content":"switch ready"}}]})"}});
    const auto empty_auth = cloud_chat(transport, *openai, "gpt-4o-mini", "", {{"user", "ping"}}, 64);
    CHECK_EQ(empty_auth.status.code, Code::Auth);

    const auto ok_reply = cloud_chat(transport, *openai, "gpt-4o-mini", "sk-test-openai", {{"user", "ping"}}, 64);
    REQUIRE_OK(ok_reply);
    CHECK_EQ(*ok_reply, std::string("switch ready"));
    CHECK_EQ(transport.requests().back().headers[0].second, std::string("Bearer sk-test-openai"));

    // Reasoning models (o4-mini / gpt-5) should emit max_completion_tokens instead of max_tokens.
    const auto reasoning_reply = cloud_chat(transport, *openai, "o4-mini", "sk-test-openai", {{"user", "ping"}}, 128);
    REQUIRE_OK(reasoning_reply);
    const auto req_json = Json::parse(transport.requests().back().body);
    REQUIRE_OK(req_json);
    CHECK((*req_json).contains("max_completion_tokens"));
    CHECK(!(*req_json).contains("max_tokens"));
}

TEST_CASE(chat_archive_persists_lists_and_deletes_explicitly) {
    const std::string dir = "build/testdata/persist_" + ChatSession::create("").id();
    ChatArchive archive(dir);

    auto c1 = ChatSession::create("qwen3-4b.gguf");
    c1.add("user", "Persistent question 1");
    c1.add("assistant", "Persistent answer 1");
    REQUIRE_OK(archive.save(c1));

    auto c2 = ChatSession::create("openai:gpt-4o-mini");
    c2.add("user", "Cloud ChatGPT question");
    c2.add("assistant", "Cloud ChatGPT answer");
    REQUIRE_OK(archive.save(c2));

    auto summaries = archive.summaries();
    REQUIRE_OK(summaries);
    CHECK_EQ(summaries->size(), size_t{2});

    // Reject path traversal in delete.
    CHECK(!archive.remove("../escape.json").ok());
    CHECK(!archive.remove("nonexistent.json").ok());

    // Delete active chat c2 explicitly and confirm c1 remains and becomes active.
    REQUIRE_OK(archive.remove(c2.id()));
    auto after_list = archive.list();
    REQUIRE_OK(after_list);
    CHECK_EQ(after_list->size(), size_t{1});
    auto restored = archive.restore();
    REQUIRE_OK(restored);
    CHECK_EQ(restored->id(), c1.id());
    CHECK_EQ(restored->history().size(), size_t{2});

    REQUIRE_OK(archive.remove(c1.id()));
    auto empty_list = archive.list();
    REQUIRE_OK(empty_list);
    CHECK(empty_list->empty());
    cleanup_dir(dir);
}

TEST_CASE(autotuner_measures_hardware_and_persists_profile) {
    const std::string root = "build/testdata/autotune_" + ChatSession::create("").id();
    const Paths paths = Paths::from_root(root);
    REQUIRE_OK(paths.ensure_all());

    HardwareProfile hw;
    hw.platform = PlatformKind::Desktop;
    hw.cpu.usable_cores = 2;
    hw.memory.total_bytes = 2560ull * 1024 * 1024;
    hw.memory.available_bytes = 2048ull * 1024 * 1024;
    hw.memory.app_heap_bytes = 2048ull * 1024 * 1024;
    hw.gpu.api = "none";
    hw.storage.free_bytes = 32ull * 1024 * 1024 * 1024;
    hw.storage.valid = true;

    Settings settings;
    const auto report = AutoTuner::run(paths, hw, settings);
    REQUIRE_OK(report);
    CHECK(report->best_threads >= 1u);
    CHECK(report->measured_gops >= 0.0);
    CHECK(!report->kv_quant.empty());
    CHECK(!report->compute_mode.empty());
    CHECK(fs::exists(fs::join(paths.config, "autotuner.json")));
    CHECK(fs::exists(fs::join(paths.diagnostics, "autotuner_log.json")));

    AutoTuner::apply(settings, *report);
    CHECK_EQ(settings.threads, report->best_threads);
    CHECK_EQ(settings.kv_quant, report->kv_quant);
    CHECK_EQ(settings.compute_mode, report->compute_mode);
    cleanup_dir(root);
}

TEST_CASE(dev_agent_patches_workspace_inspects_and_syncs_github) {
    const std::string root = "build/testdata/devagent_" + ChatSession::create("").id();
    const Paths paths = Paths::from_root(root);
    REQUIRE_OK(paths.ensure_all());
    REQUIRE_OK(fs::write_file(fs::join(paths.root, "workspace/hello.lua"), "print('v1')\n"));
    REQUIRE_OK(fs::write_file(fs::join(paths.logs, "tegranova.log"), "[info] boot ok\n[info] token=secret123\n"));

    // Hardware inspect & logs tools
    ToolRegistry reg(paths);
    CHECK(reg.has_tool("hardware_inspect"));
    CHECK(reg.has_tool("workspace_patch"));
    CHECK(reg.has_tool("github_upload_file"));
    CHECK(reg.has_tool("run_autotune"));

    const auto inspect_exec = reg.execute("hardware_inspect", Json::object());
    CHECK(inspect_exec.ok);
    CHECK(inspect_exec.data.contains("cpu"));

    const auto patch_bad = dev_workspace_patch(paths, "../outside.txt", "a", "b");
    CHECK(!patch_bad.ok());

    const auto patch_ok = dev_workspace_patch(paths, "hello.lua", "print('v1')", "print('v2')");
    REQUIRE_OK(patch_ok);
    auto patched = fs::read_file(fs::join(paths.root, "workspace/hello.lua"));
    REQUIRE_OK(patched);
    CHECK(patched->find("v2") != std::string::npos);

    // GitHub upload via MockTransport (GET existing file SHA + PUT updated content)
    MockTransport transport;
    transport.add_route({"GET", "https://api.github.com/repos/testowner/tegranova/contents/switch/patch.lua",
                         {200, {}, R"({"sha":"deadbeef1234"})"}});
    transport.add_route({"PUT", "https://api.github.com/repos/testowner/tegranova/contents/switch/patch.lua",
                         {200, {}, R"({"commit":{"sha":"cafebabe9999"}})"}});

    const auto up = dev_github_upload(transport, "ghp_secret_tok", "testowner/tegranova", "main",
                                      "switch/patch.lua", "print('v2')\n", "chore: test patch");
    REQUIRE_OK(up);
    CHECK_EQ(up->commit_sha, std::string("cafebabe9999"));
    CHECK_EQ(transport.requests().size(), size_t{2});
    CHECK_EQ(transport.requests()[1].method, std::string("PUT"));
    const auto put_body = Json::parse(transport.requests()[1].body);
    REQUIRE_OK(put_body);
    CHECK_EQ((*put_body)["sha"].as_string(), std::string("deadbeef1234"));
    CHECK_EQ((*put_body)["branch"].as_string(), std::string("main"));
    CHECK(!(*put_body)["content"].as_string().empty());

    // OpenAPI & /api/dev/* endpoints via ApiServer
    ApiConfig acfg;
    acfg.require_token = true;
    acfg.token = "dev-tok";
    ApiDependencies deps;
    deps.paths = &paths;
    ApiServer server(acfg, deps);

    const auto spec = server.handle("GET", "/openapi.json", "", {}, "", true);
    CHECK_EQ(spec.status, 200);
    const auto spec_json = Json::parse(spec.body);
    REQUIRE_OK(spec_json);
    CHECK_EQ((*spec_json)["openapi"].as_string(), std::string("3.1.0"));
    CHECK((*spec_json)["paths"].contains("/api/dev/inspect"));

    const auto unauth = server.handle("GET", "/api/dev/inspect", "", {}, "", true);
    CHECK_EQ(unauth.status, 401);

    const auto authed = server.handle("GET", "/api/dev/inspect", "", {{"Authorization", "Bearer dev-tok"}}, "", true);
    CHECK_EQ(authed.status, 200);
    const auto tune = server.handle("POST", "/api/dev/autotune", "", {{"Authorization", "Bearer dev-tok"}}, "{}", true);
    CHECK_EQ(tune.status, 200);
    cleanup_dir(root);
}

TEST_CASE(libraries_unlock_multi_b_qwen_abliterated_loras_and_extensions) {
    HardwareProfile hw;
    hw.memory.app_heap_bytes = 3500ull * 1024 * 1024;
    hw.storage.free_bytes = 64ull * 1024 * 1024 * 1024;
    hw.storage.valid = true;

    const auto abliterated = library_catalog_starters(hw, 1024, LibrarySource::HuggingFace, LibraryCategory::Abliterated);
    CHECK(!abliterated.empty());
    bool found_abliterated = false;
    for (const auto& r : abliterated) {
        if (r.id.find("abliterated") != std::string::npos || r.id.find("uncensored") != std::string::npos)
            found_abliterated = true;
    }
    CHECK(found_abliterated);

    const auto models = library_catalog_starters(hw, 1024, LibrarySource::HuggingFace, LibraryCategory::Models);
    bool found_multi_b_qwen = false;
    for (const auto& r : models) {
        if (r.id.find("Qwen") != std::string::npos && (r.id.find("3B") != std::string::npos || r.id.find("4B") != std::string::npos || r.id.find("7B") != std::string::npos))
            found_multi_b_qwen = true;
    }
    CHECK(found_multi_b_qwen);

    MockTransport transport;
    transport.add_route({"GET", "https://huggingface.co/api/models/user/Qwen2.5-3B-abliterated-GGUF",
        {200, {}, R"({"id":"user/Qwen2.5-3B-abliterated-GGUF","sha":"main","siblings":[
          {"rfilename":"Qwen2.5-3B-abliterated-Q4_K_M.gguf","lfs":{"size":1900000000,"sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}},
          {"rfilename":"qwen-reasoning-lora.gguf","lfs":{"size":50000000,"sha256":"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"}},
          {"rfilename":"helper-plugin.lua","size":2048}]})"}});

    const auto hf_files = library_files(transport, LibrarySource::HuggingFace, "", "user/Qwen2.5-3B-abliterated-GGUF", true);
    REQUIRE_OK(hf_files);
    CHECK_EQ(hf_files->size(), size_t{3});

    const Paths paths = Paths::from_root("build/testdata/libroutes");
    for (const auto& f : *hf_files) {
        const auto t = make_library_task(f, paths);
        CHECK(t.ok());
        if (!t.ok()) continue;
        if (f.name.find("lora") != std::string::npos) {
            CHECK(t->dest_path.find("loras/llm/") != std::string::npos);
        } else if (fs::extension(f.name) == "lua") {
            CHECK(t->dest_path.find("extensions/") != std::string::npos);
        } else {
            CHECK(t->dest_path.find("models/llm/") != std::string::npos);
        }
    }

    transport.add_route({"GET", "https://civitai.com/api/v1/models/909",
        {200, {}, R"({"id":909,"name":"UnfilteredStyle","type":"LORA","nsfw":true,"modelVersions":[
          {"id":910,"files":[{"name":"style.safetensors","sizeKB":1024,"type":"Model",
           "hashes":{"SHA256":"DDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD"},
           "downloadUrl":"https://civitai.com/api/download/models/910"}]}]})"}});
    CHECK(!library_files(transport, LibrarySource::Civitai, "", "909", false).ok());
    const auto unrestricted = library_files(transport, LibrarySource::Civitai, "", "909", true);
    REQUIRE_OK(unrestricted);
    CHECK_EQ(unrestricted->size(), size_t{1});
}
