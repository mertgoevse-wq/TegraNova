// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tiny_model.hpp"
#include "tn/chat.hpp"
#include "tn/cloud_chat.hpp"
#include "tn/config.hpp"
#include "tn/diag.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/http.hpp"
#include "tn/json.hpp"
#include "tn/mcp.hpp"
#include "tn/plugin_installer.hpp"
#include "tn/quant.hpp"
#include "tn/rag.hpp"
#include "tn/safety.hpp"
#include "tn/theme.hpp"

using namespace tn;

namespace {

void cleanup_dir_rec(const std::string& dir) {
    auto list = fs::list_dir(dir);
    if (!list.ok()) return;
    for (const auto& name : *list) {
        const std::string p = fs::join(dir, name);
        if (fs::is_dir(p)) cleanup_dir_rec(p);
        else fs::remove_file(p);
    }
    fs::remove_file(dir);
}

double relative_lum(Color c) {
    auto chan = [](uint8_t u) {
        double v = static_cast<double>(u) / 255.0;
        return (v <= 0.03928) ? (v / 12.92) : std::pow((v + 0.055) / 1.055, 2.4);
    };
    return 0.2126 * chan(c.r) + 0.7152 * chan(c.g) + 0.0722 * chan(c.b);
}

double contrast_ratio(Color a, Color b) {
    const double la = relative_lum(a);
    const double lb = relative_lum(b);
    const double hi = la > lb ? la : lb;
    const double lo = la > lb ? lb : la;
    return (hi + 0.05) / (lo + 0.05);
}

}  // namespace

TEST_CASE(roadmap_safety_crash_fat32_splits_oom_and_cache_prune) {
    const Paths paths = Paths::from_root("build/testdata_wave1_safety");
    cleanup_dir_rec(paths.root);
    REQUIRE_OK(paths.ensure_all());

    CrashSnapshot snap;
    snap.screen = "models";
    snap.model = "Qwen2.5-1.5B-Q4_K_M.gguf";
    snap.reason = "test fatal snapshot";
    snap.free_heap_bytes = 256ull * 1024 * 1024;
    REQUIRE_OK(write_crash_snapshot(paths, snap));
    const std::string crash_txt = fs::join(paths.logs, "crash_last.txt");
    CHECK(fs::exists(crash_txt));
    auto raw = fs::read_file(crash_txt);
    REQUIRE_OK(raw);
    CHECK(raw->find("Qwen2.5-1.5B-Q4_K_M.gguf") != std::string::npos);

    // Small OOM headroom probe succeeds safely without crashing
    CHECK(check_oom_headroom(1024 * 1024));

    // FAT32 filename sanitization & >4 GiB limit check
    CHECK_EQ(sanitize_fat32_filename(" bad:file*?\"name<>|.gguf "), std::string("bad_file___name___.gguf"));
    CHECK(is_fat32_oversize(4294967296ULL, "fat32"));
    CHECK(!is_fat32_oversize(4294967296ULL, "exfat"));
    CHECK(!is_fat32_oversize(1024ULL * 1024 * 1024, "fat32"));

    // Split GGUF detection (00001-of-00002 + 00002-of-00002)
    const std::string p1 = fs::join(paths.models, "llm");
    REQUIRE_OK(fs::ensure_dirs(p1));
    const std::string s1 = fs::join(p1, "qwen3-4b-00001-of-00002.gguf");
    const std::string s2 = fs::join(p1, "qwen3-4b-00002-of-00002.gguf");
    REQUIRE_OK(fs::write_file(s1, "shard1"));
    REQUIRE_OK(fs::write_file(s2, "shard2"));
    const auto splits = discover_gguf_splits(s1);
    CHECK_EQ(splits.size(), size_t{2});
    CHECK_EQ(splits[0], s1);
    CHECK_EQ(splits[1], s2);

    // Cache pruner keeps rag_index.json while bounding total cache bytes
    const std::string rag_keep = fs::join(paths.cache, "rag_index.json");
    const std::string old_tmp = fs::join(paths.cache, "frame_old.bin");
    const std::string new_tmp = fs::join(paths.cache, "frame_mid.bin");
    REQUIRE_OK(fs::write_file(rag_keep, "{\"keep\":true}"));
    REQUIRE_OK(fs::write_file(old_tmp, std::string(1024, 'a')));
    REQUIRE_OK(fs::write_file(new_tmp, std::string(1024, 'b')));
    const auto removed = prune_cache_dir(paths.cache, 256);
    CHECK(removed >= 2);
    CHECK(fs::exists(rag_keep));

    cleanup_dir_rec(paths.root);
}

TEST_CASE(roadmap_fast_math_and_q4_kv_cache_generation) {
    for (float x : {-8.0f, -2.5f, -0.5f, 0.0f, 0.7f, 2.2f, 6.0f}) {
        const float exact_e = std::exp(x);
        const float approx_e = quant::fast_expf(x);
        const float rel_err = std::fabs(approx_e - exact_e) / (exact_e > 1e-6f ? exact_e : 1e-6f);
        CHECK(rel_err < 0.01f);

        const float exact_s = x / (1.0f + std::exp(-x));
        const float approx_s = quant::fast_siluf(x);
        CHECK(std::fabs(approx_s - exact_s) < 0.02f);
    }

    CHECK_EQ(std::string(kv_quant_name(KvQuant::Q4_0)), std::string("q4_0"));
    CHECK(parse_kv_quant("q4_0") == KvQuant::Q4_0);
    const uint64_t bytes_q8 = kv_cache_bytes(4, 2, 64, 128, KvQuant::Q8_0);
    const uint64_t bytes_q4 = kv_cache_bytes(4, 2, 64, 128, KvQuant::Q4_0);
    CHECK(bytes_q4 < bytes_q8);
    CHECK(bytes_q4 * 100 < bytes_q8 * 60);

    const std::string dir = "build/testdata_wave1_q4kv";
    cleanup_dir_rec(dir);
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string model_path = fs::join(dir, "tiny_q4kv.gguf");
    CHECK(tn_test::write_tiny_llama_model(model_path));

    Engine::Options opts;
    opts.n_ctx = 32;
    opts.n_threads = 1;
    opts.kv_quant = KvQuant::Q4_0;
    auto engine = Engine::load(model_path, opts);
    CHECK(engine.ok());
    if (!engine.ok()) return;
    CHECK((*engine)->info().kv_quant == KvQuant::Q4_0);
    GenerationParams gp;
    gp.max_tokens = 8;
    gp.temperature = 0.0f;
    std::string out;
    auto st = (*engine)->generate_text("hello", gp, [&](int32_t, const std::string& p) {
        out += p;
        return true;
    });
    REQUIRE_OK(st);
    CHECK(st->generated_tokens > 0);
    cleanup_dir_rec(dir);
}

TEST_CASE(roadmap_oled_and_contrast_themes_meet_wcag_aa) {
    const Theme oled = theme_by_name("oled");
    CHECK_EQ(std::string(oled.name), std::string("oled"));
    CHECK_EQ(oled.bg.r, uint8_t{0});
    CHECK_EQ(oled.bg.g, uint8_t{0});
    CHECK_EQ(oled.bg.b, uint8_t{0});
    CHECK(contrast_ratio(oled.text, oled.bg) >= 4.5);
    CHECK(contrast_ratio(oled.text, oled.surface) >= 4.5);
    CHECK(contrast_ratio(oled.muted, oled.bg) >= 4.5);

    const Theme ctr = theme_by_name("contrast");
    CHECK(contrast_ratio(ctr.text, ctr.bg) >= 4.5);
    CHECK(contrast_ratio(ctr.muted, ctr.bg) >= 4.5);
}

TEST_CASE(roadmap_fuzzy_rag_and_chat_archive_search) {
    const Paths paths = Paths::from_root("build/testdata_wave1_search");
    cleanup_dir_rec(paths.root);
    REQUIRE_OK(paths.ensure_all());

    const std::string ws_dir = fs::join(paths.root, "workspace");
    REQUIRE_OK(fs::ensure_dirs(ws_dir));
    const std::string ws_doc = fs::join(ws_dir, "switch_notes.md");
    REQUIRE_OK(fs::write_file(
        ws_doc,
        "# Switch Hardware Notes\nTegraNova Plugin-Konfiguration speichert Modelle sicher auf SwitchSpeicher.\n"));
    RagIndex rag;
    RagStats stats;
    REQUIRE_OK(rag.rebuild(paths, &stats));
    CHECK(stats.documents >= 1);
    // Fuzzy trigram query with minor typo still finds the chunk!
    const auto fuzzy_hits = rag.query("Plugn Konfigurat", 3);
    CHECK(!fuzzy_hits.empty());

    ChatSession s1 = ChatSession::create("qwen2.5-1.5b.gguf");
    s1.add("user", "Wie optimiere ich Maxwell Compute Shader?");
    s1.add("assistant", "Verwende deko3d Ringbuffer und Q8_0 MatVec.");
    ChatArchive arc(paths.chats);
    REQUIRE_OK(arc.save(s1));

    const auto matches = arc.search("Maxwell", 5);
    CHECK(!matches.empty());
    CHECK_EQ(matches[0].id, s1.id());

    cleanup_dir_rec(paths.root);
}

TEST_CASE(roadmap_plugin_catalog_bundles_mcp_sync_all_and_cloud_retry) {
    CHECK(starter_github_plugins().size() >= 3);

    const Paths paths = Paths::from_root("build/testdata_wave1_bundle");
    cleanup_dir_rec(paths.root);
    REQUIRE_OK(paths.ensure_all());

    PluginRegistry reg(fs::join(paths.config, "plugins.json"));
    InstalledPlugin p;
    p.id = "demo-bundle";
    p.repo = "acme/demo-bundle";
    p.url = "https://github.com/acme/demo-bundle";
    p.name = "Demo Bundle";
    p.format = "claude-code";
    p.mcp_servers = {"demo_srv"};
    REQUIRE_OK(reg.upsert(p));
    REQUIRE_OK(reg.save());

    McpManager mcp;
    McpServerConfig srv{"demo_srv", "Demo MCP", "https://mcp.example.local/demo", "custom", "", "", true};
    REQUIRE_OK(mcp.upsert_server(srv));
    REQUIRE_OK(mcp.save(fs::join(paths.config, "mcp_servers.json")));

    const std::string bundle_path = fs::join(paths.outputs, "backup_bundle.json");
    REQUIRE_OK(export_plugin_bundle(reg, mcp, bundle_path));
    auto raw_bundle = fs::read_file(bundle_path);
    REQUIRE_OK(raw_bundle);
    CHECK(raw_bundle->find("demo-bundle") != std::string::npos);

    // Import into clean registry + MCP manager
    PluginRegistry reg2(fs::join(paths.config, "plugins2.json"));
    McpManager mcp2;
    REQUIRE_OK(import_plugin_bundle(bundle_path, reg2, mcp2));
    CHECK(reg2.find_plugin("demo-bundle") != nullptr);
    CHECK(mcp2.find("demo_srv") != nullptr);

    // McpManager::sync_all_enabled
    MockTransport mcp_http;
    mcp_http.add_route({"POST",
                        "https://mcp.example.local/demo",
                        {200,
                         {{"Content-Type", "application/json"}},
                         R"({"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"ping_tool","description":"Ping"}]}})"}});
    Credentials creds;
    const auto batch = mcp2.sync_all_enabled(mcp_http, creds);
    CHECK_EQ(batch.size(), size_t{1});
    CHECK(batch[0].second.ok());

    // Cloud transient 503 retry once and succeed on 2nd request
    MockTransport cloud_http;
    cloud_http.set_fail_next_times(1, Code::Network, "transient 503");
    cloud_http.add_route({"POST",
                          "https://integrate.api.nvidia.com/v1/chat/completions",
                          {200, {}, R"({"choices":[{"message":{"content":"Recovered after retry"}}]})"}});
    const auto* nim = find_cloud_provider("nim");
    CHECK(nim != nullptr);
    if (nim) {
        const auto ans = cloud_chat(cloud_http, *nim, "meta/llama-3.3-70b-instruct", "nvapi-demo",
                                    {{"user", "ping"}}, 32);
        REQUIRE_OK(ans);
        CHECK_EQ(*ans, std::string("Recovered after retry"));
        CHECK_EQ(cloud_http.requests().size(), size_t{2});
    }

    cleanup_dir_rec(paths.root);
}

TEST_CASE(roadmap_preflight_hardware_and_tls_selftest) {
    const Paths paths = Paths::from_root("build/testdata_wave1_preflight");
    cleanup_dir_rec(paths.root);
    REQUIRE_OK(paths.ensure_all());

    HardwareProfile hw;
    hw.platform = PlatformKind::Horizon;
    hw.platform_name = "Nintendo Switch";
    hw.applet_mode_measured = true;
    hw.applet_mode = false;
    hw.memory.total_bytes = 4ull * 1024 * 1024 * 1024;
    hw.memory.available_bytes = 3ull * 1024 * 1024 * 1024;
    hw.memory.app_heap_bytes = 3200ull * 1024 * 1024;
    hw.memory.heap_measured = true;
    hw.storage.valid = true;
    hw.storage.fs_type = "fat32";
    hw.storage.free_bytes = 32ull * 1024 * 1024 * 1024;

    MockTransport net;
    net.add_route({"GET", "https://api.github.com/", {200, {}, "{}"}});
    net.add_route({"GET", "https://huggingface.co/", {200, {}, "ok"}});
    net.add_route({"GET", "https://integrate.api.nvidia.com/", {200, {}, "{}"}});

    const PreflightReport rep = run_preflight_selftest(hw, paths, &net, true);
    CHECK(rep.checks.size() >= 5);
    CHECK(!rep.has_fail());
    CHECK(rep.to_json()["checks"].is_array());
    CHECK(rep.to_text().find("Pre-Flight") != std::string::npos);

    cleanup_dir_rec(paths.root);
}
