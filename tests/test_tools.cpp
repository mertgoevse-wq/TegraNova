// Unit tests for MemoryStore, ToolRegistry, math parser, slash commands,
// thinking/tool_call parsers, and multi-step cloud_chat_agent.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "test_framework.hpp"
#include "tn/agent.hpp"
#include "tn/cloud_chat.hpp"
#include "tn/fs.hpp"
#include "tn/memory_store.hpp"
#include "tn/tools.hpp"

using namespace tn;

namespace {

void cleanup_dir_tools(const std::string& dir) {
    auto list = fs::list_dir(dir);
    if (!list.ok()) return;
    for (const auto& name : *list) {
        const std::string p = fs::join(dir, name);
        if (fs::is_dir(p)) cleanup_dir_tools(p);
        else fs::remove_file(p);
    }
}

class MultiToolMockTransport final : public HttpTransport {
public:
    Result<HttpResponse> request(const HttpRequest& req, const HttpOptions&, const ChunkSink&,
                                 const CancelFn&) override {
        requests.push_back(req);
        const size_t idx = std::min(requests.size() - 1, replies.size() - 1);
        return Result<HttpResponse>::success({200, {}, replies[idx]});
    }
    bool supports_tls() const override { return true; }
    std::string name() const override { return "multi-tool mock"; }

    std::vector<HttpRequest> requests;
    std::vector<std::string> replies;
};

}  // namespace

TEST_CASE(tools_sandbox_path_blocks_traversal_and_absolute) {
    const std::string base = "build/testdata_tools/workspace";
    CHECK(!resolve_sandbox_path(base, "").ok());
    CHECK(!resolve_sandbox_path(base, "../secret.txt").ok());
    CHECK(!resolve_sandbox_path(base, "a/../../b.txt").ok());
    CHECK(!resolve_sandbox_path(base, "/etc/passwd").ok());
    CHECK(!resolve_sandbox_path(base, "\\windows\\win.ini").ok());
    CHECK(!resolve_sandbox_path(base, "C:/autoexec.bat").ok());
    CHECK(!resolve_sandbox_path(base, "sdmc:/switch/file").ok());
    CHECK(!resolve_sandbox_path(base, std::string(190, 'a')).ok());

    auto valid = resolve_sandbox_path(base, "notes/todo.txt");
    REQUIRE_OK(valid);
    CHECK(valid->find("notes") != std::string::npos);
    CHECK(valid->find("todo.txt") != std::string::npos);
}

TEST_CASE(tools_math_evaluator_handles_scientific_expressions) {
    auto r1 = evaluate_math_expression("2 + 3 * 4");
    REQUIRE_OK(r1);
    CHECK_NEAR(*r1, 14.0, 1e-9);

    auto r2 = evaluate_math_expression("sqrt(9) + 2^3 - abs(-5)");
    REQUIRE_OK(r2);
    CHECK_NEAR(*r2, 6.0, 1e-9);

    auto r3 = evaluate_math_expression("sin(pi / 2) + cos(0) + floor(3.8)");
    REQUIRE_OK(r3);
    CHECK_NEAR(*r3, 5.0, 1e-9);

    auto r4 = evaluate_math_expression("10 % 3 + max(4, 9)");
    REQUIRE_OK(r4);
    CHECK_NEAR(*r4, 10.0, 1e-9);

    CHECK(!evaluate_math_expression("1 / 0").ok());
    CHECK(!evaluate_math_expression("sqrt(-1)").ok());
    CHECK(!evaluate_math_expression("unknown_fn(5)").ok());
    CHECK(!evaluate_math_expression("(2 + 3").ok());
}

TEST_CASE(tools_memory_store_persists_atomically) {
    const std::string dir = "build/testdata_memory";
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string path = fs::join(dir, "memory.json");
    fs::remove_file(path);

    MemoryStore store;
    REQUIRE_OK(store.load(path));
    CHECK(store.entries().empty());
    REQUIRE_OK(store.upsert("console", "Nintendo Switch V1"));
    REQUIRE_OK(store.upsert("language", "German"));
    REQUIRE_OK(store.upsert("console", "Switch Erista HAC-001"));
    CHECK_EQ(store.entries().size(), static_cast<size_t>(2));
    CHECK(store.format_for_prompt().find("Switch Erista HAC-001") != std::string::npos);

    MemoryStore reloaded;
    REQUIRE_OK(reloaded.load(path));
    CHECK_EQ(reloaded.entries().size(), static_cast<size_t>(2));
    CHECK(reloaded.remove("language"));
    CHECK_EQ(reloaded.entries().size(), static_cast<size_t>(1));

    cleanup_dir_tools(dir);
}

TEST_CASE(tools_registry_executes_all_sandboxed_tools) {
    const Paths paths = Paths::from_root("build/testdata_registry");
    REQUIRE_OK(paths.ensure_all());
    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &memory);

    CHECK(reg.specs().size() >= 14);
    CHECK(!reg.compact_prompt_catalog().empty());
    CHECK_EQ(reg.openai_tools_schema().size(), reg.specs().size());

    // 1. workspace_write + workspace_read + workspace_list + workspace_search
    {
        Json args = Json::object();
        args["path"] = "notes/hello.txt";
        args["content"] = "TegraNova Switch V1 AI workspace test\nLine two";
        auto w = reg.execute("workspace_write", args);
        CHECK(w.ok);
        CHECK(!w.created_file.empty());

        Json rargs = Json::object();
        rargs["path"] = "notes/hello.txt";
        auto r = reg.execute("workspace_read", rargs);
        CHECK(r.ok);
        CHECK(r.output.find("TegraNova Switch V1") != std::string::npos);

        Json largs = Json::object();
        largs["area"] = "workspace";
        largs["subdir"] = "notes";
        auto l = reg.execute("workspace_list", largs);
        CHECK(l.ok);
        CHECK(l.output.find("hello.txt") != std::string::npos);

        Json sargs = Json::object();
        sargs["query"] = "Switch V1";
        auto s = reg.execute("workspace_search", sargs);
        CHECK(s.ok);
        CHECK(s.output.find("hello.txt") != std::string::npos);
    }

    // 2. Traversal attempt through tool must fail cleanly
    {
        Json args = Json::object();
        args["path"] = "../outside.txt";
        args["content"] = "evil";
        auto bad = reg.execute("workspace_write", args);
        CHECK(!bad.ok);
    }

    // 3. calculate + run_lua
    {
        Json cargs = Json::object();
        cargs["expression"] = "2^10 + 24";
        auto calc = reg.execute("calculate", cargs);
        CHECK(calc.ok);
        CHECK(calc.output.find("1048") != std::string::npos);

        Json largs = Json::object();
        largs["code"] = "print('lua', 6 * 7)";
        auto lua = reg.execute("run_lua", largs);
        CHECK(lua.ok);
        CHECK(lua.output.find("42") != std::string::npos);
    }

    // 4. generate_pdf + generate_image + generate_video + generate_audio + save_artifact
    {
        Json pargs = Json::object();
        pargs["filename"] = "test_doc";
        pargs["title"] = "Doc Title";
        pargs["markdown"] = "# Heading\n\nBody text";
        auto pdf = reg.execute("generate_pdf", pargs);
        CHECK(pdf.ok);
        CHECK(fs::exists(pdf.created_file));

        Json iargs = Json::object();
        iargs["prompt"] = "circuit board";
        iargs["preset"] = "circuit";
        iargs["width"] = 64;
        iargs["height"] = 64;
        iargs["seed"] = 7;
        auto img = reg.execute("generate_image", iargs);
        CHECK(img.ok);
        CHECK(fs::exists(img.created_file));

        Json vargs = Json::object();
        vargs["preset"] = "orbit";
        vargs["width"] = 64;
        vargs["height"] = 48;
        vargs["frames"] = 3;
        vargs["fps"] = 10;
        vargs["seed"] = 5;
        auto vid = reg.execute("generate_video", vargs);
        CHECK(vid.ok);
        CHECK(fs::exists(vid.created_file));

        Json aargs = Json::object();
        aargs["mode"] = "sfx";
        aargs["content"] = "laser";
        aargs["duration_s"] = 0.4;
        aargs["sample_rate"] = 22050;
        auto aud = reg.execute("generate_audio", aargs);
        CHECK(aud.ok);
        CHECK(fs::exists(aud.created_file));

        Json art_args = Json::object();
        art_args["filename"] = "hello.py";
        art_args["kind"] = "code";
        art_args["content"] = "print('artifact')\n";
        auto art = reg.execute("save_artifact", art_args);
        CHECK(art.ok);
        CHECK(fs::exists(art.created_file));
    }

    // 5. memory_save + memory_list + memory_delete + chat_message_count
    {
        Json ms = Json::object();
        ms["key"] = "user";
        ms["value"] = "Mert";
        CHECK(reg.execute("memory_save", ms).ok);
        auto ml = reg.execute("memory_list", Json::object());
        CHECK(ml.ok);
        CHECK(ml.output.find("Mert") != std::string::npos);
        Json md = Json::object();
        md["key"] = "user";
        CHECK(reg.execute("memory_delete", md).ok);
        auto cnt = reg.execute("chat_message_count", Json::object(), 9);
        CHECK(cnt.ok);
        CHECK(cnt.output.find("9") != std::string::npos);
    }

    cleanup_dir_tools(paths.root);
}

TEST_CASE(agent_parsers_and_slash_commands) {
    const auto parsed = split_thinking_message("<think>Step 1: check math</think>\n42 is the answer.");
    CHECK(parsed.has_thought);
    CHECK_EQ(parsed.thought, std::string("Step 1: check math"));
    CHECK_EQ(parsed.answer, std::string("42 is the answer."));

    const auto plain = split_thinking_message("Direct answer.");
    CHECK(!plain.has_thought);
    CHECK_EQ(plain.answer, std::string("Direct answer."));

    const std::string tool_text =
        "Let me compute that:\n"
        "<tool_call>{\"name\":\"calculate\",\"arguments\":{\"expression\":\"7*6\"}}</tool_call>\n"
        "```tool_call\n{\"name\":\"run_lua\",\"arguments\":{\"code\":\"print(1)\"}}\n```";
    const auto calls = extract_local_tool_calls(tool_text);
    CHECK_EQ(calls.size(), static_cast<size_t>(2));
    CHECK_EQ(calls[0].name, std::string("calculate"));
    CHECK_EQ(calls[0].arguments["expression"].as_string(), std::string("7*6"));
    CHECK_EQ(calls[1].name, std::string("run_lua"));

    const Paths paths = Paths::from_root("build/testdata_slash");
    REQUIRE_OK(paths.ensure_all());
    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &memory);
    std::string persona = "agent";
    const std::vector<std::pair<std::string, std::string>> history = {
        {"user", "Hi"},
        {"assistant", "Hello from Switch!"},
    };

    CHECK(dispatch_slash_command("/help", paths, reg, memory, history, &persona).handled);
    CHECK(dispatch_slash_command("/calc 12 * 12", paths, reg, memory, history, &persona).response_text.find("144") !=
          std::string::npos);
    CHECK(dispatch_slash_command("/remember gpu Maxwell", paths, reg, memory, history, &persona).handled);
    CHECK(dispatch_slash_command("/memory", paths, reg, memory, history, &persona).response_text.find("Maxwell") !=
          std::string::npos);
    CHECK(dispatch_slash_command("/forget gpu", paths, reg, memory, history, &persona).handled);

    const auto pdf_cmd = dispatch_slash_command("/pdf # Report\nHello", paths, reg, memory, history, &persona);
    CHECK(pdf_cmd.handled);
    CHECK(!pdf_cmd.created_file.empty());
    CHECK(fs::exists(pdf_cmd.created_file));

    const auto pdf_chat = dispatch_slash_command("/pdf-chat", paths, reg, memory, history, &persona);
    CHECK(pdf_chat.handled);
    CHECK(fs::exists(pdf_chat.created_file));

    const auto md_chat = dispatch_slash_command("/md-chat", paths, reg, memory, history, &persona);
    CHECK(md_chat.handled);
    CHECK(fs::exists(md_chat.created_file));

    const auto img_cmd = dispatch_slash_command("/img nebula", paths, reg, memory, history, &persona);
    CHECK(img_cmd.handled);
    CHECK(fs::exists(img_cmd.created_file));

    const auto vid_cmd = dispatch_slash_command("/vid orbit", paths, reg, memory, history, &persona);
    CHECK(vid_cmd.handled);
    CHECK(fs::exists(vid_cmd.created_file));

    const auto aud_cmd = dispatch_slash_command("/audio coin", paths, reg, memory, history, &persona);
    CHECK(aud_cmd.handled);
    CHECK(fs::exists(aud_cmd.created_file));

    const auto p_cmd = dispatch_slash_command("/persona coder", paths, reg, memory, history, &persona);
    CHECK(p_cmd.handled);
    CHECK_EQ(persona, std::string("coder"));

    const auto plan_cmd = dispatch_slash_command("/plan Build a Pong game", paths, reg, memory, history, &persona);
    CHECK(plan_cmd.handled);
    CHECK(plan_cmd.should_send_to_llm);

    cleanup_dir_tools(paths.root);
}

TEST_CASE(cloud_chat_agent_executes_multi_step_tool_loop) {
    const Paths paths = Paths::from_root("build/testdata_cloud_agent");
    REQUIRE_OK(paths.ensure_all());
    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &memory);

    MultiToolMockTransport transport;
    transport.replies = {
        R"({"choices":[{"message":{"content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"calculate","arguments":"{\"expression\":\"6*7\"}"}}]}}]})",
        R"({"choices":[{"message":{"content":"","tool_calls":[{"id":"c2","type":"function","function":{"name":"generate_pdf","arguments":"{\"filename\":\"answer\",\"title\":\"Answer\",\"markdown\":\"Result is 42.\"}"}}]}}]})",
        R"({"choices":[{"message":{"content":"Calculated 42 and generated the PDF report."}}]})",
    };

    const auto& provider = *find_cloud_provider("ollama");
    std::vector<ToolExecution> log;
    auto res = cloud_chat_agent(transport, provider, provider.default_model, "",
                                {{"user", "Compute 6*7 and save a PDF"}}, 128, reg, &log, 4);
    REQUIRE_OK(res);
    CHECK_EQ(*res, std::string("Calculated 42 and generated the PDF report."));
    CHECK_EQ(transport.requests.size(), static_cast<size_t>(3));
    CHECK_EQ(log.size(), static_cast<size_t>(2));
    CHECK_EQ(log[0].name, std::string("calculate"));
    CHECK_EQ(log[1].name, std::string("generate_pdf"));
    CHECK(fs::exists(log[1].created_file));

    cleanup_dir_tools(paths.root);
}
