// Unit & integration tests for Offline BM25 RAG, Declarative Workflows, and Chat Compaction.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#else
#include <unistd.h>
#endif

#include "test_framework.hpp"
#include "tn/agent.hpp"
#include "tn/config.hpp"
#include "tn/fs.hpp"
#include "tn/json.hpp"
#include "tn/memory_store.hpp"
#include "tn/rag.hpp"
#include "tn/tools.hpp"
#include "tn/workflows.hpp"

using namespace tn;

namespace {

void cleanup_tree(const std::string& dir) {
    if (!fs::exists(dir)) return;
    if (!fs::is_dir(dir)) {
        fs::remove_file(dir);
        return;
    }
    auto entries = fs::list_dir(dir);
    if (entries.ok()) {
        for (const auto& name : *entries) {
            if (name == "." || name == "..") continue;
            cleanup_tree(fs::join(dir, name));
        }
    }
#ifdef _WIN32
    _rmdir(dir.c_str());
#else
    rmdir(dir.c_str());
#endif
}

}  // namespace

TEST_CASE(rag_bm25_index_and_pdf_markdown_persistence) {
    const std::string root = "build/testdata_rag_idx";
    cleanup_tree(root);
    const Paths paths = Paths::from_root(root);
    REQUIRE_OK(paths.ensure_all());

    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &memory);

    REQUIRE_OK(fs::ensure_dirs(fs::join(paths.root, "workspace/guides")));
    REQUIRE_OK(fs::ensure_dirs(fs::join(paths.root, "workspace/src")));
    REQUIRE_OK(fs::write_file_atomic(
        fs::join(paths.root, "workspace/guides/maxwell_gpu.md"),
        "# Maxwell Tegra X1 Architecture\n\n"
        "The Nintendo Switch V1 uses the NVIDIA Maxwell GM20B GPU with 256 CUDA cores.\n"
        "FP16 half-precision shaders accelerate local GGUF matrix multiplications.\n"));
    REQUIRE_OK(fs::write_file_atomic(
        fs::join(paths.root, "workspace/src/mixer.cpp"),
        "// Offline synthesizer DSP mixer\n"
        "float soft_clip(float sample) { return sample / (1.0f + (sample < 0 ? -sample : sample)); }\n"));

    // Generate a real PDF 1.4 document in outputs/documents/ to verify PDF text extraction during indexing.
    {
        Json pdf_args = Json::object();
        pdf_args["filename"] = "handbook";
        pdf_args["title"] = "TegraNova Kernel Handbook";
        pdf_args["markdown"] =
            "# DMA & Tensor Guide\n\n"
            "DMA ring buffers and FP16 tensor packing keep Cortex-A57 latencies predictable.";
        auto pdf = reg.execute("generate_pdf", pdf_args);
        CHECK(pdf.ok);
        CHECK(fs::exists(pdf.created_file));
    }

    // Artifact + saved chat note
    REQUIRE_OK(fs::ensure_dirs(fs::join(paths.outputs, "artifacts")));
    REQUIRE_OK(fs::write_file_atomic(
        fs::join(paths.outputs, "artifacts/release_notes.md"),
        "# Switch SD Card Checklist\n\nVerify sha256 checksums before deploying TegraNova.nro.\n"));
    REQUIRE_OK(fs::write_file_atomic(
        fs::join(paths.chats, "session_01.json"),
        R"({"title":"Quantizer Research","messages":[{"role":"user","text":"Explain xenon_quantizer block layout"}]})"));

    RagIndex idx;
    RagStats stats;
    REQUIRE_OK(idx.rebuild(paths, &stats));
    CHECK(stats.documents >= static_cast<size_t>(5));
    CHECK(stats.chunks >= static_cast<size_t>(5));
    CHECK(stats.indexed_bytes > static_cast<uint64_t>(0));
    CHECK_EQ(idx.document_count(), stats.documents);
    CHECK_EQ(idx.chunk_count(), stats.chunks);

    const auto gpu_hits = idx.query("Maxwell Tegra X1 GPU CUDA", 3);
    CHECK(!gpu_hits.empty());
    CHECK(gpu_hits[0].source.find("maxwell_gpu.md") != std::string::npos);
    CHECK(gpu_hits[0].score > 0.0);

    const auto pdf_hits = idx.query("DMA ring buffers FP16 tensor packing", 4);
    CHECK(!pdf_hits.empty());
    bool found_pdf = false;
    for (const auto& h : pdf_hits) {
        if (h.source.find("handbook.pdf") != std::string::npos) {
            found_pdf = true;
            break;
        }
    }
    CHECK(found_pdf);

    const auto art_hits = idx.query("sha256 checksums Switch SD", 3);
    CHECK(!art_hits.empty());
    CHECK(art_hits[0].source.find("release_notes.md") != std::string::npos);

    const auto chat_hits = idx.query("xenon_quantizer block layout", 3);
    CHECK(!chat_hits.empty());
    CHECK(chat_hits[0].source.find("session_01.json") != std::string::npos);

    const std::string ctx = RagIndex::format_context(gpu_hits, 200);
    CHECK(!ctx.empty());
    CHECK(ctx.size() <= static_cast<size_t>(260));

    const std::string index_path = fs::join(paths.cache, "rag_index.json");
    REQUIRE_OK(idx.save(index_path));
    CHECK(fs::exists(index_path));

    RagIndex reloaded;
    REQUIRE_OK(reloaded.load(index_path));
    CHECK_EQ(reloaded.document_count(), idx.document_count());
    CHECK_EQ(reloaded.chunk_count(), idx.chunk_count());
    const auto reloaded_hits = reloaded.query("Maxwell Tegra X1", 2);
    CHECK(!reloaded_hits.empty());
    CHECK_EQ(reloaded_hits[0].source, gpu_hits[0].source);

    cleanup_tree(root);
}

TEST_CASE(workflows_presets_and_execution) {
    const std::string root = "build/testdata_workflows";
    cleanup_tree(root);
    const Paths paths = Paths::from_root(root);
    REQUIRE_OK(paths.ensure_all());

    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &memory);

    const std::string wf_dir = fs::join(paths.root, "workflows");
    WorkflowManager wf;
    REQUIRE_OK(wf.load(wf_dir));
    CHECK(wf.workflows().size() >= static_cast<size_t>(5));
    CHECK(wf.find("cinema_trailer") != nullptr);
    CHECK(wf.find("research_report") != nullptr);
    CHECK(wf.find("code_lab") != nullptr);
    CHECK(wf.find("audio_pack") != nullptr);
    CHECK(wf.find("daily_snapshot") != nullptr);
    CHECK(!wf.summary().empty());

    // Custom workflow JSON persistence + {{input}} / {{prev_output}} chaining
    WorkflowSpec custom;
    custom.id = "custom_calc";
    custom.name = "Custom Calc Writer";
    custom.description = "Computes 6*7 and stores formatted report.";
    WorkflowStep s1;
    s1.tool = "calculate";
    s1.args["expression"] = "6 * 7";
    WorkflowStep s2;
    s2.tool = "workspace_write";
    s2.args["path"] = "wf/custom_out.txt";
    s2.args["content"] = "Topic={{input}}\nResult={{prev_output}}\nFile={{prev_file}}";
    custom.steps = {s1, s2};
    REQUIRE_OK(wf.save_workflow(custom));

    WorkflowManager reloaded;
    REQUIRE_OK(reloaded.load(wf_dir));
    const WorkflowSpec* found_custom = reloaded.find("custom_calc");
    CHECK(found_custom != nullptr);
    if (found_custom != nullptr) {
        CHECK_EQ(found_custom->steps.size(), static_cast<size_t>(2));
    }

    const std::string run_log = fs::join(wf_dir, "last_run.json");
    const auto custom_res = reloaded.run("custom_calc", "SwitchV1", reg, run_log);
    CHECK(custom_res.ok);
    CHECK_EQ(custom_res.steps.size(), static_cast<size_t>(2));
    CHECK(!custom_res.created_files.empty());
    CHECK(fs::exists(custom_res.created_files[0]));
    auto written = fs::read_file(custom_res.created_files[0]);
    REQUIRE_OK(written);
    CHECK(written->find("Topic=SwitchV1") != std::string::npos);
    CHECK(written->find("42") != std::string::npos);
    CHECK(fs::exists(run_log));

    // Built-in offline workflows
    const auto research = reloaded.run("research_report", "Offline Switch AI", reg, run_log);
    CHECK(research.ok);
    CHECK(!research.created_files.empty());
    CHECK(fs::exists(research.created_files[0]));

    const auto code_res = reloaded.run("code_lab", "TegraLua", reg, run_log);
    CHECK(code_res.ok);
    CHECK(!code_res.created_files.empty());
    CHECK(fs::exists(code_res.created_files[0]));

    const auto aud_res = reloaded.run("audio_pack", "Menu Chime", reg, run_log);
    CHECK(aud_res.ok);
    CHECK(!aud_res.created_files.empty());
    CHECK(fs::exists(aud_res.created_files[0]));

    cleanup_tree(root);
}

TEST_CASE(compact_history_rag_and_workflow_slash_commands) {
    const std::string root = "build/testdata_rag_slash";
    cleanup_tree(root);
    const Paths paths = Paths::from_root(root);
    REQUIRE_OK(paths.ensure_all());

    MemoryStore memory;
    REQUIRE_OK(memory.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &memory);

    REQUIRE_OK(fs::ensure_dirs(fs::join(paths.root, "workspace")));
    REQUIRE_OK(fs::write_file_atomic(
        fs::join(paths.root, "workspace/tegra_specs.md"),
        "NVIDIA Tegra X1 Erista runs four Cortex-A57 cores at 1020 MHz stock and up to 1785 MHz.\n"));

    // Verify the 4 new tools in ToolRegistry
    bool has_rebuild = false;
    bool has_query = false;
    bool has_list_wf = false;
    bool has_run_wf = false;
    for (const auto& sp : reg.specs()) {
        if (sp.name == "rag_index_rebuild") has_rebuild = true;
        if (sp.name == "rag_query") has_query = true;
        if (sp.name == "list_workflows") has_list_wf = true;
        if (sp.name == "run_workflow") has_run_wf = true;
    }
    CHECK(has_rebuild);
    CHECK(has_query);
    CHECK(has_list_wf);
    CHECK(has_run_wf);

    {
        auto rebuild_res = reg.execute("rag_index_rebuild", Json::object());
        CHECK(rebuild_res.ok);

        Json qargs = Json::object();
        qargs["query"] = "Cortex-A57 1785 MHz";
        qargs["top_k"] = 3;
        auto qres = reg.execute("rag_query", qargs);
        CHECK(qres.ok);
        CHECK(qres.output.find("tegra_specs.md") != std::string::npos);

        auto lwres = reg.execute("list_workflows", Json::object());
        CHECK(lwres.ok);
        CHECK(lwres.output.find("research_report") != std::string::npos);

        Json rwargs = Json::object();
        rwargs["id"] = "research_report";
        rwargs["input"] = "TegraX1";
        auto rwres = reg.execute("run_workflow", rwargs);
        CHECK(rwres.ok);
        CHECK(!rwres.created_file.empty());
        CHECK(fs::exists(rwres.created_file));
    }

    // History compactor tests
    std::vector<std::pair<std::string, std::string>> short_hist = {{"user", "Hello"}, {"assistant", "Hi!"}};
    CHECK_EQ(compact_chat_history(short_hist, 4).size(), static_cast<size_t>(2));

    std::vector<std::pair<std::string, std::string>> long_hist;
    for (int i = 1; i <= 5; ++i) {
        long_hist.push_back({"user", "Question " + std::to_string(i) + " about TegraNova quantization"});
        long_hist.push_back({"assistant", "Answer " + std::to_string(i) + " explaining Q4_K_M weights"});
    }
    const auto compacted = compact_chat_history(long_hist, 4);
    CHECK_EQ(compacted.size(), static_cast<size_t>(5));
    CHECK(compacted[0].second.find("Context recap") != std::string::npos);
    CHECK_EQ(compacted[1], long_hist[6]);
    CHECK_EQ(compacted[4], long_hist[9]);

    // Slash commands: /reindex, /rag, /ask, /workflow, /compact, /help
    std::string persona = "agent";
    const auto help_cmd = dispatch_slash_command("/help", paths, reg, memory, long_hist, &persona);
    CHECK(help_cmd.handled);
    CHECK(help_cmd.response_text.find("/rag") != std::string::npos);
    CHECK(help_cmd.response_text.find("/ask") != std::string::npos);
    CHECK(help_cmd.response_text.find("/workflow") != std::string::npos);
    CHECK(help_cmd.response_text.find("/compact") != std::string::npos);

    const auto reidx_cmd = dispatch_slash_command("/reindex", paths, reg, memory, long_hist, &persona);
    CHECK(reidx_cmd.handled);
    CHECK(reidx_cmd.response_text.find("Indexed") != std::string::npos);

    const auto rag_cmd = dispatch_slash_command("/rag Tegra X1", paths, reg, memory, long_hist, &persona);
    CHECK(rag_cmd.handled);
    CHECK(rag_cmd.response_text.find("tegra_specs.md") != std::string::npos);

    const auto ask_cmd = dispatch_slash_command("/ask Tegra X1 clock speed", paths, reg, memory, long_hist, &persona);
    CHECK(ask_cmd.handled);
    CHECK(ask_cmd.should_send_to_llm);
    CHECK(ask_cmd.rewritten_prompt.find("Tegra X1 clock speed") != std::string::npos);
    CHECK(ask_cmd.rewritten_prompt.find("tegra_specs.md") != std::string::npos);

    const auto wf_list_cmd = dispatch_slash_command("/workflow list", paths, reg, memory, long_hist, &persona);
    CHECK(wf_list_cmd.handled);
    CHECK(wf_list_cmd.response_text.find("code_lab") != std::string::npos);

    const auto wf_run_cmd =
        dispatch_slash_command("/workflow run research_report NeonHorizon", paths, reg, memory, long_hist, &persona);
    CHECK(wf_run_cmd.handled);
    CHECK(!wf_run_cmd.created_file.empty());
    CHECK(fs::exists(wf_run_cmd.created_file));

    const auto cmp_cmd = dispatch_slash_command("/compact", paths, reg, memory, long_hist, &persona);
    CHECK(cmp_cmd.handled);
    CHECK(cmp_cmd.compact_history);
    CHECK_EQ(cmp_cmd.compacted_history.size(), static_cast<size_t>(5));

    cleanup_tree(root);
}
