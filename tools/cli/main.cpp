// TegraNova desktop CLI: the portable companion and development harness.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "tn/api.hpp"
#include "tn/autotuner.hpp"
#include "tn/backend.hpp"
#include "tn/benchmark.hpp"
#include "tn/cinema.hpp"
#include "tn/compat.hpp"
#include "tn/cloud_chat.hpp"
#include "tn/config.hpp"
#include "tn/dev_agent.hpp"
#include "tn/diag.hpp"
#include "tn/download.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/hub.hpp"
#include "tn/hub_search.hpp"
#include "tn/http.hpp"
#include "tn/hybrid.hpp"
#include "tn/json.hpp"
#include "tn/library.hpp"
#include "tn/log.hpp"
#include "tn/mcp.hpp"
#include "tn/media.hpp"
#include "tn/memory.hpp"
#include "tn/memory_store.hpp"
#include "tn/model_compiler.hpp"
#include "tn/pdf.hpp"
#include "tn/plugin_installer.hpp"
#include "tn/rag.hpp"
#include "tn/safety.hpp"
#include "tn/tnx.hpp"
#include "tn/tnx_convert.hpp"
#include "tn/workflows.hpp"
#include "tn/platform.hpp"
#include "tn/quant.hpp"
#include "tn/renderers.hpp"
#include "tn/sha256.hpp"
#include "tn/sandbox.hpp"
#include "tn/smoke_test.hpp"
#include "tn/studio_image.hpp"
#include "tn/tools.hpp"
#include "tn/ui.hpp"
#include "tn/version.hpp"
#include "tn/vkb.hpp"

namespace {

using namespace tn;

struct Args {
    std::vector<std::string> positional;
    std::string model;
    std::string prompt;
    std::string lora;
    std::string provider;
    std::string file;
    bool install = false;
    bool adapter = false;
    bool image_models = false;
    double lora_strength = 1.0;
    std::string out;
    std::string root;
    int max_tokens = 128;
    uint32_t ctx = 0;
    uint32_t threads = 0;
    double temperature = 0.7;
    double top_p = 0.95;
    int top_k = 40;
    double repeat_penalty = 1.0;
    uint64_t seed = 0;
    bool stats_json = false;
    bool chat = true;
    bool quiet = false;
    bool raw = false;
    bool json = false;
    bool lan = false;
    bool no_token = false;
    bool all_screens = false;
    bool docked = false;
    bool online = false;
    bool switch_profile = false;
    bool tools = false;
    int port = 11434;
    int width = 1280;
    int height = 720;
    std::string token;
    std::string screen;
    std::string theme;
    std::string lang;
    std::string query;
    std::string preset;
    std::string mode;
    std::string title;
    std::string camera;
    std::string look;
    std::string scene;
    std::string end_image;
    std::string kv_quant = "fp32";
    std::string compute_mode;
    std::string target = "glsl";
    int shard_mib = 2048;
    std::string kind;
    bool no_digest = false;
    bool stream_layers = false;
    uint32_t max_resident_layers = 0;
    double hybrid_split = 1.0;
    bool speculative = false;
    bool int8_activations = false;
    int frames = 24;
    int fps = 12;
    bool register_ref = false;
    double timeout_s = 30.0;

    std::string next(int& i, int argc, char** argv, bool& ok) {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "error: option needs a value\n");
            ok = false;
            return {};
        }
        return argv[++i];
    }
};

bool parse_args(int argc, char** argv, int start, Args& a) {
    bool ok = true;
    for (int i = start; i < argc; ++i) {
        std::string s = argv[i];
        if (s == "-m" || s == "--model") a.model = a.next(i, argc, argv, ok);
        else if (s == "-p" || s == "--prompt") a.prompt = a.next(i, argc, argv, ok);
        else if (s == "-n" || s == "--max-tokens" || s == "--tokens")
            a.max_tokens = std::atoi(a.next(i, argc, argv, ok).c_str());
        else if (s == "-c" || s == "--ctx") a.ctx = static_cast<uint32_t>(std::atoi(a.next(i, argc, argv, ok).c_str()));
        else if (s == "-t" || s == "--threads") a.threads = static_cast<uint32_t>(std::atoi(a.next(i, argc, argv, ok).c_str()));
        else if (s == "--temp" || s == "--temperature") a.temperature = std::atof(a.next(i, argc, argv, ok).c_str());
        else if (s == "--top-p") a.top_p = std::atof(a.next(i, argc, argv, ok).c_str());
        else if (s == "--top-k") a.top_k = std::atoi(a.next(i, argc, argv, ok).c_str());
        else if (s == "--repeat-penalty") a.repeat_penalty = std::atof(a.next(i, argc, argv, ok).c_str());
        else if (s == "--provider") a.provider = a.next(i, argc, argv, ok);
        else if (s == "--file") a.file = a.next(i, argc, argv, ok);
        else if (s == "--install") a.install = true;
        else if (s == "--adapter") a.adapter = true;
        else if (s == "--image") a.image_models = true;
        else if (s == "--lora") a.lora = a.next(i, argc, argv, ok);
        else if (s == "--lora-strength") a.lora_strength = std::atof(a.next(i, argc, argv, ok).c_str());
        else if (s == "--seed") a.seed = std::strtoull(a.next(i, argc, argv, ok).c_str(), nullptr, 10);
        else if (s == "-o" || s == "--out") a.out = a.next(i, argc, argv, ok);
        else if (s == "--root") a.root = a.next(i, argc, argv, ok);
        else if (s == "--stats") a.stats_json = true;
        else if (s == "--json") a.json = true;
        else if (s == "--port") a.port = std::atoi(a.next(i, argc, argv, ok).c_str());
        else if (s == "--lan") a.lan = true;
        else if (s == "--token") a.token = a.next(i, argc, argv, ok);
        else if (s == "--no-token") a.no_token = true;
        else if (s == "--screen") a.screen = a.next(i, argc, argv, ok);
        else if (s == "--theme") a.theme = a.next(i, argc, argv, ok);
        else if (s == "--lang") a.lang = a.next(i, argc, argv, ok);
        else if (s == "--width") a.width = std::atoi(a.next(i, argc, argv, ok).c_str());
        else if (s == "--height") a.height = std::atoi(a.next(i, argc, argv, ok).c_str());
        else if (s == "--all") a.all_screens = true;
        else if (s == "--docked") a.docked = true;
        else if (s == "--online") a.online = true;
        else if (s == "--switch") a.switch_profile = true;
        else if (s == "--tools") a.tools = true;
        else if (s == "--query") a.query = a.next(i, argc, argv, ok);
        else if (s == "--preset") a.preset = a.next(i, argc, argv, ok);
        else if (s == "--mode") a.mode = a.next(i, argc, argv, ok);
        else if (s == "--title") a.title = a.next(i, argc, argv, ok);
        else if (s == "--camera") a.camera = a.next(i, argc, argv, ok);
        else if (s == "--look") a.look = a.next(i, argc, argv, ok);
        else if (s == "--scene") a.scene = a.next(i, argc, argv, ok);
        else if (s == "--end-image") a.end_image = a.next(i, argc, argv, ok);
        else if (s == "--kv-quant") a.kv_quant = a.next(i, argc, argv, ok);
        else if (s == "--int8-activations") a.int8_activations = true;
        else if (s == "--shard-mib") a.shard_mib = std::atoi(a.next(i, argc, argv, ok).c_str());
        else if (s == "--kind") a.kind = a.next(i, argc, argv, ok);
        else if (s == "--no-digest") a.no_digest = true;
        else if (s == "--compute-mode") a.compute_mode = a.next(i, argc, argv, ok);
        else if (s == "--target") a.target = a.next(i, argc, argv, ok);
        else if (s == "--stream-layers") a.stream_layers = true;
        else if (s == "--max-resident-layers")
            a.max_resident_layers = static_cast<uint32_t>(std::atoi(a.next(i, argc, argv, ok).c_str()));
        else if (s == "--hybrid-split") a.hybrid_split = std::atof(a.next(i, argc, argv, ok).c_str());
        else if (s == "--speculative") a.speculative = true;
        else if (s == "--frames") a.frames = std::atoi(a.next(i, argc, argv, ok).c_str());
        else if (s == "--fps") a.fps = std::atoi(a.next(i, argc, argv, ok).c_str());
        else if (s == "--register") a.register_ref = true;
        else if (s == "--timeout") a.timeout_s = std::atof(a.next(i, argc, argv, ok).c_str());
        else if (s == "--no-chat") a.chat = false;
        else if (s == "--quiet" || s == "-q") a.quiet = true;
        else if (s == "--raw") a.raw = true;
        else if (s == "-h" || s == "--help") { return false; }
        else a.positional.push_back(s);
    }
    return ok;
}

void usage() {
    std::printf(
        "TegraNova AI Studio %s - desktop companion\n\n"
        "Usage: tegranova <command> [options]\n\n"
        "Commands:\n"
        "  info                        platform + build information\n"
        "  diag [--out FILE]           structured hardware diagnostics (JSON)\n"
        "  models [dir]                list GGUF models in the model directory\n"
        "  library --query TEXT [--image] [--adapter]    search Hugging Face\n"
        "  library --provider hf -m ID [--file NAME --install] [--root DIR]\n"
        "  library --provider civitai -m ID [--file NAME --install] [--root DIR]\n"
        "  sandbox --file FILE        run a bounded offline Lua workspace\n"
        "  compat -m FILE --switch    estimate compatibility in Switch application mode\n"
        "  inspect -m FILE             print model metadata as JSON\n"
        "  tokenize -m FILE -p TEXT    show token ids (compare with llama-tokenize)\n"
        "  compat -m FILE              hardware compatibility verdict\n"
        "  run -m FILE -p TEXT         generate text (real CPU inference)\n"
        "  smoke -m FILE [--register]  post-download smoke test against the recorded reference\n"
        "  chat -m FILE                interactive chat session\n"
        "  cloud-chat --provider ID    chat via openai, kilo, nim (nvidia), groq, openrouter, tryflama, ollama, llamacpp or local-api [--tools]\n"
        "    [-m ID] [-p TEXT]         model override and optional single prompt\n"
        "  cloud-models --provider ID  list NVIDIA NIM / OpenAI / Kilo / Groq models & presets\n"
        "  autotune [--root DIR]       benchmark hardware threads, tune KV/Hybrid+Stream, save settings\n"
        "  dev inspect [--root DIR]    inspect hardware, installed assets, and AutoTuner status (JSON)\n"
        "  bench -m FILE               prompt/generation throughput benchmark\n"
        "  serve -m FILE [--port N]    local Ollama-compatible API (loopback, opt-in)\n"
        "  hash FILE                   SHA-256 of a file\n"
        "  ui --out FILE [--screen S]  render a UI screenshot (--screen image --file PNG_OR_JPEG)\n"
        "  pdf --out FILE [-p TEXT] [--file MD] [--title T]  generate PDF 1.4 offline\n"
        "  image-local [-p PROMPT] [--preset P] [--root DIR] generate procedural PNG\n"
        "  video-local [--preset P] [--file PNG] [--root DIR] generate Stage-A GIF89a + PNGs\n"
        "  cinema [--camera C] [--look L] [--scene S] [--file PNG] [--end-image PNG] [--frames N] [--root DIR]\n"
        "  audio-local [--mode M] [-p CONTENT] [--root DIR]  synthesize 16-bit WAV\n"
        "  mcp [list|add ID URL|enable ID|disable ID|sync ID] [--root DIR]\n"
        "  plugin [list|install URL|enable ID|disable ID|remove ID] [--root DIR]\n"
        "                              install & wire GitHub MCP / Claude Code / Codex repos\n"
        "  preflight [--online] [--root DIR]  run Pre-Flight memory, SD I/O & TLS selftest\n"
        "  cache-prune [--root DIR]    trim non-essential cache files safely\n"
        "  rag [index|query TEXT] [--root DIR]               offline BM25 knowledge base\n"
        "  workflow [list|run ID [-p INPUT]] [--root DIR]    run declarative multi-step workflow\n"
        "  compile -m FILE [--target glsl|cpp|wgsl] [-o DIR] AOT-compile GGUF + hybrid schedule\n"
        "  hybrid-plan -m FILE [--mode M] [--switch]         compute 3-tier CPU/GPU/RAM layer split\n"
        "  render-file --file IN --out OUT.png               render MD/Code/JSON/CSV/SVG/IMG/WAV/PDF/Hex to PNG\n"
        "  tool <name> [-p JSON_ARGS] [--root DIR]           execute sandboxed agent tool\n"
        "  selftest                    run internal kernel checks\n\n"
        "Common options:\n"
        "  -n/--max-tokens N, -c/--ctx N, -t/--threads N, --temp T, --top-p P,\n"
        "  --top-k K, --repeat-penalty R, --seed S, --no-chat, --stats,\n"
        "  --kv-quant [fp32|fp16|q8_0], --stream-layers, --max-resident-layers N,\n"
        "  --hybrid-split R, --speculative, --int8-activations,\n"
        "  --lora FILE [--lora-strength F]\n\n"
        "Environment: TN_DATA_DIR, TN_CONFIG_DIR, TN_LOG_LEVEL\n",
        kVersionString);
}

int cmd_cloud_chat(const Args& a) {
    const auto* provider = find_cloud_provider(a.provider);
    if (!provider) {
        std::fprintf(stderr, "Choose --provider kilo, nim (nvidia), groq, openrouter, tryflama, ollama, llamacpp or local-api.\n");
        return 1;
    }
    const std::string model = a.model.empty() ? provider->default_model : a.model;
    const char* key = *provider->key_env ? std::getenv(provider->key_env) : nullptr;
    auto transport = make_http_transport();
    std::fprintf(stderr, "%s handles this chat (%s).\n", provider->id, model.c_str());
    std::vector<ChatMessage> messages;
    auto turn = [&](const std::string& prompt) {
        messages.push_back({"user", prompt});
        auto result = cloud_chat(*transport, *provider, model, key ? key : "", messages, a.max_tokens, a.tools);
        if (!result.ok()) {
            messages.pop_back();
            std::fprintf(stderr, "%s\n", result.status.message.c_str());
            return false;
        }
        std::cout << *result << '\n';
        messages.push_back({"assistant", std::move(*result)});
        if (messages.size() > 16) messages.erase(messages.begin(), messages.begin() + 2);
        return true;
    };
    if (!a.prompt.empty()) return turn(a.prompt) ? 0 : 1;
    for (std::string line; std::cerr << "> " && std::getline(std::cin, line);) {
        if (line == "/exit") break;
        if (line == "/clear") messages.clear();
        else if (!line.empty()) turn(line);
    }
    return 0;
}

int cmd_info() {
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    std::printf("%s %s\n", kProductName, kVersionString);
    std::printf("platform      : %s\n", hw.platform_name.c_str());
    std::printf("revision      : %s\n", hw.hardware_revision.c_str());
    std::printf("cpu           : %s (%u threads)\n", hw.cpu.model_name.c_str(), hw.cpu.usable_cores);
    std::printf("memory        : %.1f MiB total, %.1f MiB available\n",
                static_cast<double>(hw.memory.total_bytes) / (1024.0 * 1024.0),
                static_cast<double>(hw.memory.available_bytes) / (1024.0 * 1024.0));
    std::printf("model budget  : %.1f MiB\n", static_cast<double>(usable_model_memory(hw)) / (1024.0 * 1024.0));
    std::printf("data dir      : %s\n", platform->data_dir().c_str());
    std::printf("config dir    : %s\n", platform->config_dir().c_str());
    std::printf("kernel        : %s\n", "see engine log");
    return 0;
}

int cmd_hash(const Args& a) {
    if (a.positional.empty()) {
        std::fprintf(stderr, "usage: tegranova hash <file>\n");
        return 2;
    }
    auto h = sha256_file(a.positional[0]);
    if (!h.ok()) {
        std::fprintf(stderr, "error: %s\n", h.status.message.c_str());
        return 1;
    }
    std::printf("%s  %s\n", h->c_str(), a.positional[0].c_str());
    return 0;
}

int cmd_inspect(const Args& a) {
    if (a.model.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        return 2;
    }
    Engine::Options opts;
    opts.lora_path = a.lora;
    opts.lora_strength = static_cast<float>(a.lora_strength);
    opts.n_ctx = a.ctx;
    opts.n_threads = a.threads;
    auto engine = Engine::load(a.model, opts);
    if (!engine.ok()) {
        std::fprintf(stderr, "error: %s\n", engine.status.message.c_str());
        return 1;
    }
    Json j = (*engine)->info().to_json();
    std::printf("%s\n", j.dump(2).c_str());
    return 0;
}

// TNX container commands: pack a model into the unified container, inspect
// it, and verify the payload digests.
int cmd_tnx(const Args& a, const std::string& mode) {
    if (mode == "pack" || mode == "convert") {
        if (a.model.empty() || a.out.empty()) {
            std::fprintf(stderr, "error: tnx pack --model FILE --out FILE.tnx [--shard-mib N] [--kind KIND]\n");
            return 2;
        }
        tnx::ConvertOptions options;
        options.source_path = a.model;
        options.output_path = a.out;
        options.shard_bytes = static_cast<uint64_t>(a.shard_mib > 0 ? a.shard_mib : 2048) * 1024 * 1024;
        options.kind = tnx::model_kind_from_name(a.kind);
        options.compute_digests = !a.no_digest;
        auto report = tnx::convert_gguf(options);
        if (!report.ok()) {
            std::fprintf(stderr, "error: %s\n", report.status.message.c_str());
            return 1;
        }
        Json j = Json::object();
        j["manifest"] = a.out;
        j["tensors"] = static_cast<uint64_t>(report->tensors);
        j["shards"] = static_cast<uint64_t>(report->shards);
        j["payload_bytes"] = report->payload_bytes;
        j["layer_groups"] = static_cast<uint64_t>(report->layer_groups);
        j["quantization"] = report->quantization;
        j["architecture"] = report->architecture;
        std::printf("%s\n", j.dump(2).c_str());
        return 0;
    }
    if (mode == "inspect") {
        if (a.model.empty()) {
            std::fprintf(stderr, "error: tnx inspect --model FILE.tnx\n");
            return 2;
        }
        const tnx::InspectResult result = tnx::inspect(a.model);
        if (!result.ok) {
            std::fprintf(stderr, "error: %s\n", result.error.c_str());
            return 1;
        }
        const tnx::Manifest& m = result.manifest;
        Json j = Json::object();
        j["kind"] = tnx::model_kind_name(m.kind);
        j["name"] = m.name;
        j["architecture"] = m.architecture;
        j["quantization"] = m.quantization;
        j["source_format"] = m.source_format;
        j["source_model"] = m.source_model;
        j["created_at"] = m.created_at;
        j["total_payload_bytes"] = m.total_payload_bytes;
        j["max_group"] = static_cast<uint64_t>(m.max_group);
        j["tensor_count"] = static_cast<uint64_t>(m.tensors.size());
        j["shard_count"] = static_cast<uint64_t>(m.shards.size());
        Json shards = Json::array();
        for (const auto& s : m.shards) {
            Json sj = Json::object();
            sj["file"] = s.file;
            sj["bytes"] = s.bytes;
            sj["sha256"] = s.sha256;
            shards.push_back(sj);
        }
        j["shards"] = shards;
        if (a.json) {
            std::printf("%s\n", j.dump(2).c_str());
        } else {
            std::printf("kind:        %s\n", tnx::model_kind_name(m.kind));
            std::printf("architecture: %s\n", m.architecture.c_str());
            std::printf("quantization: %s\n", m.quantization.c_str());
            std::printf("tensors:     %zu\n", m.tensors.size());
            std::printf("shards:      %zu\n", m.shards.size());
            std::printf("payload:     %.1f MiB\n", static_cast<double>(m.total_payload_bytes) / (1024.0 * 1024.0));
            for (const auto& s : m.shards) {
                std::printf("  %s  %.1f MiB\n", s.file.c_str(), static_cast<double>(s.bytes) / (1024.0 * 1024.0));
            }
        }
        return 0;
    }
    if (mode == "verify") {
        if (a.model.empty()) {
            std::fprintf(stderr, "error: tnx verify --model FILE.tnx\n");
            return 2;
        }
        const tnx::VerifyReport report = tnx::verify(a.model);
        Json j = Json::object();
        j["ok"] = report.ok;
        j["checked_tensors"] = report.checked_tensors;
        j["mismatched_tensors"] = report.mismatched_tensors;
        j["missing_tensors"] = report.missing_tensors;
        j["checked_bytes"] = report.checked_bytes;
        Json problems = Json::array();
        for (const auto& p : report.problems) problems.push_back(p);
        j["problems"] = problems;
        std::printf("%s\n", j.dump(2).c_str());
        return report.ok ? 0 : 1;
    }
    std::fprintf(stderr, "error: unknown tnx mode '%s' (pack|inspect|verify)\n", mode.c_str());
    return 2;
}

int cmd_run(const Args& a) {
    if (a.prompt.empty()) {
        std::fprintf(stderr, "error: --prompt is required\n");
        return 2;
    }
    Engine::Options opts;
    opts.lora_path = a.lora;
    opts.lora_strength = static_cast<float>(a.lora_strength);
    opts.n_ctx = a.ctx;
    opts.n_threads = a.threads;
    opts.kv_quant = parse_kv_quant(a.kv_quant);
    opts.int8_activations = a.int8_activations;
    opts.allow_layer_streaming = a.stream_layers || (!a.compute_mode.empty() && parse_compute_mode(a.compute_mode) == ComputeMode::HybridStreaming);
    opts.max_resident_layers = a.max_resident_layers;
    opts.hybrid_gpu_split = static_cast<float>(a.hybrid_split);
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    auto engine_result = Engine::load(a.model, opts, &hw);
    if (!engine_result.ok()) {
        std::fprintf(stderr, "error: %s\n", engine_result.status.message.c_str());
        return 1;
    }
    Engine& engine = **engine_result;
    std::string prompt = a.prompt;
    if (!a.raw) {
        std::vector<ChatMessage> messages;
        messages.push_back({"user", a.prompt});
        prompt = engine.chat_template().format(messages);
    }
    GenerationParams params;
    params.max_tokens = a.max_tokens;
    params.temperature = static_cast<float>(a.temperature);
    params.top_p = static_cast<float>(a.top_p);
    params.top_k = a.top_k;
    params.repeat_penalty = static_cast<float>(a.repeat_penalty);
    params.seed = a.seed;
    params.speculative_lookup = a.speculative;
    std::fflush(stdout);
    auto stats = engine.generate_text(
        prompt, params,
        [](int32_t, const std::string& piece) {
            std::fputs(piece.c_str(), stdout);
            std::fflush(stdout);
            return true;
        },
        true, [] { return false; });
    std::printf("\n");
    if (!stats.ok()) {
        std::fprintf(stderr, "error: %s\n", stats.status.message.c_str());
        return 1;
    }
    std::fprintf(stderr, "\n[%u prompt tokens @ %.2f tok/s | %u generated @ %.2f tok/s | %.1f MiB]\n",
                 stats->prompt_tokens, stats->prompt_tokens_per_s(), stats->generated_tokens,
                 stats->gen_tokens_per_s(), static_cast<double>(stats->peak_memory_bytes) / (1024.0 * 1024.0));
    if (a.stats_json) std::printf("%s\n", stats->to_json().dump(2).c_str());
    return 0;
}

int cmd_smoke(const Args& a) {
    if (a.model.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        return 2;
    }
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);

    SmokeOptions opts;
    opts.n_threads = a.threads;
    opts.n_ctx = a.ctx;
    opts.timeout_s = a.timeout_s > 0.0 ? a.timeout_s : 30.0;
    opts.record_observed = a.register_ref;

    SmokeReport report;
    auto st = run_smoke_test(a.model, paths.root, opts, report,
                             [](const SmokeOutcome& o) {
                                 std::fprintf(stderr, "  [%s] %s: %s\n", smoke_result_name(o.result),
                                              o.case_name.c_str(), o.observed_text.c_str());
                             });
    if (a.json) {
        std::printf("%s\n", report.to_json().dump(2).c_str());
    } else {
        std::printf("model   : %s\n", a.model.c_str());
        std::printf("sha256  : %s\n", report.model_sha256.c_str());
        std::printf("arch    : %s\n", report.arch.c_str());
        std::printf("reference: %s\n", report.spec_found ? "found" : "none (use --register to create one)");
        for (const auto& o : report.outcomes) {
            std::printf("- %-22s %s\n", o.case_name.c_str(), smoke_result_name(o.result));
            if (!o.observed_text.empty()) std::printf("  output : %s\n", o.observed_text.c_str());
            if (!o.error_message.empty()) std::printf("  note   : %s\n", o.error_message.c_str());
        }
    }
    if (!st.ok() && report.outcomes.empty()) {
        std::fprintf(stderr, "error: %s\n", st.message.c_str());
        return 1;
    }
    if (!report.all_passed()) {
        std::fprintf(stderr, "SMOKE TEST FAILED (%s)\n", smoke_result_name(report.outcomes.empty()
                                                                               ? SmokeResult::LoadFailed
                                                                               : report.outcomes[0].result));
        return 1;
    }
    std::fprintf(stderr, "SMOKE TEST PASSED\n");
    return 0;
}

int cmd_bench(const Args& a) {
    if (a.model.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        return 2;
    }
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    Engine::Options opts;
    opts.lora_path = a.lora;
    opts.lora_strength = static_cast<float>(a.lora_strength);
    opts.n_ctx = a.ctx;
    opts.n_threads = a.threads;
    opts.kv_quant = parse_kv_quant(a.kv_quant);
    opts.int8_activations = a.int8_activations;
    opts.allow_layer_streaming = a.stream_layers || (!a.compute_mode.empty() && parse_compute_mode(a.compute_mode) == ComputeMode::HybridStreaming);
    opts.max_resident_layers = a.max_resident_layers;
    opts.hybrid_gpu_split = static_cast<float>(a.hybrid_split);
    const double t0 = Clock::monotonic_s();
    auto engine_result = Engine::load(a.model, opts, &hw);
    if (!engine_result.ok()) {
        std::fprintf(stderr, "error: %s\n", engine_result.status.message.c_str());
        return 1;
    }
    const double load_s = Clock::monotonic_s() - t0;
    Engine& engine = **engine_result;
    GenerationParams params;
    params.max_tokens = a.max_tokens > 0 ? a.max_tokens : 32;
    params.temperature = 0.0f;  // greedy for reproducibility
    params.seed = 1234;
    params.speculative_lookup = a.speculative;
    const std::string prompt =
        a.prompt.empty() ? "The quick brown fox jumps over the lazy dog. " : a.prompt;
    auto stats = engine.generate_text(prompt, params, nullptr, true);
    if (!stats.ok()) {
        std::fprintf(stderr, "error: %s\n", stats.status.message.c_str());
        return 1;
    }
    Json out = Json::object();
    out["model"] = engine.info().name;
    out["path"] = engine.info().path;
    out["arch"] = engine.info().arch;
    out["quantization"] = engine.info().quantization;
    out["threads"] = static_cast<int64_t>(engine.thread_count());
    out["ctx"] = engine.n_ctx();
    out["load_time_s"] = load_s;
    out["prompt_tokens"] = stats->prompt_tokens;
    out["generated_tokens"] = stats->generated_tokens;
    out["pp_tokens_per_s"] = stats->prompt_tokens_per_s();
    out["tg_tokens_per_s"] = stats->gen_tokens_per_s();
    out["pp_time_s"] = stats->pp_time_s;
    out["tg_time_s"] = stats->tg_time_s;
    out["model_memory_bytes"] = stats->peak_memory_bytes;
    out["host"] = hw.platform_name;
    out["cpu"] = hw.cpu.model_name;
    out["timestamp"] = Clock::iso8601_now();
    out["version"] = kVersionString;
    out["backend"] = "CPU";
    // Persist for the UI's Benchmark Center. Only measured values are stored.
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    Json run = out;
    run["model"] = engine.info().path;
    run["pp_tps"] = stats->prompt_tokens_per_s();
    run["tg_tps"] = stats->gen_tokens_per_s();
    run["peak_memory_bytes"] = stats->peak_memory_bytes;
    run["note"] = "host measurement";
    record_benchmark_run(paths, run);
    std::printf("%s\n", out.dump(2).c_str());
    return 0;
}

int cmd_chat(const Args& a) {
    if (a.model.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        return 2;
    }
    Engine::Options opts;
    opts.lora_path = a.lora;
    opts.lora_strength = static_cast<float>(a.lora_strength);
    opts.n_ctx = a.ctx;
    opts.n_threads = a.threads;
    opts.kv_quant = parse_kv_quant(a.kv_quant);
    opts.int8_activations = a.int8_activations;
    opts.allow_layer_streaming = a.stream_layers || (!a.compute_mode.empty() && parse_compute_mode(a.compute_mode) == ComputeMode::HybridStreaming);
    opts.max_resident_layers = a.max_resident_layers;
    opts.hybrid_gpu_split = static_cast<float>(a.hybrid_split);
    auto engine_result = Engine::load(a.model, opts);
    if (!engine_result.ok()) {
        std::fprintf(stderr, "error: %s\n", engine_result.status.message.c_str());
        return 1;
    }
    Engine& engine = **engine_result;
    std::vector<ChatMessage> history;
    std::printf("TegraNova chat (%s). Empty line or /exit quits.\n", engine.info().name.c_str());
    std::string line;
    while (true) {
        std::printf("> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty() || line == "/exit" || line == "/quit") break;
        history.push_back({"user", line});
        const std::string prompt = engine.chat_template().format(history);
        GenerationParams params;
        params.max_tokens = a.max_tokens;
        params.temperature = static_cast<float>(a.temperature);
        params.seed = a.seed;
        auto stats = engine.generate_text(
            prompt, params,
            [](int32_t, const std::string& piece) {
                std::fputs(piece.c_str(), stdout);
                std::fflush(stdout);
                return true;
            },
            true);
        std::printf("\n");
        if (!stats.ok()) {
            std::fprintf(stderr, "error: %s\n", stats.status.message.c_str());
            break;
        }
        std::fprintf(stderr, "[%.2f tok/s]\n", stats->gen_tokens_per_s());
    }
    return 0;
}

int cmd_tokenize(const Args& a) {
    if (a.model.empty() || a.prompt.empty()) {
        std::fprintf(stderr, "usage: tegranova tokenize -m FILE -p TEXT [--raw]\n");
        return 2;
    }
    Engine::Options opts;
    opts.lora_path = a.lora;
    opts.lora_strength = static_cast<float>(a.lora_strength);
    opts.n_threads = 1;
    auto engine = Engine::load(a.model, opts);
    if (!engine.ok()) {
        std::fprintf(stderr, "error: %s\n", engine.status.message.c_str());
        return 1;
    }
    const auto ids = (*engine)->tokenizer().encode(a.prompt, !a.raw);
    Json out = Json::array();
    for (int32_t id : ids) {
        Json item = Json::object();
        item["id"] = id;
        item["text"] = (*engine)->tokenizer().decode(id);
        out.push_back(item);
    }
    std::printf("%s\n", out.dump(2).c_str());
    return 0;
}

int cmd_library(const Args& a) {
    auto transport = make_http_transport();
    auto error = [](const Status& status) {
        std::fprintf(stderr, "%s\n", status.message.c_str());
        return 1;
    };
    if (!transport->supports_tls())
        return error(Status(Code::Unsupported, "Model catalogs require a TLS-enabled build."));
    if (!a.provider.empty() && a.provider != "hf" && a.provider != "civitai")
        return error(Status(Code::InvalidArgument, "Select hf or civitai."));
    if (a.install && (a.file.empty() || a.model.empty()))
        return error(Status(Code::InvalidArgument, "Installation requires a repository ID and --file."));

    if (a.provider == "civitai") {
        const char* configured_key = std::getenv("CIVITAI_API_KEY");
        const std::string key = configured_key ? configured_key : "";
        if (a.model.empty()) {
            const auto rows = hub_search_civitai(*transport, "https://civitai.com", key, a.query, 12, "", true);
            if (!rows.ok()) return error(rows.status);
            for (const auto& row : *rows) std::printf("%s  %s (%s)\n", row.catalog_id.c_str(), row.id.c_str(), row.badge.c_str());
            return 0;
        }
        const auto files = library_files(*transport, LibrarySource::Civitai, key, a.model, true);
        if (!files.ok()) return error(files.status);
        if (!a.install) {
            for (const auto& file : *files)
                std::printf("%s  %.1f MiB\n", file.name.c_str(), static_cast<double>(file.bytes) / 1048576.0);
            return 0;
        }
        const auto selected = std::find_if(files->begin(), files->end(), [&](const LibraryFile& file) {
            return file.name == a.file;
        });
        if (selected == files->end()) return error(Status(Code::NotFound, "No verified file with that name."));
        const auto platform = create_platform();
        const auto paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
        const auto ready = paths.ensure_all();
        if (!ready.ok()) return error(ready);
        auto task = make_library_task(*selected, paths);
        if (!task.ok()) return error(task.status);
        DownloadManager manager(*transport, paths.downloads);
        const auto index = manager.enqueue(std::move(*task));
        if (!index.ok()) return error(index.status);
        auto& pending = manager.tasks()[*index];
        if (pending.state != DownloadState::Completed) {
            const auto result = manager.run(pending, {}, {}, key);
            if (!result.ok()) return error(result);
        }
        std::printf("%s\n", pending.dest_path.c_str());
        return 0;
    }

    HuggingFaceClient client(*transport, "https://huggingface.co", "");
    if (a.model.empty()) {
        HubFilters filters;
        filters.search = a.query;
        if (!a.adapter) filters.task = a.image_models ? "text-to-image" : "text-generation";
        auto page = client.search(filters);
        if (!page.ok()) return error(page.status);
        for (const auto& model : page->models)
            std::printf("%s  %s\n", model.id.c_str(), model.pipeline_tag.c_str());
        return 0;
    }
    if (a.model.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_./") !=
            std::string::npos || a.model.find("..") != std::string::npos ||
        std::count(a.model.begin(), a.model.end(), '/') != 1 || a.model.front() == '/' || a.model.back() == '/')
        return error(Status(Code::InvalidArgument, "Expected a Hugging Face owner/repository ID."));
    auto model = client.model_info(a.model);
    if (!model.ok()) return error(model.status);
    const auto& files = model->files;
    const bool image = fs::extension(a.file) == "safetensors";
    const std::string directory = a.adapter ? (image ? "loras/image" : "loras/llm") :
                                               (image ? "models/diffusion" : "models/llm");

    if (!a.install) {
        for (const auto& file : files)
            if (fs::extension(file.name) == "gguf" || fs::extension(file.name) == "safetensors")
                std::printf("%-70s %10.1f MiB\n", file.name.c_str(), static_cast<double>(file.size_bytes) / 1048576.0);
        return 0;
    }
    const auto selected = std::find_if(files.begin(), files.end(), [&](const auto& f) { return f.name == a.file; });
    if (selected == files.end()) return error(Status(Code::NotFound, "File is not listed by this model."));
    const auto ext = fs::extension(selected->name);
    const auto name = fs::basename(selected->name);
    const auto url = parse_url(selected->download_url);
    if ((ext != "gguf" && ext != "safetensors") ||
        name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.- ") !=
            std::string::npos || name.find("..") != std::string::npos ||
        selected->sha256.size() != 64 || selected->sha256.find_first_not_of("0123456789abcdefABCDEF") != std::string::npos ||
        !url.ok() || !url->tls || !url->userinfo.empty() ||
        url->host != "huggingface.co")
        return error(Status(Code::InvalidArgument, "Installation requires a hosted GGUF or Safetensors file with SHA-256."));

    auto platform = create_platform();
    const auto root = a.root.empty() ? platform->data_dir() : a.root;
    const auto paths = Paths::from_root(root);
    const auto status = paths.ensure_all();
    if (!status.ok()) return error(status);
    DownloadManager manager(*transport, paths.downloads);
    DownloadTask task;
    task.display_name = name;
    task.dest_path = fs::join(fs::join(root, directory), name);
    task.url = selected->download_url;
    task.expected_sha256 = selected->sha256;
    std::transform(task.expected_sha256.begin(), task.expected_sha256.end(), task.expected_sha256.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    task.expected_bytes = selected->size_bytes;
    if (fs::exists(task.dest_path)) {
        auto existing = sha256_file(task.dest_path);
        if (!existing.ok() || *existing != task.expected_sha256)
            return error(Status(Code::IoError, "A different file already occupies the destination."));
    }
    auto index = manager.enqueue(std::move(task));
    if (!index.ok()) return error(index.status);
    auto& queued = manager.tasks()[*index];
    if (queued.state != DownloadState::Completed) {
        const auto installed = manager.run(queued);
        if (!installed.ok()) return error(installed);
    }
    std::printf("%s\n", queued.dest_path.c_str());
    if (directory == "models/llm") {
        const auto facts = ModelFacts::inspect(queued.dest_path);
        if (facts.ok()) {
            const auto hw = platform->detect();
            const auto verdict = evaluate(*facts, hw, a.ctx ? a.ctx : 1024);
            std::printf("This host: %s\n", verdict.reason_en.c_str());
        }
    }
    return 0;
}

int cmd_models(const Args& a) {
    auto platform = create_platform();
    const std::string dir = a.positional.empty() ? (platform->data_dir() + "/models/llm") : a.positional[0];
    auto files = fs::list_dir(dir);
    if (!files.ok()) {
        std::fprintf(stderr, "no model directory at %s (%s)\n", dir.c_str(), files.status.message.c_str());
        return 1;
    }
    for (const auto& f : *files) {
        if (fs::extension(f) != "gguf") continue;
        const std::string path = fs::join(dir, f);
        std::printf("%-60s %10.1f MiB\n", f.c_str(),
                    static_cast<double>(fs::file_size(path)) / (1024.0 * 1024.0));
    }
    return 0;
}

int cmd_compat(const Args& a) {
    if (a.model.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        return 2;
    }
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    if (a.switch_profile) {
        hw.platform = PlatformKind::Horizon;
        hw.platform_name = "Nintendo Switch (estimated application profile)";
        hw.memory.app_heap_bytes = 3ull * 1024 * 1024 * 1024;
        hw.memory.available_bytes = hw.memory.app_heap_bytes;
        hw.applet_mode = false;
        hw.applet_mode_measured = false;
    }
    auto facts = ModelFacts::inspect(a.model);
    if (!facts.ok()) {
        std::fprintf(stderr, "error: %s\n", facts.status.message.c_str());
        return 1;
    }
    const uint32_t ctx = a.ctx ? a.ctx : 1024;
    const CompatibilityVerdict verdict = evaluate(*facts, hw, ctx);
    if (a.json || a.stats_json) {
        Json out = Json::object();
        out["model"] = facts->to_json();
        out["verdict"] = verdict.to_json();
        out["context"] = static_cast<int64_t>(ctx);
        out["hardware"] = hw.platform_name;
        std::printf("%s\n", out.dump(2).c_str());
        return verdict.can_activate ? 0 : 3;
    }
    const bool de = a.lang == "de";
    std::printf("%s\n", facts->path.c_str());
    std::printf("  arch        : %s (%s)\n", facts->arch.c_str(), facts->family.c_str());
    std::printf("  quant       : %s, %.2f bits/weight\n", facts->quantization.c_str(), facts->bits_per_weight);
    std::printf("  weights     : %.1f MiB of %.1f MiB file\n",
                static_cast<double>(facts->weight_bytes) / 1048576.0,
                static_cast<double>(facts->file_bytes) / 1048576.0);
    std::printf("  context     : %u\n", ctx);
    std::printf("  state       : %s\n", de ? compat_state_label_de(verdict.state) : compat_state_label_en(verdict.state));
    std::printf("  reason      : %s\n", de ? verdict.reason_de.c_str() : verdict.reason_en.c_str());
    std::printf("  estimate    : %.1f MiB total (%.1f weights, %.1f KV, %.1f scratch), budget %.1f MiB\n",
                static_cast<double>(verdict.memory.total_bytes) / 1048576.0,
                static_cast<double>(verdict.memory.weights_bytes) / 1048576.0,
                static_cast<double>(verdict.memory.kv_bytes) / 1048576.0,
                static_cast<double>(verdict.memory.scratch_bytes) / 1048576.0,
                static_cast<double>(verdict.memory.budget_bytes) / 1048576.0);
    for (const auto& d : verdict.details) std::printf("  - %s\n", d.c_str());
    return verdict.can_activate ? 0 : 3;
}

int cmd_diag(const Args& a) {
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
#if defined(_MSC_VER)
    const std::string build = "msvc-" + std::to_string(_MSC_VER);
#elif defined(__clang__)
    const std::string build = std::string("clang-") + __clang_version__;
#else
    const std::string build = std::string("gcc-") + __VERSION__;
#endif
    DiagReport report = collect_diagnostics(hw, build);
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    fs::ensure_dirs(paths.diagnostics);
    const std::string out = a.out.empty() ? fs::join(paths.diagnostics, "report.json") : a.out;
    Status st = report.write(out);
    if (!st.ok()) std::fprintf(stderr, "warning: could not write %s: %s\n", out.c_str(), st.message.c_str());
    if (a.json || a.stats_json) {
        std::printf("%s\n", report.to_json().dump(2).c_str());
    } else {
        std::printf("%s", report.to_text().c_str());
        std::printf("\nwritten to %s\n", out.c_str());
    }
    return 0;
}

int cmd_ui(const Args& a) {
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    Settings settings;
    settings.load(fs::join(paths.config, "settings.json"));
    if (!a.theme.empty()) settings.theme = a.theme;
    if (a.lang == "de") settings.language = "de";
    if (a.lang == "en" || a.lang == "tr") settings.language = a.lang;
    if (a.online) settings.simple_mode = settings.simple_mode;  // keep user preference
    std::unique_ptr<Engine> engine;
    if (!a.model.empty()) {
        Engine::Options opts;
    opts.lora_path = a.lora;
    opts.lora_strength = static_cast<float>(a.lora_strength);
        opts.n_ctx = a.ctx ? a.ctx : settings.context;
        opts.n_threads = a.threads;
        auto loaded = Engine::load(a.model, opts, &hw);
        if (!loaded.ok()) {
            std::fprintf(stderr, "error: %s\n", loaded.status.message.c_str());
            return 1;
        }
        engine = std::move(*loaded);
    }
    UiStateInput in;
    in.hw = &hw;
    in.paths = &paths;
    in.settings = &settings;
    in.engine = engine.get();
    in.lang = parse_language(settings.language);
    in.docked = a.docked;
    in.chat_prompt = a.prompt;
    in.max_tokens = a.max_tokens;
    if (!a.screen.empty() && !screen_from_slug(a.screen, &in.screen)) {
        std::fprintf(stderr, "error: unknown screen '%s'\n", a.screen.c_str());
        return 2;
    }
    UiState state = build_ui_state(in);
    state.cloud_provider = studio_cloud_provider(0).id;
    state.cloud_model = studio_cloud_provider(0).default_model;
    if (a.all_screens && state.hf_results.empty()) {
        state.hf_results.push_back(UiHubRow{"Qwen/Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-1.5B · Switch Ready",
                                            "Q4_K_M", 2, "980 MB", "Apache-2.0", "Qwen/Qwen2.5-1.5B-Instruct-GGUF", ""});
        state.hf_results.push_back(UiHubRow{"Qwen/Qwen2.5-Coder-3B-Instruct-GGUF", "Qwen2.5-Coder-3B · LayerStream",
                                            "Q4_K_M", 1, "1.9 GB", "Apache-2.0", "Qwen/Qwen2.5-Coder-3B-Instruct-GGUF", ""});
    }
    StudioRaster preview;
    if (!a.file.empty() && (state.screen == Screen::Image || a.all_screens)) {
        auto image = load_studio_image(a.file);
        if (!image.ok()) {
            std::fprintf(stderr, "error: %s\n", image.status.message.c_str());
            return 1;
        }
        preview = std::move(*image);
        state.image_preview = &preview;
        state.image_filename = fs::basename(a.file);
        state.image_count = 1;
    }
    if (!a.file.empty() && state.screen == Screen::Sandbox && !a.all_screens) {
        const auto size = fs::file_size(a.file);
        if (size == 0 || size > kSandboxSourceBytes) return 1;
        const auto code = fs::read_file(a.file);
        if (!code.ok()) return 1;
        const auto result = run_sandbox(*code);
        state.sandbox_source = *code;
        state.sandbox_output = result.ok() ? *result : result.status.message;
    }

    if (a.online) {
        auto transport = make_http_transport();
        Credentials creds;
        creds.load(fs::join(paths.config, "credentials.json"));
        const std::string query = a.query.empty() ? "smollm2" : a.query;
        if (state.screen == Screen::Civitai) {
            auto rows = hub_search_civitai(*transport, settings.civitai_endpoint, creds.civitai_token, query);
            if (rows.ok()) {
                state.civitai_results = std::move(*rows);
                state.online = true;
            } else {
                state.notice = rows.status.message;
                state.notice_tone = "warn";
            }
        } else {
            auto rows = hub_search_hf(*transport, settings.hf_endpoint, creds.hf_token, query);
            if (rows.ok()) {
                state.hf_results = std::move(*rows);
                state.online = true;
                state.hub_query = query;
            } else {
                state.notice = rows.status.message;
                state.notice_tone = "warn";
            }
        }
    }

    const std::string out = a.out.empty() ? "ui.png" : a.out;
    if (a.all_screens) {
        fs::ensure_dirs(out);
        auto screens = visible_screens(state);
        screens.push_back(Screen::Setup);
        screens.push_back(Screen::Sandbox);
        screens.push_back(Screen::Diagnostics);
        // Populate realistic demo items if empty so previews showcase every studio cleanly.
        if (state.connectors.empty()) {
            McpManager mcp;
            mcp.load(fs::join(paths.config, "mcp_servers.json"));
            for (const auto& srv : mcp.servers()) {
                state.connectors.push_back({srv.id, srv.name, srv.url, srv.preset, srv.last_status,
                                            srv.enabled, false, srv.cached_tools.size(), {}});
            }
        }
        if (state.chat.empty()) {
            state.chat = {
                {"user", "Erstelle ein Cinema-Video mit Bullet-Time und zeige alle Tools.", ""},
                {"assistant", "Offline Cinema AVI + GIF gerendert unter outputs/videos/! Alle 16 lokalen Tools & MCP-Konnektoren sind bereit.", "local · agent"},
            };
        }
        for (Screen sc : screens) {
            UiState frame = state;
            frame.screen = sc;
            const std::string path = fs::join(out, std::string(screen_slug(sc)) + ".png");
            std::string error;
            if (!render_ui_png(frame, a.width, a.height, path, &error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
            std::printf("%-16s %s\n", screen_slug(sc), path.c_str());
        }
        // Render pop-up Virtual Keyboard showcase overlay over Chat screen
        {
            UiState vkb_frame = state;
            vkb_frame.screen = Screen::Chat;
            VirtualKeyboard vkb;
            vkb.open("Nachricht oder /Befehl eingeben", "/cinema bullet_time cyberpunk TEGRA",
                     {"/help", "/cinema ", "/pdf ", "/mcp list", "/audio melody "}, 512, true);
            vkb_frame.vkb = &vkb;
            const std::string vpath = fs::join(out, "vkb_overlay.png");
            std::string error;
            if (!render_ui_png(vkb_frame, a.width, a.height, vpath, &error)) {
                std::fprintf(stderr, "error: %s\n", error.c_str());
                return 1;
            }
            std::printf("%-16s %s\n", "vkb_overlay", vpath.c_str());
        }
        return 0;
    }
    std::string error;
    if (!render_ui_png(state, a.width, a.height, out, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("rendered %s (%dx%d, screen=%s, lang=%s, theme=%s)\n", out.c_str(), a.width, a.height,
                screen_slug(state.screen), settings.language.c_str(), state.theme_name.c_str());
    if (!state.notice.empty()) std::fprintf(stderr, "notice: %s\n", state.notice.c_str());
    return 0;
}

namespace {
volatile std::sig_atomic_t g_serve_stop = 0;
void on_sigint(int) { g_serve_stop = 1; }
}  // namespace

int cmd_serve(const Args& a) {
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    paths.ensure_all();
    Settings settings;
    settings.load(fs::join(paths.config, "settings.json"));
    Credentials creds;
    creds.load(fs::join(paths.config, "credentials.json"));
    std::unique_ptr<Engine> engine;
    if (!a.model.empty()) {
        Engine::Options opts;
    opts.lora_path = a.lora;
    opts.lora_strength = static_cast<float>(a.lora_strength);
        opts.n_ctx = a.ctx ? a.ctx : settings.context;
        opts.n_threads = a.threads;
        auto loaded = Engine::load(a.model, opts, &hw);
        if (!loaded.ok()) {
            std::fprintf(stderr, "error: %s\n", loaded.status.message.c_str());
            return 1;
        }
        engine = std::move(*loaded);
    } else {
        std::fprintf(stderr, "warning: no model loaded; /api/generate returns 503 until one is loaded\n");
    }
    auto transport = make_http_transport();
    DownloadManager downloads(*transport, paths.downloads);
    downloads.load_queue(fs::join(paths.downloads, "queue.json"));
    HuggingFaceClient hf(*transport, settings.hf_endpoint, creds.hf_token);
    ApiConfig cfg;
    cfg.enabled = true;
    cfg.port = static_cast<uint16_t>(a.port > 0 ? a.port : settings.api_port);
    if (a.lan && a.no_token) {
        std::fprintf(stderr, "error: --lan always requires a token; drop --no-token\n");
        return 1;
    }
    cfg.lan = a.lan;
    // Loopback-only serving may run unauthenticated; LAN always needs a token
    // (ApiServer forces require_token for lan, the CLI generates it if empty).
    const char* configured_key = std::getenv("TEGRANOVA_API_KEY");
    cfg.token = !a.token.empty() ? a.token : (configured_key ? configured_key : "");
    cfg.require_token = a.lan || (!a.no_token && !cfg.token.empty());
    cfg.model_name = engine ? fs::basename(engine->info().path) : "none";
    cfg.data_root = paths.models;
    MemoryStore serve_memory;
    serve_memory.load(fs::join(paths.config, "memory.json"));
    ApiDependencies deps;
    deps.engine = engine.get();
    deps.downloads = &downloads;
    deps.hf = &hf;
    deps.paths = &paths;
    deps.memory = &serve_memory;
    ApiServer server(cfg, deps);
    Status st = server.start();
    if (!st.ok()) {
        std::fprintf(stderr, "error: %s\n", st.message.c_str());
        return 1;
    }
    const char* bind_host = cfg.lan ? "0.0.0.0" : "127.0.0.1";
    std::printf("TegraNova API on http://%s:%u\n", bind_host, server.port());
    std::printf("Web Companion UI: http://%s:%u/ui\n", cfg.lan ? "<host-ip>" : "127.0.0.1", server.port());
    if (cfg.require_token) std::printf("bearer token: %s\n", server.token().c_str());
    else std::printf("warning: authentication disabled (loopback only)\n");
    std::printf("Endpoints: /ui /api/version /api/tags /api/chat /api/tools /api/rag/query /api/workflows\n");
    std::printf("/v1/models /v1/chat/completions (SSE) · Ctrl+C to stop\n");
    std::fflush(stdout);
    std::signal(SIGINT, on_sigint);
    std::signal(SIGTERM, on_sigint);
    while (!g_serve_stop) Clock::sleep_ms(100);
    server.stop();
    std::printf("\nstopped\n");
    return 0;
}

int cmd_selftest(const Args&) {
    int failures = 0;
    auto check = [&](const char* name, bool ok, const std::string& detail) {
        std::printf("%-28s %s%s%s\n", name, ok ? "PASS" : "FAIL", detail.empty() ? "" : "  ", detail.c_str());
        if (!ok) ++failures;
    };
    // SHA-256 known vector
    const std::string abc = "abc";
    const std::string hash = Sha256::hex(abc.data(), abc.size());
    check("sha256(abc)", hash == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", hash);
    // fp16 round trip
    bool fp16_ok = true;
    for (float v : {0.5f, -2.25f, 0.0f, 65504.0f, 0.099975586f}) {
        const float back = fp16_to_fp32(fp32_to_fp16(v));
        if (std::fabs(back - v) > std::fabs(v) * 0.001f + 1e-6f) fp16_ok = false;
    }
    check("fp16 round trip", fp16_ok, "");
    // Q4_0: encode 32 values, then compare fused matvec against dequantised dot product
    {
        float src[32];
        for (int i = 0; i < 32; ++i) src[i] = std::sin(static_cast<float>(i) * 0.37f) * 1.7f;
        float amax = 0.0f;
        int max_idx = 0;
        for (int i = 0; i < 32; ++i)
            if (std::fabs(src[i]) > amax) {
                amax = std::fabs(src[i]);
                max_idx = i;
            }
        const float d = src[max_idx] / -8.0f;
        uint8_t block[18];
        const uint16_t dh = fp32_to_fp16(d);
        std::memcpy(block, &dh, 2);
        std::memset(block + 2, 0, 16);
        for (int i = 0; i < 16; ++i) {
            auto q = [&](int idx) {
                const int v = static_cast<int>(std::lround(src[idx] / d)) + 8;
                return static_cast<uint8_t>(std::clamp(v, 0, 15));
            };
            block[2 + i] = static_cast<uint8_t>(q(i) | (q(i + 16) << 4));
        }
        float deq[32];
        quant::dequantize_row(gguf::TensorType::Q4_0, block, deq, 32);
        float x[32];
        for (int i = 0; i < 32; ++i) x[i] = std::cos(static_cast<float>(i) * 0.21f);
        float y = 0.0f;
        const bool ok = quant::matvec(gguf::TensorType::Q4_0, block, x, &y, 1, 32);
        float ref = 0.0f;
        for (int i = 0; i < 32; ++i) ref += deq[i] * x[i];
        const bool close = std::fabs(ref - y) <= 1e-4f * std::max(1.0f, std::fabs(ref));
        check("q4_0 matvec vs dequant", ok && close, "y=" + std::to_string(y) + " ref=" + std::to_string(ref));
    }
    // JSON round trip
    {
        auto parsed = Json::parse("{\"a\":[1,2,3],\"b\":\"x\\u00e4\",\"c\":true}");
        const bool ok = parsed.ok() && (*parsed)["a"].size() == 3 && (*parsed)["b"].as_string("") == "x\xC3\xA4" &&
                        (*parsed)["c"].as_bool(false);
        check("json parse", ok, "");
        Json obj = Json::object();
        obj["x"] = 1.5;
        auto round = Json::parse(obj.dump());
        check("json round trip", round.ok() && round->operator[]("x").as_double(0.0) == 1.5, "");
    }
    // UTF-8
    {
        const auto cps = utf8_decode("Gr\xC3\xBC\xC3\x9F" "e");
        check("utf8 decode", cps.size() == 5 && cps[3] == 0xDF, std::to_string(cps.size()) + " codepoints");
    }
    std::printf("\n%s (%d failure%s)\n", failures == 0 ? "SELFTEST OK" : "SELFTEST FAILED", failures,
                failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}

int cmd_pdf(const Args& a) {
    std::string markdown = a.prompt;
    if (markdown.empty() && !a.file.empty()) {
        auto txt = fs::read_file(a.file);
        if (!txt.ok()) {
            std::fprintf(stderr, "error: %s\n", txt.status.message.c_str());
            return 1;
        }
        markdown = std::move(*txt);
    }
    if (markdown.empty()) markdown = "# TegraNova Report\n\nGenerated offline by TegraNova AI Studio.";
    PdfOptions opts;
    opts.title = a.title.empty() ? std::string("TegraNova Document") : a.title;
    const std::string out = a.out.empty() ? "tegranova.pdf" : a.out;
    auto res = write_pdf_file(out, markdown, opts);
    if (!res.ok()) {
        std::fprintf(stderr, "error: %s\n", res.status.message.c_str());
        return 1;
    }
    std::printf("wrote %s (%u pages, %llu bytes)\n", res->path.c_str(), res->pages,
                static_cast<unsigned long long>(res->bytes));
    return 0;
}

int cmd_image_local(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    ImageGenRequest req;
    req.prompt = a.prompt.empty() ? std::string("aurora") : a.prompt;
    req.preset = a.preset.empty() ? std::string("auto") : a.preset;
    if (a.width != 1280) req.width = a.width;
    if (a.height != 720) req.height = a.height;
    req.seed = a.seed;
    auto res = generate_local_image(paths, req);
    if (!res.ok()) {
        std::fprintf(stderr, "error: %s\n", res.status.message.c_str());
        return 1;
    }
    std::printf("wrote %s (%s %dx%d, %llu bytes)\n", res->path.c_str(), res->preset.c_str(), res->width, res->height,
                static_cast<unsigned long long>(res->bytes));
    return 0;
}

int cmd_video_local(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    VideoGenRequest req;
    req.preset = a.preset.empty() ? std::string("aurora") : a.preset;
    req.title = a.title.empty() ? a.prompt : a.title;
    req.source_image = a.file;
    req.seed = a.seed;
    auto res = generate_local_video(paths, req);
    if (!res.ok()) {
        std::fprintf(stderr, "error: %s\n", res.status.message.c_str());
        return 1;
    }
    std::printf("wrote %s (%d frames, frames dir %s, %llu bytes)\n", res->gif_path.c_str(), res->frames,
                res->frames_dir.c_str(), static_cast<unsigned long long>(res->gif_bytes));
    return 0;
}

int cmd_audio_local(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    AudioGenRequest req;
    req.mode = a.mode.empty() ? std::string("melody") : a.mode;
    if (!a.prompt.empty()) req.content = a.prompt;
    req.seed = a.seed;
    auto res = generate_local_audio(paths, req);
    if (!res.ok()) {
        std::fprintf(stderr, "error: %s\n", res.status.message.c_str());
        return 1;
    }
    std::printf("wrote %s (mode=%s, %.2fs, %llu bytes)\n", res->path.c_str(), res->mode.c_str(), res->duration_s,
                static_cast<unsigned long long>(res->bytes));
    return 0;
}

int cmd_cinema(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    paths.ensure_all();
    CinemaRequest req;
    req.camera = a.camera.empty() ? std::string("bullet_time") : a.camera;
    req.look = a.look.empty() ? std::string("teal_orange") : a.look;
    req.scene = a.scene.empty() ? std::string("cyber_grid") : a.scene;
    req.title = a.title.empty() ? a.prompt : a.title;
    req.source_image = a.file;
    req.end_image = a.end_image;
    req.frames = a.frames;
    req.fps = a.fps;
    if (a.width != 1280) req.width = a.width;
    if (a.height != 720) req.height = a.height;
    req.seed = a.seed ? a.seed : 42;
    auto res = generate_cinema_video(req, paths);
    if (!res.ok()) {
        std::fprintf(stderr, "error: %s\n", res.status.message.c_str());
        return 1;
    }
    std::printf("wrote %s (%llu bytes)\nwrote %s (%llu bytes)\nframes: %s\n", res->avi_path.c_str(),
                static_cast<unsigned long long>(res->avi_bytes), res->gif_path.c_str(),
                static_cast<unsigned long long>(res->gif_bytes), res->frames_dir.c_str());
    return 0;
}

int cmd_mcp(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    paths.ensure_all();
    McpManager mgr;
    const Status lst = mgr.load(fs::join(paths.config, "mcp_servers.json"));
    if (!lst.ok()) {
        std::fprintf(stderr, "error: %s\n", lst.message.c_str());
        return 1;
    }
    const std::string sub = a.positional.empty() ? std::string("list") : a.positional[0];
    if (sub == "list") {
        std::printf("%s", mgr.summary().c_str());
        return 0;
    }
    if (sub == "add" && a.positional.size() >= 3) {
        McpServerConfig cfg;
        cfg.id = a.positional[1];
        cfg.name = a.positional[1];
        cfg.url = a.positional[2];
        const Status st = mgr.upsert_server(cfg);
        if (!st.ok()) {
            std::fprintf(stderr, "error: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("Added MCP connector '%s' -> %s\n", cfg.id.c_str(), cfg.url.c_str());
        return 0;
    }
    if ((sub == "enable" || sub == "disable") && a.positional.size() >= 2) {
        const Status st = mgr.set_enabled(a.positional[1], sub == "enable");
        if (!st.ok()) {
            std::fprintf(stderr, "error: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("MCP connector '%s' %sd.\n", a.positional[1].c_str(), sub.c_str());
        return 0;
    }
    if (sub == "sync" && a.positional.size() >= 2) {
        Credentials creds;
        creds.load(fs::join(paths.config, "credentials.json"));
        auto http = make_http_transport();
        auto tools = mgr.sync_tools(a.positional[1], *http, creds);
        if (!tools.ok()) {
            std::fprintf(stderr, "error: %s\n", tools.status.message.c_str());
            return 1;
        }
        std::printf("Synced %zu tools from '%s'.\n", tools->size(), a.positional[1].c_str());
        return 0;
    }
    std::fprintf(stderr, "usage: tegranova mcp [list|add ID URL|enable ID|disable ID|sync ID]\n");
    return 1;
}

int cmd_rag(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    const Status ensured = paths.ensure_all();
    if (!ensured.ok()) {
        std::fprintf(stderr, "error: %s\n", ensured.message.c_str());
        return 1;
    }
    const std::string sub = a.positional.empty() ? std::string("index") : a.positional[0];
    const std::string idx_path = fs::join(paths.cache, "rag_index.json");
    RagIndex idx;
    if (sub == "index" || sub == "rebuild") {
        RagStats stats;
        const Status st = idx.rebuild(paths, &stats);
        if (!st.ok()) {
            std::fprintf(stderr, "error: %s\n", st.message.c_str());
            return 1;
        }
        const Status sv = idx.save(idx_path);
        if (!sv.ok()) {
            std::fprintf(stderr, "error: %s\n", sv.message.c_str());
            return 1;
        }
        std::printf("Indexed %zu files (%zu chunks, %llu bytes) -> %s\n", stats.documents, stats.chunks,
                    static_cast<unsigned long long>(stats.indexed_bytes), idx_path.c_str());
        return 0;
    }
    if (sub == "query" || sub == "search") {
        std::string query = a.prompt;
        if (query.empty() && a.positional.size() >= 2) {
            for (size_t i = 1; i < a.positional.size(); ++i) {
                if (i > 1) query += ' ';
                query += a.positional[i];
            }
        }
        if (query.empty()) {
            std::fprintf(stderr, "usage: tegranova rag query [-p TEXT | QUERY...] [--root DIR]\n");
            return 1;
        }
        if (!idx.load(idx_path).ok() || idx.chunk_count() == 0) {
            RagStats stats;
            idx.rebuild(paths, &stats);
            idx.save(idx_path);
        }
        const auto hits = idx.query(query, 5);
        if (hits.empty()) {
            std::printf("No matching chunks found for '%s'.\n", query.c_str());
            return 0;
        }
        std::printf("%s\n", RagIndex::format_context(hits, 1400).c_str());
        return 0;
    }
    std::fprintf(stderr, "usage: tegranova rag [index|query TEXT] [--root DIR]\n");
    return 1;
}

int cmd_workflow(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    const Status ensured = paths.ensure_all();
    if (!ensured.ok()) {
        std::fprintf(stderr, "error: %s\n", ensured.message.c_str());
        return 1;
    }
    const std::string wf_dir = fs::join(paths.root, "workflows");
    WorkflowManager wf;
    const Status st = wf.load(wf_dir);
    if (!st.ok()) {
        std::fprintf(stderr, "error: %s\n", st.message.c_str());
        return 1;
    }
    const std::string sub = a.positional.empty() ? std::string("list") : a.positional[0];
    if (sub == "list") {
        std::printf("%s\n", wf.summary().c_str());
        return 0;
    }
    if (sub == "run" && a.positional.size() >= 2) {
        const std::string id = a.positional[1];
        std::string input = a.prompt;
        if (input.empty() && a.positional.size() >= 3) {
            for (size_t i = 2; i < a.positional.size(); ++i) {
                if (i > 2) input += ' ';
                input += a.positional[i];
            }
        }
        MemoryStore mem;
        mem.load(fs::join(paths.config, "memory.json"));
        ToolRegistry reg(paths, &mem);
        const WorkflowRunResult rr = wf.run(id, input, reg, fs::join(wf_dir, "last_run.json"));
        std::printf("%s\n", rr.summary.c_str());
        for (const auto& f : rr.created_files) std::printf("Created: %s\n", f.c_str());
        return rr.ok ? 0 : 1;
    }
    std::fprintf(stderr, "usage: tegranova workflow [list|run ID [-p INPUT]] [--root DIR]\n");
    return 1;
}

int cmd_compile(const Args& a) {
    const std::string model = !a.model.empty() ? a.model : (a.positional.empty() ? std::string() : a.positional[0]);
    if (model.empty()) {
        std::fprintf(stderr, "usage: tegranova compile -m MODEL.gguf [--target glsl|cpp|wgsl] [-o OUT_DIR]\n");
        return 2;
    }
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    if (a.switch_profile) {
        hw.platform = PlatformKind::Horizon;
        hw.platform_name = "Nintendo Switch";
        hw.memory.total_bytes = 4ull * 1024 * 1024 * 1024;
        hw.memory.app_heap_bytes = 3200ull * 1024 * 1024;
        hw.memory.available_bytes = hw.memory.app_heap_bytes;
    }
    CompileOptions co;
    co.target = parse_compile_target(a.target);
    co.output_dir = a.out;
    co.mode = a.compute_mode.empty() ? (!a.mode.empty() ? parse_compute_mode(a.mode) : ComputeMode::HybridStreaming)
                                     : parse_compute_mode(a.compute_mode);
    co.kv_quant = parse_kv_quant(a.kv_quant);
    if (a.ctx > 0) co.n_ctx = a.ctx;

    auto res = compile_model_target(model, co, &hw);
    if (!res.ok()) {
        std::fprintf(stderr, "error: %s\n", res.status.message.c_str());
        return 1;
    }
    std::printf("%s\nBuild: %s\nPlan: %s\n", res->summary.c_str(), res->build_command.c_str(),
                res->plan_json_path.c_str());
    for (const auto& f : res->emitted_files) std::printf("Emitted: %s\n", f.c_str());
    return 0;
}

int cmd_hybrid_plan(const Args& a) {
    const std::string model = !a.model.empty() ? a.model : (a.positional.empty() ? std::string() : a.positional[0]);
    if (model.empty()) {
        std::fprintf(stderr, "usage: tegranova hybrid-plan -m MODEL.gguf [--mode hybrid_stream] [--switch]\n");
        return 2;
    }
    auto facts = ModelFacts::inspect(model);
    if (!facts.ok()) {
        std::fprintf(stderr, "error: %s\n", facts.status.message.c_str());
        return 1;
    }
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    if (a.switch_profile) {
        hw.platform = PlatformKind::Horizon;
        hw.platform_name = "Nintendo Switch";
        hw.memory.total_bytes = 4ull * 1024 * 1024 * 1024;
        hw.memory.app_heap_bytes = 3200ull * 1024 * 1024;
        hw.memory.available_bytes = hw.memory.app_heap_bytes;
    }
    const uint32_t ctx = a.ctx ? a.ctx : 1024u;
    const ComputeMode mode =
        a.compute_mode.empty() ? (!a.mode.empty() ? parse_compute_mode(a.mode) : ComputeMode::HybridStreaming)
                               : parse_compute_mode(a.compute_mode);
    ModelInfo info;
    info.n_layer = facts->n_layer;
    info.n_head_kv = facts->n_head_kv;
    info.head_dim = facts->head_dim;
    info.weight_bytes = facts->file_bytes;
    info.kv_bytes = kv_cache_bytes(facts->n_layer, facts->n_head_kv, facts->head_dim, ctx, parse_kv_quant(a.kv_quant));
    info.scratch_bytes = 32ull * 1024 * 1024;
    const HybridPlan plan = plan_hybrid_execution(info, hw, mode);
    if (a.json) {
        Json j = Json::object();
        j["mode"] = compute_mode_name(mode);
        j["backend"] = backend_kind_name(plan.primary_backend);
        j["gpu_layers"] = static_cast<uint64_t>(plan.gpu_layers);
        j["ram_layers"] = static_cast<uint64_t>(plan.ram_layers);
        j["stream_layers"] = static_cast<uint64_t>(plan.stream_layers);
        j["stream_buffer_bytes"] = plan.stream_buffer_bytes;
        j["resident_weight_bytes"] = plan.resident_weight_bytes;
        j["kv_quant"] = kv_quant_name(plan.recommended_kv_quant);
        j["rationale"] = plan.rationale;
        std::printf("%s\n", j.dump(2).c_str());
    } else {
        std::printf("Mode: %s | Backend: %s | GPU: %u | RAM: %u | Stream: %u | KV: %s\n%s\n",
                    compute_mode_label(mode), backend_kind_name(plan.primary_backend),
                    static_cast<unsigned>(plan.gpu_layers), static_cast<unsigned>(plan.ram_layers),
                    static_cast<unsigned>(plan.stream_layers), kv_quant_name(plan.recommended_kv_quant),
                    plan.rationale.c_str());
    }
    return 0;
}

int cmd_render_file(const Args& a) {
    const std::string in_path = !a.file.empty() ? a.file : (a.positional.empty() ? std::string() : a.positional[0]);
    if (in_path.empty()) {
        std::fprintf(stderr, "usage: tegranova render-file --file INPUT --out OUTPUT.png\n");
        return 1;
    }
    auto doc = load_file_for_render(in_path);
    if (!doc.ok()) {
        std::fprintf(stderr, "error: %s\n", doc.status.message.c_str());
        return 1;
    }
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    if (!font.ok()) return 1;
    const Theme theme = theme_by_name(a.theme.empty() ? "midnight" : a.theme.c_str());
    Canvas canvas(a.width, a.height);
    canvas.clear(theme.bg);
    canvas.fill_round_rect(Rect{16, 14, static_cast<float>(a.width - 32), 44}, 10.0f, theme.surface);
    canvas.text(*font, doc->filename + "  [" + file_render_kind_name(doc->kind) + "]  -  " + doc->summary,
                32, 26, 15.0f, theme.accent_hi);
    render_document_canvas(canvas, *font, theme, *doc,
                           Rect{16, 68, static_cast<float>(a.width - 32), static_cast<float>(a.height - 84)}, 0.0f);
    const std::string out = a.out.empty() ? "rendered.png" : a.out;
    std::string err;
    if (!canvas.write_png(out, &err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::printf("rendered %s (%s) -> %s\n", doc->filename.c_str(), file_render_kind_name(doc->kind), out.c_str());
    return 0;
}

int cmd_tool(const Args& a) {
    if (a.positional.empty()) {
        std::fprintf(stderr, "usage: tegranova tool <name> [-p JSON_ARGS] [--root DIR]\n");
        return 1;
    }
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    paths.ensure_all();
    MemoryStore memory;
    memory.load(fs::join(paths.config, "memory.json"));
    ToolRegistry registry(paths, &memory);
    Json args = Json::object();
    if (!a.prompt.empty()) {
        auto parsed = Json::parse(a.prompt);
        if (!parsed.ok() || !parsed->is_object()) {
            std::fprintf(stderr, "error: -p must be a JSON object\n");
            return 1;
        }
        args = std::move(*parsed);
    }
    const auto exec = registry.execute(a.positional.front(), args);
    std::printf("%s\n", exec.output.c_str());
    return exec.ok ? 0 : 1;
}

int cmd_autotune(const Args& a) {
    auto platform = create_platform();
    const HardwareProfile hw = platform->detect();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    paths.ensure_all();
    Settings settings;
    settings.load(fs::join(paths.config, "settings.json"));
    auto rep = AutoTuner::run(paths, hw, settings);
    if (!rep.ok()) {
        std::fprintf(stderr, "error: %s\n", rep.status.message.c_str());
        return 1;
    }
    AutoTuner::apply(settings, *rep);
    settings.save(fs::join(paths.config, "settings.json"));
    std::printf("%s\n", rep->to_json().dump(2).c_str());
    return 0;
}

int cmd_dev(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    paths.ensure_all();
    const std::string sub = a.positional.empty() ? "inspect" : a.positional.front();
    if (sub == "logs") {
        auto logs = dev_read_logs(paths, 80);
        std::printf("%s\n", logs.ok() ? logs->c_str() : logs.status.message.c_str());
        return logs.ok() ? 0 : 1;
    }
    auto info = dev_hardware_inspect(paths);
    if (!info.ok()) {
        std::fprintf(stderr, "error: %s\n", info.status.message.c_str());
        return 1;
    }
    std::printf("%s\n", info->dump(2).c_str());
    return 0;
}

int cmd_plugin(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    paths.ensure_all();
    const std::string sub = a.positional.empty() ? "list" : a.positional.front();
    PluginRegistry reg(fs::join(paths.config, "plugins.json"));
    reg.load();
    McpManager mcp;
    mcp.load(fs::join(paths.config, "mcp_servers.json"));

    if (sub == "list") {
        std::printf("Installed plugins (%zu):\n", reg.plugins().size());
        for (const auto& p : reg.plugins()) {
            std::printf("- %s [%s | %s] %s | skills=%zu mcp=%zu%s\n", p.id.c_str(), p.format.c_str(),
                        p.enabled ? "enabled" : "disabled", p.repo.c_str(), p.skills.size(), p.mcp_servers.size(),
                        p.bridge_ps1.empty() ? "" : " | bridge-script");
        }
        return 0;
    }
    if (sub == "install") {
        const std::string target = a.positional.size() >= 2 ? a.positional[1] : a.file;
        if (target.empty()) {
            std::fprintf(stderr, "usage: tegranova plugin install <github_url_or_owner/repo> [--root DIR]\n");
            return 2;
        }
        Credentials creds;
        creds.load(fs::join(paths.config, "credentials.json"));
        auto http = make_http_transport();
        auto rep = install_github_plugin(paths, *http, creds, target, &reg, &mcp, nullptr, true);
        if (!rep.ok()) {
            std::fprintf(stderr, "error: %s\n", rep.status.message.c_str());
            return 1;
        }
        std::printf("%s\n", rep->summary.c_str());
        return 0;
    }
    if (sub == "remove" || sub == "enable" || sub == "disable") {
        if (a.positional.size() < 2) {
            std::fprintf(stderr, "usage: tegranova plugin %s <plugin_id> [--root DIR]\n", sub.c_str());
            return 2;
        }
        const std::string& id = a.positional[1];
        Status st = Status::success();
        if (sub == "remove") st = reg.remove(id, &mcp, true);
        else {
            st = reg.set_enabled(id, sub == "enable");
            if (st.ok()) st = reg.save();
        }
        if (!st.ok()) {
            std::fprintf(stderr, "error: %s\n", st.message.c_str());
            return 1;
        }
        std::printf("ok: plugin %s -> %s\n", id.c_str(), sub.c_str());
        return 0;
    }
    std::fprintf(stderr, "unknown plugin subcommand '%s'\n", sub.c_str());
    return 2;
}

int cmd_cloud_models(const Args& a) {
    const std::string pid = a.provider.empty() ? "nim" : a.provider;
    const auto* provider = find_cloud_provider(pid);
    if (!provider) {
        std::fprintf(stderr, "Unknown provider '%s'. Use nim (nvidia), kilo, groq, openrouter, openai, tryflama.\n",
                     pid.c_str());
        return 1;
    }
    std::printf("Provider: %s (%s)\n", cloud_provider_display_name(provider->id).c_str(), provider->endpoint);
    const char* key = *provider->key_env ? std::getenv(provider->key_env) : nullptr;
    if (key && *key) {
        auto http = make_http_transport();
        auto live = fetch_cloud_models(*http, *provider, key);
        if (live.ok() && !live->empty()) {
            std::printf("Live /models (%zu):\n", live->size());
            for (const auto& m : *live) std::printf("- %s\n", m.c_str());
            return 0;
        }
    }
    const auto presets = cloud_provider_presets(provider->id);
    std::printf("Built-in model presets (%zu):\n", presets.size());
    for (const auto& m : presets) std::printf("- %s\n", m.c_str());
    return 0;
}

int cmd_preflight(const Args& a) {
    auto platform = create_platform();
    const HardwareProfile hw = platform->detect();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    paths.ensure_all();
    std::unique_ptr<HttpTransport> http;
    if (a.online) http = make_http_transport();
    const PreflightReport rep = run_preflight_selftest(hw, paths, http.get(), a.online);
    if (a.json || a.stats_json) {
        std::printf("%s\n", rep.to_json().dump(2).c_str());
    } else {
        std::printf("%s", rep.to_text().c_str());
    }
    return rep.has_fail() ? 1 : 0;
}

int cmd_cache_prune(const Args& a) {
    auto platform = create_platform();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    paths.ensure_all();
    const size_t removed = prune_cache_dir(paths.cache, 64ull * 1024 * 1024);
    std::printf("Pruned %zu cache file(s) in %s\n", removed, paths.cache.c_str());
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }
    if (const char* lvl = std::getenv("TN_LOG_LEVEL")) {
        int v = std::atoi(lvl);
        Log::instance().set_level(static_cast<LogLevel>(v));
    }
    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help" || cmd == "version") {
        usage();
        return 0;
    }
    if (cmd == "hash") {
        Args a;
        parse_args(argc, argv, 2, a);
        return cmd_hash(a);
    }
    Args a;
    if (!parse_args(argc, argv, 2, a)) {
        usage();
        return 1;
    }
    if (cmd == "info") return cmd_info();
    if (cmd == "tnx") {
        const std::string mode = a.positional.empty() ? std::string("inspect") : a.positional[0];
        return cmd_tnx(a, mode);
    }
    if (cmd == "inspect") return cmd_inspect(a);
    if (cmd == "models") return cmd_models(a);
    if (cmd == "library") return cmd_library(a);
    if (cmd == "tokenize") return cmd_tokenize(a);
    if (cmd == "run") return cmd_run(a);
    if (cmd == "smoke") return cmd_smoke(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "chat") return cmd_chat(a);
    if (cmd == "cloud-chat") return cmd_cloud_chat(a);
    if (cmd == "cloud-models") return cmd_cloud_models(a);
    if (cmd == "sandbox") {
        const auto size = fs::file_size(a.file);
        if (size == 0 || size > kSandboxSourceBytes) {
            std::fprintf(stderr, "Select a Lua workspace of 1 byte to 8 KiB.\n");
            return 1;
        }
        const auto text = fs::read_file(a.file);
        const auto output = text.ok() ? run_sandbox(*text) : Result<std::string>::failure(text.status);
        if (!output.ok()) {
            std::fprintf(stderr, "%s\n", output.status.message.c_str());
            return 1;
        }
        std::fputs(output->c_str(), stdout);
        return 0;
    }
    if (cmd == "compat") return cmd_compat(a);
    if (cmd == "diag") return cmd_diag(a);
    if (cmd == "ui") return cmd_ui(a);
    if (cmd == "pdf") return cmd_pdf(a);
    if (cmd == "image-local") return cmd_image_local(a);
    if (cmd == "video-local") return cmd_video_local(a);
    if (cmd == "cinema") return cmd_cinema(a);
    if (cmd == "audio-local") return cmd_audio_local(a);
    if (cmd == "mcp") return cmd_mcp(a);
    if (cmd == "plugin") return cmd_plugin(a);
    if (cmd == "preflight") return cmd_preflight(a);
    if (cmd == "cache-prune") return cmd_cache_prune(a);
    if (cmd == "rag") return cmd_rag(a);
    if (cmd == "workflow") return cmd_workflow(a);
    if (cmd == "compile") return cmd_compile(a);
    if (cmd == "hybrid-plan") return cmd_hybrid_plan(a);
    if (cmd == "render-file") return cmd_render_file(a);
    if (cmd == "tool") return cmd_tool(a);
    if (cmd == "autotune") return cmd_autotune(a);
    if (cmd == "dev") return cmd_dev(a);
    if (cmd == "serve") return cmd_serve(a);
    if (cmd == "selftest") return cmd_selftest(a);
    std::fprintf(stderr, "unknown command '%s'\n\n", cmd.c_str());
    usage();
    return 1;
}
