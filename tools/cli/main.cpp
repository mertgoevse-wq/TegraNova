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
#include "tn/backend.hpp"
#include "tn/benchmark.hpp"
#include "tn/compat.hpp"
#include "tn/cloud_chat.hpp"
#include "tn/config.hpp"
#include "tn/diag.hpp"
#include "tn/download.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/hub.hpp"
#include "tn/http.hpp"
#include "tn/json.hpp"
#include "tn/log.hpp"
#include "tn/memory.hpp"
#include "tn/platform.hpp"
#include "tn/quant.hpp"
#include "tn/sha256.hpp"
#include "tn/smoke_test.hpp"
#include "tn/ui.hpp"
#include "tn/version.hpp"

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
    int port = 11434;
    int width = 1280;
    int height = 720;
    std::string token;
    std::string screen;
    std::string theme;
    std::string lang;
    std::string query;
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
        else if (s == "--query") a.query = a.next(i, argc, argv, ok);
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
        "  inspect -m FILE             print model metadata as JSON\n"
        "  tokenize -m FILE -p TEXT    show token ids (compare with llama-tokenize)\n"
        "  compat -m FILE              hardware compatibility verdict\n"
        "  run -m FILE -p TEXT         generate text (real CPU inference)\n"
        "  smoke -m FILE [--register]  post-download smoke test against the recorded reference\n"
        "  chat -m FILE                interactive chat session\n"
        "  cloud-chat --provider ID    chat via kilo, nim, groq, openrouter, tryflama, ollama or local-api\n"
        "    [-m ID] [-p TEXT]         model override and optional single prompt\n"
        "  bench -m FILE               prompt/generation throughput benchmark\n"
        "  serve -m FILE [--port N]    local Ollama-compatible API (loopback, opt-in)\n"
        "  hash FILE                   SHA-256 of a file\n"
        "  ui --out FILE [--screen S]  render a UI screenshot of the native shell\n"
        "  selftest                    run internal kernel checks\n\n"
        "Common options:\n"
        "  -n/--max-tokens N, -c/--ctx N, -t/--threads N, --temp T, --top-p P,\n"
        "  --top-k K, --repeat-penalty R, --seed S, --no-chat, --stats,\n"
        "  --lora FILE [--lora-strength F]  apply a CPU LoRA adapter\n\n"
        "Environment: TN_DATA_DIR, TN_CONFIG_DIR, TN_LOG_LEVEL\n",
        kVersionString);
}

int cmd_cloud_chat(const Args& a) {
    const auto* provider = find_cloud_provider(a.provider);
    if (!provider) {
        std::fprintf(stderr, "Choose --provider kilo, nim, groq, openrouter, tryflama, ollama or local-api.\n");
        return 1;
    }
    const std::string model = a.model.empty() ? provider->default_model : a.model;
    const char* key = *provider->key_env ? std::getenv(provider->key_env) : nullptr;
    auto transport = make_http_transport();
    std::fprintf(stderr, "%s handles this chat (%s).\n", provider->id, model.c_str());
    std::vector<ChatMessage> messages;
    auto turn = [&](const std::string& prompt) {
        messages.push_back({"user", prompt});
        auto result = cloud_chat(*transport, *provider, model, key ? key : "", messages, a.max_tokens);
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

int cmd_run(const Args& a) {
    if (a.model.empty()) {
        std::fprintf(stderr, "error: --model is required\n");
        return 2;
    }
    if (a.prompt.empty()) {
        std::fprintf(stderr, "error: --prompt is required\n");
        return 2;
    }
    Engine::Options opts;
    opts.lora_path = a.lora;
    opts.lora_strength = static_cast<float>(a.lora_strength);
    opts.n_ctx = a.ctx;
    opts.n_threads = a.threads;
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

bool is_general_catalog_model(std::string id) {
    std::transform(id.begin(), id.end(), id.begin(), [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    for (const char* marker : {"abliterated", "jailbroken", "uncensored", "nsfw"})
        if (id.find(marker) != std::string::npos) return false;
    return true;
}

int cmd_library(const Args& a) {
    auto transport = make_http_transport();
    auto error = [](const Status& status) {
        std::fprintf(stderr, "%s\n", status.message.c_str());
        return 1;
    };
    if (!transport->supports_tls())
        return error(Status(Code::Unsupported, "Model catalogs require a TLS-enabled build."));
    if (!a.provider.empty() && a.provider != "hf")
        return error(Status(Code::InvalidArgument, "The model library supports Hugging Face."));
    if (a.install && (a.file.empty() || a.model.empty()))
        return error(Status(Code::InvalidArgument, "Installation requires a repository ID and --file."));

    HuggingFaceClient client(*transport, "https://huggingface.co", "");
    if (a.model.empty()) {
        HubFilters filters;
        filters.search = a.query;
        if (!a.adapter) filters.task = a.image_models ? "text-to-image" : "text-generation";
        auto page = client.search(filters);
        if (!page.ok()) return error(page.status);
        for (const auto& model : page->models)
            if (is_general_catalog_model(model.id)) std::printf("%s  %s\n", model.id.c_str(), model.pipeline_tag.c_str());
        return 0;
    }
    if (a.model.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_./") !=
            std::string::npos || a.model.find("..") != std::string::npos ||
        std::count(a.model.begin(), a.model.end(), '/') != 1 || a.model.front() == '/' || a.model.back() == '/')
        return error(Status(Code::InvalidArgument, "Expected a Hugging Face owner/repository ID."));
    if (!is_general_catalog_model(a.model))
        return error(Status(Code::Permission, "Choose a general-purpose model in the library."));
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

// Approximate parameter hint from a repo name ("~135M"); display only.
std::string param_hint(const std::string& id) {
    for (size_t i = 0; i + 1 < id.size(); ++i) {
        if (id[i] < '0' || id[i] > '9') continue;
        size_t j = i;
        while (j < id.size() && ((id[j] >= '0' && id[j] <= '9') || id[j] == '.')) ++j;
        if (j < id.size() && (id[j] == 'M' || id[j] == 'B') && j + 1 < id.size() &&
            !std::isalnum(static_cast<unsigned char>(id[j + 1]))) {
            return "~" + id.substr(i, j - i + 1);
        }
    }
    return "—";
}

int cmd_ui(const Args& a) {
    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    const Paths paths = Paths::from_root(a.root.empty() ? platform->data_dir() : a.root);
    Settings settings;
    settings.load(fs::join(paths.config, "settings.json"));
    if (!a.theme.empty()) settings.theme = a.theme;
    if (a.lang == "de") settings.language = "de";
    if (a.lang == "en") settings.language = "en";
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
    in.lang = settings.language == "de" ? Lang::De : Lang::En;
    in.docked = a.docked;
    in.chat_prompt = a.prompt;
    in.max_tokens = a.max_tokens;
    if (!a.screen.empty() && !screen_from_slug(a.screen, &in.screen)) {
        std::fprintf(stderr, "error: unknown screen '%s'\n", a.screen.c_str());
        return 2;
    }
    UiState state = build_ui_state(in);

    if (a.online) {
        auto transport = make_http_transport();
        Credentials creds;
        creds.load(fs::join(paths.config, "credentials.json"));
        const std::string query = a.query.empty() ? "smollm2" : a.query;
        if (state.screen == Screen::Civitai) {
            CivitaiClient client(*transport, settings.civitai_endpoint, creds.civitai_token);
            CivitaiFilters f;
            f.query = query;
            f.limit = 8;
            auto found = client.search(f);
            if (found.ok()) {
                for (const auto& m : *found) {
                    UiHubRow row;
                    row.id = m.name;
                    row.meta = m.type + " · " + m.creator + " · " + std::to_string(m.downloads) + " downloads";
                    row.badge = m.versions.empty() ? "no versions" : m.versions.front().base_model;
                    row.badge_level = 5;
                    row.size_text = m.versions.empty() || m.versions.front().files.empty()
                                        ? "—"
                                        : std::to_string(m.versions.front().files.front().size_bytes / 1048576) + " MB";
                    row.license = m.nsfw ? "NSFW" : "public";
                    state.civitai_results.push_back(std::move(row));
                }
                state.online = true;
            } else {
                state.notice = found.status.message;
                state.notice_tone = "warn";
            }
        } else {
            HuggingFaceClient client(*transport, settings.hf_endpoint, creds.hf_token);
            HubFilters f;
            f.search = query;
            f.limit = 8;
            f.task = "text-generation";
            auto found = client.search(f);
            if (found.ok()) {
                for (const auto& m : found->models) {
                    UiHubRow row;
                    row.id = m.id;
                    row.meta = std::to_string(m.downloads) + " downloads · " + std::to_string(m.likes) + " likes · " +
                               m.last_modified.substr(0, 10);
                    row.badge = m.gated == "false" ? "open" : "gated";
                    row.badge_level = m.gated == "false" ? 2 : 3;
                    row.size_text = param_hint(m.id);
                    row.license = m.license.empty() ? "unknown" : m.license;
                    state.hf_results.push_back(std::move(row));
                }
                state.online = true;
                state.hub_query = query;
            } else {
                state.notice = found.status.message;
                state.notice_tone = "warn";
            }
        }
    }

    const std::string out = a.out.empty() ? "ui.png" : a.out;
    if (a.all_screens) {
        fs::ensure_dirs(out);
        auto screens = visible_screens(state);
        screens.push_back(Screen::Diagnostics);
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
        return 0;
    }
    std::string error;
    if (!render_ui_png(state, a.width, a.height, out, &error)) {
        std::fprintf(stderr, "error: %s\n", error.c_str());
        return 1;
    }
    std::printf("rendered %s (%dx%d, screen=%s, lang=%s, theme=%s)\n", out.c_str(), a.width, a.height,
                screen_slug(state.screen), state.lang == Lang::De ? "de" : "en", state.theme_name.c_str());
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
    ApiDependencies deps;
    deps.engine = engine.get();
    deps.downloads = &downloads;
    deps.hf = &hf;
    ApiServer server(cfg, deps);
    Status st = server.start();
    if (!st.ok()) {
        std::fprintf(stderr, "error: %s\n", st.message.c_str());
        return 1;
    }
    std::printf("TegraNova API on http://%s:%u\n", cfg.lan ? "0.0.0.0" : "127.0.0.1", server.port());
    if (cfg.require_token) std::printf("bearer token: %s\n", server.token().c_str());
    else std::printf("warning: authentication disabled (loopback only)\n");
    std::printf("Endpoints: /api/version /api/tags /api/show /api/generate /api/chat /api/ps /api/pull /api/delete\n");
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
    if (cmd == "inspect") return cmd_inspect(a);
    if (cmd == "models") return cmd_models(a);
    if (cmd == "library") return cmd_library(a);
    if (cmd == "tokenize") return cmd_tokenize(a);
    if (cmd == "run") return cmd_run(a);
    if (cmd == "smoke") return cmd_smoke(a);
    if (cmd == "bench") return cmd_bench(a);
    if (cmd == "chat") return cmd_chat(a);
    if (cmd == "cloud-chat") return cmd_cloud_chat(a);
    if (cmd == "compat") return cmd_compat(a);
    if (cmd == "diag") return cmd_diag(a);
    if (cmd == "ui") return cmd_ui(a);
    if (cmd == "serve") return cmd_serve(a);
    if (cmd == "selftest") return cmd_selftest(a);
    std::fprintf(stderr, "unknown command '%s'\n\n", cmd.c_str());
    usage();
    return 1;
}
