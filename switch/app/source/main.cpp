// TegraNova AI Studio - native Nintendo Switch application (M0/M1/M2 shell).
//
// The UI is rendered by the portable software rasterizer into the libnx
// framebuffer (linear shadow buffer), which keeps the console path independent
// of any GPU driver. Inference runs on the CPU engine with the same code the
// host tests exercise.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <switch.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "tn/api.hpp"
#include "tn/benchmark.hpp"
#include "tn/chat.hpp"
#include "tn/chat_history.hpp"
#include "tn/cloud_chat.hpp"
#include "tn/compat.hpp"
#include "tn/config.hpp"
#include "tn/diag.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/http.hpp"
#include "tn/hub_search.hpp"
#include "tn/json.hpp"
#include "tn/library.hpp"
#include "tn/log.hpp"
#include "tn/platform.hpp"
#include "tn/sandbox.hpp"
#include "tn/smoke_test.hpp"
#include "tn/studio_image.hpp"
#include "tn/ui.hpp"
#include "tn/version.hpp"
#include "gpu_probe.hpp"

namespace {

using namespace tn;

constexpr int kWidth = 1280;
constexpr int kHeight = 720;

Framebuffer g_fb;
bool g_fb_ready = false;
bool g_frame_presented = false;
PadState g_pad;
Font g_font;
std::unique_ptr<Engine> g_engine;
UiState g_state;
Screen g_screen = Screen::Dashboard;
int g_selected_model = 0;
bool g_models_scanned = false;
std::vector<std::string> g_model_paths;
std::vector<UiChatMessage> g_chat;
ChatSession g_session;
std::vector<std::string> g_chat_files;
std::vector<std::string> g_lora_files;
size_t g_lora_selection = 0;
float g_chat_scroll = 0;
std::vector<std::string> g_templates;
size_t g_template_selection = 0;
bool g_generating = false;
size_t g_cloud_selection = 0;
std::string g_cloud_model = studio_cloud_provider(0).default_model;
std::vector<UiChatMessage> g_cloud_messages;
float g_cloud_scroll = 0;
std::vector<std::string> g_images;
size_t g_image_selection = 0;
std::unique_ptr<StudioRaster> g_image_preview;
const HardwareProfile* g_hw = nullptr;
const Paths* g_paths = nullptr;
const Settings* g_settings = nullptr;
// Hub search results survive refresh_state(), which rebuilds g_state from scratch.
std::vector<UiHubRow> g_hf_rows;
std::vector<UiHubRow> g_civitai_rows;
std::string g_hf_query;
std::string g_civitai_query;
bool g_hub_online = false;
std::vector<LibraryFile> g_library_files;
std::string g_library_title;
bool g_library_open = false;
bool g_show_starters = true;
std::unique_ptr<HttpTransport> g_download_transport;
std::unique_ptr<DownloadManager> g_downloads;
std::string g_sandbox_source = "for i = 1, 5 do print(i, i * i) end";
std::string g_sandbox_output;
// Local API. Poll-driven: it is served from the UI loop, so the console spawns no thread.
std::unique_ptr<ApiServer> g_api;

void blit(Canvas& canvas, u32 stride) {
    auto* dst = static_cast<uint8_t*>(framebufferBegin(&g_fb, &stride));
    if (!dst) return;
    const int w = canvas.width() < kWidth ? canvas.width() : kWidth;
    for (int y = 0; y < canvas.height() && y < kHeight; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * stride, canvas.pixels().data() + static_cast<size_t>(y) * w * 4,
                    static_cast<size_t>(w) * 4);
    }
    framebufferEnd(&g_fb);
    if (!g_frame_presented) {
        g_frame_presented = true;
        TN_INFO("display", "First frame presented");
    }
}

void draw_frame(Canvas& canvas) {
    g_state.screen = g_screen;
    render_ui_canvas(g_state, g_font, canvas);
    if (g_screen == Screen::Chat) g_chat_scroll = g_state.chat_scroll;
    if (g_screen == Screen::Cloud) g_cloud_scroll = g_state.cloud_scroll;
    u32 stride = 0;
    blit(canvas, stride);
}

bool init_framebuffer() {
    const ::Result created = framebufferCreate(&g_fb, nwindowGetDefault(), kWidth, kHeight,
                                                 PIXEL_FORMAT_RGBA_8888, 2);
    if (R_FAILED(created)) {
        TN_ERROR("display", "framebufferCreate failed: 0x%08x", created);
        return false;
    }
    const ::Result linear = framebufferMakeLinear(&g_fb);
    if (R_FAILED(linear)) {
        TN_ERROR("display", "framebufferMakeLinear failed: 0x%08x", linear);
        framebufferClose(&g_fb);
        return false;
    }
    g_fb_ready = true;
    return true;
}

std::string ask_text(const std::string& guide, const std::string& draft = "", bool multiline = false) {
    SwkbdConfig kbd;
    const ::Result opened = swkbdCreate(&kbd, 0);
    if (R_FAILED(opened)) {
        TN_WARN("keyboard", "swkbdCreate failed: 0x%08x", opened);
        g_state.notice = "The system keyboard could not open.";
        g_state.notice_tone = "warn";
        return {};
    }
    swkbdConfigMakePresetDefault(&kbd);
    swkbdConfigSetGuideText(&kbd, guide.c_str());
    if (!draft.empty()) swkbdConfigSetInitialText(&kbd, draft.c_str());
    swkbdConfigSetReturnButtonFlag(&kbd, multiline);
    swkbdConfigSetStringLenMax(&kbd, multiline ? 2000 : 512);
    char out[kSandboxSourceBytes + 1] = {0};
    const ::Result rc = swkbdShow(&kbd, out, sizeof(out));
    swkbdClose(&kbd);
    if (R_FAILED(rc)) TN_DEBUG("keyboard", "Keyboard dismissed: 0x%08x", rc);
    return R_SUCCEEDED(rc) ? std::string(out) : std::string();
}

void load_settings(Settings* settings, const Paths& paths) {
    const auto loaded = settings->load(fs::join(paths.config, "settings.json"));
    if (!loaded.ok()) TN_WARN("settings", "Load failed (%s)", code_name(loaded.code));
}

void save_settings(const Settings& settings, const Paths& paths) {
    const auto saved = settings.save(fs::join(paths.config, "settings.json"));
    if (!saved.ok()) TN_ERROR("settings", "Save failed (%s)", code_name(saved.code));
}

void refresh_state(const HardwareProfile& hw, const Paths& paths, const Settings& settings) {
    UiStateInput in;
    in.hw = &hw;
    in.paths = &paths;
    in.settings = &settings;
    in.engine = g_engine.get();
    in.api_running = g_api != nullptr;
    if (g_models_scanned) in.installed_models = &g_state.models;
    in.screen = g_screen;
    in.lang = parse_language(settings.language);
    in.docked = hw.mode == OperatingMode::Docked;
    const std::string selected = g_model_paths.empty()
                                     ? std::string()
                                     : fs::join(fs::join(paths.models, "llm"), fs::basename(
                                           g_model_paths[static_cast<size_t>(g_selected_model % g_model_paths.size())]));
    const std::string notice_before = g_state.notice;
    const std::string tone_before = g_state.notice_tone;
    const std::string notice_seen_before = g_state.notice_seen;
    const uint64_t notice_since_before = g_state.notice_since_ns;
    const int setup_page = g_state.setup_page;
    const size_t library_selection = g_state.library_selection;
    g_state = build_ui_state(in);
    g_state.can_exit = true;
    g_state.hf_results = g_show_starters ? library_starters(hw, settings.context) : g_hf_rows;
    g_state.civitai_results = g_civitai_rows;
    g_state.hub_query = g_screen == Screen::Civitai ? g_civitai_query : g_show_starters ? "" : g_hf_query;
    g_state.online = g_hub_online;
    g_state.setup_page = setup_page;
    g_state.hub_files_open = g_library_open;
    g_state.hub_title = g_library_title;
    g_state.library_selection = library_selection;
    for (const auto& file : g_library_files) {
        const auto text = file.kind == LibraryKind::Text;
        const auto note = text ? "Memory and architecture checked after download" : "Image asset for desktop workflows";
        const auto size = std::to_string(file.bytes / (1024 * 1024)) + " MiB";
        g_state.hub_files.push_back({file.name, note, text ? "GGUF" : "Safetensors", 1, size, "", {}, {}});
    }
    if (g_downloads) {
        g_state.downloads.clear();
        const auto& tasks = g_downloads->tasks();
        for (auto it = tasks.rbegin(); it != tasks.rend(); ++it) {
            const auto& task = *it;
            const auto bytes = task.state == DownloadState::Completed ? task.bytes_done :
                               fs::file_size(DownloadManager::part_path(task.dest_path));
            g_state.downloads.push_back({task.display_name, task.error, bytes,
                                         task.expected_bytes, 0, download_state_name(task.state)});
        }
    }
    g_state.sandbox_source = g_sandbox_source;
    g_state.sandbox_output = g_sandbox_output;
    g_state.cloud_provider = studio_cloud_provider(g_cloud_selection).id;
    g_state.cloud_model = g_cloud_model;
    g_state.cloud_chat = g_cloud_messages;
    g_state.cloud_scroll = g_cloud_scroll;
    g_state.image_preview = g_image_preview.get();
    g_state.image_count = g_images.size();
    g_state.image_index = g_image_selection;
    if (!g_images.empty()) g_state.image_filename = g_images[g_image_selection];
    g_models_scanned = true;
    if (!notice_before.empty()) {
        g_state.notice = notice_before;
        g_state.notice_tone = tone_before;
        // Keep the TTL running across the rebuild; otherwise every input would
        // restart the seven-second countdown.
        g_state.notice_seen = notice_seen_before;
        g_state.notice_since_ns = notice_since_before;
    }
    if (!selected.empty() && !g_engine) g_state.model_name = fs::basename(selected);
    // build_ui_state() cannot know about the device session or the list cursor,
    // so re-apply them here; otherwise every refresh wipes the conversation.
    // The transient notice is also lost by the rebuild, and that is what shows
    // selection and benchmark results, so carry it across explicitly.
    g_state.chat = g_chat;
    g_state.chat_title = g_session.title();
    g_state.chat_archived = g_chat_files.size();
    g_state.chat_scroll = g_chat_scroll;
    g_state.lora_files = g_lora_files;
    g_state.lora_selection = g_lora_selection;
    g_state.prompt_templates = g_templates;
    g_state.template_selection = g_template_selection;
    if (g_engine) g_state.active_lora = g_engine->info().lora_name;
    g_state.selection = g_selected_model;
    if (g_generating) {
        g_state.notice = "generating... B cancels";
        g_state.notice_tone = "info";
    }
}

// The token is written before the listener opens, so a client never holds a token
// that the next start would replace. A corrupt credentials.json is an error: treating
// it as empty would overwrite the Hub tokens on save.
Status api_start(const Paths& paths, const Settings& settings) {
    const std::string path = fs::join(paths.config, "credentials.json");
    Credentials creds;
    const Status loaded = creds.load(path);
    if (!loaded.ok()) return loaded;
    if (creds.api_token.empty()) {
        creds.api_token = ApiServer::generate_token();
        fs::ensure_dirs(paths.config);
        const Status saved = creds.save(path);
        if (!saved.ok()) return saved;
    }
    ApiConfig config;
    config.port = settings.api_port;
    config.lan = settings.api_lan;
    config.require_token = settings.api_token_required;
    config.token = creds.api_token;
    config.data_root = paths.models;
    config.poll_driven = true;
    ApiDependencies deps;
    deps.engine = g_engine.get();
    auto server = std::make_unique<ApiServer>(config, deps);
    const Status started = server->start();
    if (!started.ok()) return started;
    g_api = std::move(server);
    return Status::success();
}

void api_stop() {
    if (g_api) g_api->stop();
    g_api.reset();
}

void api_toggle(const Paths& paths, Settings& settings) {
    if (g_api) {
        api_stop();
        settings.api_enabled = false;
        g_state.notice = "API server stopped.";
        g_state.notice_tone = "info";
    } else {
        const Status started = api_start(paths, settings);
        settings.api_enabled = started.ok();
        g_state.notice = started.ok() ? "API on port " + std::to_string(settings.api_port) +
                                            ". Token: credentials.json."
                                      : "API not started: " + started.message;
        g_state.notice_tone = started.ok() ? "success" : "danger";
    }
    save_settings(settings, paths);
}

void api_toggle_lan(const Paths& paths, Settings& settings) {
    if (g_api) {
        g_state.notice = "Stop the API before changing LAN access.";
        g_state.notice_tone = "warn";
        return;
    }
    settings.api_lan = !settings.api_lan;
    if (settings.api_lan) settings.api_token_required = true;
    save_settings(settings, paths);
    g_state.notice = settings.api_lan ? "LAN access on: all interfaces, token required." : "LAN access off: loopback only.";
    g_state.notice_tone = settings.api_lan ? "warn" : "info";
}

// Called every frame. The engine pointer is passed on each call because load and
// unload paths replace g_engine in several places.
void api_service() {
    if (!g_api) return;
    g_api->set_engine(g_engine.get());
    g_api->poll(0);
}

void scan_models(const Paths& paths) {
    g_models_scanned = false;
    g_model_paths.clear();
    auto files = fs::list_dir(fs::join(paths.models, "llm"));
    if (!files.ok()) return;
    for (const auto& name : *files) {
        if (fs::extension(name) == "gguf") g_model_paths.push_back(fs::join(fs::join(paths.models, "llm"), name));
    }
    if (g_selected_model >= static_cast<int>(g_model_paths.size())) g_selected_model = 0;
    // Prefer the model that was last loaded, not index 0.
    if (g_settings && !g_settings->last_model.empty()) {
        const std::string last = fs::basename(g_settings->last_model);
        for (size_t i = 0; i < g_model_paths.size(); ++i) {
            if (fs::basename(g_model_paths[i]) == last) {
                g_selected_model = static_cast<int>(i);
                break;
            }
        }
    }
}

// Persist a measured run in the same schema the host `bench` command writes so
// the Benchmark Center has something to show after a console run.
void record_benchmark(const Paths& paths, const Engine& engine, const GenerationStats& stats, double load_s) {
    Json run = Json::object();
    run["model"] = engine.info().name;
    run["path"] = engine.info().path;
    run["arch"] = engine.info().arch;
    run["quantization"] = engine.info().quantization;
    run["quant"] = engine.info().quantization;
    run["threads"] = static_cast<int64_t>(engine.thread_count());
    run["ctx"] = static_cast<int64_t>(engine.n_ctx());
    run["load_time_s"] = load_s;
    run["prompt_tokens"] = static_cast<int64_t>(stats.prompt_tokens);
    run["generated_tokens"] = static_cast<int64_t>(stats.generated_tokens);
    run["pp_tps"] = stats.prompt_tokens_per_s();
    run["tg_tps"] = stats.gen_tokens_per_s();
    run["peak_memory_bytes"] = static_cast<uint64_t>(stats.peak_memory_bytes);
    run["backend"] = "CPU";
    run["host"] = "Nintendo Switch (reported by the app)";
    run["note"] = "device benchmark";
    run["timestamp"] = Clock::iso8601_now();
    run["version"] = kVersionString;
    record_benchmark_run(paths, run);
}

void show_chat(ChatSession session) {
    g_session = std::move(session);
    g_chat_scroll = 0;
    g_chat.clear();
    for (const auto& entry : g_session.history()) {
        if (entry.role == "user" || entry.role == "assistant")
            g_chat.push_back({entry.role, entry.content, ""});
    }
}

void save_chat(const Paths& paths) {
    const ChatArchive archive(paths.chats);
    const auto status = archive.save(g_session);
    if (!status.ok()) {
        TN_ERROR("chat", "Archive save failed (%s)", code_name(status.code));
        g_state.notice = status.message;
        g_state.notice_tone = "danger";
    }
    auto files = archive.list();
    if (files.ok()) g_chat_files = std::move(*files);
}

void send_message(const Paths& paths, const std::string& text) {
    if (text.empty()) return;
    if (g_engine) g_session.set_model_path(g_engine->info().path);
    g_session.add("user", text);
    g_chat.push_back({"user", text, ""});
    g_chat_scroll = 0;
    save_chat(paths);
    if (!g_engine && g_state.notice_tone != "danger") {
        g_state.notice = "Message saved. Load a model to generate a reply.";
        g_state.notice_tone = "info";
    }
}

void browse_chats(const Paths& paths, bool older) {
    if (g_chat_files.empty()) return;
    const auto current = std::find(g_chat_files.begin(), g_chat_files.end(), g_session.id() + ".json");
    const auto count = g_chat_files.size();
    const auto index = current == g_chat_files.end() ? 0u :
        (static_cast<size_t>(current - g_chat_files.begin()) + (older ? 1 : count - 1)) % count;
    auto opened = ChatArchive(paths.chats).open(g_chat_files[index]);
    if (opened.ok()) {
        show_chat(std::move(*opened));
        save_chat(paths);
    } else {
        g_state.notice = opened.status.message;
        g_state.notice_tone = "danger";
    }
}

void scan_loras(const Paths& paths) {
    auto files = fs::list_dir(fs::join(paths.loras, "llm"));
    if (!files.ok()) return;
    for (const auto& file : *files)
        if (fs::extension(file) == "gguf") g_lora_files.push_back(file);
}

void select_lora(const HardwareProfile& hw, const Paths& paths, const Settings& settings) {
    if (!g_engine || g_lora_files.empty()) {
        g_state.notice = g_engine ? "Copy a GGUF adapter to loras/llm" : "Load a base model in Models first";
        g_state.notice_tone = "warn";
        return;
    }
    const auto base = g_engine->info().path;
    Engine::Options opts;
    opts.n_ctx = g_engine->n_ctx();
    opts.n_threads = settings.threads;
    const auto adapter = fs::join(fs::join(paths.loras, "llm"), g_lora_files[g_lora_selection]);
    if (g_engine->info().lora_path != adapter) {
        opts.lora_path = adapter;
        const auto size = fs::file_size(adapter);
        if (!size || size > usable_model_memory(hw) / 4) {
            g_state.notice = "Adapter file is missing or exceeds the load budget";
            g_state.notice_tone = "danger";
            return;
        }
    }
    // Application-mode memory is shared. Release the old engine before loading the replacement.
    g_engine.reset();
    auto loaded = Engine::load(base, opts, &hw);
    if (!loaded.ok()) {
        g_state.notice = loaded.status.message;
        g_state.notice_tone = "danger";
        opts.lora_path.clear();
        auto fallback = Engine::load(base, opts, &hw);
        if (fallback.ok()) g_engine = std::move(*fallback);
        return;
    }
    g_engine = std::move(*loaded);
    g_state.notice = opts.lora_path.empty() ? "Base model restored" : "Loaded " + g_engine->info().lora_name;
    g_state.notice_tone = "success";
}

// Fixed self-test that every freshly loaded model must pass before chat can use it.
// The engine is already resident, so no second copy of the model is loaded.
// The first run on a file stores its output as the reference; later runs compare against it.
bool run_self_test(const Paths& paths, const std::string& path, Engine& engine, const std::string& lang,
                   std::string& message, bool& tone_ok) {
    SmokeOptions opts;
    opts.timeout_s = 120.0;  // A53/A57 are slow; a 16-token greedy run must still finish
    opts.record_observed = true;
    SmokeReport report;
    const Status st = run_smoke_test_loaded(engine, path, paths.root, opts, report);
    const bool de = lang == "de";
    tone_ok = false;
    if (!st.ok() || !report.all_passed()) {
        const std::string why = report.outcomes.empty() ? st.message : report.outcomes.front().error_message;
        message = de ? "Selbsttest fehlgeschlagen, Modell nicht aktiviert: " + why
                     : "Self-test failed, model not activated: " + why;
        return false;
    }
    tone_ok = true;
    const bool recorded = !report.outcomes.empty() && report.outcomes.front().reference_recorded;
    if (recorded) {
        message = de ? "Selbsttest bestanden. Referenz beim ersten Lauf gespeichert (nur Selbstkonsistenz)."
                     : "Self-test passed. Reference stored on first run (self-consistency only).";
    } else {
        message = de ? "Selbsttest bestanden." : "Self-test passed.";
    }
    return true;
}

tn::Result<std::unique_ptr<Engine>> load_selected(const HardwareProfile& hw, const Paths& paths, const Settings& settings) {
    if (g_model_paths.empty())
        return tn::Result<std::unique_ptr<Engine>>::failure(Code::NotFound, "no models installed");
    const std::string& path = g_model_paths[static_cast<size_t>(g_selected_model % g_model_paths.size())];
    (void)paths;
    Engine::Options opts;
    opts.n_ctx = settings.context;
    opts.n_threads = settings.threads;  // 0 uses every core allowed by Horizon
    TN_INFO("engine", "Loading CPU model (%llu bytes, context %u)",
            static_cast<unsigned long long>(fs::file_size(path)), static_cast<unsigned>(opts.n_ctx));
    auto loaded = Engine::load(path, opts, &hw);
    if (!loaded.ok()) TN_ERROR("engine", "Model load failed (%s)", code_name(loaded.status.code));
    else TN_INFO("engine", "Model loaded");
    return loaded;
}

// Text fallback if the framebuffer is unavailable (e.g. applet restrictions).
int console_ui(const HardwareProfile& hw) {
    consoleInit(nullptr);
    std::printf("\x1b[2J");
    const DiagReport report = collect_diagnostics(hw);
    std::printf("%s %s - text mode fallback\n\n", kProductName, kVersionString);
    std::printf("%s\n", report.to_text().c_str());
    std::printf("\nFramebuffer unavailable; press + to exit.\n");
    consoleUpdate(nullptr);
    while (appletMainLoop()) {
        padUpdate(&g_pad);
        if (padGetButtonsDown(&g_pad) & HidNpadButton_Plus) break;
        consoleUpdate(nullptr);
    }
    consoleExit(nullptr);
    return 0;
}

void generate_reply(Canvas& canvas, const Paths& paths) {
    if (!g_engine) return;
    GenerationParams params;
    params.max_tokens = 160;
    params.temperature = 0.7f;
    params.top_p = 0.95f;
    params.repeat_penalty = 1.1f;
    // Trim history to what the context can hold, newest turns first. Without
    // this a long conversation eventually fails forever and the broken state is
    // even persisted to session.json.
    std::vector<ChatMessage> messages;
    messages.push_back({"system", kChatSystemPrompt});
    // A tiny context must not produce a request that cannot fit: shrink the
    // generation reserve first, then refuse with a clear message.
    if (params.max_tokens > static_cast<int32_t>(g_engine->n_ctx()) / 3) {
        params.max_tokens = static_cast<int32_t>(g_engine->n_ctx()) / 3;
    }
    int budget = static_cast<int>(g_engine->n_ctx()) - params.max_tokens - 4;
    std::vector<ChatMessage> history;
    for (const auto& m : g_chat)
        if (m.role == "user" || m.role == "assistant") history.push_back(ChatMessage{m.role, m.text});
    // Measure the *formatted* prompt, template wrappers included; the helper
    // keeps the newest message even when it has to truncate it.
    auto count_tokens = [&](const std::vector<ChatMessage>& candidate) {
        std::vector<ChatMessage> all;
        all.reserve(candidate.size() + 1);
        all.push_back(messages.front());
        all.insert(all.end(), candidate.begin(), candidate.end());
        return static_cast<int>(g_engine->tokenizer()
                                    .encode(g_engine->chat_template().format(all), true)
                                    .size());
    };
    bool dropped = false;
    const std::vector<ChatMessage> tail = trim_chat_history(history, count_tokens, budget, &dropped);
    if (tail.empty()) {
        TN_WARN("engine", "Insufficient chat context (budget %d tokens)", budget);
        g_state.notice = "Context window too small for this conversation - increase it in Settings";
        g_state.notice_tone = "danger";
        refresh_state(*g_hw, *g_paths, *g_settings);
        draw_frame(canvas);
        return;
    }
    messages.insert(messages.end(), tail.begin(), tail.end());
    const std::string prompt = g_engine->chat_template().format(messages);
    g_chat_scroll = 0;
    g_chat.push_back(UiChatMessage{"assistant", "", ""});
    g_generating = true;
    g_state.chat = g_chat;
    g_state.notice = dropped ? "Generating (older turns dropped)... B cancels" : "generating... B cancels";
    g_state.notice_tone = dropped ? "warn" : "info";
    draw_frame(canvas);
    uint64_t last_draw = 0;
    TN_INFO("engine", "Starting chat generation (up to %d tokens)", params.max_tokens);
    auto stats = g_engine->generate_text(
        prompt, params,
        [&](int32_t, const std::string& piece) {
            g_chat.back().text += piece;
            // Only touch the transcript while generating. Calling refresh_state()
            // here would rescan the SD card and inspect every GGUF per token.
            const uint64_t now = Clock::monotonic_ns();
            if (now - last_draw >= 200ull * 1000 * 1000) {
                last_draw = now;
                g_state.chat = g_chat;
                draw_frame(canvas);
            }
            return true;
        },
        true,
        [] {
            // Poll the pad while the engine is busy; the engine checks this
            // during prompt processing as well, so B works before token one.
            padUpdate(&g_pad);
            return !appletMainLoop() || (padGetButtonsDown(&g_pad) & HidNpadButton_B) != 0;
        });
    if (stats.ok() && !g_chat.back().text.empty()) g_session.add("assistant", g_chat.back().text);
    if (stats.ok() && stats->cancelled) {
        TN_INFO("engine", "Generation cancelled after %u tokens", stats->generated_tokens);
        if (g_chat.back().text.empty()) g_chat.back().text = "(cancelled)";
        g_chat.back().meta = "cancelled";
        char done[96];
        std::snprintf(done, sizeof(done), "Cancelled after %u tokens", stats->generated_tokens);
        g_state.notice = done;
        g_state.notice_tone = "warn";
    } else if (stats.ok()) {
        char meta[96];
        std::snprintf(meta, sizeof(meta), "%.1f tok/s - %u tokens", stats->gen_tokens_per_s(), stats->generated_tokens);
        g_chat.back().meta = meta;
        TN_INFO("engine", "generated %u tokens at %.2f tok/s", stats->generated_tokens, stats->gen_tokens_per_s());
        char done[96];
        std::snprintf(done, sizeof(done), "Generated %u tokens at %.1f tok/s", stats->generated_tokens,
                      stats->gen_tokens_per_s());
        g_state.notice = done;
        g_state.notice_tone = "success";
    } else {
        TN_ERROR("engine", "Generation failed (%s)", code_name(stats.status.code));
        g_chat.back().text = "Error: " + stats.status.message;
        g_chat.back().meta = "failed";
        g_state.notice = stats.status.message;
        g_state.notice_tone = "danger";
    }
    g_generating = false;
    save_chat(paths);
    refresh_state(*g_hw, *g_paths, *g_settings);
    draw_frame(canvas);
}

// X on a hub screen opens the keyboard and runs one blocking search. Only
// the rows are kept; nothing is downloaded from here.
void search_hub(Canvas& canvas, const Paths& paths, const Settings& settings, bool edit_query = true) {
    const bool civitai = g_screen == Screen::Civitai;
    auto& previous_query = civitai ? g_civitai_query : g_hf_query;
    const std::string query = edit_query ?
        ask_text(civitai ? "Search Civitai" : "Search GGUF models on Hugging Face", previous_query) : previous_query;
    if (edit_query && query.empty()) return;
    g_state.notice = "Searching...";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    Credentials creds;
    creds.load(fs::join(paths.config, "credentials.json"));
    auto transport = make_http_transport();
    if (civitai) {
        auto rows = hub_search_civitai(*transport, settings.civitai_endpoint, creds.civitai_token, query);
        if (rows.ok()) {
            g_civitai_rows = std::move(*rows);
            previous_query = query;
            g_hub_online = true;
            g_state.notice = std::to_string(g_civitai_rows.size()) + " results";
            g_state.notice_tone = "success";
        } else {
            g_state.notice = rows.status.message;
            g_state.notice_tone = "warn";
        }
    } else {
        auto rows = hub_search_hf(*transport, settings.hf_endpoint, creds.hf_token, query);
        if (rows.ok()) {
            g_hf_rows = std::move(*rows);
            previous_query = query;
            g_show_starters = false;
            g_hub_online = true;
            g_state.notice = std::to_string(g_hf_rows.size()) + " results";
            g_state.notice_tone = "success";
        } else {
            g_state.notice = rows.status.message;
            g_state.notice_tone = "warn";
        }
    }
    g_state.library_selection = 0;
    if (g_hub_online) {
        Json cache = Json::object();
        cache["hf"] = save_library_rows(g_hf_rows);
        cache["civitai"] = save_library_rows(g_civitai_rows);
        cache["hf_query"] = g_hf_query;
        cache["civitai_query"] = g_civitai_query;
        const auto saved = cache.write_file(fs::join(paths.cache, "library.json"), 2);
        if (!saved.ok()) TN_WARN("library", "Cache save failed (%s)", code_name(saved.code));
    }
    refresh_state(*g_hw, *g_paths, *g_settings);
    draw_frame(canvas);
}

void show_error(const Status& status) {
    g_state.notice = status.message;
    g_state.notice_tone = "danger";
}

bool is_library_screen(Screen screen) {
    return screen == Screen::HuggingFace || screen == Screen::Civitai;
}

void open_library_files(Canvas& canvas, const Paths& paths) {
    const bool civitai = g_screen == Screen::Civitai;
    const auto& rows = civitai ? g_state.civitai_results : g_state.hf_results;
    if (g_state.library_selection >= rows.size()) return;
    const auto row = rows[g_state.library_selection];
    Credentials creds;
    const auto loaded = creds.load(fs::join(paths.config, "credentials.json"));
    if (!loaded.ok()) return show_error(loaded);
    g_state.notice = "Fetching file information …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    const auto files = library_files(*g_download_transport, civitai ? LibrarySource::Civitai : LibrarySource::HuggingFace,
                                     civitai ? creds.civitai_token : creds.hf_token, row.catalog_id);
    if (!files.ok()) return show_error(files.status);
    g_library_files = *files;
    g_library_title = row.id;
    g_library_open = true;
    const auto preferred = std::find_if(g_library_files.begin(), g_library_files.end(), [&](const LibraryFile& file) {
        return file.name == row.preferred_file;
    });
    g_state.library_selection = preferred == g_library_files.end() ? 0 :
                                static_cast<size_t>(preferred - g_library_files.begin());
    g_state.notice.clear();
}

void load_model(Canvas& canvas, const HardwareProfile& hw, const Paths& paths, Settings& settings, bool open_chat) {
    if (g_model_paths.empty()) return show_error(Status(Code::NotFound, "No GGUF model found in models/llm."));
    const std::string want = g_model_paths[static_cast<size_t>(g_selected_model)];
    if (g_engine && g_engine->info().path == want) {
        if (open_chat) {
            g_screen = Screen::Chat;
        } else {
            g_engine.reset();
            g_state.notice = "Model unloaded";
            g_state.notice_tone = "info";
        }
        return;
    }
    const auto facts = ModelFacts::inspect(want);
    if (!facts.ok()) return show_error(facts.status);
    const auto verdict = evaluate(*facts, hw, settings.context);
    if (!verdict.can_activate)
        return show_error(Status(Code::Unsupported, settings.language == "de" ? verdict.reason_de : verdict.reason_en));
    g_state.notice = "Loading " + fs::basename(want) + " …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    g_engine.reset();
    auto engine = load_selected(hw, paths, settings);
    if (!engine.ok()) return show_error(engine.status);
    std::string message;
    bool passed = false;
    run_self_test(paths, want, **engine, settings.language, message, passed);
    if (!passed) return show_error(Status(Code::Unsupported, message));
    g_engine = std::move(*engine);
    settings.last_model = g_engine->info().path;
    save_settings(settings, paths);
    g_state.notice = message;
    g_state.notice_tone = "success";
    if (open_chat) g_screen = Screen::Chat;
}

void install_library_file(Canvas& canvas, const HardwareProfile& hw, const Paths& paths, Settings& settings) {
    if (g_state.library_selection >= g_library_files.size()) return;
    const auto file = g_library_files[g_state.library_selection];
    const uint64_t memory = hw.memory.app_heap_bytes ? hw.memory.app_heap_bytes : hw.memory.available_bytes;
    if (file.kind == LibraryKind::Text && (memory <= 96ull * 1024 * 1024 || file.bytes > memory - 96ull * 1024 * 1024))
        return show_error(Status(Code::Exhausted, "Too large for current memory. Try a smaller GGUF or title override."));
    auto task = make_library_task(file, paths);
    if (!task.ok()) return show_error(task.status);
    Credentials creds;
    const auto loaded = creds.load(fs::join(paths.config, "credentials.json"));
    if (!loaded.ok()) return show_error(loaded);
    const auto& token = file.source == LibrarySource::Civitai ? creds.civitai_token : creds.hf_token;
    if (std::any_of(token.begin(), token.end(), [](unsigned char ch) { return ch <= 32 || ch >= 127; }))
        return show_error(Status(Code::InvalidArgument, "The library key contains invalid characters."));

    auto& tasks = g_downloads->tasks();
    auto queued = std::find_if(tasks.begin(), tasks.end(), [&](const DownloadTask& entry) {
        return entry.dest_path == task->dest_path;
    });
    if (queued != tasks.end()) {
        if (queued->expected_sha256 != task->expected_sha256 && fs::exists(DownloadManager::part_path(task->dest_path)))
            return show_error(Status(Code::Busy, "A different download already owns this partial file."));
        // Use the freshly validated URL and digest. Disk queue data never drives a request.
        tasks.erase(queued);
    }
    const auto index = g_downloads->enqueue(std::move(*task));
    if (!index.ok()) return show_error(index.status);
    auto& job = tasks[*index];
    const auto queue_path = fs::join(paths.downloads, "queue.json");
    const auto persisted = g_downloads->save_queue(queue_path);
    if (!persisted.ok()) return show_error(persisted);
    if (job.state != DownloadState::Completed) {
        g_screen = Screen::Downloads;
        g_state.notice = "Downloading …  B pauses";
        g_state.notice_tone = "info";
        refresh_state(hw, paths, settings);
        draw_frame(canvas);
        const auto result = g_downloads->run(job, [&](const DownloadProgress& progress) {
            if (!g_state.downloads.empty()) {
                auto& row = g_state.downloads.front();
                row.done = progress.bytes_done;
                row.total = progress.bytes_total;
                row.speed_bps = progress.bytes_per_s;
                row.state = download_state_name(progress.state);
            }
            draw_frame(canvas);
        }, [&] {
            padUpdate(&g_pad);
            if (!appletMainLoop() || (padGetButtonsDown(&g_pad) & (HidNpadButton_B | HidNpadButton_Plus)))
                g_downloads->pause(job);
            return false;
        }, token);
        const auto saved = g_downloads->save_queue(queue_path);
        if (!saved.ok()) return show_error(saved);
        if (!result.ok()) {
            if (job.state == DownloadState::Paused) {
                g_state.notice = "Paused. Reopen this file in the library to resume.";
                g_state.notice_tone = "info";
            } else if (result.code == Code::Auth) {
                const auto key_field = file.source == LibrarySource::Civitai ? "civitai_token" : "hf_token";
                show_error(Status(Code::Auth, result.message + " Check config/credentials.json → " + key_field));
            } else {
                show_error(result);
            }
            return;
        }
    }
    g_library_open = false;
    g_library_files.clear();
    if (file.kind != LibraryKind::Text) {
        g_state.notice = "Saved " + job.display_name + " for desktop image workflows.";
        g_state.notice_tone = "success";
        return;
    }
    g_screen = Screen::Models;
    scan_models(paths);
    const auto selected = std::find(g_model_paths.begin(), g_model_paths.end(), job.dest_path);
    if (selected == g_model_paths.end()) return show_error(Status(Code::NotFound, "Installed file was not found."));
    g_selected_model = static_cast<int>(selected - g_model_paths.begin());
    load_model(canvas, hw, paths, settings, true);
}

void resume_library_download(Canvas& canvas, const HardwareProfile& hw, const Paths& paths, Settings& settings) {
    const auto& tasks = g_downloads->tasks();
    if (g_state.library_selection >= tasks.size()) return;
    const auto& job = tasks[tasks.size() - 1 - g_state.library_selection];
    if (job.state == DownloadState::Completed) {
        g_state.notice = "File already installed.";
        g_state.notice_tone = "info";
        return;
    }
    const auto directory = fs::dirname(job.dest_path);
    const bool text = directory == fs::join(paths.models, "llm");
    const bool adapter = directory == fs::join(paths.loras, "image");
    LibraryFile file{text ? LibrarySource::HuggingFace : LibrarySource::Civitai,
                     text ? LibraryKind::Text : adapter ? LibraryKind::ImageAdapter : LibraryKind::Image,
                     fs::basename(job.dest_path), job.url, job.expected_sha256, job.expected_bytes};
    const auto verified = make_library_task(file, paths);
    if (!verified.ok() || verified->dest_path != job.dest_path)
        return show_error(Status(Code::Permission, "Queue entry is invalid. Reopen the file in the library."));
    g_library_files = {std::move(file)};
    g_state.library_selection = 0;
    install_library_file(canvas, hw, paths, settings);
}

void save_sandbox_source(const Paths& paths, const std::string& source) {
    if (source.empty() || source.size() > kSandboxSourceBytes) return;
    const auto saved = fs::write_file_atomic(fs::join(paths.root, "workflows/sandbox.lua"), source);
    if (!saved.ok()) return show_error(saved);
    g_sandbox_source = source;
    g_sandbox_output.clear();
}

void open_sandbox(const Paths& paths, const std::vector<UiChatMessage>& history) {
    for (auto it = history.rbegin(); it != history.rend(); ++it) {
        if (it->role != "assistant") continue;
        const auto code = sandbox_lua_block(it->text);
        if (!code.empty()) save_sandbox_source(paths, code);
        break;
    }
    g_screen = Screen::Sandbox;
}

void select_cloud_provider(bool next) {
    const size_t delta = next ? 1 : kStudioCloudProviders - 1;
    g_cloud_selection = (g_cloud_selection + delta) % kStudioCloudProviders;
    g_cloud_model = studio_cloud_provider(g_cloud_selection).default_model;
    g_cloud_messages.clear();
    g_cloud_scroll = 0;
}

void send_cloud_message(Canvas& canvas, const Paths& paths) {
    const auto& provider = studio_cloud_provider(g_cloud_selection);
    Credentials creds;
    const auto loaded = creds.load(fs::join(paths.config, "credentials.json"));
    if (!loaded.ok()) return show_error(loaded);
    const auto& key = static_cast<const Json&>(creds.cloud_keys)[provider.id].as_string();
    const bool kilo = std::strcmp(provider.id, "kilo") == 0;
    if (key.empty() && !kilo)
        return show_error(Status(Code::Auth, std::string("config/credentials.json → cloud_keys → ") + provider.id));

    const std::string text = ask_text(std::string("Send to ") + provider.id + " (online)");
    if (text.empty()) return;
    std::vector<ChatMessage> messages;
    size_t bytes = text.size();
    for (size_t i = g_cloud_messages.size(); i >= 2 && messages.size() < 30; i -= 2) {
        const auto& answer = g_cloud_messages[i - 1];
        const auto& question = g_cloud_messages[i - 2];
        const size_t turn_size = answer.text.size() + question.text.size();
        if (turn_size > 65536 - bytes) break;
        bytes += turn_size;
        messages.push_back({answer.role, answer.text});
        messages.push_back({question.role, question.text});
    }
    std::reverse(messages.begin(), messages.end());
    messages.push_back({"user", text});
    g_state.notice = std::string("HTTPS → ") + provider.id + " …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    auto transport = make_http_transport();
    auto answer = cloud_chat(*transport, provider, g_cloud_model, key, messages, 512);
    if (!answer.ok()) return show_error(answer.status);
    if (g_cloud_messages.size() >= 32) g_cloud_messages.erase(g_cloud_messages.begin(), g_cloud_messages.begin() + 2);
    g_cloud_messages.push_back({"user", text, ""});
    g_cloud_messages.push_back({"assistant", std::move(*answer), g_cloud_model});
    g_cloud_scroll = 0;
    g_state.notice.clear();
}

void open_gallery_image(const Paths& paths) {
    g_image_preview.reset();
    if (g_images.empty()) return;
    auto image = load_studio_image(fs::join(fs::join(paths.outputs, "images"), g_images[g_image_selection]));
    if (!image.ok()) return show_error(image.status);
    g_image_preview = std::make_unique<StudioRaster>(std::move(*image));
}

void scan_gallery(const Paths& paths, const std::string& selected = "") {
    const std::string dir = fs::join(paths.outputs, "images");
    const auto entries = fs::list_dir(dir);
    if (!entries.ok()) return show_error(entries.status);
    g_images.clear();
    g_image_selection = 0;
    for (const auto& entry : *entries) {
        const auto extension = fs::extension(entry);
        if ((extension == "jpg" || extension == "jpeg" || extension == "png") && !fs::is_dir(fs::join(dir, entry))) {
            if (entry == selected) g_image_selection = g_images.size();
            g_images.push_back(entry);
        }
    }
    open_gallery_image(paths);
}

void request_gallery_image(Canvas& canvas, const Paths& paths) {
    Credentials creds;
    const auto loaded = creds.load(fs::join(paths.config, "credentials.json"));
    if (!loaded.ok()) return show_error(loaded);
    if (creds.gemini_api_key.empty())
        return show_error(Status(Code::Auth, "config/credentials.json → gemini_api_key"));
    const auto prompt = ask_text("Send to Google Nano Banana (online, may cost)");
    if (prompt.empty()) return;
    g_state.notice = "HTTPS → Google Nano Banana …";
    g_state.notice_tone = "info";
    draw_frame(canvas);
    auto transport = make_http_transport();
    const auto image = generate_studio_image(*transport, creds.gemini_api_key, prompt);
    if (!image.ok()) return show_error(image.status);
    auto preview = decode_studio_image(image->bytes);
    if (!preview.ok()) return show_error(preview.status);
    const auto dir = fs::join(paths.outputs, "images");
    std::string filename;
    std::string path;
    const std::string prefix = "nano-banana-" + std::to_string(Clock::monotonic_ns());
    unsigned suffix = 0;
    do {
        filename = prefix + "-" + std::to_string(suffix++) + "." + image->extension;
        path = fs::join(dir, filename);
    } while (fs::exists(path));
    const auto saved = fs::write_file_atomic(path, image->bytes);
    if (!saved.ok()) return show_error(saved);
    g_images.push_back(filename);
    std::sort(g_images.begin(), g_images.end());
    g_image_selection = static_cast<size_t>(std::find(g_images.begin(), g_images.end(), filename) - g_images.begin());
    g_image_preview = std::make_unique<StudioRaster>(std::move(*preview));
    g_state.notice = filename;
    g_state.notice_tone = "success";
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    const Paths paths = Paths::from_root("sdmc:/switch/TegraNova");
    auto& log = Log::instance();
    log.set_level(LogLevel::Debug);
    const auto log_dir = fs::ensure_dirs(paths.logs);
    const auto log_open = log_dir.ok() ? log.set_file(fs::join(paths.logs, "tegranova.log"), false) : log_dir;
    struct SessionEnd {
        ~SessionEnd() {
            TN_INFO("app", "Session ended");
            Log::instance().close_file();
        }
    } session_end;
    TN_INFO("app", "Session started: %s %s", kProductName, kVersionString);
    if (!log_open.ok()) {
        TN_ERROR("log", "SD session log is unavailable (%s)", code_name(log_open.code));
    }
    const auto directories = paths.ensure_all();
    if (!directories.ok()) TN_ERROR("app", "Data directories unavailable (%s)", code_name(directories.code));

    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&g_pad);
    hidInitializeTouchScreen();

    auto platform = create_platform();
    const HardwareProfile hw = platform->detect();
    TN_INFO("app", "Horizon %s, %s mode, %u usable cores, %llu MiB available in app heap",
            hw.os_version.c_str(), hw.applet_mode ? "applet" : "application",
            static_cast<unsigned>(hw.cpu.usable_cores),
            static_cast<unsigned long long>(hw.memory.app_heap_bytes / (1024 * 1024)));

    Settings settings;
    load_settings(&settings, paths);
    settings.validate();
    if (!settings.setup_seen) g_screen = Screen::Setup;
    g_hw = &hw;
    g_paths = &paths;
    g_settings = &settings;
    g_download_transport = make_http_transport();
    g_downloads = std::make_unique<DownloadManager>(*g_download_transport, paths.downloads);
    const auto queue_path = fs::join(paths.downloads, "queue.json");
    if (fs::exists(queue_path) && fs::file_size(queue_path) <= 512 * 1024) {
        const auto queue = g_downloads->load_queue(queue_path);
        if (!queue.ok()) TN_WARN("library", "Queue restore failed (%s)", code_name(queue.code));
    }
    const auto catalog_path = fs::join(paths.cache, "library.json");
    if (fs::file_size(catalog_path) <= 128 * 1024 && fs::exists(catalog_path)) {
        const auto cache = Json::parse_file(catalog_path);
        if (cache.ok()) {
            g_hf_rows = load_library_rows((*cache)["hf"]);
            g_civitai_rows = load_library_rows((*cache)["civitai"]);
            g_hf_query = (*cache)["hf_query"].as_string();
            g_civitai_query = (*cache)["civitai_query"].as_string();
            g_show_starters = g_hf_query.empty();
        }
    }
    const auto workspace = fs::join(paths.root, "workflows/sandbox.lua");
    if (fs::file_size(workspace) <= kSandboxSourceBytes && fs::exists(workspace)) {
        const auto script = fs::read_file(workspace);
        if (script.ok() && !script->empty()) g_sandbox_source = *script;
    }
    scan_models(paths);
    scan_loras(paths);
    TN_INFO("library", "Discovered %zu models and %zu adapters", g_model_paths.size(), g_lora_files.size());
    const auto template_dir = fs::join(paths.root, "extensions");
    const auto templates = fs::list_dir(template_dir);
    if (templates.ok()) {
        for (const auto& file : *templates) {
            const auto path = fs::join(template_dir, file);
            const auto size = fs::file_size(path);
            if (fs::extension(file) == "txt" && size > 0 && size <= 512) g_templates.push_back(file);
        }
    }
    const ChatArchive archive(paths.chats);
    auto restored = archive.restore();
    show_chat(restored.ok() ? std::move(*restored) : ChatSession::create(""));
    auto files = archive.list();
    if (files.ok()) g_chat_files = std::move(*files);

    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    if (!font.ok()) {
        TN_ERROR("display", "Embedded font load failed (%s)", code_name(font.status.code));
        consoleInit(nullptr);
        std::printf("font error: %s\n", font.status.message.c_str());
        consoleUpdate(nullptr);
        while (appletMainLoop()) {
            padUpdate(&g_pad);
            if (padGetButtonsDown(&g_pad) & HidNpadButton_Plus) break;
            consoleUpdate(nullptr);
        }
        consoleExit(nullptr);
        return 1;
    }
    g_font = std::move(*font);

    if (!init_framebuffer()) return console_ui(hw);

    std::string api_boot_error;
    if (settings.api_enabled) {
        const Status started = api_start(paths, settings);
        if (!started.ok()) {
            TN_ERROR("api", "Startup failed (%s)", code_name(started.code));
            api_boot_error = started.message;
        }
    }

    Canvas canvas(kWidth, kHeight);
    refresh_state(hw, paths, settings);
    if (!api_boot_error.empty()) {
        g_state.notice = "API not started: " + api_boot_error;
        g_state.notice_tone = "warn";
    }
    if (!log.file_open()) {
        g_state.notice = "SD logging unavailable. Check the SD card.";
        g_state.notice_tone = "warn";
    }
    draw_frame(canvas);

    bool running = true;
    bool dirty = false;
    bool touch_held = false;
    while (running && appletMainLoop()) {
        padUpdate(&g_pad);
        api_service();
        if (tick_notice(g_state, Clock::monotonic_ns())) draw_frame(canvas);
        const u64 down = padGetButtonsDown(&g_pad);
        if (down & HidNpadButton_Plus) {
            running = false;
            break;
        }

        InputState in;
        const HidAnalogStickState stick = padGetStickPos(&g_pad, 0);
        in.lx = static_cast<float>(stick.x) / 32768.0f;
        in.ly = static_cast<float>(stick.y) / 32768.0f;
        in.a = (down & HidNpadButton_A) != 0;
        in.b = (down & HidNpadButton_B) != 0;
        in.plus = (down & HidNpadButton_Plus) != 0;
        in.minus = (down & HidNpadButton_Minus) != 0;
        in.up = (down & HidNpadButton_Up) != 0;
        in.down = (down & HidNpadButton_Down) != 0;
        in.left = (down & HidNpadButton_Left) != 0;
        in.right = (down & HidNpadButton_Right) != 0;
        in.l = (down & HidNpadButton_L) != 0;
        in.r = (down & HidNpadButton_R) != 0;
        in.x = (down & HidNpadButton_X) != 0;
        if (in.b && is_library_screen(g_screen) && g_library_open) {
            g_library_open = false;
            g_library_files.clear();
            g_state.library_selection = 0;
            in.b = false;
            dirty = true;
        }
        HidTouchScreenState touch = {0};
        const bool touching = hidGetTouchScreenStates(&touch, 1) > 0 && touch.count > 0;
        if (touching && !touch_held) {
            in.touch_down = true;
            in.touch_x = static_cast<float>(touch.touches[0].x);
            in.touch_y = static_cast<float>(touch.touches[0].y);
        }
        touch_held = touching;

        const Screen previous_screen = g_screen;
        UiRenderer renderer(g_state, g_font);
        if (renderer.handle_input(in, kWidth, kHeight)) {
            if (g_state.exit_requested) {
                running = false;
                break;
            }
            if (g_screen != g_state.screen)
                TN_DEBUG("ui", "Screen %s -> %s", screen_slug(g_screen), screen_slug(g_state.screen));
            g_screen = g_state.screen;
            if (previous_screen != g_screen) {
                g_library_open = false;
                g_library_files.clear();
                g_state.library_selection = 0;
            }
            if (previous_screen == Screen::Setup && g_screen != Screen::Setup && !settings.setup_seen) {
                settings.setup_seen = true;
                save_settings(settings, paths);
            }
            if (g_screen == Screen::Image && previous_screen != Screen::Image) scan_gallery(paths);
            if (g_screen == Screen::Civitai && previous_screen != Screen::Civitai && g_civitai_rows.empty())
                search_hub(canvas, paths, settings, false);
            dirty = true;
        }
        in.a = in.a || g_state.activate_requested;
        g_state.activate_requested = false;

        if (down & HidNpadButton_Minus) {
            settings.simple_mode = !settings.simple_mode;
            save_settings(settings, paths);
            refresh_state(hw, paths, settings);
            dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Cloud) {
            if (down & (HidNpadButton_L | HidNpadButton_R)) select_cloud_provider(in.r);
            if (down & HidNpadButton_Y) {
                g_cloud_messages.clear();
                g_cloud_scroll = 0;
            }
            if (down & HidNpadButton_A) {
                const auto model = ask_text("Model ID", g_cloud_model);
                if (!model.empty() && model != g_cloud_model) {
                    if (g_cloud_selection == 0 && !is_kilo_free_model(model)) {
                        show_error(Status(Code::InvalidArgument, "Kilo requires kilo-auto/free or a :free model."));
                    } else {
                        g_cloud_model = model;
                        g_cloud_messages.clear();
                        g_cloud_scroll = 0;
                    }
                }
            }
            if (in.x) send_cloud_message(canvas, paths);
            if (down & (HidNpadButton_ZL | HidNpadButton_ZR))
                g_cloud_scroll = std::max(0.0f, g_cloud_scroll + ((down & HidNpadButton_ZL) ? 250.0f : -250.0f));
            if (down != 0) dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Image) {
            if (in.a) scan_gallery(paths, g_state.image_filename);
            if ((in.l || in.r) && !g_images.empty()) {
                g_image_selection = (g_image_selection + (in.r ? 1 : g_images.size() - 1)) % g_images.size();
                open_gallery_image(paths);
            }
            if (in.x) request_gallery_image(canvas, paths);
            if (down != 0) dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Chat) {
            if (in.a) {
                open_sandbox(paths, g_chat);
                dirty = true;
            }
            if (down & HidNpadButton_Y) {
                show_chat(ChatSession::create(""));
                save_chat(paths);
                dirty = true;
            } else if (down & (HidNpadButton_L | HidNpadButton_R)) {
                browse_chats(paths, (down & HidNpadButton_R) != 0);
                dirty = true;
            }
            if (down & (HidNpadButton_ZL | HidNpadButton_ZR)) {
                g_chat_scroll = std::max(0.0f, g_chat_scroll + ((down & HidNpadButton_ZL) ? 250.0f : -250.0f));
                dirty = true;
            }
            if (down & HidNpadButton_X) {
                const std::string text = ask_text("Message to TegraNova");
                if (!text.empty()) {
                    send_message(paths, text);
                    if (g_engine) generate_reply(canvas, paths);
                }
                dirty = true;
            }
        }

        if (g_screen == Screen::Settings && (down & HidNpadButton_X)) {
            api_toggle(paths, settings);
            dirty = true;
        }
        if (g_screen == Screen::Settings && (down & HidNpadButton_L)) {
            api_toggle_lan(paths, settings);
            dirty = true;
        }
        if (g_screen == Screen::Settings && in.a) {
            settings.language = next_language(settings.language);
            save_settings(settings, paths);
            dirty = true;
        }

        if (previous_screen == g_screen && is_library_screen(g_screen)) {
            const auto& rows = g_screen == Screen::Civitai ? g_state.civitai_results : g_state.hf_results;
            const size_t count = g_library_open ? g_library_files.size() : rows.size();
            if ((in.l || in.r) && count > 0) {
                g_state.library_selection = (g_state.library_selection + (in.r ? 1 : count - 1)) % count;
                dirty = true;
            }
            if (down & HidNpadButton_Y) {
                g_library_open = false;
                g_library_files.clear();
                g_show_starters = true;
                g_screen = Screen::HuggingFace;
                g_state.library_selection = 0;
                dirty = true;
            } else if (in.x || (down & HidNpadButton_ZL)) {
                g_library_open = false;
                g_library_files.clear();
                search_hub(canvas, paths, settings, in.x);
                dirty = true;
            } else if (in.a) {
                if (g_library_open) install_library_file(canvas, hw, paths, settings);
                else open_library_files(canvas, paths);
                dirty = true;
            }
        }
        if (previous_screen == g_screen && g_screen == Screen::Downloads) {
            const size_t count = g_downloads->tasks().size();
            if ((in.l || in.r) && count > 0) {
                g_state.library_selection = (g_state.library_selection + (in.r ? 1 : count - 1)) % count;
                dirty = true;
            }
            if (in.a) {
                resume_library_download(canvas, hw, paths, settings);
                dirty = true;
            }
        }

        if (previous_screen == g_screen && g_screen == Screen::Dashboard) {
            if (in.a) {
                g_screen = Screen::Models;
                dirty = true;
            } else if (down & HidNpadButton_Y) {
                g_screen = Screen::HuggingFace;
                dirty = true;
            }
        }
        if (previous_screen == g_screen && g_screen == Screen::Logs && in.a) {
            g_screen = Screen::Diagnostics;
            dirty = true;
        }
        if (previous_screen == g_screen && g_screen == Screen::Diagnostics) {
            if (in.a || (down & HidNpadButton_Y)) {
                const bool gpu = (down & HidNpadButton_Y) != 0;
                g_state.notice = gpu ? "Running GPU probe …" : "Collecting hardware report …";
                g_state.notice_tone = "info";
                draw_frame(canvas);
                const auto saved = gpu ? run_gpu_probe().write_file(fs::join(paths.diagnostics, "gpu-probe.json"), 2) :
                                        collect_diagnostics(hw, "devkitA64").write(fs::join(paths.diagnostics, "report.json"));
                if (saved.ok()) {
                    g_state.notice = gpu ? "Saved diagnostics/gpu-probe.json" : "Saved diagnostics/report.json";
                    g_state.notice_tone = "success";
                } else {
                    show_error(saved);
                }
                dirty = true;
            }
        }
        if (previous_screen == g_screen && g_screen == Screen::Sandbox) {
            if (in.x) {
                save_sandbox_source(paths, ask_text("Edit Lua source", g_sandbox_source, true));
                dirty = true;
            } else if (in.a) {
                const auto result = run_sandbox(g_sandbox_source);
                g_sandbox_output = result.ok() ? *result : result.status.message;
                if (g_sandbox_output.empty()) g_sandbox_output = "Program finished without output.";
                dirty = true;
            } else if (down & HidNpadButton_Y) {
                if (!g_engine) {
                    show_error(Status(Code::NotFound, "Load a local model to draft Lua code."));
                } else {
                    const auto request = ask_text("What should the Lua program do?");
                    if (!request.empty()) {
                        g_screen = Screen::Chat;
                        send_message(paths, "Write a short Lua 5.4 program in a fenced lua block. "
                                            "Use print for output. Task: " + request);
                        generate_reply(canvas, paths);
                    }
                }
                dirty = true;
            }
        }
        if (g_screen == Screen::Extensions && in.x) {
            g_screen = Screen::Sandbox;
            dirty = true;
        }

        if (g_screen == Screen::Extensions && !g_templates.empty()) {
            if (down & (HidNpadButton_L | HidNpadButton_R)) {
                const auto count = g_templates.size();
                g_template_selection = (g_template_selection + ((down & HidNpadButton_R) ? 1 : count - 1)) % count;
                dirty = true;
            }
            if (down & HidNpadButton_A) {
                const auto draft = fs::read_file(fs::join(template_dir, g_templates[g_template_selection]));
                if (draft.ok() && draft->size() <= 512 && draft->find('\0') == std::string::npos) {
                    const auto text = ask_text("Edit prompt before sending", *draft);
                    if (!text.empty()) {
                        g_screen = Screen::Chat;
                        send_message(paths, text);
                        if (g_engine) generate_reply(canvas, paths);
                    }
                } else {
                    g_state.notice = "Could not read the prompt template";
                    g_state.notice_tone = "danger";
                }
                dirty = true;
            }
        }

        if (g_screen == Screen::Lora && (down & (HidNpadButton_L | HidNpadButton_R)) && !g_lora_files.empty()) {
            const size_t count = g_lora_files.size();
            g_lora_selection = (g_lora_selection + ((down & HidNpadButton_R) ? 1 : count - 1)) % count;
            dirty = true;
        }
        if (g_screen == Screen::Lora && (down & HidNpadButton_A)) {
            select_lora(hw, paths, settings);
            dirty = true;
        }

        if (g_screen == Screen::Models && (down & HidNpadButton_X)) {
            scan_models(paths);
            dirty = true;
        }

        if (g_screen == Screen::Models && !g_model_paths.empty() &&
            (down & (HidNpadButton_L | HidNpadButton_R))) {
            const int count = static_cast<int>(g_model_paths.size());
            if (down & HidNpadButton_R) g_selected_model = (g_selected_model + 1) % count;
            if (down & HidNpadButton_L) g_selected_model = (g_selected_model + count - 1) % count;
            g_state.notice = "Selected: " + fs::basename(g_model_paths[static_cast<size_t>(g_selected_model)]) +
                             "  (A loads, L/R changes)";
            g_state.notice_tone = "info";
            refresh_state(hw, paths, settings);
            dirty = true;
        }

        if (previous_screen == g_screen && g_screen == Screen::Models && in.a) {
            load_model(canvas, hw, paths, settings, false);
            dirty = true;
        }

        if (g_screen == Screen::Benchmarks && (down & HidNpadButton_Y)) {
            // Never load a second engine while one is resident: that doubles the
            // memory footprint and is the fastest way to OOM an applet.
            Engine* engine = g_engine.get();
            std::unique_ptr<Engine> temporary;
            Status load_status = Status::success();
            double load_s = 0.0;
            if (!engine) {
                const double t0 = Clock::monotonic_s();
                auto loaded = load_selected(hw, paths, settings);
                load_s = Clock::monotonic_s() - t0;
                if (loaded.ok()) {
                    temporary = std::move(*loaded);
                    engine = temporary.get();
                } else {
                    load_status = loaded.status;
                }
            }
            if (engine) {
                GenerationParams params;
                params.max_tokens = 32;
                params.temperature = 0.0f;
                auto stats = engine->generate_text("The quick brown fox jumps over the lazy dog. ", params, nullptr, true);
                if (stats.ok() && !stats->cancelled) {
                    record_benchmark(paths, *engine, *stats, load_s);
                    g_state.notice = "Benchmark: " + std::to_string(stats->prompt_tokens_per_s()) +
                                     " prompt / " + std::to_string(stats->gen_tokens_per_s()) +
                                     " gen tok/s (saved)";
                    g_state.notice_tone = "success";
                } else {
                    g_state.notice = stats.status.message;
                    g_state.notice_tone = "danger";
                }
            } else {
                g_state.notice = load_status.message;
                g_state.notice_tone = "danger";
            }
            dirty = true;
        }

        if (dirty) {
            refresh_state(hw, paths, settings);
            draw_frame(canvas);
            dirty = false;
        }
        svcSleepThread(16666667ull);  // ~60 Hz input polling
    }

    api_stop();
    if (g_engine) {
        TN_INFO("app", "unloading model");
        g_engine.reset();
    }
    save_settings(settings, paths);
    TN_INFO("app", "Stopping (%s)", running ? "system exit" : "user exit");
    if (g_fb_ready) framebufferClose(&g_fb);
    return 0;
}
