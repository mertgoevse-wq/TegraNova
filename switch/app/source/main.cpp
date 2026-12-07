// TegraNova AI Studio - native Nintendo Switch application (M0/M1/M2 shell).
//
// The UI is rendered by the portable software rasterizer into the libnx
// framebuffer (linear shadow buffer), which keeps the console path independent
// of any GPU driver. Inference runs on the CPU engine with the same code the
// host tests exercise.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <switch.h>

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "tn/chat.hpp"
#include "tn/chat_history.hpp"
#include "tn/config.hpp"
#include "tn/diag.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/json.hpp"
#include "tn/log.hpp"
#include "tn/platform.hpp"
#include "tn/ui.hpp"
#include "tn/version.hpp"

namespace {

using namespace tn;

constexpr int kWidth = 1280;
constexpr int kHeight = 720;

Framebuffer g_fb;
bool g_fb_ready = false;
PadState g_pad;
Font g_font;
std::unique_ptr<Engine> g_engine;
UiState g_state;
Screen g_screen = Screen::Dashboard;
int g_selected_model = 0;
std::vector<std::string> g_model_paths;
std::vector<UiChatMessage> g_chat;  // survives refresh_state(), persisted to chats/session.json
bool g_generating = false;
const HardwareProfile* g_hw = nullptr;
const Paths* g_paths = nullptr;
const Settings* g_settings = nullptr;

void blit(Canvas& canvas, u32 stride) {
    auto* dst = static_cast<uint8_t*>(framebufferBegin(&g_fb, &stride));
    if (!dst) return;
    const int w = canvas.width() < kWidth ? canvas.width() : kWidth;
    for (int y = 0; y < canvas.height() && y < kHeight; ++y) {
        std::memcpy(dst + static_cast<size_t>(y) * stride, canvas.pixels().data() + static_cast<size_t>(y) * w * 4,
                    static_cast<size_t>(w) * 4);
    }
    framebufferEnd(&g_fb);
}

void draw_frame(Canvas& canvas) {
    g_state.screen = g_screen;
    render_ui_canvas(g_state, g_font, canvas);
    u32 stride = 0;
    blit(canvas, stride);
}

bool init_framebuffer() {
    if (R_FAILED(framebufferCreate(&g_fb, nwindowGetDefault(), kWidth, kHeight, PIXEL_FORMAT_RGBA_8888, 2))) {
        return false;
    }
    if (R_FAILED(framebufferMakeLinear(&g_fb))) {
        framebufferClose(&g_fb);
        return false;
    }
    g_fb_ready = true;
    return true;
}

std::string ask_text(const std::string& guide) {
    SwkbdConfig kbd;
    if (R_FAILED(swkbdCreate(&kbd, 0))) return {};
    swkbdConfigMakePresetDefault(&kbd);
    swkbdConfigSetGuideText(&kbd, guide.c_str());
    swkbdConfigSetStringLenMax(&kbd, 512);
    char out[1024] = {0};
    const ::Result rc = swkbdShow(&kbd, out, sizeof(out));
    swkbdClose(&kbd);
    return R_SUCCEEDED(rc) ? std::string(out) : std::string();
}

void load_settings(Settings* settings, const Paths& paths) {
    settings->load(fs::join(paths.config, "settings.json"));
}

void save_settings(const Settings& settings, const Paths& paths) {
    fs::ensure_dirs(paths.config);
    settings.save(fs::join(paths.config, "settings.json"));
}

void refresh_state(const HardwareProfile& hw, const Paths& paths, const Settings& settings) {
    UiStateInput in;
    in.hw = &hw;
    in.paths = &paths;
    in.settings = &settings;
    in.engine = g_engine.get();
    in.screen = g_screen;
    in.lang = settings.language == "de" ? Lang::De : Lang::En;
    in.docked = hw.mode == OperatingMode::Docked;
    const std::string selected = g_model_paths.empty()
                                     ? std::string()
                                     : fs::join(fs::join(paths.models, "llm"), fs::basename(
                                           g_model_paths[static_cast<size_t>(g_selected_model % g_model_paths.size())]));
    const std::string notice_before = g_state.notice;
    const std::string tone_before = g_state.notice_tone;
    g_state = build_ui_state(in);
    if (!notice_before.empty()) {
        g_state.notice = notice_before;
        g_state.notice_tone = tone_before;
    }
    if (!selected.empty() && !g_engine) g_state.model_name = fs::basename(selected);
    // build_ui_state() cannot know about the device session or the list cursor,
    // so re-apply them here; otherwise every refresh wipes the conversation.
    // The transient notice is also lost by the rebuild, and that is what shows
    // selection and benchmark results, so carry it across explicitly.
    g_state.chat = g_chat;
    g_state.selection = g_selected_model;
    if (g_generating) {
        g_state.notice = "generating... B cancels";
        g_state.notice_tone = "info";
    }
}

void scan_models(const Paths& paths) {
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
    Json latest = Json::object();
    const std::string file = fs::join(paths.benchmarks, "latest.json");
    if (auto existing = fs::read_file(file); existing.ok()) {
        auto parsed = Json::parse(*existing);
        if (parsed.ok() && (*parsed)["runs"].is_array()) latest = *parsed;
    }
    latest["schema"] = "tegranova.benchmark/1";
    Json runs = latest["runs"].is_array() ? latest["runs"] : Json::array();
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
    runs.push_back(run);
    latest["runs"] = runs;
    fs::ensure_dirs(paths.benchmarks);
    const Status st = latest.write_file(file, 2);
    if (!st.ok()) TN_WARN("bench", "could not write %s: %s", file.c_str(), st.message.c_str());
}

// Restore the last conversation so a reboot does not lose the transcript.
void load_chat(const Paths& paths) {
    g_chat.clear();
    auto session = ChatSession::load(fs::join(paths.chats, "session.json"));
    if (!session.ok()) return;
    for (const auto& e : session->history()) {
        if (e.role == "system") continue;
        g_chat.push_back(UiChatMessage{e.role, e.content, ""});
    }
    if (!g_chat.empty()) TN_INFO("chat", "restored %zu messages", g_chat.size());
}

tn::Result<std::unique_ptr<Engine>> load_selected(const HardwareProfile& hw, const Paths& paths, const Settings& settings) {
    if (g_model_paths.empty())
        return tn::Result<std::unique_ptr<Engine>>::failure(Code::NotFound, "no models installed");
    const std::string& path = g_model_paths[static_cast<size_t>(g_selected_model % g_model_paths.size())];
    (void)paths;
    Engine::Options opts;
    opts.n_ctx = settings.context;
    opts.n_threads = settings.threads;
    return Engine::load(path, opts, &hw);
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
        g_state.notice = "Context window too small for this conversation - increase it in Settings";
        g_state.notice_tone = "danger";
        refresh_state(*g_hw, *g_paths, *g_settings);
        draw_frame(canvas);
        return;
    }
    messages.insert(messages.end(), tail.begin(), tail.end());
    const std::string prompt = g_engine->chat_template().format(messages);
    g_chat.push_back(UiChatMessage{"assistant", "", ""});
    g_generating = true;
    g_state.chat = g_chat;
    g_state.notice = dropped ? "Generating (older turns dropped)... B cancels" : "generating... B cancels";
    g_state.notice_tone = dropped ? "warn" : "info";
    draw_frame(canvas);
    uint64_t last_draw = 0;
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
                padUpdate(&g_pad);
                if (padGetButtonsDown(&g_pad) & HidNpadButton_B) g_engine->cancel();
            }
            return true;
        },
        true,
        [] {
            // Poll the pad while the engine is busy; the engine checks this
            // during prompt processing as well, so B works before token one.
            padUpdate(&g_pad);
            return (padGetButtonsDown(&g_pad) & HidNpadButton_B) != 0;
        });
    if (stats.ok() && stats->cancelled) {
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
        g_chat.back().text = "Error: " + stats.status.message;
        g_chat.back().meta = "failed";
        g_state.notice = stats.status.message;
        g_state.notice_tone = "danger";
    }
    g_generating = false;
    ChatSession session;
    for (const auto& m : g_chat) session.add(m.role, m.text);
    fs::ensure_dirs(paths.chats);
    const Status saved = session.save(fs::join(paths.chats, "session.json"));
    if (!saved.ok()) TN_WARN("chat", "session save failed: %s", saved.message.c_str());
    refresh_state(*g_hw, *g_paths, *g_settings);
    draw_frame(canvas);
}

}  // namespace

int main(int argc, char** argv) {
    (void)argc;
    (void)argv;
    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    padInitializeDefault(&g_pad);
    hidInitializeTouchScreen();

    auto platform = create_platform();
    HardwareProfile hw = platform->detect();
    const Paths paths = Paths::from_root(platform->data_dir());
    paths.ensure_all();
    Log::instance().set_file(fs::join(paths.logs, "tegranova.log"), false);
    TN_INFO("app", "%s %s starting on %s", kProductName, kVersionString, hw.platform_name.c_str());

    Settings settings;
    load_settings(&settings, paths);
    settings.validate();
    g_hw = &hw;
    g_paths = &paths;
    g_settings = &settings;
    scan_models(paths);
    load_chat(paths);

    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    if (!font.ok()) {
        consoleInit(nullptr);
        std::printf("font error: %s\n", font.status.message.c_str());
        consoleUpdate(nullptr);
        while (appletMainLoop()) {
            padUpdate(&g_pad);
            if (padGetButtonsDown(&g_pad) & HidNpadButton_Plus) break;
        }
        return 1;
    }
    g_font = std::move(*font);

    if (!init_framebuffer()) return console_ui(hw);

    Canvas canvas(kWidth, kHeight);
    refresh_state(hw, paths, settings);
    g_state.notice = "A: select/load  B: back  X: keyboard  Y: benchmark  -: simple mode";
    g_state.notice_tone = "info";
    draw_frame(canvas);

    bool running = true;
    bool dirty = false;
    while (running && appletMainLoop()) {
        padUpdate(&g_pad);
        const u64 down = padGetButtonsDown(&g_pad);
        if (down & HidNpadButton_Plus) running = false;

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
        HidTouchScreenState touch = {0};
        if (hidGetTouchScreenStates(&touch, 1) > 0 && touch.count > 0) {
            in.touch_down = true;
            in.touch_x = static_cast<float>(touch.touches[0].x);
            in.touch_y = static_cast<float>(touch.touches[0].y);
        }

        UiRenderer renderer(g_state, g_font);
        if (renderer.handle_input(in, kWidth, kHeight)) {
            g_screen = g_state.screen;
            dirty = true;
        }

        if (down & HidNpadButton_Minus) {
            settings.simple_mode = !settings.simple_mode;
            save_settings(settings, paths);
            refresh_state(hw, paths, settings);
            dirty = true;
        }

        if (g_screen == Screen::Chat && (down & HidNpadButton_X)) {
            const std::string text = ask_text("Message to TegraNova");
            if (!text.empty()) {
                g_chat.push_back(UiChatMessage{"user", text, ""});
                draw_frame(canvas);
                generate_reply(canvas, paths);
                dirty = true;
            }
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

        if (g_screen == Screen::Models && (down & HidNpadButton_A)) {
            if (g_model_paths.empty()) {
                g_state.notice = "No GGUF model found in models/llm";
                g_state.notice_tone = "danger";
            } else {
                const std::string want = g_model_paths[static_cast<size_t>(g_selected_model)];
                const bool same_loaded = g_engine && g_engine->info().path == want;
                if (g_engine) g_engine.reset();
                if (same_loaded) {
                    g_state.notice = "Unloaded " + fs::basename(want);
                    g_state.notice_tone = "info";
                } else {
                    auto loaded = load_selected(hw, paths, settings);
                    if (loaded.ok()) {
                        g_engine = std::move(*loaded);
                        settings.last_model = g_engine->info().path;
                        save_settings(settings, paths);
                        g_state.notice = "Loaded " + fs::basename(want);
                        g_state.notice_tone = "success";
                    } else {
                        g_state.notice = loaded.status.message;
                        g_state.notice_tone = "danger";
                    }
                }
                refresh_state(hw, paths, settings);
                dirty = true;
            }
        }

        if (down & HidNpadButton_Y) {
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

    if (g_engine) {
        TN_INFO("app", "unloading model");
        g_engine.reset();
    }
    save_settings(settings, paths);
    TN_INFO("app", "shutting down");
    if (g_fb_ready) framebufferClose(&g_fb);
    return 0;
}
