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
#include "tn/config.hpp"
#include "tn/diag.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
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
bool g_generating = false;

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
    g_state = build_ui_state(in);
    if (!selected.empty() && !g_engine) g_state.model_name = fs::basename(selected);
}

void scan_models(const Paths& paths) {
    g_model_paths.clear();
    auto files = fs::list_dir(fs::join(paths.models, "llm"));
    if (!files.ok()) return;
    for (const auto& name : *files) {
        if (fs::extension(name) == "gguf") g_model_paths.push_back(fs::join(fs::join(paths.models, "llm"), name));
    }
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

void generate_reply(const Paths& paths) {
    if (!g_engine) return;
    GenerationParams params;
    params.max_tokens = 160;
    params.temperature = 0.7f;
    params.top_p = 0.95f;
    params.repeat_penalty = 1.1f;
    std::vector<ChatMessage> messages;
    messages.push_back({"system", "You are a concise assistant running offline on a Nintendo Switch."});
    for (const auto& m : g_state.chat)
        if (m.role == "user" || m.role == "assistant") messages.push_back({m.role, m.text});
    const std::string prompt = g_engine->chat_template().format(messages);
    g_state.chat.push_back(UiChatMessage{"assistant", "", ""});
    g_generating = true;
    int since_draw = 0;
    auto stats = g_engine->generate_text(
        prompt, params,
        [&](int32_t, const std::string& piece) {
            g_generating = false;
            g_state.chat.back().text += piece;
            // Keep the UI responsive: redraw a few times per second at most.
            if (++since_draw >= 8) {
                since_draw = 0;
                padUpdate(&g_pad);
                if (padGetButtonsDown(&g_pad) & HidNpadButton_B) g_engine->cancel();
            }
            return true;
        },
        true);
    g_generating = false;
    if (stats.ok()) {
        char meta[96];
        std::snprintf(meta, sizeof(meta), "%.1f tok/s · %u tokens", stats->gen_tokens_per_s(), stats->generated_tokens);
        g_state.chat.back().meta = meta;
        TN_INFO("engine", "generated %u tokens at %.2f tok/s", stats->generated_tokens, stats->gen_tokens_per_s());
        ChatSession session;
        for (const auto& m : g_state.chat) session.add(m.role, m.text);
        fs::ensure_dirs(paths.chats);
        session.save(fs::join(paths.chats, "session.json"));
    } else {
        g_state.chat.back().text = "Error: " + stats.status.message;
    }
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
    scan_models(paths);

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
                g_state.chat.push_back(UiChatMessage{"user", text, ""});
                draw_frame(canvas);
                generate_reply(paths);
                refresh_state(hw, paths, settings);
                dirty = true;
            }
        }

        if (g_screen == Screen::Models && (down & HidNpadButton_A)) {
            if (g_engine) {
                g_engine.reset();
            } else {
                auto loaded = load_selected(hw, paths, settings);
                if (loaded.ok()) {
                    g_engine = std::move(*loaded);
                    settings.last_model = g_engine->info().path;
                    save_settings(settings, paths);
                } else {
                    g_state.notice = loaded.status.message;
                    g_state.notice_tone = "danger";
                }
                refresh_state(hw, paths, settings);
                dirty = true;
            }
        }

        if (down & HidNpadButton_Y) {
            auto loaded = load_selected(hw, paths, settings);
            if (loaded.ok() && *loaded) {
                Engine& engine = **loaded;
                GenerationParams params;
                params.max_tokens = 32;
                params.temperature = 0.0f;
                auto stats = engine.generate_text("The quick brown fox jumps over the lazy dog. ", params, nullptr, true);
                g_state.notice = stats.ok() ? "Benchmark: " + std::to_string(stats->prompt_tokens_per_s()) +
                                                  " prompt / " + std::to_string(stats->gen_tokens_per_s()) + " gen tok/s"
                                            : stats.status.message;
                g_state.notice_tone = stats.ok() ? "success" : "danger";
            } else {
                g_state.notice = loaded.status.message;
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
