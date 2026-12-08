// UI state model: screen table, navigation, simple mode, state assembly.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <set>
#include <string>

#include "test_framework.hpp"
#include "tn/renderers.hpp"
#include "tn/ui.hpp"
#include "tn/vkb.hpp"
#include "tn/config.hpp"
#include "tn/fs.hpp"
#include "tn/platform.hpp"

using namespace tn;

TEST_CASE(ui_screen_table_is_complete_and_roundtrips) {
    CHECK_EQ(static_cast<int>(Screen::Count), 21);
    std::set<std::string> slugs;
    for (int i = 0; i < static_cast<int>(Screen::Count); ++i) {
        const Screen s = static_cast<Screen>(i);
        const std::string slug = screen_slug(s);
        CHECK(!slug.empty());
        CHECK(slugs.insert(slug).second);  // every slug is unique
        Screen back = Screen::Count;
        CHECK(screen_from_slug(slug, &back));
        CHECK_EQ(static_cast<int>(back), i);
        CHECK(std::string(screen_title(s, Lang::En)).size() > 0);
        CHECK(std::string(screen_title(s, Lang::De)).size() > 0);
    }
    Screen ignored = Screen::Dashboard;
    CHECK(!screen_from_slug("does-not-exist", &ignored));
    CHECK_EQ(static_cast<int>(ignored), static_cast<int>(Screen::Dashboard));
}

TEST_CASE(ui_visible_screens_simple_and_expert) {
    UiState expert;
    expert.simple_mode = false;
    auto full = visible_screens(expert);
    CHECK_EQ(full.size(), static_cast<size_t>(18));
    CHECK_EQ(static_cast<int>(full.front()), static_cast<int>(Screen::Dashboard));
    CHECK_EQ(static_cast<int>(full.back()), static_cast<int>(Screen::Logs));
    bool has_diagnostics = false;
    bool has_connectors = false;
    for (Screen s : full) {
        has_diagnostics = has_diagnostics || s == Screen::Diagnostics;
        has_connectors = has_connectors || s == Screen::Connectors;
    }
    CHECK(!has_diagnostics);
    CHECK(has_connectors);

    UiState simple;
    simple.simple_mode = true;
    auto reduced = visible_screens(simple);
    CHECK_EQ(reduced.size(), static_cast<size_t>(10));
    CHECK_EQ(static_cast<int>(reduced[1]), static_cast<int>(Screen::Chat));
    CHECK_EQ(static_cast<int>(reduced.back()), static_cast<int>(Screen::Settings));
}

TEST_CASE(ui_handle_input_navigation_and_modes) {
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font.ok());
    if (!font.ok()) return;  // Result<Font> is move-only: REQUIRE_OK would copy it.
    UiState state;
    state.screen = Screen::Dashboard;
    UiRenderer renderer(state, *font);

    InputState down;
    down.down = true;
    CHECK(renderer.handle_input(down, 1280.0f, 720.0f));
    CHECK_EQ(static_cast<int>(state.screen), static_cast<int>(Screen::Chat));

    InputState up;
    up.up = true;
    CHECK(renderer.handle_input(up, 1280.0f, 720.0f));
    CHECK_EQ(static_cast<int>(state.screen), static_cast<int>(Screen::Dashboard));

    // Up from the first entry wraps to the last visible screen.
    CHECK(renderer.handle_input(up, 1280.0f, 720.0f));
    CHECK_EQ(static_cast<int>(state.screen), static_cast<int>(Screen::Logs));

    // B returns to the dashboard from any other screen.
    InputState back;
    back.b = true;
    CHECK(renderer.handle_input(back, 1280.0f, 720.0f));
    CHECK_EQ(static_cast<int>(state.screen), static_cast<int>(Screen::Dashboard));

    // Minus toggles simple mode and keeps an allowed screen.
    state.screen = Screen::Civitai;
    InputState minus;
    minus.minus = true;
    CHECK(renderer.handle_input(minus, 1280.0f, 720.0f));
    CHECK(state.simple_mode);
    CHECK_EQ(static_cast<int>(state.screen), static_cast<int>(Screen::Dashboard));

    // Plus opens the quit dialog; a second press closes it.
    InputState plus;
    plus.plus = true;
    CHECK(renderer.handle_input(plus, 1280.0f, 720.0f));
    CHECK_EQ(state.dialog, 2);
    renderer.handle_input(plus, 1280.0f, 720.0f);
    CHECK_EQ(state.dialog, 0);

    // No input means no redraw.
    CHECK(!renderer.handle_input(InputState{}, 1280.0f, 720.0f));
}

TEST_CASE(ui_build_state_from_synthetic_horizon_profile) {
    HardwareProfile hw;
    hw.platform = PlatformKind::Horizon;
    hw.platform_name = "Nintendo Switch";
    hw.soc = "NVIDIA Tegra X1 (T210)";
    hw.hardware_revision = "Erista (HAC-001)";
    hw.revision_measured = true;
    hw.cfw = "Atmosphère";
    hw.atmosphere_version = "1.7.1";
    hw.mode = OperatingMode::Handheld;
    hw.applet_mode = false;
    hw.applet_mode_measured = true;
    hw.cpu.logical_cores = 4;
    hw.cpu.usable_cores = 3;
    hw.cpu.model_name = "Cortex-A57";
    hw.cpu.frequency_hz = 1020000000ull;
    hw.cpu.neon = true;
    hw.memory.total_bytes = 4ull * 1024 * 1024 * 1024;
    hw.memory.available_bytes = 3ull * 1024 * 1024 * 1024;
    hw.memory.app_heap_bytes = 3ull * 1024 * 1024 * 1024;
    hw.memory.heap_measured = true;
    hw.storage.valid = true;
    hw.storage.fs_type = "exFAT";
    hw.storage.free_bytes = 100ull * 1024 * 1024 * 1024;
    hw.display.width = 1280;
    hw.display.height = 720;
    hw.gpu.name = "GM20B (Maxwell)";

    Settings settings;
    settings.language = "de";
    settings.theme = "paper";
    settings.simple_mode = false;
    settings.context = 2048;
    settings.threads = 3;
    settings.api_enabled = true;

    UiStateInput in;
    in.hw = &hw;
    in.settings = &settings;
    in.api_running = true;  // the live server, not the saved flag
    in.screen = Screen::Hardware;
    in.lang = Lang::En;  // settings language wins
    const UiState state = build_ui_state(in);

    CHECK_EQ(static_cast<int>(state.screen), static_cast<int>(Screen::Hardware));
    CHECK_EQ(static_cast<int>(state.lang), static_cast<int>(Lang::De));
    CHECK_EQ(state.theme_name, std::string("paper"));
    CHECK(!state.simple_mode);
    CHECK(state.hardware_measured);
    CHECK(state.device_name.find("Erista") != std::string::npos);
    CHECK(state.device_note.find("Atmosphère") != std::string::npos);
    CHECK_EQ(state.ram_text, std::string("4.0 GB"));
    CHECK_EQ(state.ram_free_text, std::string("3.0 GB"));
    CHECK_EQ(state.cpu_clock_text, std::string("1020 MHz"));
    CHECK_EQ(state.backend_name, std::string("CPU"));
    CHECK_EQ(state.context, 2048);
    CHECK_EQ(state.threads, 3);
    CHECK(state.api_running);
    CHECK(!state.model_loaded);
    CHECK(state.hardware_stats.size() >= 8);
    CHECK(state.diagnostic_stats.size() >= 4);
    CHECK_EQ(state.profile, std::string("Balanced"));

    UiStateInput no_hw;
    const UiState fallback = build_ui_state(no_hw);
    CHECK(!fallback.hardware_measured);
    CHECK(fallback.device_name.find("Switch") != std::string::npos);
    CHECK_EQ(fallback.backend_name, std::string("CPU"));
    CHECK_EQ(fallback.composer, std::string("Load a model to start"));
}

TEST_CASE(ui_api_status_comes_from_running_server) {
    // A saved api_enabled flag must not claim a server that is not listening.
    Settings settings;
    settings.api_enabled = true;
    settings.api_port = 8080;
    settings.api_lan = true;
    UiStateInput in;
    in.settings = &settings;
    in.api_running = false;
    const UiState off = build_ui_state(in);
    CHECK(!off.api_running);
    CHECK_EQ(off.api_port, 8080);
    CHECK(off.api_lan);
    CHECK(off.api_token_required);
    in.api_running = true;
    CHECK(build_ui_state(in).api_running);
}

TEST_CASE(ui_settings_language_and_theme_roundtrip) {
    Settings s;
    s.language = "de";
    s.theme = "aurora";
    s.context = 4096;
    s.threads = 4;
    s.api_enabled = false;
    const Json j = s.to_json();
    const Settings back = Settings::from_json(j);
    CHECK_EQ(back.language, std::string("de"));
    CHECK_EQ(back.theme, std::string("aurora"));
    CHECK_EQ(back.context, static_cast<uint32_t>(4096));
    CHECK_EQ(back.threads, static_cast<uint32_t>(4));
    CHECK(!back.api_enabled);
    CHECK_EQ(static_cast<int>(theme_by_name(back.theme.c_str()).name[0]), static_cast<int>('a'));
}

TEST_CASE(ui_notice_expires_and_reports_changes) {
    UiState state;
    state.notice_ttl_ns = 1000;
    state.notice = "hello";
    CHECK(tick_notice(state, 100));    // notice appeared
    CHECK(!tick_notice(state, 200));   // unchanged
    CHECK(tick_notice(state, 1300));   // TTL elapsed
    CHECK(state.notice.empty());
    CHECK(!tick_notice(state, 1400));  // stays cleared

    state.notice = "second";
    CHECK(tick_notice(state, 5000));   // new notice restarts the TTL
    CHECK(!tick_notice(state, 5900));
    CHECK(tick_notice(state, 6100));
}

TEST_CASE(ui_console_exit_button_has_a_bounded_touch_target) {
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font.ok());
    if (!font.ok()) return;
    UiState state;
    UiRenderer renderer(state, *font);
    InputState tap;
    tap.touch_down = true;
    tap.touch_x = 1070.0f;
    tap.touch_y = 32.0f;
    renderer.handle_input(tap, 1280.0f, 720.0f);
    CHECK(!state.exit_requested);

    state.can_exit = true;
    renderer.handle_input(tap, 1280.0f, 720.0f);
    CHECK(!state.exit_requested);
    tap.touch_x = 1230.0f;
    renderer.handle_input(tap, 1280.0f, 720.0f);
    CHECK(state.exit_requested);
}

TEST_CASE(ui_brand_raster_respects_canvas_clip) {
    Canvas canvas(24, 24);
    canvas.clear(Color{1, 2, 3, 255});
    canvas.push_clip(Rect{8, 8, 8, 8});
    paint_brand_mark(canvas, Rect{4, 4, 16, 16});
    canvas.pop_clip();
    const auto& pixels = canvas.pixels();
    const auto offset = [](int x, int y) { return (y * 24 + x) * 4; };
    CHECK_EQ(pixels[offset(6, 12) + 2], 3);
    CHECK(pixels[offset(12, 12) + 2] > 30);
}

TEST_CASE(ui_renders_audio_tools_video_and_settings_screens) {
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font.ok());
    if (!font.ok()) return;
    UiState state;
    state.audio_files = {"track_1.wav"};
    state.video_clips = {"clip_aurora"};
    state.doc_files = {"report.pdf"};
    state.memory_items = {"console: Switch V1"};
    state.compute_mode = "Hybrid (Exp.)";
    state.persona = "coder";

    Canvas canvas(1280, 720);
    UiRenderer renderer(state, *font);
    state.connectors = {{"chatgpt", "ChatGPT MCP", "http://192.168.1.10:3001/mcp", "chatgpt", "Ready", true, true, 1,
                         {"ask"}}};
    state.audio_waveform_peaks = {0.2f, 0.7f, 0.4f, 0.9f};
    for (Screen scr : {Screen::Audio, Screen::Tools, Screen::Connectors, Screen::Video, Screen::Settings}) {
        state.screen = scr;
        canvas.clear(Color{0, 0, 0, 255});
        renderer.render(canvas);
        bool non_zero = false;
        for (size_t i = 0; i < canvas.pixels().size(); i += 17) {
            if (canvas.pixels()[i] != 0) {
                non_zero = true;
                break;
            }
        }
        CHECK(non_zero);
    }

    // Viewer overlay inside Tools scrolls & closes on B
    RenderedDocument vdoc;
    vdoc.filename = "guide.md";
    vdoc.kind = FileRenderKind::Markdown;
    vdoc.content_height = 900.0f;
    vdoc.lines.push_back({1, "", "Title"});
    state.screen = Screen::Tools;
    state.viewer_doc = &vdoc;
    state.viewer_open = true;
    renderer.render(canvas);
    InputState scroll_dn;
    scroll_dn.zr = true;
    CHECK(renderer.handle_input(scroll_dn, 1280.0f, 720.0f));
    CHECK(state.viewer_scroll > 0.0f);
    InputState close_b;
    close_b.b = true;
    CHECK(renderer.handle_input(close_b, 1280.0f, 720.0f));
    CHECK(!state.viewer_open);
    CHECK(state.screen == Screen::Tools);

    // Pop-up VirtualKeyboard intercepts input without navigating underlying screens
    VirtualKeyboard vkb;
    vkb.open("Prompt", "abc");
    state.vkb = &vkb;
    state.screen = Screen::Chat;
    InputState vkb_nav;
    vkb_nav.b = true;
    CHECK(renderer.handle_input(vkb_nav, 1280.0f, 720.0f));
    CHECK(!vkb.is_open());
    CHECK(state.screen == Screen::Chat);  // did NOT exit Chat to Dashboard!
}

TEST_CASE(ui_themes_pass_wcag_aa_contrast_floor_and_dashboard_touch_navigates) {
    auto linearize = [](uint8_t c) {
        const double v = static_cast<double>(c) / 255.0;
        return (v <= 0.03928) ? (v / 12.92) : std::pow((v + 0.055) / 1.055, 2.4);
    };
    auto lum = [&](Color c) {
        return 0.2126 * linearize(c.r) + 0.7152 * linearize(c.g) + 0.0722 * linearize(c.b);
    };
    auto ratio = [&](Color a, Color b) {
        const double l1 = lum(a);
        const double l2 = lum(b);
        return (std::max(l1, l2) + 0.05) / (std::min(l1, l2) + 0.05);
    };

    for (const char* name : {"midnight", "aurora", "paper", "contrast"}) {
        const Theme t = theme_by_name(name);
        CHECK(ratio(t.text, t.bg) >= 10.0);
        CHECK(ratio(t.text, t.surface) >= 9.0);
        CHECK(ratio(t.muted, t.surface) >= 4.5);
        CHECK(ratio(t.faint, t.surface) >= 4.5);
        CHECK(ratio(t.on_accent, t.accent) >= 4.5);
    }

    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font.ok());
    if (!font.ok()) return;
    UiState state;
    state.screen = Screen::Dashboard;
    UiRenderer renderer(state, *font);
    InputState tap;
    tap.touch_down = true;
    tap.touch_x = 320.0f;
    tap.touch_y = 212.0f;  // Zone 1 primary "Browse Hugging Face" CTA
    CHECK(renderer.handle_input(tap, 1280.0f, 720.0f));
    CHECK(state.screen == Screen::HuggingFace);
}
