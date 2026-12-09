// Shared UI shell: Graphite Instrument chrome, Switch hardware keycaps, dashboard, and chat.
// Styled according to unslop-anything monochrome + brand accent principles (>= 4.5:1 contrast,
// hairline structural grouping, zero decorative blobs or nested-card clutter).
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/ui.hpp"
#include "tn/vkb.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "tn/cloud_chat.hpp"
#include "tn/version.hpp"

namespace tn {
namespace {

constexpr int kIconDashboard = 0;
constexpr int kIconChat = 1;
constexpr int kIconImage = 2;
constexpr int kIconVideo = 3;
constexpr int kIconCloud = 4;
constexpr int kIconFlame = 5;
constexpr int kIconBox = 6;
constexpr int kIconDownload = 7;
constexpr int kIconLayers = 8;
constexpr int kIconGrid = 9;
constexpr int kIconChip = 10;
constexpr int kIconGauge = 11;
constexpr int kIconGear = 12;
constexpr int kIconTerminal = 13;
constexpr int kIconAudio = 19;
constexpr int kIconTools = 20;
constexpr int kIconConnectors = 21;

std::string display_message(const UiChatMessage& message) {
    const auto& text = message.text;
    constexpr char open[] = "<think>";
    constexpr char close[] = "</think>";
    if (message.role == "assistant" && text.compare(0, sizeof(open) - 1, open) == 0) {
        const auto first_content = text.find_first_not_of(" \t\r\n", sizeof(open) - 1);
        if (first_content != std::string::npos && text.compare(first_content, sizeof(close) - 1, close) == 0) {
            const auto answer = text.find_first_not_of(" \t\r\n", first_content + sizeof(close) - 1);
            return answer == std::string::npos ? std::string() : text.substr(answer);
        }
    }
    return text;
}

bool split_keycap_prefix(const std::string& text, std::string* cap_out, std::string* label_out) {
    static const char* const kCaps[] = {"ZL", "ZR", "A", "B", "X", "Y", "L", "R", "+", "-"};
    for (const char* cap : kCaps) {
        const size_t len = std::strlen(cap);
        if (text.size() > len + 2 && text.compare(0, len, cap) == 0 && text[len] == ' ' && text[len + 1] == ' ') {
            if (cap_out) *cap_out = cap;
            if (label_out) *label_out = text.substr(len + 2);
            return true;
        }
    }
    return false;
}

std::string one_dec_str(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.1f", v);
    return buf;
}

}  // namespace

std::vector<Screen> visible_screens(const UiState& state) {
    if (state.simple_mode) {
        return {Screen::Dashboard, Screen::Chat, Screen::Cloud, Screen::Image, Screen::Audio,
                Screen::Tools, Screen::Connectors, Screen::Models, Screen::Downloads, Screen::Settings};
    }
    // Setup opens from the dashboard. Diagnostics can render on demand.
    return {Screen::Dashboard, Screen::Chat, Screen::Cloud, Screen::Image, Screen::Video,
            Screen::Audio,     Screen::Tools, Screen::Connectors, Screen::HuggingFace, Screen::Civitai,
            Screen::Models,    Screen::Downloads, Screen::Lora, Screen::Extensions, Screen::Hardware,
            Screen::Benchmarks, Screen::Settings, Screen::Logs};
}

const char* screen_slug(Screen s) {
    switch (s) {
        case Screen::Dashboard: return "dashboard";
        case Screen::Chat: return "chat";
        case Screen::Image: return "image";
        case Screen::Video: return "video";
        case Screen::Audio: return "audio";
        case Screen::Tools: return "tools";
        case Screen::Connectors: return "connectors";
        case Screen::HuggingFace: return "huggingface";
        case Screen::Civitai: return "civitai";
        case Screen::Models: return "models";
        case Screen::Downloads: return "downloads";
        case Screen::Lora: return "lora";
        case Screen::Extensions: return "extensions";
        case Screen::Hardware: return "hardware";
        case Screen::Benchmarks: return "benchmarks";
        case Screen::Settings: return "settings";
        case Screen::Logs: return "logs";
        case Screen::Diagnostics: return "diagnostics";
        case Screen::Setup: return "setup";
        case Screen::Cloud: return "cloud";
        case Screen::Sandbox: return "sandbox";
        default: return "dashboard";
    }
}

bool screen_from_slug(const std::string& slug, Screen* out) {
    for (int i = 0; i < static_cast<int>(Screen::Count); ++i) {
        if (slug == screen_slug(static_cast<Screen>(i))) {
            if (out) *out = static_cast<Screen>(i);
            return true;
        }
    }
    return false;
}

const char* screen_title(Screen s, Lang lang) {
    const bool de = lang == Lang::De;
    switch (s) {
        case Screen::Dashboard: return translate_ui(lang, "Dashboard", "Übersicht");
        case Screen::Chat: return translate_ui(lang, "Local chat", "Lokaler Chat");
        case Screen::Cloud: return translate_ui(lang, "Cloud Chat", "Cloud Chat");
        case Screen::Sandbox: return translate_ui(lang, "Sandbox", "Sandbox");
        case Screen::Setup: return translate_ui(lang, "Setup", "Einrichtung");
        case Screen::Image: return translate_ui(lang, "Image Studio", "Bildstudio");
        case Screen::Video: return translate_ui(lang, "Cinema Studio", "Kino-Studio");
        case Screen::Audio: return translate_ui(lang, "Audio Studio", "Audiostudio");
        case Screen::Tools: return translate_ui(lang, "Tools & Viewer", "Tools & Viewer");
        case Screen::Connectors: return translate_ui(lang, "MCP Connectors", "MCP-Konnektoren");
        case Screen::HuggingFace: return "Hugging Face";
        case Screen::Civitai: return "Civitai";
        case Screen::Models: return translate_ui(lang, "Installed Models", "Installierte Modelle");
        case Screen::Downloads: return translate_ui(lang, "Download Manager", "Downloads");
        case Screen::Lora: return de ? "LoRA Manager" : "LoRA Manager";
        case Screen::Extensions: return translate_ui(lang, "Extensions", "Erweiterungen");
        case Screen::Hardware: return de ? "Hardware Center" : "Hardware Center";
        case Screen::Benchmarks: return de ? "Benchmarks" : "Benchmark Center";
        case Screen::Settings: return translate_ui(lang, "Settings", "Einstellungen");
        case Screen::Logs: return translate_ui(lang, "Logs & Diagnostics", "Logs und Diagnose");
        case Screen::Diagnostics: return de ? "Diagnose (M0)" : "Diagnostics (M0)";
        default: return "";
    }
}

UiRenderer::UiRenderer(UiState& state, const Font& font)
    : state_(state), font_(font), theme_(theme_by_name(state.theme_name.c_str())) {}

void UiRenderer::render(Canvas& canvas) {
    width_ = static_cast<float>(canvas.width());
    height_ = static_cast<float>(canvas.height());
    scale_ = std::clamp(height_ / 720.0f, 0.75f, 1.75f);
    theme_ = theme_by_name(state_.theme_name.c_str());

    canvas.clear(theme_.bg);

    draw_sidebar(canvas);
    draw_topbar(canvas);
    draw_screen(canvas);
    if (!state_.notice.empty()) {
        const Rect area = content_area();
        const Rect notice{area.x + S(16.0f), area.bottom() - S(52.0f), area.w - S(32.0f), S(42.0f)};
        const Color tone = state_.notice_tone == "danger" ? theme_.danger :
                           state_.notice_tone == "warn" ? theme_.warn :
                           state_.notice_tone == "success" ? theme_.success : theme_.accent;
        canvas.shadow(notice, S(6.0f), S(10.0f), Color(0, 0, 0, 95));
        canvas.fill_round_rect(notice, S(6.0f), theme_.surface_hi);
        canvas.stroke_round_rect(notice, S(6.0f), 1.0f, tone);
        status_dot(canvas, notice.x + S(16.0f), notice.cy(), tone);
        canvas.text(font_, font_.ellipsize(state_.notice, S(13.0f), notice.w - S(42.0f)),
                    notice.x + S(30.0f), notice.y + S(12.0f), S(13.0f), theme_.text);
    }
    if (state_.vkb && state_.vkb->is_open()) {
        state_.vkb->render(canvas, font_, theme_, width_, height_);
    }
    if (state_.show_perf_hud) {
        const std::string hud =
            "HUD | " + state_.backend_name + " (" + state_.compute_mode + "/" + state_.kv_quant + ")" +
            " | PP " + (state_.pp_tps > 0 ? one_dec_str(state_.pp_tps) : "—") +
            " TG " + (state_.tg_tps > 0 ? one_dec_str(state_.tg_tps) : "—") + " tok/s" +
            (state_.battery_pct >= 0 ? (" | BAT " + std::to_string(state_.battery_pct) + "%") : "") +
            " | Plugins " + std::to_string(state_.plugins.size());
        const Rect hr{S(230.0f), S(62.0f), std::min(width_ - S(254.0f), S(640.0f)), S(24.0f)};
        canvas.fill_round_rect(hr, S(4.0f), theme_.surface_hi.with_alpha(235));
        canvas.stroke_round_rect(hr, S(4.0f), 1.0f, theme_.accent);
        canvas.text(font_, font_.ellipsize(hud, S(10.5f), hr.w - S(16.0f)), hr.x + S(8.0f), hr.y + S(5.5f),
                    S(10.5f), theme_.text);
    }
}

Rect UiRenderer::content_area() const {
    const float sidebar_w = S(216.0f);
    const float top_h = S(60.0f);
    return Rect{sidebar_w + S(24.0f), top_h + S(20.0f), width_ - sidebar_w - S(48.0f), height_ - top_h - S(36.0f)};
}

void UiRenderer::status_dot(Canvas& c, float x, float y, Color color) {
    c.fill_circle(x, y, S(3.0f), color);
}

void UiRenderer::draw_sidebar_item(Canvas& c, Rect r, int index, const char* label, int icon_id) {
    const bool active = static_cast<int>(state_.screen) == index;
    if (active) {
        c.fill_round_rect(r, S(5.0f), theme_.surface_hi);
        c.fill_rect(Rect{r.x, r.y + S(5.0f), S(2.5f), r.h - S(10.0f)}, theme_.accent);
    }
    const Color fg = active ? theme_.text : theme_.muted;
    icon(c, icon_id, Rect{r.x + S(12.0f), r.cy() - S(8.0f), S(15.0f), S(15.0f)}, active ? theme_.accent : fg);
    c.text(font_, label ? label : "", r.x + S(36.0f), r.cy() - S(8.5f), S(13.0f), fg);
}

void UiRenderer::draw_sidebar(Canvas& canvas) {
    const float w = S(216.0f);
    canvas.fill_rect(Rect{0, 0, w, height_}, theme_.sidebar);
    canvas.fill_rect(Rect{w - 1.0f, 0, 1.0f, height_}, theme_.border);

    // Clean brand mark (no glowing rings)
    const Rect logo{S(20.0f), S(16.0f), S(32.0f), S(32.0f)};
    canvas.fill_round_rect(logo, S(6.0f), theme_.accent);
    paint_brand_mark(canvas, logo.inset(S(3.0f)));
    canvas.text(font_, "TegraNova", logo.right() + S(10.0f), logo.y + S(1.0f), S(16.0f), theme_.text);
    canvas.text(font_, "Switch AI", logo.right() + S(10.0f), logo.y + S(20.0f), S(10.5f), theme_.muted);

    float y = S(74.0f);
    const float sec_step = state_.simple_mode ? S(16.0f) : S(15.0f);
    const float item_h = state_.simple_mode ? S(30.0f) : S(25.0f);
    const float item_step = state_.simple_mode ? S(32.0f) : S(27.0f);
    const auto section = [&](const char* en, const char* de) {
        canvas.text(font_, T(en, de), S(24.0f), y, S(10.5f), theme_.faint);
        y += sec_step;
    };
    const auto item = [&](Screen s, const std::string& label, int icon_id) {
        const Rect r{S(12.0f), y, w - S(24.0f), item_h};
        draw_sidebar_item(canvas, r, static_cast<int>(s), label.c_str(), icon_id);
        y += item_step;
    };

    if (state_.simple_mode) {
        section("Start", "Start");
        item(Screen::Dashboard, T("Dashboard", "Übersicht"), kIconDashboard);
        item(Screen::Chat, T("Chat", "Chat"), kIconChat);
        item(Screen::Cloud, T("Cloud Chat", "Cloud Chat"), kIconCloud);
        item(Screen::Image, T("Images", "Bilder"), kIconImage);
        item(Screen::Audio, T("Audio", "Audio"), kIconAudio);
        item(Screen::Tools, T("Tools", "Tools"), kIconTools);
        item(Screen::Connectors, T("Connectors", "Konnektoren"), kIconConnectors);
        item(Screen::Models, T("Models", "Modelle"), kIconBox);
        item(Screen::Downloads, T("Downloads", "Downloads"), kIconDownload);
        section("System", "System");
        item(Screen::Settings, T("Settings", "Einstellungen"), kIconGear);
    } else {
        section("Studio", "Studio");
        item(Screen::Dashboard, T("Dashboard", "Übersicht"), kIconDashboard);
        item(Screen::Chat, T("Chat", "Chat"), kIconChat);
        item(Screen::Cloud, T("Cloud Chat", "Cloud Chat"), kIconCloud);
        item(Screen::Image, T("Image", "Bild"), kIconImage);
        item(Screen::Video, T("Cinema", "Kino"), kIconVideo);
        item(Screen::Audio, T("Audio", "Audio"), kIconAudio);
        item(Screen::Tools, T("Tools", "Tools"), kIconTools);
        item(Screen::Connectors, T("MCP Apps", "MCP-Apps"), kIconConnectors);
        section("Library", "Bibliothek");
        item(Screen::HuggingFace, "Hugging Face", kIconCloud);
        item(Screen::Civitai, "Civitai", kIconFlame);
        item(Screen::Models, T("Installed", "Installiert"), kIconBox);
        item(Screen::Downloads, T("Downloads", "Downloads"), kIconDownload);
        item(Screen::Lora, "LoRA", kIconLayers);
        item(Screen::Extensions, T("Extensions", "Erweiterungen"), kIconGrid);
        section("System", "System");
        item(Screen::Hardware, T("Hardware", "Hardware"), kIconChip);
        item(Screen::Benchmarks, T("Benchmarks", "Benchmarks"), kIconGauge);
        item(Screen::Settings, T("Settings", "Einstellungen"), kIconGear);
        item(Screen::Logs, T("Logs", "Logs"), kIconTerminal);
    }

    // Footer status (clean facts, no decorative dot on static runtime label)
    const Rect footer{0, height_ - S(72.0f), w, S(72.0f)};
    canvas.fill_rect(Rect{0, footer.y, w, 1.0f}, theme_.border);
    canvas.text(font_, T("CPU Runtime", "CPU-Runtime"), footer.x + S(20.0f), footer.y + S(14.0f), S(12.0f),
                theme_.text);
    canvas.text(font_,
                std::string("v") + kVersionString + " / " + (state_.hardware_measured ? T("Switch", "Switch") : T("Host", "Host")),
                footer.x + S(20.0f), footer.y + S(32.0f), S(10.5f), theme_.muted);
    if (state_.api_running) {
        canvas.fill_round_rect(Rect{footer.x + S(18.0f), footer.y + S(48.0f), w - S(36.0f), S(18.0f)}, S(4.0f),
                               theme_.warn.with_alpha(26));
        const std::string api_label = std::string(state_.api_lan ? "API LAN :" : "API :") + std::to_string(state_.api_port);
        canvas.text(font_, api_label, footer.x + S(26.0f), footer.y + S(50.0f), S(10.0f), theme_.warn);
    }
}

Rect UiRenderer::exit_button() const {
    return Rect{width_ - S(100.0f), S(16.0f), S(76.0f), S(28.0f)};
}

void UiRenderer::draw_topbar(Canvas& canvas) {
    const float sidebar_w = S(216.0f);
    canvas.fill_rect(Rect{sidebar_w, 0, width_ - sidebar_w, S(60.0f)}, theme_.bg);
    canvas.fill_rect(Rect{sidebar_w, S(60.0f) - 1.0f, width_ - sidebar_w, 1.0f}, theme_.border);
    const std::string t = screen_title(state_.screen, state_.lang);
    canvas.text(font_, t, sidebar_w + S(24.0f), S(18.0f), S(19.0f), theme_.text);

    // Only show a subtitle in topbar when it carries concrete live state rather than filler.
    std::string fact;
    if (state_.screen == Screen::Models && !state_.models.empty()) {
        fact = std::to_string(state_.models.size()) + T(" on SD", " auf SD");
    } else if (state_.screen == Screen::Video) {
        fact = state_.cinema_camera + " / " + state_.cinema_look;
    } else if (state_.screen == Screen::Connectors && !state_.connectors.empty()) {
        size_t active = 0;
        for (const auto& m : state_.connectors) if (m.enabled) ++active;
        fact = std::to_string(active) + "/" + std::to_string(state_.connectors.size()) + T(" active", " aktiv");
    }
    if (!fact.empty()) {
        const float tw = font_.measure(t, S(19.0f));
        canvas.text(font_, fact, sidebar_w + S(24.0f) + tw + S(14.0f), S(23.0f), S(11.5f), theme_.muted);
    }

    // Right-side status & hardware pills (dots ONLY on genuine active status)
    float x = width_ - S(24.0f);
    if (state_.can_exit) {
        const Rect quit = exit_button();
        button(canvas, quit, T("Exit", "Beenden"), false);
        x = quit.x - S(8.0f);
    }
    const auto pill_right = [&](const std::string& text, Color fg, Color bg, Color border_col, bool has_dot) {
        const float w = font_.measure(text, S(11.0f)) + (has_dot ? S(28.0f) : S(20.0f));
        x -= w;
        const Rect r{x, S(17.0f), w, S(26.0f)};
        canvas.fill_round_rect(r, S(5.0f), bg);
        canvas.stroke_round_rect(r, S(5.0f), 1.0f, border_col);
        if (has_dot) canvas.fill_circle(r.x + S(11.0f), r.cy(), S(2.8f), fg);
        canvas.text(font_, text, r.x + (has_dot ? S(19.0f) : S(10.0f)), r.y + S(6.5f), S(11.0f), fg);
        x -= S(8.0f);
    };
    pill_right(state_.mode_label, theme_.muted, theme_.surface, theme_.border, false);
    if (state_.battery_pct >= 0) {
        const Color bcol = state_.battery_pct <= 15 ? theme_.danger :
                           state_.battery_pct <= 35 ? theme_.warn : theme_.success;
        pill_right("BAT " + std::to_string(state_.battery_pct) + "%", bcol, theme_.surface,
                   bcol.with_alpha(110), false);
    }
    if (state_.model_loaded) {
        pill_right(state_.backend_name, theme_.success, theme_.surface, theme_.success.with_alpha(110), true);
    }
    pill_right(std::string("RAM ") + state_.ram_text, theme_.muted, theme_.surface, theme_.border, false);
    if (!state_.connectors.empty()) {
        size_t active_mcp = 0;
        for (const auto& m : state_.connectors) if (m.enabled) ++active_mcp;
        const bool any_on = active_mcp > 0;
        pill_right("MCP " + std::to_string(active_mcp) + "/" + std::to_string(state_.connectors.size()),
                   any_on ? theme_.success : theme_.muted, theme_.surface,
                   any_on ? theme_.success.with_alpha(100) : theme_.border, any_on);
    }
    if (state_.screen == Screen::Cloud) {
        pill_right("HTTPS", theme_.accent_hi, theme_.surface, theme_.accent.with_alpha(110), true);
    } else if (state_.screen == Screen::Chat || state_.screen == Screen::Setup) {
        pill_right("Offline", theme_.success, theme_.surface, theme_.success.with_alpha(100), true);
    }
}

void UiRenderer::draw_screen(Canvas& canvas) {
    canvas.push_clip(Rect{0, S(60.0f), width_, height_ - S(60.0f)});
    switch (state_.screen) {
        case Screen::Dashboard: draw_dashboard(canvas); break;
        case Screen::Chat: draw_chat(canvas); break;
        case Screen::Cloud: draw_chat(canvas); break;
        case Screen::Setup: draw_setup(canvas); break;
        case Screen::Sandbox: draw_sandbox(canvas); break;
        case Screen::Image: draw_image(canvas); break;
        case Screen::Video: draw_video(canvas); break;
        case Screen::Audio: draw_audio(canvas); break;
        case Screen::Tools: draw_tools(canvas); break;
        case Screen::Connectors: draw_connectors(canvas); break;
        case Screen::HuggingFace: draw_hub(canvas, false); break;
        case Screen::Civitai: draw_hub(canvas, true); break;
        case Screen::Models: draw_models(canvas); break;
        case Screen::Downloads: draw_downloads(canvas); break;
        case Screen::Lora: draw_lora(canvas); break;
        case Screen::Extensions: draw_extensions(canvas); break;
        case Screen::Hardware: draw_hardware(canvas); break;
        case Screen::Benchmarks: draw_benchmarks(canvas); break;
        case Screen::Settings: draw_settings(canvas); break;
        case Screen::Logs: draw_logs(canvas); break;
        case Screen::Diagnostics: draw_diagnostics(canvas); break;
        default: break;
    }
    canvas.pop_clip();
}

// ---------------------------------------------------------------- widgets

void UiRenderer::card(Canvas& c, Rect r, bool raised, bool interactive) {
    c.fill_round_rect(r, S(theme_.radius), raised ? theme_.surface_hi : theme_.surface);
    c.stroke_round_rect(r, S(theme_.radius), 1.0f, interactive ? theme_.accent.with_alpha(150) : theme_.border);
}

void UiRenderer::hline(Canvas& c, float x, float y, float w) {
    if (w > 0.0f) c.fill_rect(Rect{x, y, w, 1.0f}, theme_.border);
}

void UiRenderer::vline(Canvas& c, float x, float y, float h) {
    if (h > 0.0f) c.fill_rect(Rect{x, y, 1.0f, h}, theme_.border);
}

float UiRenderer::keycap(Canvas& c, float x, float cy, const std::string& cap, bool on_primary) {
    const float w = std::max(S(19.0f), font_.measure(cap, S(10.0f)) + S(10.0f));
    const float h = S(18.0f);
    const Rect r{x, cy - h * 0.5f, w, h};
    const Color bg = on_primary ? theme_.on_accent.with_alpha(36) : theme_.bg;
    const Color border = on_primary ? theme_.on_accent.with_alpha(110) : theme_.border;
    const Color fg = on_primary ? theme_.on_accent : theme_.text;
    c.fill_round_rect(r, S(4.0f), bg);
    c.stroke_round_rect(r, S(4.0f), 1.0f, border);
    c.text_center(font_, cap, r, S(10.0f), fg);
    return w;
}

void UiRenderer::section_label(Canvas& c, Rect r, const std::string& text) {
    c.text(font_, text, r.x, r.y, S(12.0f), theme_.muted);
}

void UiRenderer::title(Canvas& c, Rect r, const std::string& text, float size) {
    c.text(font_, text, r.x, r.y, S(size), theme_.text);
}

void UiRenderer::paragraph(Canvas& c, Rect r, const std::string& text, Color color, float size) {
    const auto lines = font_.wrap(text, S(size), r.w);
    float y = r.y;
    for (const auto& line : lines) {
        c.text(font_, line, r.x, y, S(size), color);
        y += S(size * 1.45f);
    }
}

void UiRenderer::badge(Canvas& c, Rect r, const std::string& text, int tone) {
    Color fg = theme_.muted;
    Color bg = theme_.surface_hi;
    switch (tone) {
        case 1: fg = theme_.accent_hi; bg = theme_.accent.with_alpha(26); break;
        case 2: fg = theme_.success; bg = theme_.success.with_alpha(24); break;
        case 3: fg = theme_.warn; bg = theme_.warn.with_alpha(24); break;
        case 4: fg = theme_.danger; bg = theme_.danger.with_alpha(24); break;
        case 5: fg = theme_.teal; bg = theme_.teal.with_alpha(22); break;
        default: break;
    }
    c.fill_round_rect(r, S(5.0f), bg);
    c.text_center(font_, text, r, S(10.5f), fg);
}

void UiRenderer::button(Canvas& c, Rect r, const std::string& text, bool primary, bool enabled) {
    const Color bg = !enabled ? theme_.surface : (primary ? theme_.accent : theme_.surface_hi);
    const Color fg = !enabled ? theme_.faint : (primary ? theme_.on_accent : theme_.text);
    c.fill_round_rect(r, S(6.0f), bg);
    if (!primary || !enabled) c.stroke_round_rect(r, S(6.0f), 1.0f, theme_.border);

    std::string cap;
    std::string label;
    if (r.w >= S(74.0f) && split_keycap_prefix(text, &cap, &label)) {
        const float cap_w = keycap(c, r.x + S(10.0f), r.cy(), cap, primary && enabled);
        const float tx = r.x + S(10.0f) + cap_w + S(8.0f);
        const float avail = std::max(S(16.0f), r.right() - tx - S(8.0f));
        c.text(font_, font_.ellipsize(label, S(12.5f), avail), tx, r.cy() - S(7.5f), S(12.5f), fg);
    } else {
        c.text_center(font_, font_.ellipsize(text, S(12.5f), std::max(S(8.0f), r.w - S(10.0f))), r, S(12.5f), fg);
    }
}

void UiRenderer::progress(Canvas& c, Rect r, float t, Color color) {
    c.fill_round_rect(r, r.h * 0.5f, theme_.surface_hi);
    const float w = std::clamp(t, 0.0f, 1.0f) * r.w;
    if (w > 0.5f) c.fill_round_rect(Rect{r.x, r.y, w, r.h}, r.h * 0.5f, color);
}

void UiRenderer::empty_state(Canvas& c, Rect r, const std::string& heading, const std::string& sub) {
    const float cy = r.cy();
    icon(c, kIconBox, Rect{r.cx() - S(13.0f), cy - S(46.0f), S(26.0f), S(26.0f)}, theme_.faint);
    c.text_center(font_, heading, Rect{r.x, cy - S(10.0f), r.w, S(22.0f)}, S(14.5f), theme_.text);
    c.push_clip(Rect{r.x + S(24.0f), cy + S(18.0f), r.w - S(48.0f), S(48.0f)});
    const auto lines = font_.wrap(sub, S(12.0f), r.w - S(48.0f));
    float y = cy + S(18.0f);
    for (const auto& line : lines) {
        c.text_center(font_, line, Rect{r.x, y, r.w, S(17.0f)}, S(12.0f), theme_.muted);
        y += S(17.0f);
    }
    c.pop_clip();
}

void UiRenderer::chip(Canvas& c, Rect r, const std::string& text, bool active, bool small) {
    const Color bg = active ? theme_.accent.with_alpha(26) : theme_.surface_hi;
    const Color fg = active ? theme_.accent_hi : theme_.muted;
    c.fill_round_rect(r, S(5.0f), bg);
    c.stroke_round_rect(r, S(5.0f), 1.0f, active ? theme_.accent.with_alpha(110) : theme_.border);
    std::string cap;
    std::string label;
    if (r.w >= S(90.0f) && r.h >= S(22.0f) && split_keycap_prefix(text, &cap, &label)) {
        const float cap_w = keycap(c, r.x + S(8.0f), r.cy(), cap, false);
        const float tx = r.x + S(8.0f) + cap_w + S(8.0f);
        const float avail = std::max(S(16.0f), r.right() - tx - S(8.0f));
        c.text(font_, font_.ellipsize(label, small ? S(10.0f) : S(11.5f), avail), tx,
               r.cy() - (small ? S(6.0f) : S(7.0f)), small ? S(10.0f) : S(11.5f), fg);
    } else {
        c.text_center(font_, font_.ellipsize(text, small ? S(10.0f) : S(11.5f), std::max(S(16.0f), r.w - S(12.0f))), r,
                      small ? S(10.0f) : S(11.5f), fg);
    }
}

void UiRenderer::table_header(Canvas& c, Rect r, const std::vector<std::string>& cols,
                              const std::vector<float>& weights) {
    float x = r.x;
    const float total = r.w;
    float sum = 0;
    for (float w : weights) sum += w;
    for (size_t i = 0; i < cols.size(); ++i) {
        const float w = total * weights[i] / sum;
        c.text(font_, cols[i], x, r.y, S(11.0f), theme_.muted);
        x += w;
    }
}

void UiRenderer::icon(Canvas& c, int id, Rect r, Color color) {
    const float u = std::min(r.w, r.h) / 16.0f;
    const float x = r.x;
    const float y = r.y;
    const auto rr = [&](float rx, float ry, float rw, float rh, float rad) {
        c.fill_round_rect(Rect{x + rx * u, y + ry * u, rw * u, rh * u}, rad * u, color);
    };
    const auto ln = [&](float x0, float y0, float x1, float y1, float t) {
        c.line(x + x0 * u, y + y0 * u, x + x1 * u, y + y1 * u, t * u, color);
    };
    switch (id) {
        case kIconDashboard:
            rr(2, 2, 5, 5, 1.4f);
            rr(9, 2, 5, 5, 1.4f);
            rr(2, 9, 5, 5, 1.4f);
            rr(9, 9, 5, 5, 1.4f);
            break;
        case kIconChat:
            c.stroke_round_rect(Rect{x + 1.5f * u, y + 2 * u, 13 * u, 10 * u}, 3 * u, 1.6f * u, color);
            ln(4.5f, 12, 4.5f, 15, 1.6f);
            ln(4.5f, 15, 8, 12, 1.6f);
            rr(5, 6, 1.4f, 1.4f, 0.7f);
            rr(7.4f, 6, 1.4f, 1.4f, 0.7f);
            rr(9.8f, 6, 1.4f, 1.4f, 0.7f);
            break;
        case kIconImage:
            c.stroke_round_rect(Rect{x + 1.5f * u, y + 2.5f * u, 13 * u, 11 * u}, 2.5f * u, 1.5f * u, color);
            c.fill_circle(x + 5.2f * u, y + 6.2f * u, 1.2f * u, color);
            c.fill_triangle(x + 3 * u, y + 12 * u, x + 8 * u, y + 6.5f * u, x + 12.5f * u, y + 12 * u, color);
            break;
        case kIconVideo:
            c.stroke_round_rect(Rect{x + 1.5f * u, y + 3 * u, 13 * u, 10 * u}, 2.5f * u, 1.5f * u, color);
            c.fill_triangle(x + 6.5f * u, y + 6 * u, x + 6.5f * u, y + 10 * u, x + 10.5f * u, y + 8 * u, color);
            break;
        case kIconCloud:
            c.fill_circle(x + 5.5f * u, y + 9.5f * u, 3.0f * u, color);
            c.fill_circle(x + 9.0f * u, y + 7.0f * u, 3.6f * u, color);
            c.fill_circle(x + 12.0f * u, y + 9.8f * u, 2.6f * u, color);
            c.fill_rect(Rect{x + 5.0f * u, y + 9.0f * u, 7.5f * u, 4.0f * u}, color);
            break;
        case kIconFlame:
            c.fill_triangle(x + 8 * u, y + 1.5f * u, x + 3.6f * u, y + 9.5f * u, x + 12.4f * u, y + 9.5f * u, color);
            c.fill_circle(x + 8 * u, y + 10.5f * u, 4.2f * u, color);
            c.fill_circle(x + 8 * u, y + 11.5f * u, 1.9f * u, theme_.surface);
            break;
        case kIconBox:
            c.stroke_round_rect(Rect{x + 2.5f * u, y + 5 * u, 11 * u, 8.5f * u}, 2.0f * u, 1.5f * u, color);
            ln(2.5f, 5, 8, 1.6f, 1.5f);
            ln(13.5f, 5, 8, 1.6f, 1.5f);
            ln(8, 1.6f, 8, 5, 1.4f);
            break;
        case kIconDownload:
            ln(8, 2, 8, 10, 1.6f);
            ln(8, 10, 5, 7, 1.6f);
            ln(8, 10, 11, 7, 1.6f);
            ln(3, 13.5f, 13, 13.5f, 1.6f);
            break;
        case kIconLayers:
            for (int i = 0; i < 3; ++i) {
                const float oy = static_cast<float>(i) * 4.0f;
                ln(8, 2.5f + oy, 14, 5.0f + oy, 1.4f);
                ln(8, 2.5f + oy, 2, 5.0f + oy, 1.4f);
                ln(2, 5.0f + oy, 8, 7.5f + oy, 1.4f);
                ln(14, 5.0f + oy, 8, 7.5f + oy, 1.4f);
            }
            break;
        case kIconGrid:
            rr(2, 2, 4.4f, 4.4f, 1.2f);
            rr(9.6f, 2, 4.4f, 4.4f, 1.2f);
            rr(2, 9.6f, 4.4f, 4.4f, 1.2f);
            rr(9.6f, 9.6f, 4.4f, 4.4f, 1.2f);
            break;
        case kIconChip:
            c.stroke_round_rect(Rect{x + 3.5f * u, y + 3.5f * u, 9 * u, 9 * u}, 2.0f * u, 1.5f * u, color);
            c.fill_round_rect(Rect{x + 6.0f * u, y + 6.0f * u, 4 * u, 4 * u}, 1.0f * u, color);
            for (int i = 0; i < 3; ++i) {
                const float o = 4.5f + static_cast<float>(i) * 3.5f;
                ln(o, 1.5f, o, 3.5f, 1.3f);
                ln(o, 12.5f, o, 14.5f, 1.3f);
                ln(1.5f, o, 3.5f, o, 1.3f);
                ln(12.5f, o, 14.5f, o, 1.3f);
            }
            break;
        case kIconGauge:
            c.fill_ring(x + 8 * u, y + 9 * u, 6.6f * u, 5.2f * u, color);
            ln(8, 9, 11.4f, 5.6f, 1.6f);
            c.fill_circle(x + 8 * u, y + 9 * u, 1.2f * u, color);
            break;
        case kIconGear:
            c.fill_ring(x + 8 * u, y + 8 * u, 6.2f * u, 3.4f * u, color);
            for (int i = 0; i < 6; ++i) {
                const float a = static_cast<float>(i) * 3.14159265f / 3.0f;
                c.fill_circle(x + 8 * u + std::cos(a) * 6.4f * u, y + 8 * u + std::sin(a) * 6.4f * u, 1.3f * u, color);
            }
            break;
        case kIconTerminal:
            c.stroke_round_rect(Rect{x + 1.5f * u, y + 2.5f * u, 13 * u, 11 * u}, 2.5f * u, 1.5f * u, color);
            ln(4.5f, 6.0f, 6.5f, 8.0f, 1.5f);
            ln(6.5f, 8.0f, 4.5f, 10.0f, 1.5f);
            ln(8.5f, 10.5f, 11.5f, 10.5f, 1.5f);
            break;
        case kIconAudio:
            ln(2.5f, 9.5f, 2.5f, 12.5f, 1.8f);
            ln(5.5f, 6.0f, 5.5f, 13.5f, 1.8f);
            ln(8.5f, 3.0f, 8.5f, 14.0f, 1.8f);
            ln(11.5f, 5.0f, 11.5f, 12.5f, 1.8f);
            ln(14.0f, 8.0f, 14.0f, 11.5f, 1.8f);
            break;
        case kIconTools:
            c.stroke_round_rect(Rect{x + 2.5f * u, y + 2.0f * u, 11 * u, 12.0f * u}, 2.0f * u, 1.5f * u, color);
            ln(5.0f, 5.5f, 11.0f, 5.5f, 1.4f);
            ln(5.0f, 8.5f, 11.0f, 8.5f, 1.4f);
            ln(5.0f, 11.5f, 9.0f, 11.5f, 1.4f);
            break;
        case kIconConnectors:
            c.fill_circle(x + 4.0f * u, y + 4.5f * u, 2.2f * u, color);
            c.fill_circle(x + 12.0f * u, y + 4.5f * u, 2.2f * u, color);
            c.fill_circle(x + 8.0f * u, y + 12.0f * u, 2.4f * u, color);
            ln(4.0f, 4.5f, 8.0f, 12.0f, 1.5f);
            ln(12.0f, 4.5f, 8.0f, 12.0f, 1.5f);
            ln(4.0f, 4.5f, 12.0f, 4.5f, 1.3f);
            break;
        default:
            c.fill_circle(r.cx(), r.cy(), r.w * 0.4f, color);
            break;
    }
}

// ---------------------------------------------------------------- dashboard

void UiRenderer::draw_dashboard(Canvas& c) {
    const Rect area = content_area();

    // Zone 1: Active runtime hero band (content-first, no gradient banner or glowing brand tile)
    const Rect overview{area.x, area.y, area.w, S(168.0f)};
    card(c, overview, false, false);

    const float pad_x = overview.x + S(20.0f);
    const float text_w = overview.w - S(40.0f);
    const std::string status_tag = state_.model_loaded
        ? T("Active Local Model", "Aktives lokales Modell")
        : T("Offline Runtime Ready", "Offline-Runtime bereit");
    c.text(font_, status_tag, pad_x, overview.y + S(16.0f), S(11.5f),
           state_.model_loaded ? theme_.success : theme_.muted);

    const std::string headline = state_.model_loaded
        ? state_.model_name
        : T("Ready for local GGUF & offline studios", "Bereit für lokale GGUF-Modelle & Studios");
    c.text(font_, font_.ellipsize(headline, S(23.0f), text_w), pad_x, overview.y + S(36.0f), S(23.0f), theme_.text);

    if (state_.model_loaded) {
        const std::string specs = state_.model_arch + "  /  " + state_.model_quant + "  /  " + state_.compute_mode +
                                  "  /  " + state_.model_size_text;
        c.text(font_, font_.ellipsize(specs, S(13.0f), text_w), pad_x, overview.y + S(70.0f), S(13.0f), theme_.muted);
    } else {
        c.text(font_,
               font_.ellipsize(T("Load a GGUF model or launch Cinema 2.5D, Image, Audio WAV, PDF Viewer, or MCP Connectors.",
                                 "GGUF-Modell laden oder Kino-Studio, Bild, Audio-WAV, Datei-Viewer & MCP direkt starten."),
                               S(12.5f), text_w),
               pad_x, overview.y + S(70.0f), S(12.5f), theme_.muted);
    }

    const float btn_y = overview.y + S(116.0f);
    button(c, Rect{pad_x, btn_y, S(215.0f), S(36.0f)}, T("Y  Browse Hugging Face", "Y  Hugging Face öffnen"), true);
    button(c, Rect{pad_x + S(227.0f), btn_y, S(182.0f), S(36.0f)}, T("A  Installed models", "A  Installierte Modelle"), false);
    button(c, Rect{pad_x + S(421.0f), btn_y, S(162.0f), S(36.0f)}, T("X  Setup guide", "X  Einrichtung"), false);
    button(c, Rect{pad_x + S(595.0f), btn_y, S(178.0f), S(36.0f)}, T("R  Auto-Tune Switch", "R  Auto-Optimierung"), false);

    // Zone 2: 6 Quick-Launch Studio Cells (crisp flat hairline tiles, zero tinted square icon slop)
    const float tile_gap = S(12.0f);
    const float tiles_y = overview.bottom() + S(16.0f);
    const float tile_w = (area.w - tile_gap * 5.0f) / 6.0f;
    const float tile_h = S(98.0f);
    struct TileSpec {
        const char* title_en;
        const char* title_de;
        const char* sub_en;
        const char* sub_de;
        int icon_id;
    };
    const TileSpec tiles[6] = {
        {"AI Chat", "KI-Chat", "GGUF + Tools", "GGUF + Tools", kIconChat},
        {"Cinema Studio", "Kino-Studio", "AVI / GIF / FX", "AVI / GIF / FX", kIconVideo},
        {"Image Studio", "Bildstudio", "Art + Gemini", "Art + Gemini", kIconImage},
        {"Audio DSP", "Audio DSP", "WAV + audout", "WAV + audout", kIconAudio},
        {"MCP Apps", "MCP-Apps", "JSON-RPC / SSE", "JSON-RPC / SSE", kIconConnectors},
        {"File Viewer", "Datei-Viewer", "10 Formats", "10 Formate", kIconTools},
    };
    for (int i = 0; i < 6; ++i) {
        const Rect tr{area.x + static_cast<float>(i) * (tile_w + tile_gap), tiles_y, tile_w, tile_h};
        card(c, tr, false, false);
        icon(c, tiles[i].icon_id, Rect{tr.x + S(14.0f), tr.y + S(16.0f), S(16.0f), S(16.0f)}, theme_.muted);
        c.text(font_, T(tiles[i].title_en, tiles[i].title_de), tr.x + S(14.0f), tr.y + S(44.0f), S(13.5f), theme_.text);
        c.text(font_, T(tiles[i].sub_en, tiles[i].sub_de), tr.x + S(14.0f), tr.y + S(68.0f), S(11.0f), theme_.faint);
    }

    // Zone 3: Unified Hardware Telemetry Ledger & Session Activity (no empty n/a stat cards)
    const float ledger_y = tiles_y + tile_h + S(16.0f);
    const Rect ledger{area.x, ledger_y, area.w, std::max(S(180.0f), area.bottom() - ledger_y)};
    card(c, ledger, false, false);

    const float split_x = ledger.x + ledger.w * 0.56f;
    vline(c, split_x, ledger.y + S(16.0f), ledger.h - S(32.0f));

    // Left: Console & Runtime Ledger
    const float lx = ledger.x + S(20.0f);
    const float lw = split_x - lx - S(20.0f);
    c.text(font_, T("Console & Runtime", "Konsole & Laufzeit"), lx, ledger.y + S(16.0f), S(13.5f), theme_.text);

    size_t mcp_active = 0;
    for (const auto& m : state_.connectors) if (m.enabled) ++mcp_active;
    const std::string ctx_str = state_.context > 0 ? std::to_string(state_.context) : "1024";
    const std::string speed_val =
        state_.tg_tps > 0
            ? (one_dec_str(state_.pp_tps) + " pp / " + one_dec_str(state_.tg_tps) + " gen tok/s")
            : T("Idle (CPU verified)", "Bereit (CPU verifiziert)");
    struct KvRow {
        std::string key;
        std::string val;
    };
    const KvRow rows[5] = {
        {T("Hardware", "Hardware"), state_.device_name + " (" + state_.mode_label + ")"},
        {T("Memory", "Speicher"), state_.ram_text + "  /  App Heap " + state_.ram_free_text},
        {T("Compute", "Rechenweg"), state_.backend_name + " (" + state_.compute_mode + ")  /  Ctx " + ctx_str},
        {T("Auto-Tuner", "Auto-Tuner"),
         state_.autotune_summary.empty() ? speed_val : state_.autotune_summary},
        {T("Storage & Cloud", "SD & Cloud"),
         state_.storage_text + (state_.chatgpt_connected ? "  /  ChatGPT OK" : "  /  OpenAPI")},
    };
    float ry = ledger.y + S(46.0f);
    const float row_step = std::min(S(48.0f), (ledger.h - S(58.0f)) / 5.0f);
    for (int i = 0; i < 5; ++i) {
        if (i > 0) hline(c, lx, ry - S(6.0f), lw);
        c.text(font_, rows[i].key, lx, ry + S(4.0f), S(11.5f), theme_.faint);
        c.text_right(font_, font_.ellipsize(rows[i].val, S(12.0f), lw * 0.68f),
                     Rect{lx, ry + S(3.0f), lw, S(20.0f)}, S(12.0f), theme_.text);
        ry += row_step;
    }

    // Right: Session Activity & Live Endpoints
    const float rx = split_x + S(20.0f);
    const float rw = ledger.right() - rx - S(20.0f);
    c.text(font_, T("Session Activity", "Sitzungsaktivität"), rx, ledger.y + S(16.0f), S(13.5f), theme_.text);
    const std::string endpoint_badge =
        (state_.api_running ? ("API :" + std::to_string(state_.api_port)) : T("API off", "API aus")) +
        std::string(" / ") + std::to_string(mcp_active) + " MCP";
    c.text_right(font_, endpoint_badge, Rect{rx, ledger.y + S(16.0f), rw, S(18.0f)}, S(11.0f), theme_.muted);

    float ay = ledger.y + S(46.0f);
    if (state_.activities.empty()) {
        paragraph(c, Rect{rx, ay, rw, S(96.0f)},
                  T("No active jobs this session.\n\nPress Y to download a GGUF model, open Local Chat for offline inference, or launch Cinema Studio to export AVI and GIF clips.",
                    "Noch keine Jobs in dieser Sitzung.\n\nDrücke Y für Modelle, öffne Lokaler Chat für Offline-Inferenz oder starte Kino-Studio für AVI/GIF-Clips."),
                  theme_.muted, S(12.0f));
    } else {
        for (size_t i = 0; i < state_.activities.size() && ay + S(32.0f) < ledger.bottom() - S(64.0f); ++i) {
            if (i > 0) hline(c, rx, ay - S(6.0f), rw);
            c.text(font_, font_.ellipsize(state_.activities[i], S(12.0f), rw), rx, ay + S(3.0f), S(12.0f), theme_.text);
            ay += row_step;
        }
    }
    const float hint_y = ledger.bottom() - S(46.0f);
    hline(c, rx, hint_y - S(10.0f), rw);
    c.text(font_, T("D-Pad  Navigate    A  Select    B  Home    -  Simple menu    +  Quit",
                    "Steuerkreuz  Navigation    A  Auswahl    B  Übersicht    -  Einfach    +  Beenden"),
           rx, hint_y + S(4.0f), S(10.5f), theme_.faint);
}

void UiRenderer::draw_chat(Canvas& c) {
    const bool cloud = state_.screen == Screen::Cloud;
    const auto& messages = cloud ? state_.cloud_chat : state_.chat;
    float& scroll = cloud ? state_.cloud_scroll : state_.chat_scroll;
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float left_w = S(248.0f);
    const Rect left{area.x, area.y, left_w, area.h};
    const Rect right{left.right() + gap, area.y, area.w - left_w - gap, area.h};

    card(c, left);
    section_label(c, Rect{left.x + S(16.0f), left.y + S(14.0f), left.w - S(32.0f), S(14.0f)},
                  T("Conversations", "Unterhaltungen"));
    button(c, Rect{left.x + S(14.0f), left.y + S(36.0f), left.w - S(28.0f), S(32.0f)}, T("Y  New chat", "Y  Neuer Chat"),
           false);
    button(c, Rect{left.x + S(14.0f), left.y + S(74.0f), left.w - S(28.0f), S(28.0f)},
           state_.chat_delete_armed ? T("R3  Confirm delete!", "R3  Löschen bestätigen!")
                                    : T("R3  Delete chat", "R3  Chat löschen"),
           false);
    float y = left.y + S(112.0f);
    if (cloud) {
        paragraph(c, Rect{left.x + S(16.0f), y, left.w - S(32.0f), S(220.0f)},
                  T("L/R  Switch provider\nA  Change model\nX  Ask + Dev/GitHub tools\nL3  Set OpenAI/GitHub key\n\n"
                    "Chats persist on SD until deleted.",
                    "L/R  Anbieter wählen\nA  Modell ändern\nX  Senden (Dev/GitHub)\nL3  OpenAI/GitHub-Key\n\n"
                    "Chats bleiben dauerhaft gespeichert bis zum Löschen."),
                  theme_.muted, S(12.0f));
        hline(c, left.x + S(14.0f), left.bottom() - S(68.0f), left.w - S(28.0f));
        c.text(font_, state_.chatgpt_connected ? "ChatGPT API: OK" : "ChatGPT: L3 for key", left.x + S(16.0f),
               left.bottom() - S(54.0f), S(10.5f), state_.chatgpt_connected ? theme_.success : theme_.muted);
        c.text(font_, state_.github_connected ? "GitHub Sync: OK" : "GitHub: L3 for token", left.x + S(16.0f),
               left.bottom() - S(32.0f), S(10.5f), state_.github_connected ? theme_.success : theme_.faint);
    } else if (messages.empty()) {
        c.text(font_, T("No saved chats", "Keine gespeicherten Chats"), left.x + S(16.0f), y, S(12.0f), theme_.muted);
    } else {
        const Rect row{left.x + S(12.0f), y, left.w - S(24.0f), S(46.0f)};
        c.fill_round_rect(row, S(5.0f), theme_.surface_hi);
        c.fill_rect(Rect{row.x, row.y + S(6.0f), S(2.5f), row.h - S(12.0f)}, theme_.accent);
        c.text(font_,
               font_.ellipsize(state_.chat_title.empty() ? T("Current session", "Aktuelle Sitzung") : state_.chat_title,
                               S(12.5f), row.w - S(24.0f)),
               row.x + S(12.0f), row.y + S(8.0f), S(12.5f), theme_.text);
        c.text(font_, std::to_string(state_.chat.size()) + T(" messages", " Nachrichten"), row.x + S(12.0f),
               row.y + S(26.0f), S(10.5f), theme_.muted);
    }
    if (!cloud) {
        c.text(font_, "L / R  " + T("Switch chat", "Chat wechseln") + " (" + std::to_string(state_.chat_archived) + ")",
               left.x + S(16.0f), y + S(62.0f), S(11.0f), theme_.muted);
        hline(c, left.x + S(14.0f), left.bottom() - S(58.0f), left.w - S(28.0f));
        c.text(font_, T("Permanent JSON storage", "Dauerhaft auf SD gespeichert"), left.x + S(16.0f),
               left.bottom() - S(46.0f), S(10.5f), theme_.muted);
        c.text(font_, "sdmc:/switch/TegraNova/chats", left.x + S(16.0f), left.bottom() - S(28.0f), S(10.0f),
               theme_.faint);
    }

    // Right transcript stage
    card(c, right);
    const float header_h = S(48.0f);
    c.text(font_, cloud ? cloud_provider_display_name(state_.cloud_provider)
                        : (state_.model_loaded ? state_.model_name : T("No model loaded", "Kein Modell geladen")),
           right.x + S(16.0f), right.y + S(10.0f), S(13.5f), theme_.text);
    const std::string meta =
        cloud ? state_.cloud_model
              : (state_.model_loaded
                     ? (state_.model_quant + "  /  temp 0.7  /  top-p 0.95  /  ctx " + std::to_string(state_.context))
                     : T("Load a model to start", "Lade ein Modell zum Starten"));
    c.text(font_, font_.ellipsize(meta, S(10.5f), right.w - S(176.0f)), right.x + S(16.0f),
           right.y + S(29.0f), S(10.5f), theme_.muted);
    const std::string right_badge =
        cloud ? (state_.tools_enabled ? "HTTPS + Tools" : "HTTPS")
              : (state_.compute_mode + " / " + state_.persona);
    badge(c, Rect{right.right() - S(144.0f), right.y + S(13.0f), S(128.0f), S(22.0f)}, right_badge, 1);
    hline(c, right.x + S(1.0f), right.y + header_h, right.w - S(2.0f));

    const Rect transcript{right.x + S(16.0f), right.y + header_h + S(10.0f), right.w - S(32.0f),
                          right.h - header_h - S(108.0f)};
    c.push_clip(transcript);
    float ty = transcript.y + S(6.0f);
    if (messages.empty()) {
        empty_state(c, transcript, T("Start a conversation", "Starte eine Unterhaltung"),
                    cloud ? T("Kilo Auto Free can connect without a key.",
                              "Kilo Auto Free kann sich ohne Schlüssel verbinden.")
                          : T("Tokens stream from the local GGUF model. Nothing leaves the console.",
                              "Tokens streamen aus dem lokalen GGUF-Modell. Nichts verlässt die Konsole."));
    }
    const float max_w = transcript.w * 0.78f;
    std::vector<std::vector<std::string>> wrapped;
    float total_height = 0.0f;
    for (const auto& message : messages) {
        wrapped.push_back(font_.wrap(display_message(message), S(13.0f), max_w - S(24.0f)));
        total_height += wrapped.back().size() * S(19.0f) + S(message.meta.empty() ? 38.0f : 44.0f);
    }
    const float overflow = std::max(0.0f, total_height - transcript.h + S(4.0f));
    scroll = std::clamp(scroll, 0.0f, overflow);
    ty -= overflow - scroll;
    size_t index = 0;
    for (const auto& msg : messages) {
        const bool user = msg.role == "user";
        const auto& lines = wrapped[index++];
        float text_h = 0;
        float widest = 0.0f;
        for (const auto& line : lines) {
            text_h += S(19.0f);
            widest = std::max(widest, font_.measure(line, S(13.0f)));
        }
        const float bw = std::min(max_w, std::max(widest + S(26.0f), S(120.0f)));
        const float bh = text_h + S(22.0f);
        const float bx = user ? transcript.right() - bw : transcript.x;
        const Rect bubble{bx, ty, bw, bh};
        if (bubble.bottom() < transcript.y || bubble.y > transcript.bottom()) {
            ty += bh + S(msg.meta.empty() ? 14.0f : 20.0f);
            continue;
        }
        if (user) {
            c.fill_round_rect(bubble, S(6.0f), theme_.accent.with_alpha(26));
            c.stroke_round_rect(bubble, S(6.0f), 1.0f, theme_.accent.with_alpha(95));
        } else {
            c.fill_round_rect(bubble, S(6.0f), theme_.surface_hi);
            c.fill_rect(Rect{bubble.x, bubble.y + S(6.0f), S(2.5f), std::max(0.0f, bubble.h - S(12.0f))},
                        msg.meta == "tool" ? theme_.teal : theme_.accent);
            c.stroke_round_rect(bubble, S(6.0f), 1.0f, theme_.border);
        }
        float ly = bubble.y + S(11.0f);
        for (const auto& line : lines) {
            c.text(font_, line, bubble.x + S(13.0f), ly, S(13.0f), theme_.text);
            ly += S(19.0f);
        }
        if (!msg.meta.empty()) {
            c.text(font_, msg.meta,
                   user ? bubble.right() - font_.measure(msg.meta, S(10.0f)) - S(4.0f) : bubble.x + S(4.0f),
                   bubble.bottom() + S(3.0f), S(10.0f), theme_.faint);
            ty += bh + S(20.0f);
        } else {
            ty += bh + S(14.0f);
        }
    }
    c.pop_clip();

    // Composer
    const Rect composer{right.x + S(16.0f), right.bottom() - S(84.0f), right.w - S(32.0f), S(46.0f)};
    c.fill_round_rect(composer, S(6.0f), theme_.bg);
    c.stroke_round_rect(composer, S(6.0f), 1.0f, theme_.border);
    const auto composer_hint =
        cloud ? T("X / Tap: Keyboard  (/mcp, /cinema, /pdf)", "X / Tippen: Tastatur  (/mcp, /cinema, /pdf)")
              : state_.composer;
    c.text(font_, font_.ellipsize(composer_hint, S(12.5f), composer.w - S(64.0f)), composer.x + S(14.0f),
           composer.y + S(13.0f), S(12.5f), theme_.muted);
    const Rect send{composer.right() - S(38.0f), composer.y + S(6.0f), S(32.0f), S(34.0f)};
    c.fill_round_rect(send, S(5.0f), cloud || state_.model_loaded ? theme_.accent : theme_.surface_hi);
    c.fill_triangle(send.x + S(11.0f), send.y + S(10.0f), send.x + S(11.0f), send.y + S(24.0f), send.x + S(23.0f),
                    send.y + S(17.0f), cloud || state_.model_loaded ? theme_.on_accent : theme_.faint);
    c.text(font_,
           cloud ? T("ZL/ZR: Scroll", "ZL/ZR: Scrollen")
                 : T("X / Tap: Keyboard    A: Lua sandbox    ZL/ZR: Scroll",
                     "X / Tippen: Tastatur    A: Lua-Sandbox    ZL/ZR: Scrollen"),
           composer.x + S(2.0f), composer.bottom() + S(7.0f), S(10.5f), theme_.faint);
    if (!cloud && state_.last_generation_s > 0) {
        c.text_right(font_,
                     std::to_string(state_.generated_tokens) + " tok  /  " + one_dec_str(state_.tg_tps) + " tok/s",
                     Rect{composer.x, composer.bottom() + S(7.0f), composer.w, S(14.0f)}, S(10.5f), theme_.faint);
    }
}

}  // namespace tn
