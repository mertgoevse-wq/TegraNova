// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/ui.hpp"
#include "tn/vkb.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>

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
constexpr int kIconPulse = 14;
constexpr int kIconSearch = 15;
constexpr int kIconChevron = 16;
constexpr int kIconCheck = 17;
constexpr int kIconSpark = 18;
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

[[maybe_unused]] std::string format_bytes(uint64_t bytes) {
    char buf[64];
    if (bytes >= 1024ull * 1024 * 1024) {
        std::snprintf(buf, sizeof(buf), "%.1f GB", static_cast<double>(bytes) / (1024.0 * 1024.0 * 1024.0));
    } else if (bytes >= 1024ull * 1024) {
        std::snprintf(buf, sizeof(buf), "%.0f MB", static_cast<double>(bytes) / (1024.0 * 1024.0));
    } else if (bytes >= 1024) {
        std::snprintf(buf, sizeof(buf), "%.0f KB", static_cast<double>(bytes) / 1024.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
    }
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
    const std::vector<Screen> screens = visible_screens(state_);
    focus_index_ = 0;
    for (size_t i = 0; i < screens.size(); ++i)
        if (screens[i] == state_.screen) focus_index_ = static_cast<int>(i);

    canvas.clear(theme_.bg);
    canvas.gradient_rect(Rect{0, 0, width_, height_}, theme_.bg, theme_.bg.mix(theme_.surface, 0.25f));
    // Soft accent glow for depth (subtle, cheap, resolution independent).
    canvas.push_clip(Rect{0, 0, width_, height_});
    for (int i = 5; i >= 1; --i) {
        const float r = S(320.0f) + static_cast<float>(i) * S(70.0f);
        canvas.fill_circle(width_ - S(120.0f), -S(90.0f), r, theme_.accent.with_alpha(5));
    }
    for (int i = 4; i >= 1; --i) {
        const float r = S(220.0f) + static_cast<float>(i) * S(60.0f);
        canvas.fill_circle(S(60.0f), height_ - S(40.0f), r, theme_.teal.with_alpha(3));
    }
    canvas.pop_clip();

    draw_sidebar(canvas);
    draw_topbar(canvas);
    draw_screen(canvas);
    if (!state_.notice.empty()) {
        const Rect area = content_area();
        const Rect notice{area.x + S(16.0f), area.bottom() - S(54.0f), area.w - S(32.0f), S(44.0f)};
        const Color tone = state_.notice_tone == "danger" ? theme_.danger :
                           state_.notice_tone == "warn" ? theme_.warn :
                           state_.notice_tone == "success" ? theme_.success : theme_.accent;
        canvas.shadow(notice, S(10.0f), S(8.0f), Color(0, 0, 0, 70));
        canvas.fill_round_rect(notice, S(10.0f), theme_.surface_hi);
        canvas.stroke_round_rect(notice, S(10.0f), 1.0f, tone);
        status_dot(canvas, notice.x + S(16.0f), notice.cy(), tone);
        canvas.text(font_, font_.ellipsize(state_.notice, S(13.0f), notice.w - S(42.0f)),
                    notice.x + S(30.0f), notice.y + S(13.0f), S(13.0f), theme_.text);
    }
    if (state_.vkb && state_.vkb->is_open()) {
        state_.vkb->render(canvas, font_, theme_, width_, height_);
    }
}

Rect UiRenderer::content_area() const {
    const float sidebar_w = S(216.0f);
    const float top_h = S(60.0f);
    return Rect{sidebar_w + S(24.0f), top_h + S(20.0f), width_ - sidebar_w - S(48.0f), height_ - top_h - S(36.0f)};
}

void UiRenderer::status_dot(Canvas& c, float x, float y, Color color) {
    c.fill_circle(x, y, S(3.5f), color.with_alpha(70));
    c.fill_circle(x, y, S(2.2f), color);
}

void UiRenderer::draw_sidebar_item(Canvas& c, Rect r, int index, const char* label_en, const char* label_de,
                                   int icon_id) {
    const bool active = static_cast<int>(state_.screen) == index;
    if (active) {
        c.fill_round_rect(r, S(9.0f), theme_.surface_hi);
        c.fill_round_rect(Rect{r.x + S(1.0f), r.y + S(9.0f), S(3.0f), r.h - S(18.0f)}, S(1.5f), theme_.accent);
    }
    const Color fg = active ? theme_.text : theme_.muted;
    icon(c, icon_id, Rect{r.x + S(12.0f), r.cy() - S(8.0f), S(16.0f), S(16.0f)}, active ? theme_.accent : fg);
    c.text(font_, active ? label_en : label_en, r.x + S(38.0f), r.cy() - S(9.5f), S(13.5f), fg);
    (void)label_de;
}

void UiRenderer::draw_sidebar(Canvas& canvas) {
    const float w = S(216.0f);
    canvas.fill_rect(Rect{0, 0, w, height_}, theme_.sidebar);
    canvas.fill_rect(Rect{w - 1.0f, 0, 1.0f, height_}, theme_.border);

    // Brand
    const Rect logo{w - S(188.0f), S(20.0f), S(34.0f), S(34.0f)};
    canvas.fill_round_rect(logo, S(10.0f), theme_.accent);
    for (int i = 3; i >= 1; --i) {
        const float spread = static_cast<float>(i) * S(1.6f);
        canvas.stroke_round_rect(logo.inset(-spread), S(10.0f) + spread, 1.0f, theme_.accent.with_alpha(26));
    }
    paint_brand_mark(canvas, logo.inset(S(2.0f)));
    canvas.text(font_, "TegraNova", logo.right() + S(10.0f), logo.y + S(3.0f), S(16.5f), theme_.text);
    canvas.text(font_, "AI STUDIO", logo.right() + S(11.0f), logo.y + S(22.0f), S(8.5f), theme_.faint);

    float y = S(74.0f);
    const float sec_step = state_.simple_mode ? S(16.0f) : S(15.0f);
    const float item_h = state_.simple_mode ? S(30.0f) : S(25.0f);
    const float item_step = state_.simple_mode ? S(32.0f) : S(27.0f);
    const auto section = [&](const char* en, const char* de) {
        canvas.text(font_, T(en, de), S(28.0f), y, S(8.5f), theme_.faint);
        y += sec_step;
    };
    const auto item = [&](Screen s, const char* en, const char* de, int icon_id) {
        const Rect r{S(14.0f), y, w - S(26.0f), item_h};
        draw_sidebar_item(canvas, r, static_cast<int>(s), en, de, icon_id);
        y += item_step;
    };

    if (state_.simple_mode) {
        section("START", "START");
        item(Screen::Dashboard, T("Dashboard", "Übersicht").c_str(), nullptr, kIconDashboard);
        item(Screen::Chat, T("Chat", "Chat").c_str(), nullptr, kIconChat);
        item(Screen::Cloud, T("Cloud Chat", "Cloud Chat").c_str(), nullptr, kIconCloud);
        item(Screen::Image, T("Images", "Bilder").c_str(), nullptr, kIconImage);
        item(Screen::Audio, T("Audio", "Audio").c_str(), nullptr, kIconAudio);
        item(Screen::Tools, T("Tools", "Tools").c_str(), nullptr, kIconTools);
        item(Screen::Connectors, T("Connectors", "Konnektoren").c_str(), nullptr, kIconConnectors);
        item(Screen::Models, T("Models", "Modelle").c_str(), nullptr, kIconBox);
        item(Screen::Downloads, T("Downloads", "Downloads").c_str(), nullptr, kIconDownload);
        section("SYSTEM", "SYSTEM");
        item(Screen::Settings, T("Settings", "Einstellungen").c_str(), nullptr, kIconGear);
    } else {
        section("STUDIO", "STUDIO");
        item(Screen::Dashboard, T("Dashboard", "Übersicht").c_str(), nullptr, kIconDashboard);
        item(Screen::Chat, T("Chat", "Chat").c_str(), nullptr, kIconChat);
        item(Screen::Cloud, T("Cloud Chat", "Cloud Chat").c_str(), nullptr, kIconCloud);
        item(Screen::Image, T("Image", "Bild").c_str(), nullptr, kIconImage);
        item(Screen::Video, T("Cinema", "Kino").c_str(), nullptr, kIconVideo);
        item(Screen::Audio, T("Audio", "Audio").c_str(), nullptr, kIconAudio);
        item(Screen::Tools, T("Tools", "Tools").c_str(), nullptr, kIconTools);
        item(Screen::Connectors, T("MCP Apps", "MCP-Apps").c_str(), nullptr, kIconConnectors);
        section("LIBRARY", "BIBLIOTHEK");
        item(Screen::HuggingFace, "Hugging Face", "Hugging Face", kIconCloud);
        item(Screen::Civitai, "Civitai", "Civitai", kIconFlame);
        item(Screen::Models, T("Installed", "Installiert").c_str(), nullptr, kIconBox);
        item(Screen::Downloads, T("Downloads", "Downloads").c_str(), nullptr, kIconDownload);
        item(Screen::Lora, "LoRA", "LoRA", kIconLayers);
        item(Screen::Extensions, T("Extensions", "Erweiterungen").c_str(), nullptr, kIconGrid);
        section("SYSTEM", "SYSTEM");
        item(Screen::Hardware, T("Hardware", "Hardware").c_str(), nullptr, kIconChip);
        item(Screen::Benchmarks, T("Benchmarks", "Benchmarks").c_str(), nullptr, kIconGauge);
        item(Screen::Settings, T("Settings", "Einstellungen").c_str(), nullptr, kIconGear);
        item(Screen::Logs, T("Logs", "Logs").c_str(), nullptr, kIconTerminal);
    }

    // Footer status
    const Rect footer{0, height_ - S(74.0f), w, S(74.0f)};
    canvas.fill_rect(Rect{0, footer.y, w, 1.0f}, theme_.border);
    status_dot(canvas, footer.x + S(26.0f), footer.y + S(24.0f), theme_.success);
    canvas.text(font_, T("CPU runtime ready", "CPU Runtime bereit"), footer.x + S(36.0f), footer.y + S(15.0f), S(11.5f),
                theme_.text);
    canvas.text(font_, std::string("v") + kVersionString + "  ·  " + (state_.hardware_measured ? T("switch", "switch") : T("host", "host")),
                footer.x + S(36.0f), footer.y + S(32.0f), S(10.0f), theme_.faint);
    if (state_.api_running) {
        canvas.fill_round_rect(Rect{footer.x + S(20.0f), footer.y + S(45.0f), w - S(40.0f), S(18.0f)}, S(5.0f),
                               theme_.warn.with_alpha(28));
        const std::string api_label = std::string(state_.api_lan ? "API LAN :" : "API :") + std::to_string(state_.api_port);
        canvas.text(font_, api_label, footer.x + S(30.0f), footer.y + S(48.0f), S(10.0f), theme_.warn);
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
    std::string subtitle;
    switch (state_.screen) {
        case Screen::Dashboard: subtitle = T("local inference runtime", "lokale Inferenz-Laufzeit"); break;
        case Screen::Chat: subtitle = T("streaming GGUF chat", "streaming GGUF-Chat"); break;
        case Screen::Image: subtitle = T("procedural & Nano Banana", "prozedural & Nano Banana"); break;
        case Screen::Video: subtitle = T("Higgsfield-style offline Cinema + AVI/GIF", "Higgsfield-Style Offline-Kino + AVI/GIF"); break;
        case Screen::Audio: subtitle = T("WAV synth & audout playback", "WAV-Synthese & Switch-Audio"); break;
        case Screen::Tools: subtitle = T("PDF, 10-format Viewer & Memory", "PDF, 10-Format-Viewer & Speicher"); break;
        case Screen::Connectors: subtitle = T("MCP: ChatGPT, YouTube, GitHub & LAN", "MCP: ChatGPT, YouTube, GitHub & LAN"); break;
        case Screen::HuggingFace: subtitle = T("model hub", "Modell-Hub"); break;
        case Screen::Civitai: subtitle = T("checkpoints and LoRAs", "Checkpoints und LoRAs"); break;
        case Screen::Models: subtitle = T("on SD storage", "auf der SD-Karte"); break;
        case Screen::Downloads: subtitle = T("resume and verify", "Fortsetzen und prüfen"); break;
        case Screen::Hardware: subtitle = T("measured vs assumed", "gemessen vs. angenommen"); break;
        case Screen::Settings: subtitle = T("stored atomically", "atomar gespeichert"); break;
        default: break;
    }
    if (!subtitle.empty()) {
        const float tw = font_.measure(t, S(19.0f));
        canvas.text(font_, subtitle, sidebar_w + S(24.0f) + tw + S(12.0f), S(24.0f), S(10.0f), theme_.faint);
    }

    // Right-side chips
    float x = width_ - S(24.0f);
    if (state_.can_exit) {
        const Rect quit = exit_button();
        button(canvas, quit, T("Exit", "Beenden"), false);
        x = quit.x - S(8.0f);
    }
    const auto chip_right = [&](const std::string& text, Color fg, Color bg, float dot_color_alpha) {
        const float w = font_.measure(text, S(10.5f)) + S(26.0f);
        x -= w;
        const Rect r{x, S(17.0f), w, S(26.0f)};
        canvas.fill_round_rect(r, S(13.0f), bg);
        if (dot_color_alpha > 0) canvas.fill_circle(r.x + S(12.0f), r.cy(), S(3.0f), fg);
        canvas.text(font_, text, r.x + (dot_color_alpha > 0 ? S(20.0f) : S(13.0f)), r.y + S(7.0f), S(10.5f), fg);
        x -= S(8.0f);
    };
    chip_right(state_.mode_label, theme_.muted, theme_.surface, 1.0f);
    if (state_.model_loaded) chip_right(state_.backend_name, theme_.teal, theme_.teal.with_alpha(18), 1.0f);
    chip_right(std::string("RAM ") + state_.ram_text, theme_.muted, theme_.surface, 1.0f);
    if (!state_.connectors.empty()) {
        size_t active_mcp = 0;
        for (const auto& m : state_.connectors) if (m.enabled) ++active_mcp;
        chip_right("MCP " + std::to_string(active_mcp) + "/" + std::to_string(state_.connectors.size()),
                   active_mcp > 0 ? theme_.teal : theme_.faint,
                   active_mcp > 0 ? theme_.teal.with_alpha(20) : theme_.surface, 1.0f);
    }
    if (state_.screen == Screen::Cloud) chip_right("HTTPS", theme_.accent, theme_.surface, 1.0f);
    else if (state_.screen == Screen::Chat || state_.screen == Screen::Setup)
        chip_right("Offline", theme_.success, theme_.success.with_alpha(16), 1.0f);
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
    c.shadow(r, S(theme_.radius), raised ? S(12.0f) : S(6.0f), Color(0, 0, 0, raised ? 55 : 28));
    c.fill_round_rect(r, S(theme_.radius), raised ? theme_.surface_hi : theme_.surface);
    c.fill_rect(Rect{r.x + S(12.0f), r.y + 1.0f, std::max(0.0f, r.w - S(24.0f)), 1.0f}, theme_.text.with_alpha(18));
    c.stroke_round_rect(r, S(theme_.radius), 1.0f, interactive ? theme_.accent.with_alpha(135) : theme_.border);
}

void UiRenderer::section_label(Canvas& c, Rect r, const std::string& text) {
    c.text(font_, text, r.x, r.y, S(9.5f), theme_.faint);
}

void UiRenderer::title(Canvas& c, Rect r, const std::string& text, float size) {
    c.text(font_, text, r.x, r.y, S(size), theme_.text);
}

void UiRenderer::body(Canvas& c, Rect r, const std::string& text) {
    c.push_clip(r);
    const auto lines = font_.wrap(text, S(12.5f), r.w);
    float y = r.y;
    for (const auto& line : lines) {
        c.text(font_, line, r.x, y, S(12.5f), theme_.muted);
        y += S(18.0f);
    }
    c.pop_clip();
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
        case 1: fg = theme_.accent; bg = theme_.accent.with_alpha(24); break;
        case 2: fg = theme_.success; bg = theme_.success.with_alpha(22); break;
        case 3: fg = theme_.warn; bg = theme_.warn.with_alpha(22); break;
        case 4: fg = theme_.danger; bg = theme_.danger.with_alpha(22); break;
        case 5: fg = theme_.teal; bg = theme_.teal.with_alpha(20); break;
        default: break;
    }
    c.fill_round_rect(r, S(6.0f), bg);
    c.text_center(font_, text, r, S(10.0f), fg);
}

void UiRenderer::button(Canvas& c, Rect r, const std::string& text, bool primary, bool enabled) {
    const Color bg = !enabled ? theme_.surface_hi : (primary ? theme_.accent : theme_.surface_hi);
    const Color fg = !enabled ? theme_.faint : (primary ? theme_.on_accent : theme_.text);
    c.fill_round_rect(r, S(9.0f), bg);
    if (!primary) c.stroke_round_rect(r, S(9.0f), 1.0f, theme_.border);
    c.text_center(font_, text, r, S(12.5f), fg);
}

void UiRenderer::progress(Canvas& c, Rect r, float t, Color color) {
    c.fill_round_rect(r, r.h * 0.5f, theme_.surface_hi);
    const float w = std::clamp(t, 0.0f, 1.0f) * r.w;
    if (w > 0.5f) c.fill_round_rect(Rect{r.x, r.y, w, r.h}, r.h * 0.5f, color);
}

void UiRenderer::stat_card(Canvas& c, Rect r, const UiStat& stat) {
    card(c, r);
    section_label(c, Rect{r.x + S(16.0f), r.y + S(14.0f), r.w, S(12.0f)}, stat.label);
    Color value_color = theme_.text;
    if (stat.tone == 1) value_color = theme_.accent;
    if (stat.tone == 2) value_color = theme_.teal;
    if (stat.tone == 3) value_color = theme_.warn;
    if (stat.tone == 4) value_color = theme_.danger;
    c.text(font_, stat.value, r.x + S(16.0f), r.y + S(32.0f), S(23.0f), value_color);
    if (!stat.note.empty()) c.text(font_, stat.note, r.x + S(16.0f), r.bottom() - S(24.0f), S(10.0f), theme_.faint);
}

void UiRenderer::empty_state(Canvas& c, Rect r, const std::string& heading, const std::string& sub) {
    const float cy = r.cy();
    c.fill_round_rect(Rect{r.cx() - S(22.0f), cy - S(58.0f), S(44.0f), S(44.0f)}, S(12.0f), theme_.surface_hi);
    icon(c, kIconBox, Rect{r.cx() - S(12.0f), cy - S(48.0f), S(24.0f), S(24.0f)}, theme_.faint);
    c.text_center(font_, heading, Rect{r.x, cy - S(6.0f), r.w, S(22.0f)}, S(14.0f), theme_.text);
    c.push_clip(Rect{r.x + S(20.0f), cy + S(20.0f), r.w - S(40.0f), S(44.0f)});
    const auto lines = font_.wrap(sub, S(11.5f), r.w - S(40.0f));
    float y = cy + S(20.0f);
    for (const auto& line : lines) {
        c.text_center(font_, line, Rect{r.x, y, r.w, S(16.0f)}, S(11.5f), theme_.faint);
        y += S(16.0f);
    }
    c.pop_clip();
}

void UiRenderer::key_value(Canvas& c, Rect r, const std::string& k, const std::string& v) {
    c.text(font_, k, r.x, r.y + S(2.0f), S(11.5f), theme_.faint);
    c.text_right(font_, v, r, S(11.5f), theme_.text);
}

void UiRenderer::chip(Canvas& c, Rect r, const std::string& text, bool active, bool small) {
    const Color bg = active ? theme_.accent.with_alpha(28) : theme_.surface_hi;
    const Color fg = active ? theme_.accent_hi : theme_.muted;
    c.fill_round_rect(r, r.h * 0.5f, bg);
    if (active) c.stroke_round_rect(r, r.h * 0.5f, 1.0f, theme_.accent.with_alpha(90));
    c.text_center(font_, text, r, small ? S(9.5f) : S(11.0f), fg);
}

void UiRenderer::table_header(Canvas& c, Rect r, const std::vector<std::string>& cols,
                              const std::vector<float>& weights) {
    float x = r.x;
    const float total = r.w;
    float sum = 0;
    for (float w : weights) sum += w;
    for (size_t i = 0; i < cols.size(); ++i) {
        const float w = total * weights[i] / sum;
        c.text(font_, cols[i], x, r.y, S(9.5f), theme_.faint);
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
        case kIconPulse:
            ln(1.5f, 8.5f, 4.5f, 8.5f, 1.5f);
            ln(4.5f, 8.5f, 6.0f, 4.0f, 1.5f);
            ln(6.0f, 4.0f, 8.5f, 12.0f, 1.5f);
            ln(8.5f, 12.0f, 10.5f, 7.0f, 1.5f);
            ln(10.5f, 7.0f, 14.5f, 7.0f, 1.5f);
            break;
        case kIconSearch:
            c.fill_ring(x + 7 * u, y + 7 * u, 5.2f * u, 4.0f * u, color);
            ln(10.8f, 10.8f, 14.5f, 14.5f, 1.8f);
            break;
        case kIconChevron:
            ln(6, 3.5f, 11, 8, 1.8f);
            ln(11, 8, 6, 12.5f, 1.8f);
            break;
        case kIconCheck:
            ln(3, 8.5f, 6.5f, 12, 1.8f);
            ln(6.5f, 12, 13, 3.5f, 1.8f);
            break;
        case kIconSpark:
            c.fill_triangle(x + 8 * u, y + 2 * u, x + 9.6f * u, y + 7.0f * u, x + 14 * u, y + 8 * u, color);
            c.fill_triangle(x + 14 * u, y + 8 * u, x + 9.6f * u, y + 9.0f * u, x + 8 * u, y + 14 * u, color);
            c.fill_triangle(x + 8 * u, y + 14 * u, x + 6.4f * u, y + 9.0f * u, x + 2 * u, y + 8 * u, color);
            c.fill_triangle(x + 2 * u, y + 8 * u, x + 6.4f * u, y + 7.0f * u, x + 8 * u, y + 2 * u, color);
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
    const Rect overview{area.x, area.y, area.w, S(228.0f)};
    card(c, overview, true, false);
    c.push_clip(overview.inset(S(2.0f)));
    c.gradient_rect_h(Rect{overview.x, overview.y, overview.w, S(70.0f)}, theme_.accent.with_alpha(28),
                      theme_.teal.with_alpha(12));
    c.pop_clip();

    const Rect heading{overview.x + S(26.0f), overview.y + S(22.0f), overview.w - S(120.0f), S(46.0f)};
    c.text(font_, T("TegraNova AI Studio", "TegraNova AI Studio"), heading.x, heading.y, S(28.0f), theme_.text);
    const std::string model = state_.model_loaded ? state_.model_name : T("No model loaded", "Kein Modell geladen");
    c.text(font_, font_.ellipsize(model, S(15.0f), heading.w), heading.x, heading.bottom() - S(4.0f), S(15.0f),
           state_.model_loaded ? theme_.teal : theme_.muted);
    if (state_.model_loaded) {
        c.text(font_,
               state_.model_arch + "  " + state_.model_quant + "  ·  " + state_.compute_mode + "  ·  " +
                   state_.model_size_text,
               heading.x, heading.bottom() + S(24.0f), S(12.5f), theme_.faint);
    } else {
        paragraph(c, Rect{heading.x, heading.bottom() + S(24.0f), heading.w, S(44.0f)},
                  T("Run GGUF models, Higgsfield-style Cinema AVI/GIF, Audio WAV, PDF & MCP connectors natively.",
                    "GGUF-Modelle, Higgsfield-Style Kino-AVI/GIF, Audio-WAV, PDF & MCP-Konnektoren nativ nutzen."),
                  theme_.faint, S(13.0f));
    }

    const Rect hero_mark{overview.right() - S(82.0f), overview.y + S(24.0f), S(56.0f), S(56.0f)};
    c.fill_round_rect(hero_mark, S(14.0f), theme_.accent.with_alpha(32));
    paint_brand_mark(c, hero_mark.inset(S(6.0f)));

    const float btn_y = overview.bottom() - S(58.0f);
    button(c, Rect{heading.x, btn_y, S(225.0f), S(40.0f)}, T("Y  Browse Hugging Face", "Y  Hugging Face öffnen"), true);
    button(c, Rect{heading.x + S(237.0f), btn_y, S(190.0f), S(40.0f)}, T("A  Installed models", "A  Installierte Modelle"), false);
    button(c, Rect{heading.x + S(439.0f), btn_y, S(172.0f), S(40.0f)}, T("X  Setup guide", "X  Einrichtung"), false);

    // 6 Quick-Launch Studio Tiles
    const float tile_gap = S(12.0f);
    const float tiles_y = overview.bottom() + S(14.0f);
    const float tile_w = (area.w - tile_gap * 5.0f) / 6.0f;
    const float tile_h = S(108.0f);
    struct TileSpec {
        const char* title_en;
        const char* title_de;
        const char* sub_en;
        const char* sub_de;
        int icon_id;
        Color tint;
    };
    const TileSpec tiles[6] = {
        {"AI Chat", "KI Chat", "GGUF + Tools", "GGUF + Tools", kIconChat, theme_.accent},
        {"Cinema Studio", "Kino-Studio", "AVI / GIF / FX", "AVI / GIF / FX", kIconVideo, theme_.warn},
        {"Image Studio", "Bildstudio", "9 Presets + AI", "9 Presets + KI", kIconImage, theme_.teal},
        {"Audio DSP", "Audio DSP", "WAV + audout", "WAV + audout", kIconAudio, theme_.success},
        {"MCP Apps", "MCP-Apps", "ChatGPT / YT", "ChatGPT / YT", kIconConnectors, theme_.accent_hi},
        {"File Viewer", "Datei-Viewer", "10 Formats", "10 Formate", kIconTools, theme_.muted},
    };
    for (int i = 0; i < 6; ++i) {
        const Rect tr{area.x + static_cast<float>(i) * (tile_w + tile_gap), tiles_y, tile_w, tile_h};
        card(c, tr, false, i == 1 || i == 4);
        const Rect ibox{tr.x + S(14.0f), tr.y + S(14.0f), S(32.0f), S(32.0f)};
        c.fill_round_rect(ibox, S(8.0f), tiles[i].tint.with_alpha(30));
        icon(c, tiles[i].icon_id, ibox.inset(S(7.0f)), tiles[i].tint);
        c.text(font_, T(tiles[i].title_en, tiles[i].title_de), tr.x + S(14.0f), tr.y + S(56.0f), S(12.5f), theme_.text);
        c.text(font_, T(tiles[i].sub_en, tiles[i].sub_de), tr.x + S(14.0f), tr.y + S(77.0f), S(10.0f), theme_.faint);
    }

    // Stat Strip
    const float stats_y = tiles_y + tile_h + S(14.0f);
    const float stat_w = (area.w - tile_gap * 3.0f) / 4.0f;
    const float stat_h = S(104.0f);
    for (size_t i = 0; i < state_.dashboard_stats.size() && i < 4; ++i) {
        const Rect sr{area.x + static_cast<float>(i) * (stat_w + tile_gap), stats_y, stat_w, stat_h};
        stat_card(c, sr, state_.dashboard_stats[i]);
    }

    // Bottom hardware summary strip
    const float strip_y = stats_y + stat_h + S(14.0f);
    const Rect strip{area.x, strip_y, area.w, std::max(S(64.0f), area.bottom() - strip_y)};
    card(c, strip);
    const float cw = (strip.w - S(56.0f)) / 3.0f;
    c.text(font_, T("DEVICE", "GERÄT"), strip.x + S(18.0f), strip.y + S(16.0f), S(9.5f), theme_.faint);
    c.text(font_, font_.ellipsize(state_.device_name, S(12.5f), cw), strip.x + S(18.0f), strip.y + S(36.0f), S(12.5f),
           theme_.text);

    c.text(font_, T("MODEL MEMORY", "MODELLSPEICHER"), strip.x + S(26.0f) + cw, strip.y + S(16.0f), S(9.5f), theme_.faint);
    c.text(font_, font_.ellipsize(state_.ram_free_text, S(12.5f), cw), strip.x + S(26.0f) + cw, strip.y + S(36.0f),
           S(12.5f), theme_.teal);

    c.text(font_, T("SD STORAGE & KEYBOARD", "SD-SPEICHER & TASTATUR"), strip.x + S(34.0f) + cw * 2.0f,
           strip.y + S(16.0f), S(9.5f), theme_.faint);
    c.text(font_,
           font_.ellipsize(state_.storage_text + (state_.use_builtin_keyboard ? "  |  VKB" : "  |  swkbd"), S(12.0f),
                           cw),
           strip.x + S(34.0f) + cw * 2.0f, strip.y + S(36.0f), S(12.0f), theme_.muted);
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
    section_label(c, Rect{left.x + S(16.0f), left.y + S(14.0f), left.w, S(12.0f)}, T("CONVERSATIONS", "UNTERHALTUNGEN"));
    button(c, Rect{left.x + S(14.0f), left.y + S(32.0f), left.w - S(28.0f), S(32.0f)}, T("Y  New chat", "Y  Neuer Chat"),
           false);
    float y = left.y + S(76.0f);
    if (cloud) {
        paragraph(c, Rect{left.x + S(16.0f), y, left.w - S(32.0f), S(190.0f)},
                  T("L/R  Choose provider\nA  Change model\nX  Write and send\n\n"
                    "This session is sent to the selected provider. Switching resets the conversation.",
                    "L/R  Anbieter wählen\nA  Modell ändern\nX  Schreiben und senden\n\n"
                    "Der gewählte Anbieter erhält diesen Chat. Beim Wechsel beginnt ein neuer Chat."),
                  theme_.muted, S(13.0f));
    } else if (messages.empty()) {
        c.text(font_, T("No saved chats", "Keine gespeicherten Chats"), left.x + S(16.0f), y, S(11.5f), theme_.faint);
    } else {
        const Rect row{left.x + S(10.0f), y, left.w - S(20.0f), S(46.0f)};
        c.fill_round_rect(row, S(8.0f), theme_.surface_hi);
        c.fill_rect(Rect{row.x + S(1.0f), row.y + S(8.0f), S(2.0f), row.h - S(16.0f)}, theme_.accent);
        c.text(font_, font_.ellipsize(state_.chat_title.empty() ? T("Current session", "Aktuelle Sitzung") : state_.chat_title,
                                    S(12.0f), row.w - S(24.0f)), row.x + S(12.0f), row.y + S(8.0f), S(12.0f), theme_.text);
        c.text(font_, std::to_string(state_.chat.size()) + T(" messages", " Nachrichten"), row.x + S(12.0f), row.y + S(26.0f),
               S(10.0f), theme_.faint);
    }
    if (!cloud) {
        c.text(font_, "L / R   " + T("Switch chat", "Chat wechseln") + " (" + std::to_string(state_.chat_archived) + ")",
               left.x + S(16.0f), y + S(62.0f), S(10.0f), theme_.muted);
        const Rect note{left.x + S(14.0f), left.bottom() - S(64.0f), left.w - S(28.0f), S(50.0f)};
        c.fill_round_rect(note, S(8.0f), theme_.bg.with_alpha(120));
        c.text(font_, T("Chats are stored as JSON on SD.", "Chats werden als JSON auf SD gespeichert."), note.x + S(10.0f),
               note.y + S(8.0f), S(9.5f), theme_.faint);
        c.text(font_, "sdmc:/switch/TegraNova/chats", note.x + S(10.0f), note.y + S(24.0f), S(9.0f), theme_.faint);
    }

    // Right panel
    card(c, right);
    const float header_h = S(44.0f);
    c.fill_round_rect(Rect{right.x + S(1.0f), right.y + S(1.0f), right.w - S(2.0f), header_h}, S(theme_.radius),
                      theme_.surface_hi.with_alpha(120));
    c.text(font_, cloud ? state_.cloud_provider : state_.model_loaded ? state_.model_name :
                          T("No model loaded", "Kein Modell geladen"),
           right.x + S(16.0f), right.y + S(12.0f), S(12.5f), theme_.text);
    const std::string meta = cloud ? state_.cloud_model : state_.model_loaded
                                 ? state_.model_quant + "  ·  temp 0.7  ·  top-p 0.95  ·  ctx " + std::to_string(state_.context)
                                 : T("Load a model to start", "Lade ein Modell zum Starten");
    c.text(font_, font_.ellipsize(meta, S(9.5f), right.w - S(160.0f)), right.x + S(16.0f),
           right.y + S(28.0f), S(9.5f), theme_.faint);
    const std::string right_badge =
        cloud ? (state_.tools_enabled ? "HTTPS+Tools" : "HTTPS")
              : (state_.compute_mode + " · " + state_.persona);
    badge(c, Rect{right.right() - S(142.0f), right.y + S(12.0f), S(126.0f), S(20.0f)}, right_badge, 1);

    const Rect transcript{right.x + S(16.0f), right.y + header_h + S(12.0f), right.w - S(32.0f),
                          right.h - header_h - S(112.0f)};
    c.push_clip(transcript);
    float ty = transcript.y + S(4.0f);
    if (messages.empty()) {
        paint_chat_background(c, transcript);
        empty_state(c, transcript, T("Start a conversation", "Starte eine Unterhaltung"),
                    cloud ? T("Kilo Auto Free can connect without a key.",
                              "Kilo Auto Free kann sich ohne Schlüssel verbinden.") :
                    T("Tokens stream from the local GGUF model. Nothing leaves the console.",
                      "Tokens streamen aus dem lokalen GGUF-Modell. Nichts verlässt die Konsole."));
    }
    const float max_w = transcript.w * 0.78f;
    std::vector<std::vector<std::string>> wrapped;
    float total_height = 0.0f;
    for (const auto& message : messages) {
        wrapped.push_back(font_.wrap(display_message(message), S(12.5f), max_w - S(24.0f)));
        total_height += wrapped.back().size() * S(18.5f) + S(message.meta.empty() ? 38.0f : 42.0f);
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
            text_h += S(18.5f);
            widest = std::max(widest, font_.measure(line, S(12.5f)));
        }
        const float bw = std::min(max_w, std::max(widest + S(24.0f), S(120.0f)));
        const float bh = text_h + S(24.0f);
        const float bx = user ? transcript.right() - bw : transcript.x;
        const Rect bubble{bx, ty, bw, bh};
        if (bubble.bottom() < transcript.y || bubble.y > transcript.bottom()) {
            ty += bh + S(msg.meta.empty() ? 14.0f : 18.0f);
            continue;
        }
        if (user) {
            c.fill_round_rect(bubble, S(12.0f), theme_.accent.with_alpha(30));
            c.stroke_round_rect(bubble, S(12.0f), 1.0f, theme_.accent.with_alpha(60));
        } else {
            c.fill_round_rect(bubble, S(12.0f), theme_.surface_hi);
            c.fill_round_rect(Rect{bubble.x + S(2.0f), bubble.y + S(10.0f), S(3.0f), std::max(0.0f, bubble.h - S(20.0f))},
                              S(1.5f), msg.meta == "tool" ? theme_.teal : theme_.accent);
            c.stroke_round_rect(bubble, S(12.0f), 1.0f, theme_.border);
        }
        float ly = bubble.y + S(12.0f);
        for (const auto& line : lines) {
            c.text(font_, line, bubble.x + S(12.0f), ly, S(12.5f), user ? theme_.text : theme_.text);
            ly += S(18.5f);
        }
        if (!msg.meta.empty()) {
            c.text(font_, msg.meta, user ? bubble.right() - font_.measure(msg.meta, S(9.0f)) - S(4.0f) : bubble.x + S(4.0f),
                   bubble.bottom() + S(2.0f), S(9.0f), theme_.faint);
            ty += bh + S(18.0f);
        } else {
            ty += bh + S(14.0f);
        }
    }
    c.pop_clip();

    // Composer
    const Rect composer{right.x + S(16.0f), right.bottom() - S(84.0f), right.w - S(32.0f), S(48.0f)};
    c.fill_round_rect(composer, S(12.0f), theme_.bg);
    c.stroke_round_rect(composer, S(12.0f), 1.0f, theme_.border);
    const auto composer_hint =
        cloud ? T("X / Tap: Keyboard  (/mcp, /cinema, /pdf)", "X / Tippen: Tastatur  (/mcp, /cinema, /pdf)")
              : state_.composer;
    c.text(font_, font_.ellipsize(composer_hint, S(12.0f), composer.w - S(64.0f)), composer.x + S(14.0f),
           composer.y + S(14.0f), S(12.0f), theme_.faint);
    const Rect send{composer.right() - S(38.0f), composer.y + S(7.0f), S(34.0f), S(34.0f)};
    c.fill_round_rect(send, S(9.0f), cloud || state_.model_loaded ? theme_.accent : theme_.surface_hi);
    c.fill_triangle(send.x + S(12.0f), send.y + S(10.0f), send.x + S(12.0f), send.y + S(24.0f), send.x + S(24.0f),
                    send.y + S(17.0f), cloud || state_.model_loaded ? theme_.on_accent : theme_.faint);
    c.text(font_, cloud ? T("ZL/ZR: Scroll", "ZL/ZR: Scrollen") :
                          T("X/Tap: Pop-up Keyboard   A: Lua sandbox   ZL/ZR: Scroll", "X/Tippen: Tastatur   A: Lua-Sandbox   ZL/ZR: Scrollen"),
           composer.x + S(2.0f), composer.bottom() + S(6.0f), S(9.0f), theme_.faint);
    if (!cloud && state_.last_generation_s > 0) {
        c.text_right(font_,
                     std::to_string(state_.generated_tokens) + " tok  ·  " +
                         std::to_string(static_cast<int>(state_.tg_tps * 10) / 10.0).substr(0, 4) + " tok/s",
                     Rect{composer.x, composer.bottom() + S(6.0f), composer.w, S(12.0f)}, S(9.0f), theme_.faint);
    }
}

}  // namespace tn
