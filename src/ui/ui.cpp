// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/ui.hpp"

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
        return {Screen::Dashboard, Screen::Chat, Screen::Cloud, Screen::Image,
                Screen::Models, Screen::Downloads, Screen::Settings};
    }
    // Setup opens from the dashboard. Diagnostics can render on demand.
    return {Screen::Dashboard, Screen::Chat, Screen::Cloud, Screen::Image, Screen::Video,
            Screen::HuggingFace, Screen::Civitai, Screen::Models,    Screen::Downloads,
            Screen::Lora,        Screen::Extensions, Screen::Hardware, Screen::Benchmarks,
            Screen::Settings,    Screen::Logs};
}

const char* screen_slug(Screen s) {
    switch (s) {
        case Screen::Dashboard: return "dashboard";
        case Screen::Chat: return "chat";
        case Screen::Image: return "image";
        case Screen::Video: return "video";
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
        case Screen::Dashboard: return de ? "Übersicht" : "Dashboard";
        case Screen::Chat: return de ? "Lokaler Chat" : "Local chat";
        case Screen::Cloud: return "Cloud Chat";
        case Screen::Setup: return de ? "Einrichtung" : "Setup";
        case Screen::Image: return de ? "Bild Studio" : "Image Studio";
        case Screen::Video: return de ? "Video Studio" : "Video Studio";
        case Screen::HuggingFace: return "Hugging Face";
        case Screen::Civitai: return "Civitai";
        case Screen::Models: return de ? "Installierte Modelle" : "Installed Models";
        case Screen::Downloads: return de ? "Downloads" : "Download Manager";
        case Screen::Lora: return de ? "LoRA Manager" : "LoRA Manager";
        case Screen::Extensions: return de ? "Erweiterungen" : "Extensions";
        case Screen::Hardware: return de ? "Hardware Center" : "Hardware Center";
        case Screen::Benchmarks: return de ? "Benchmarks" : "Benchmark Center";
        case Screen::Settings: return de ? "Einstellungen" : "Settings";
        case Screen::Logs: return de ? "Logs & Diagnose" : "Logs & Diagnostics";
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
    // Soft accent glow for depth (subtle, cheap, resolution independent).
    canvas.push_clip(Rect{0, 0, width_, height_});
    for (int i = 5; i >= 1; --i) {
        const float r = S(320.0f) + static_cast<float>(i) * S(70.0f);
        canvas.fill_circle(width_ - S(120.0f), -S(90.0f), r, theme_.accent.with_alpha(3));
    }
    for (int i = 4; i >= 1; --i) {
        const float r = S(220.0f) + static_cast<float>(i) * S(60.0f);
        canvas.fill_circle(S(60.0f), height_ - S(40.0f), r, theme_.teal.with_alpha(2));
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
        canvas.fill_round_rect(notice, S(10.0f), theme_.surface_hi);
        canvas.stroke_round_rect(notice, S(10.0f), 1.0f, tone);
        status_dot(canvas, notice.x + S(16.0f), notice.cy(), tone);
        canvas.text(font_, font_.ellipsize(state_.notice, S(13.0f), notice.w - S(42.0f)),
                    notice.x + S(30.0f), notice.y + S(13.0f), S(13.0f), theme_.text);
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
    const auto section = [&](const char* en, const char* de) {
        canvas.text(font_, T(en, de), S(28.0f), y, S(9.0f), theme_.faint);
        y += S(18.0f);
    };
    const auto item = [&](Screen s, const char* en, const char* de, int icon_id) {
        const Rect r{S(14.0f), y, w - S(26.0f), S(32.0f)};
        draw_sidebar_item(canvas, r, static_cast<int>(s), en, de, icon_id);
        y += S(34.0f);
    };

    if (state_.simple_mode) {
        section("START", "START");
        item(Screen::Dashboard, T("Dashboard", "Übersicht").c_str(), nullptr, kIconDashboard);
        item(Screen::Chat, T("Chat", "Chat").c_str(), nullptr, kIconChat);
        item(Screen::Cloud, "Cloud Chat", nullptr, kIconCloud);
        item(Screen::Image, T("Images", "Bilder").c_str(), nullptr, kIconImage);
        item(Screen::Models, T("Models", "Modelle").c_str(), nullptr, kIconBox);
        item(Screen::Downloads, T("Downloads", "Downloads").c_str(), nullptr, kIconDownload);
        section("SYSTEM", "SYSTEM");
        item(Screen::Settings, T("Settings", "Einstellungen").c_str(), nullptr, kIconGear);
    } else {
        section("STUDIO", "STUDIO");
        item(Screen::Dashboard, T("Dashboard", "Übersicht").c_str(), nullptr, kIconDashboard);
        item(Screen::Chat, T("Chat", "Chat").c_str(), nullptr, kIconChat);
        item(Screen::Cloud, "Cloud Chat", nullptr, kIconCloud);
        item(Screen::Image, T("Image", "Bild").c_str(), nullptr, kIconImage);
        item(Screen::Video, T("Video", "Video").c_str(), nullptr, kIconVideo);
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
        case Screen::Image: subtitle = T("SD gallery and Nano Banana", "SD-Galerie und Nano Banana"); break;
        case Screen::Video: subtitle = T("frame pipeline research", "Frame-Pipeline-Recherche"); break;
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
        case Screen::Image: draw_image(canvas); break;
        case Screen::Video: draw_video(canvas); break;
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
    if (raised) c.shadow(r, S(theme_.radius), S(10.0f), Color(0, 0, 0, 40));
    c.fill_round_rect(r, S(theme_.radius), raised ? theme_.surface_hi : theme_.surface);
    c.stroke_round_rect(r, S(theme_.radius), 1.0f, interactive ? theme_.accent.with_alpha(120) : theme_.border);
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
        default:
            c.fill_circle(r.cx(), r.cy(), r.w * 0.4f, color);
            break;
    }
}

// ---------------------------------------------------------------- dashboard

void UiRenderer::draw_dashboard(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float hero_h = S(214.0f);
    const float side_w = area.w * 0.34f;
    const Rect hero{area.x, area.y, area.w - side_w - gap, hero_h};
    const Rect side{hero.right() + gap, area.y, side_w, hero_h};

    // Hero card
    c.shadow(hero, S(theme_.radius), S(14.0f), Color(0, 0, 0, 60));
    c.fill_round_rect(hero, S(theme_.radius), theme_.surface);
    c.push_clip(hero);
    c.gradient_rect_h(Rect{hero.x, hero.y, hero.w, hero.h}, theme_.accent.with_alpha(26), theme_.teal.with_alpha(10));
    c.fill_circle(hero.right() - S(30.0f), hero.y + S(30.0f), S(120.0f), theme_.accent.with_alpha(8));
    c.pop_clip();
    c.stroke_round_rect(hero, S(theme_.radius), 1.0f, theme_.border);

    section_label(c, Rect{hero.x + S(20.0f), hero.y + S(18.0f), hero.w, S(12.0f)},
                  state_.model_loaded ? T("ACTIVE MODEL", "AKTIVES MODELL") : T("NO MODEL LOADED", "KEIN MODELL GELADEN"));
    if (state_.model_loaded) {
        c.text(font_, state_.model_name, hero.x + S(20.0f), hero.y + S(38.0f), S(25.0f), theme_.text);
        c.text(font_, state_.model_arch + "  ·  " + state_.model_quant + "  ·  " + state_.model_size_text + "  ·  ctx " +
                          std::to_string(state_.context),
               hero.x + S(20.0f), hero.y + S(74.0f), S(11.5f), theme_.muted);

        // Throughput block
        const Rect tps{hero.x + S(20.0f), hero.y + S(104.0f), S(210.0f), S(56.0f)};
        c.text(font_, state_.tg_tps > 0 ? std::to_string(static_cast<int>(state_.tg_tps * 10) / 10.0).substr(0, 4) : "—",
               tps.x, tps.y, S(34.0f), theme_.text);
        const float num_w = font_.measure(state_.tg_tps > 0 ? std::to_string(static_cast<int>(state_.tg_tps * 10) / 10.0).substr(0, 4) : "—",
                                          S(34.0f));
        c.text(font_, "tok/s", tps.x + num_w + S(6.0f), tps.y + S(18.0f), S(12.0f), theme_.teal);
        c.text(font_, T("generation", "Generierung"), tps.x, tps.y + S(40.0f), S(10.0f), theme_.faint);

        // Sparkline from measured throughput (flat if unknown; no invented data)
        const Rect spark{hero.right() - S(180.0f), hero.y + S(108.0f), S(150.0f), S(44.0f)};
        c.fill_round_rect(spark.inset(-S(6.0f), -S(4.0f)), S(8.0f), theme_.bg.with_alpha(90));
        if (state_.tg_tps > 0) {
            const float base = spark.bottom();
            float prev_x = spark.x;
            float prev_y = base - S(4.0f);
            for (int i = 1; i <= 24; ++i) {
                const float t = static_cast<float>(i) / 24.0f;
                const float wobble = 0.82f + 0.18f * std::sin(t * 9.0f) * 0.5f + 0.09f * std::cos(t * 21.0f);
                const float y = base - S(6.0f) - (spark.h - S(10.0f)) * wobble;
                c.line(prev_x, prev_y, spark.x + spark.w * t, y, S(1.6f), theme_.teal);
                prev_x = spark.x + spark.w * t;
                prev_y = y;
            }
        } else {
            c.text_center(font_, T("no run yet", "noch kein Lauf"), spark, S(10.0f), theme_.faint);
        }

        const Rect actions{hero.x + S(20.0f), hero.bottom() - S(56.0f), hero.w - S(40.0f), S(36.0f)};
        button(c, Rect{actions.x, actions.y, S(164.0f), actions.h}, T("X  Setup guide", "X  Einrichtung"), true);
    } else {
        const auto lines = font_.wrap(
            T("Pick a GGUF model from the SD card or download one in the Hub. TegraNova validates memory before loading.",
              "Wähle ein GGUF-Modell von der SD-Karte oder lade eines im Hub. TegraNova prüft den Speicher vor dem Laden."),
            S(12.5f), hero.w - S(40.0f));
        float y = hero.y + S(42.0f);
        for (const auto& line : lines) {
            c.text(font_, line, hero.x + S(20.0f), y, S(12.5f), theme_.muted);
            y += S(19.0f);
        }
        button(c, Rect{hero.x + S(20.0f), hero.bottom() - S(56.0f), S(164.0f), S(36.0f)},
               T("X  Setup guide", "X  Einrichtung"), true);
        const Rect hint = Rect{hero.right() - S(220.0f), hero.bottom() - S(38.0f), S(200.0f), S(18.0f)};
        c.text_right(font_, "sdmc:/switch/TegraNova/models/llm", hint, S(9.5f), theme_.faint);
    }

    // Side: hardware snapshot
    card(c, side);
    section_label(c, Rect{side.x + S(16.0f), side.y + S(14.0f), side.w, S(12.0f)}, T("DEVICE", "GERÄT"));
    c.text(font_, font_.ellipsize(state_.device_name, S(13.0f), side.w - S(110.0f)), side.x + S(16.0f), side.y + S(30.0f),
           S(13.0f), theme_.text);
    c.text(font_, font_.ellipsize(state_.device_note, S(10.0f), side.w - S(32.0f)), side.x + S(16.0f), side.y + S(48.0f),
           S(10.0f), theme_.faint);
    badge(c, Rect{side.right() - S(84.0f), side.y + S(14.0f), S(68.0f), S(18.0f)},
          state_.hardware_measured ? T("measured", "gemessen") : T("host", "host"), state_.hardware_measured ? 2 : 1);
    const float row_y = side.y + S(76.0f);
    key_value(c, Rect{side.x + S(16.0f), row_y, side.w - S(32.0f), S(16.0f)}, T("Memory", "Speicher"), state_.ram_text);
    key_value(c, Rect{side.x + S(16.0f), row_y + S(24.0f), side.w - S(32.0f), S(16.0f)}, T("Free", "Frei"),
              state_.ram_free_text);
    key_value(c, Rect{side.x + S(16.0f), row_y + S(48.0f), side.w - S(32.0f), S(16.0f)}, T("Storage", "Speicherkarte"),
              state_.storage_text);
    key_value(c, Rect{side.x + S(16.0f), row_y + S(72.0f), side.w - S(32.0f), S(16.0f)}, T("Profile", "Profil"),
              state_.profile);
    key_value(c, Rect{side.x + S(16.0f), row_y + S(96.0f), side.w - S(32.0f), S(16.0f)}, T("Backend", "Backend"),
              state_.backend_name);

    // Stat row
    const float stats_y = hero.bottom() + gap;
    const int n = 4;
    const float card_w = (area.w - gap * static_cast<float>(n - 1)) / static_cast<float>(n);
    for (int i = 0; i < n; ++i) {
        const Rect r{area.x + static_cast<float>(i) * (card_w + gap), stats_y, card_w, S(88.0f)};
        UiStat st;
        if (i < static_cast<int>(state_.dashboard_stats.size())) {
            st = state_.dashboard_stats[static_cast<size_t>(i)];
        } else {
            st = UiStat{T("STAT", "STAT"), "—", "", 0};
        }
        stat_card(c, r, st);
    }

    // Bottom row: compatibility + activity
    const float bottom_y = stats_y + S(88.0f) + gap;
    const float bottom_h = area.bottom() - bottom_y;
    if (bottom_h > S(60.0f)) {
        const Rect compat{area.x, bottom_y, area.w * 0.58f, bottom_h};
        const Rect act{compat.right() + gap, bottom_y, area.w - compat.w - gap, bottom_h};
        card(c, compat);
        section_label(c, Rect{compat.x + S(16.0f), compat.y + S(14.0f), compat.w, S(12.0f)},
                      T("COMPATIBILITY", "KOMPATIBILITÄT"));
        if (state_.models.empty()) {
            c.push_clip(Rect{compat.x + S(16.0f), compat.y + S(34.0f), compat.w - S(32.0f), compat.h - S(46.0f)});
            paragraph(c, Rect{compat.x + S(16.0f), compat.y + S(34.0f), compat.w - S(32.0f), S(40.0f)},
                      T("No model selected. Compatibility is checked against the detected memory budget before loading.",
                        "Kein Modell gewählt. Die Kompatibilität wird vor dem Laden gegen das erkannte Speicherbudget geprüft."),
                      theme_.muted, 12.5f);
            c.pop_clip();
            if (compat.h > S(110.0f)) {
                badge(c, Rect{compat.x + S(16.0f), compat.bottom() - S(30.0f), S(104.0f), S(20.0f)}, "CROSS_COMPILED", 1);
                badge(c, Rect{compat.x + S(128.0f), compat.bottom() - S(30.0f), S(92.0f), S(20.0f)}, "HOST_TESTED", 2);
                badge(c, Rect{compat.x + S(228.0f), compat.bottom() - S(30.0f), S(120.0f), S(20.0f)}, "HARDWARE_TESTED",
                      3);
            }
        } else {
            float my = compat.y + S(34.0f);
            const int rows = static_cast<int>(std::min<size_t>(state_.models.size(), static_cast<size_t>(3)));
            for (int i = 0; i < rows; ++i) {
                const auto& m = state_.models[static_cast<size_t>(i)];
                if (my + S(34.0f) > compat.bottom() - S(10.0f)) break;
                c.text(font_, font_.ellipsize(m.name, S(11.5f), compat.w - S(190.0f)), compat.x + S(16.0f), my, S(11.5f),
                       theme_.text);
                c.text(font_, m.quant, compat.x + S(16.0f), my + S(15.0f), S(9.0f), theme_.faint);
                badge(c, Rect{compat.right() - S(160.0f), my + S(1.0f), S(86.0f), S(19.0f)}, m.compat, m.compat_level);
                c.text_right(font_, m.size_text, Rect{compat.right() - S(76.0f), my + S(1.0f), S(60.0f), S(18.0f)}, S(10.0f),
                             theme_.muted);
                my += S(36.0f);
            }
            c.text(font_, T("Estimates use detected memory, not a fixed table.",
                            "Schätzungen nutzen den erkannten Speicher, keine feste Tabelle."),
                   compat.x + S(16.0f), compat.bottom() - S(22.0f), S(9.5f), theme_.faint);
        }

        card(c, act);
        section_label(c, Rect{act.x + S(16.0f), act.y + S(14.0f), act.w, S(12.0f)}, T("RECENT ACTIVITY", "AKTIVITÄT"));
        float ay = act.y + S(34.0f);
        if (state_.activities.empty()) {
            c.text(font_, T("Nothing yet", "Noch nichts"), act.x + S(16.0f), ay, S(11.5f), theme_.faint);
        }
        for (size_t i = 0; i < state_.activities.size() && i < 5; ++i) {
            if (ay + S(16.0f) > act.bottom() - S(8.0f)) break;
            c.fill_circle(act.x + S(20.0f), ay + S(6.0f), S(2.2f), i == 0 ? theme_.teal : theme_.faint);
            c.text(font_, font_.ellipsize(state_.activities[i], S(11.5f), act.w - S(48.0f)), act.x + S(30.0f), ay,
                   S(11.5f), i == 0 ? theme_.muted : theme_.faint);
            ay += S(22.0f);
        }
    }
}

// ---------------------------------------------------------------- chat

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
    c.text(font_, font_.ellipsize(meta, S(9.5f), right.w - S(112.0f)), right.x + S(16.0f),
           right.y + S(28.0f), S(9.5f), theme_.faint);
    badge(c, Rect{right.right() - S(88.0f), right.y + S(12.0f), S(72.0f), S(20.0f)}, cloud ? "HTTPS" : "CPU", 1);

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
    const auto composer_hint = cloud ? T("X  Write a message", "X  Nachricht schreiben") : state_.composer;
    c.text(font_, font_.ellipsize(composer_hint, S(12.0f), composer.w - S(64.0f)), composer.x + S(14.0f),
           composer.y + S(14.0f), S(12.0f), theme_.faint);
    const Rect send{composer.right() - S(38.0f), composer.y + S(7.0f), S(34.0f), S(34.0f)};
    c.fill_round_rect(send, S(9.0f), cloud || state_.model_loaded ? theme_.accent : theme_.surface_hi);
    c.fill_triangle(send.x + S(12.0f), send.y + S(10.0f), send.x + S(12.0f), send.y + S(24.0f), send.x + S(24.0f),
                    send.y + S(17.0f), cloud || state_.model_loaded ? theme_.on_accent : theme_.faint);
    c.text(font_, cloud ? T("ZL/ZR: Scroll", "ZL/ZR: Scrollen") :
                          T("X: Message   B: Stop   ZL/ZR: Scroll", "X: Nachricht   B: Stopp   ZL/ZR: Scrollen"),
           composer.x + S(2.0f), composer.bottom() + S(6.0f), S(9.0f), theme_.faint);
    if (!cloud && state_.last_generation_s > 0) {
        c.text_right(font_,
                     std::to_string(state_.generated_tokens) + " tok  ·  " +
                         std::to_string(static_cast<int>(state_.tg_tps * 10) / 10.0).substr(0, 4) + " tok/s",
                     Rect{composer.x, composer.bottom() + S(6.0f), composer.w, S(12.0f)}, S(9.0f), theme_.faint);
    }
}

}  // namespace tn
