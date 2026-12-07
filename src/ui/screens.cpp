// Screen renderers (part 2 of the UI) and controller/touch navigation.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "tn/ui.hpp"

namespace tn {
namespace {

constexpr int kBullet = 3;

std::string pct_text(double v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.0f%%", v);
    return buf;
}

}  // namespace

// ---------------------------------------------------------------- input

bool UiRenderer::handle_input(const InputState& in, float width, float height) {
    width_ = width;
    height_ = height;
    scale_ = std::clamp(height_ / 720.0f, 0.75f, 1.75f);
    const std::vector<Screen> screens = visible_screens(state_);
    int focus = 0;
    for (size_t i = 0; i < screens.size(); ++i)
        if (screens[i] == state_.screen) focus = static_cast<int>(i);
    bool changed = false;
    if (in.up) {
        focus = (focus + static_cast<int>(screens.size()) - 1) % static_cast<int>(screens.size());
        state_.screen = screens[static_cast<size_t>(focus)];
        state_.scroll = 0;
        changed = true;
    }
    if (in.down) {
        focus = (focus + 1) % static_cast<int>(screens.size());
        state_.screen = screens[static_cast<size_t>(focus)];
        state_.scroll = 0;
        changed = true;
    }
    if (in.left && state_.tab > 0) {
        --state_.tab;
        changed = true;
    }
    if (in.right) {
        ++state_.tab;
        changed = true;
    }
    if (in.b) {
        if (state_.screen != Screen::Dashboard) {
            state_.screen = Screen::Dashboard;
            changed = true;
        }
    }
    if (in.minus) {
        state_.simple_mode = !state_.simple_mode;
        if (state_.simple_mode && state_.screen != Screen::Dashboard && state_.screen != Screen::Chat &&
            state_.screen != Screen::Models && state_.screen != Screen::Downloads && state_.screen != Screen::Settings) {
            state_.screen = Screen::Dashboard;
        }
        changed = true;
    }
    if (in.plus) {
        state_.dialog = state_.dialog == 2 ? 0 : 2;
        changed = true;
    }
    if (in.touch_down) {
        // Sidebar hit test mirrors draw_sidebar().
        const float sidebar_w = S(216.0f);
        if (in.touch_x < sidebar_w && in.touch_y > S(78.0f)) {
            float y = S(74.0f);
            size_t index = 0;
            // Section labels precede each group; the per-group counts mirror draw_sidebar().
            const int groups = state_.simple_mode ? 2 : 3;
            for (int g = 0; g < groups && index < screens.size(); ++g) {
                y += S(18.0f);  // section label
                const int per_group = state_.simple_mode ? (g == 0 ? 4 : 1) : (g == 0 ? 4 : (g == 1 ? 6 : 4));
                for (int i = 0; i < per_group && index < screens.size(); ++i, ++index) {
                    const Rect r{S(14.0f), y, sidebar_w - S(26.0f), S(32.0f)};
                    if (in.touch_y >= r.y && in.touch_y < r.bottom()) {
                        if (state_.screen != screens[index]) {
                            state_.screen = screens[index];
                            state_.scroll = 0;
                            changed = true;
                        }
                        return changed;
                    }
                    y += S(34.0f);
                }
            }
        }
        if (in.touch_y < S(60.0f)) {
            changed = true;  // topbar tap: no-op but consume
        }
    }
    return changed;
}

// ---------------------------------------------------------------- image

void UiRenderer::draw_image(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float form_w = S(420.0f);
    const Rect form{area.x, area.y, form_w, area.h};
    const Rect preview{form.right() + gap, area.y, area.w - form_w - gap, area.h};

    card(c, form);
    section_label(c, Rect{form.x + S(18.0f), form.y + S(16.0f), form.w, S(12.0f)}, "PROMPT");
    const Rect prompt{form.x + S(18.0f), form.y + S(32.0f), form.w - S(36.0f), S(72.0f)};
    c.fill_round_rect(prompt, S(9.0f), theme_.bg);
    c.stroke_round_rect(prompt, S(9.0f), 1.0f, theme_.border);
    c.text(font_, T("a lighthouse on a cliff at dusk, soft light", "ein Leuchtturm auf einer Klippe, weiches Licht"),
           prompt.x + S(12.0f), prompt.y + S(12.0f), S(11.5f), theme_.text);
    c.text(font_, T("TXT2IMG", "TXT2IMG"), prompt.x + S(12.0f), prompt.bottom() - S(24.0f), S(9.0f), theme_.faint);

    section_label(c, Rect{form.x + S(18.0f), prompt.bottom() + S(14.0f), form.w, S(12.0f)}, "NEGATIVE PROMPT");
    const Rect neg{form.x + S(18.0f), prompt.bottom() + S(30.0f), form.w - S(36.0f), S(38.0f)};
    c.fill_round_rect(neg, S(9.0f), theme_.bg);
    c.stroke_round_rect(neg, S(9.0f), 1.0f, theme_.border);
    c.text(font_, "blurry, low quality, watermark", neg.x + S(12.0f), neg.y + S(11.0f), S(11.0f), theme_.faint);

    float y = neg.bottom() + S(16.0f);
    section_label(c, Rect{form.x + S(18.0f), y, form.w, S(12.0f)}, T("RESOLUTION", "AUFLÖSUNG"));
    y += S(16.0f);
    const char* sizes[] = {"128", "256", "384", "512"};
    for (int i = 0; i < 4; ++i) {
        chip(c, Rect{form.x + S(18.0f) + static_cast<float>(i) * S(68.0f), y, S(60.0f), S(26.0f)},
             std::string(sizes[i]) + "²", i == 0);
    }
    y += S(42.0f);

    const auto slider = [&](const std::string& label, const std::string& value, float t) {
        c.text(font_, label, form.x + S(18.0f), y, S(11.0f), theme_.muted);
        c.text_right(font_, value, Rect{form.x, y, form.w - S(18.0f), S(14.0f)}, S(11.0f), theme_.text);
        y += S(20.0f);
        progress(c, Rect{form.x + S(18.0f), y, form.w - S(36.0f), S(4.0f)}, t, theme_.accent.with_alpha(200));
        c.fill_circle(form.x + S(18.0f) + (form.w - S(36.0f)) * t, y + S(2.0f), S(5.0f), theme_.text);
        y += S(26.0f);
    };
    slider(T("Steps", "Schritte"), "20", 0.2f);
    slider("CFG", "7.0", 0.35f);
    slider(T("Batch", "Batch"), "1", 0.02f);

    c.text(font_, "Seed", form.x + S(18.0f), y, S(11.0f), theme_.muted);
    c.fill_round_rect(Rect{form.x + S(70.0f), y - S(4.0f), form.w - S(88.0f), S(26.0f)}, S(7.0f), theme_.bg);
    c.text(font_, "random (-1)", form.x + S(80.0f), y, S(10.5f), theme_.faint);
    y += S(40.0f);

    button(c, Rect{form.x + S(18.0f), y, form.w - S(36.0f), S(38.0f)},
           T("Generate (engine not implemented)", "Generieren (Engine nicht implementiert)"), true, false);
    c.text(font_, T("M7 · native diffusion is not available in this build", "M7 · native Diffusion in diesem Build nicht verfügbar"),
           form.x + S(18.0f), y + S(46.0f), S(9.5f), theme_.faint);

    // Preview
    card(c, preview);
    section_label(c, Rect{preview.x + S(18.0f), preview.y + S(16.0f), preview.w, S(12.0f)}, "OUTPUT");
    badge(c, Rect{preview.right() - S(122.0f), preview.y + S(12.0f), S(104.0f), S(20.0f)}, T("NOT IMPLEMENTED", "NICHT IMPLEMENTIERT"),
          3);
    const float side = std::min(preview.w - S(48.0f), preview.h - S(118.0f));
    const Rect frame{preview.cx() - side * 0.5f, preview.y + S(46.0f), side, side};
    c.fill_round_rect(frame, S(10.0f), theme_.bg);
    // Dashed border
    const int dashes = 28;
    for (int i = 0; i < dashes; ++i) {
        if (i % 2) continue;
        const float t0 = static_cast<float>(i) / dashes;
        const float t1 = static_cast<float>(i + 1) / dashes;
        const float per = 2.0f * (frame.w + frame.h);
        for (int k = 0; k < 2; ++k) {
            const float a0 = (t0 + static_cast<float>(k) * 0.5f) * per;
            const float a1 = (t1 + static_cast<float>(k) * 0.5f) * per;
            auto point = [&](float d, float* px, float* py) {
                if (d < frame.w) { *px = frame.x + d; *py = frame.y; }
                else if (d < frame.w + frame.h) { *px = frame.right(); *py = frame.y + (d - frame.w); }
                else if (d < 2 * frame.w + frame.h) { *px = frame.right() - (d - frame.w - frame.h); *py = frame.bottom(); }
                else { *px = frame.x; *py = frame.bottom() - (d - 2 * frame.w - frame.h); }
            };
            float x0, y0, x1, y1;
            point(a0, &x0, &y0);
            point(a1, &x1, &y1);
            c.line(x0, y0, x1, y1, 1.0f, theme_.border);
        }
    }
    empty_state(c, frame, T("No image engine", "Keine Bild-Engine"),
                T("Diffusion requires M7. This screen never renders a fake image.",
                  "Diffusion erfordert M7. Dieser Bildschirm zeigt nie ein fake Bild."));
    c.text(font_, T("Planned path: stable-diffusion.cpp components → quantized UNet → 256×256 first",
                    "Geplanter Pfad: stable-diffusion.cpp Komponenten → quantisierter UNet → zuerst 256×256"),
           preview.x + S(18.0f), preview.bottom() - S(26.0f), S(9.5f), theme_.faint);
}

// ---------------------------------------------------------------- video

void UiRenderer::draw_video(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float stage_h = S(122.0f);
    const float w = (area.w - gap * 2.0f) / 3.0f;
    const std::vector<std::string> titles = {T("Procedural frames", "Prozedurale Frames"),
                                             T("Temporal motion", "Temporale Bewegung"),
                                             T("Video models", "Videomodelle")};
    const std::vector<std::string> descs = {
        T("PNG frame sequences, timeline, seed-controlled images, pan and zoom.",
          "PNG-Frames, Timeline, Seed-kontrollierte Bilder, Pan und Zoom."),
        T("AnimateDiff-compatible motion modules and short temporal diffusion tests.",
          "AnimateDiff-kompatible Bewegungsmodule und kurze temporale Diffusionstests."),
        T("Quantized Wan / LTX-Video research; 4 GB RAM bounds realistic sizes.",
          "Quantisierte Wan / LTX-Video Recherche; 4 GB RAM begrenzen realistische Größen.")};
    for (int i = 0; i < 3; ++i) {
        const Rect r{area.x + static_cast<float>(i) * (w + gap), area.y, w, stage_h};
        card(c, r);
        section_label(c, Rect{r.x + S(16.0f), r.y + S(14.0f), r.w, S(12.0f)}, std::string("STAGE ") + static_cast<char>('A' + i));
        c.text(font_, titles[i], r.x + S(16.0f), r.y + S(30.0f), S(12.5f), theme_.text);
        c.push_clip(Rect{r.x + S(16.0f), r.y + S(50.0f), r.w - S(32.0f), r.h - S(60.0f)});
        const auto lines = font_.wrap(descs[i], S(10.5f), r.w - S(32.0f));
        float y = r.y + S(50.0f);
        for (const auto& line : lines) {
            c.text(font_, line, r.x + S(16.0f), y, S(10.5f), theme_.muted);
            y += S(15.0f);
        }
        c.pop_clip();
        badge(c, Rect{r.right() - S(96.0f), r.y + S(12.0f), S(80.0f), S(18.0f)},
              i == 0 ? T("planned", "geplant") : T("research", "Recherche"), i == 0 ? 1 : 3);
    }

    const float timeline_y = area.y + stage_h + gap;
    const Rect timeline{area.x, timeline_y, area.w, area.h - stage_h - gap};
    card(c, timeline);
    section_label(c, Rect{timeline.x + S(18.0f), timeline.y + S(16.0f), timeline.w, S(12.0f)}, "TIMELINE");
    badge(c, Rect{timeline.right() - S(150.0f), timeline.y + S(12.0f), S(132.0f), S(20.0f)},
          T("No renderer yet", "Noch kein Renderer"), 3);
    const float strip_y = timeline.y + S(44.0f);
    const float thumb_w = (timeline.w - S(36.0f) - S(8.0f) * 7.0f) / 8.0f;
    for (int i = 0; i < 8; ++i) {
        const Rect f{timeline.x + S(18.0f) + static_cast<float>(i) * (thumb_w + S(8.0f)), strip_y, thumb_w, S(74.0f)};
        c.fill_round_rect(f, S(7.0f), theme_.bg);
        c.stroke_round_rect(f, S(7.0f), 1.0f, i == 0 ? theme_.accent.with_alpha(120) : theme_.border);
        c.fill_circle(f.cx(), f.cy(), S(9.0f), theme_.surface_hi);
        c.fill_triangle(f.cx() - S(3.0f), f.cy() - S(5.0f), f.cx() - S(3.0f), f.cy() + S(5.0f), f.cx() + S(5.0f), f.cy(),
                        theme_.faint);
        char label[16];
        std::snprintf(label, sizeof(label), "F%02d", i + 1);
        c.text(font_, label, f.x + S(6.0f), f.bottom() - S(16.0f), S(9.0f), theme_.faint);
    }
    const float after = strip_y + S(90.0f);
    c.text(font_,
           T("Frames are written to sdmc:/switch/TegraNova/outputs/frames. Video encoding stays host-side until a native encoder is verified.",
             "Frames werden nach sdmc:/switch/TegraNova/outputs/frames geschrieben. Video-Encoding bleibt hostseitig, bis ein nativer Encoder verifiziert ist."),
           timeline.x + S(18.0f), after, S(10.5f), theme_.faint);
}

// ---------------------------------------------------------------- hub

void UiRenderer::draw_hub(Canvas& c, bool civitai) {
    const Rect area = content_area();
    const float gap = S(14.0f);
    const std::string title = civitai ? "Civitai" : "Hugging Face";
    const std::string endpoint = civitai ? "civitai.com/api/v1/models" : "huggingface.co/api/models";

    const Rect search{area.x, area.y, area.w - S(260.0f), S(40.0f)};
    c.fill_round_rect(search, S(10.0f), theme_.surface);
    c.stroke_round_rect(search, S(10.0f), 1.0f, theme_.border);
    icon(c, 15, Rect{search.x + S(12.0f), search.cy() - S(8.0f), S(16.0f), S(16.0f)}, theme_.faint);
    c.text(font_, state_.hub_query.empty() ? (civitai ? T("Search checkpoints and LoRAs", "Checkpoints und LoRAs suchen")
                                                    : T("Search GGUF models", "GGUF-Modelle suchen"))
                                          : state_.hub_query,
           search.x + S(36.0f), search.y + S(12.0f), S(12.0f), state_.hub_query.empty() ? theme_.faint : theme_.text);
    button(c, Rect{search.right() + S(12.0f), search.y, S(112.0f), search.h}, T("Search", "Suchen"), true);
    button(c, Rect{search.right() + S(132.0f), search.y, S(116.0f), search.h}, T("Refresh", "Aktualisieren"), false);

    // Filter chips
    const std::vector<std::string> chips =
        civitai ? std::vector<std::string>{T("Trending", "Beliebt"), "Checkpoints", "LoRA", "SD 1.5"}
                : std::vector<std::string>{T("Trending", "Beliebt"), T("Fits in RAM", "Passt in RAM"), "GGUF",
                                            T("Text", "Text")};
    float cx = area.x;
    for (int i = 0; i < 4; ++i) {
        const float w = font_.measure(chips[i], S(11.0f)) + S(28.0f);
        chip(c, Rect{cx, search.bottom() + S(10.0f), w, S(26.0f)}, chips[i], i == 0);
        cx += w + S(8.0f);
    }
    badge(c, Rect{area.right() - S(196.0f), search.bottom() + S(12.0f), S(196.0f), S(22.0f)},
          state_.online ? (civitai ? "REST · bearer token" : "REST · HF token") : T("OFFLINE · cached only", "OFFLINE · nur Cache"),
          state_.online ? 5 : 3);

    const Rect list{area.x, search.bottom() + S(48.0f), area.w, area.h - S(88.0f)};
    card(c, list);
    const auto& rows = civitai ? state_.civitai_results : state_.hf_results;
    if (rows.empty()) {
        empty_state(c, list, state_.online ? T("No results", "Keine Ergebnisse") : T("No offline cache", "Kein Offline-Cache"),
                    state_.online ? T("Try a different query or filter.", "Versuche eine andere Suche oder Filter.")
                                  : (civitai ? T("Connect once to cache metadata for offline browsing.",
                                                 "Verbinde dich einmal, um Metadaten offline zu cachen.")
                                             : T("Connect once to cache metadata for offline browsing.",
                                                "Verbinde dich einmal, um Metadaten offline zu cachen.")));
        return;
    }
    const float row_h = S(58.0f);
    float y = list.y + S(10.0f);
    c.push_clip(list.inset(S(1.0f)));
    for (size_t i = 0; i < rows.size(); ++i) {
        if (y + row_h > list.bottom() - S(34.0f)) break;
        const Rect r{list.x + S(12.0f), y, list.w - S(24.0f), row_h - S(6.0f)};
        if (i == static_cast<size_t>(state_.selection)) {
            c.fill_round_rect(r, S(8.0f), theme_.surface_hi);
        }
        // Thumbnail tile
        c.fill_round_rect(Rect{r.x + S(8.0f), r.y + S(8.0f), S(38.0f), S(38.0f)}, S(8.0f),
                          civitai ? theme_.warn.with_alpha(24) : theme_.accent.with_alpha(22));
        c.text_center(font_, rows[i].id.substr(0, 1), Rect{r.x + S(8.0f), r.y + S(8.0f), S(38.0f), S(38.0f)}, S(16.0f),
                      civitai ? theme_.warn : theme_.accent_hi);
        c.text(font_, font_.ellipsize(rows[i].id, S(12.5f), r.w * 0.42f), r.x + S(56.0f), r.y + S(10.0f), S(12.5f),
               theme_.text);
        c.text(font_, font_.ellipsize(rows[i].meta, S(10.0f), r.w * 0.46f), r.x + S(56.0f), r.y + S(28.0f), S(10.0f),
               theme_.faint);
        const float badge_w = font_.measure(rows[i].badge, S(10.0f)) + S(22.0f);
        badge(c, Rect{r.right() - badge_w - S(132.0f), r.y + S(16.0f), badge_w, S(20.0f)}, rows[i].badge,
              rows[i].badge_level);
        c.text_right(font_, rows[i].size_text, Rect{r.right() - S(128.0f), r.y + S(18.0f), S(60.0f), S(16.0f)}, S(10.5f),
                     theme_.muted);
        c.text_right(font_, font_.ellipsize(rows[i].license, S(9.5f), S(78.0f)),
                     Rect{r.right() - S(84.0f), r.y + S(18.0f), S(64.0f), S(16.0f)}, S(9.5f), theme_.faint);
        icon(c, 16, Rect{r.right() - S(20.0f), r.cy() - S(8.0f), S(16.0f), S(16.0f)}, theme_.faint);
        y += row_h;
    }
    c.pop_clip();
    const std::string footer = civitai
                                   ? T("Only documented REST endpoints. NSFW content is filtered by default.",
                                       "Nur dokumentierte REST-Endpunkte. NSFW-Inhalte werden standardmäßig gefiltert.")
                                   : T("Token stays on the SD card and is redacted from logs.",
                                       "Der Token bleibt auf der SD-Karte und wird in Logs zensiert.");
    c.text(font_, footer, list.x + S(14.0f), list.bottom() - S(22.0f), S(9.5f), theme_.faint);
    c.text_right(font_, endpoint, Rect{list.x, list.bottom() - S(22.0f), list.w - S(14.0f), S(14.0f)}, S(9.0f),
                 theme_.faint);
}

// ---------------------------------------------------------------- models

void UiRenderer::draw_models(Canvas& c) {
    const Rect area = content_area();
    const Rect table{area.x, area.y, area.w, area.h - S(76.0f)};
    card(c, table);
    const std::vector<std::string> cols = {T("MODEL", "MODELL"), T("ARCH", "ARCH"), "QUANT", T("SIZE", "GRÖSSE"),
                                           T("COMPATIBILITY", "KOMPATIBILITÄT"), T("STATE", "STATUS")};
    const std::vector<float> weights = {0.40f, 0.12f, 0.10f, 0.10f, 0.20f, 0.10f};
    table_header(c, Rect{table.x + S(18.0f), table.y + S(16.0f), table.w - S(36.0f), S(14.0f)}, cols, weights);
    c.fill_rect(Rect{table.x + S(12.0f), table.y + S(34.0f), table.w - S(24.0f), 1.0f}, theme_.border);
    float y = table.y + S(44.0f);
    const float row_h = S(52.0f);
    if (state_.models.empty()) {
        empty_state(c, table.inset(S(1.0f)), T("No models installed", "Keine Modelle installiert"),
                    T("Copy a .gguf file to models/llm or download one from the Hub.",
                      "Kopiere eine .gguf-Datei nach models/llm oder lade eine aus dem Hub."));
    }
    c.push_clip(table.inset(S(1.0f)));
    for (size_t i = 0; i < state_.models.size(); ++i) {
        const auto& m = state_.models[i];
        if (y + row_h > table.bottom() - S(8.0f)) break;
        const Rect r{table.x + S(12.0f), y, table.w - S(24.0f), row_h - S(4.0f)};
        if (static_cast<int>(i) == state_.selection) c.fill_round_rect(r, S(8.0f), theme_.surface_hi.with_alpha(150));
        float x = table.x + S(18.0f);
        const float total = table.w - S(36.0f);
        c.text(font_, font_.ellipsize(m.name, S(12.0f), total * 0.36f), x, r.y + S(14.0f), S(12.0f), theme_.text);
        c.text(font_, font_.ellipsize(m.path, S(9.0f), total * 0.38f), x, r.y + S(30.0f), S(9.0f), theme_.faint);
        x += total * 0.40f;
        c.text(font_, m.arch, x, r.y + S(16.0f), S(11.0f), theme_.muted);
        x += total * 0.12f;
        badge(c, Rect{x, r.y + S(14.0f), S(64.0f), S(20.0f)}, font_.ellipsize(m.quant, S(10.0f), S(52.0f)), 1);
        x += total * 0.10f;
        c.text(font_, m.size_text, x, r.y + S(16.0f), S(11.0f), theme_.muted);
        x += total * 0.10f;
        const float bw = std::min(font_.measure(m.compat, S(10.0f)) + S(22.0f), total * 0.19f);
        badge(c, Rect{x, r.y + S(14.0f), bw, S(20.0f)}, m.compat, m.compat_level);
        x += total * 0.20f;
        c.text(font_, m.state, x, r.y + S(16.0f), S(10.5f), m.state == "ready" ? theme_.success : theme_.faint);
        y += row_h;
    }
    c.pop_clip();

    const Rect bar{area.x, table.bottom() + S(14.0f), area.w, S(62.0f)};
    card(c, bar);
    c.text(font_, T("Model directory", "Modellverzeichnis"), bar.x + S(18.0f), bar.y + S(12.0f), S(10.0f), theme_.faint);
    c.text(font_, "sdmc:/switch/TegraNova/models/llm", bar.x + S(18.0f), bar.y + S(28.0f), S(11.5f), theme_.muted);
    c.text(font_, T("Free space", "Freier Speicher"), bar.x + bar.w * 0.52f, bar.y + S(12.0f), S(10.0f), theme_.faint);
    c.text(font_, state_.storage_text, bar.x + bar.w * 0.52f, bar.y + S(28.0f), S(11.5f), theme_.muted);
    button(c, Rect{bar.right() - S(216.0f), bar.y + S(13.0f), S(96.0f), S(34.0f)}, T("Import", "Importieren"), false);
    button(c, Rect{bar.right() - S(110.0f), bar.y + S(13.0f), S(96.0f), S(34.0f)}, T("Delete", "Löschen"), false, false);
}

// ---------------------------------------------------------------- downloads

void UiRenderer::draw_downloads(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float summary_h = S(112.0f);
    const float w = (area.w - gap * 3.0f) / 4.0f;
    const std::vector<std::string> labels = {T("ACTIVE", "AKTIV"), T("QUEUED", "WARTESCHLANGE"),
                                             T("COMPLETED", "FERTIG"), T("FREE SPACE", "FREIER PLATZ")};
    std::string values[4] = {"0", "0", "0", state_.storage_text};
    int active = 0, queued = 0, done = 0;
    for (const auto& d : state_.downloads) {
        if (d.state == "running" || d.state == "downloading") ++active;
        else if (d.state == "queued" || d.state == "paused") ++queued;
        else if (d.state == "completed") ++done;
    }
    values[0] = std::to_string(active);
    values[1] = std::to_string(queued);
    values[2] = std::to_string(done);
    for (int i = 0; i < 4; ++i) {
        const Rect r{area.x + static_cast<float>(i) * (w + gap), area.y, w, summary_h};
        card(c, r);
        section_label(c, Rect{r.x + S(16.0f), r.y + S(14.0f), r.w, S(12.0f)}, labels[i]);
        c.text(font_, values[i], r.x + S(16.0f), r.y + S(36.0f), S(26.0f), i == 0 ? theme_.accent : theme_.text);
        if (i == 3) c.text(font_, T("keep 256 MB reserve", "256 MB Reserve"), r.x + S(16.0f), r.y + S(72.0f), S(9.5f),
                           theme_.faint);
    }

    const Rect list{area.x, area.y + summary_h + gap, area.w, area.h - summary_h - gap};
    card(c, list);
    section_label(c, Rect{list.x + S(18.0f), list.y + S(16.0f), list.w, S(12.0f)}, "QUEUE");
    if (state_.downloads.empty()) {
        empty_state(c, list.inset(S(1.0f)), T("Download queue is empty", "Download-Warteschlange ist leer"),
                    T("Picks from Hugging Face and Civitai land here with resume, range requests and hash checks.",
                      "Downloads von Hugging Face und Civitai landen hier mit Resume, Range-Requests und Hash-Prüfung."));
        return;
    }
    float y = list.y + S(40.0f);
    for (const auto& d : state_.downloads) {
        if (y + S(66.0f) > list.bottom() - S(12.0f)) break;
        const Rect row{list.x + S(14.0f), y, list.w - S(28.0f), S(58.0f)};
        c.fill_round_rect(row, S(9.0f), theme_.surface_hi.with_alpha(90));
        c.text(font_, font_.ellipsize(d.name, S(12.0f), row.w * 0.55f), row.x + S(12.0f), row.y + S(9.0f), S(12.0f),
               theme_.text);
        c.text(font_, d.detail, row.x + S(12.0f), row.y + S(26.0f), S(9.5f), theme_.faint);
        const float t = d.total > 0 ? static_cast<float>(static_cast<double>(d.done) / static_cast<double>(d.total)) : 0.0f;
        progress(c, Rect{row.x + S(12.0f), row.y + S(44.0f), row.w - S(210.0f), S(5.0f)}, t,
                 d.state == "completed" ? theme_.success : theme_.accent);
        char detail[96];
        std::snprintf(detail, sizeof(detail), "%.1f / %.1f MB  ·  %.1f MB/s", static_cast<double>(d.done) / 1048576.0,
                      static_cast<double>(d.total) / 1048576.0, d.speed_bps / 1048576.0);
        c.text(font_, detail, row.x + S(12.0f), row.y + S(52.0f), S(8.5f), theme_.faint);
        badge(c, Rect{row.right() - S(176.0f), row.y + S(18.0f), S(72.0f), S(20.0f)}, d.state,
              d.state == "completed" ? 2 : (d.state == "paused" ? 3 : 1));
        button(c, Rect{row.right() - S(96.0f), row.y + S(16.0f), S(38.0f), S(24.0f)}, "II", false);
        button(c, Rect{row.right() - S(52.0f), row.y + S(16.0f), S(38.0f), S(24.0f)}, "X", false);
        y += S(66.0f);
    }
    c.text(font_, T("FAT32 cannot store files larger than 4 GiB — sharded models are listed per shard, never concatenated.",
                    "FAT32 speichert keine Dateien über 4 GiB — geshardete Modelle werden pro Shard gelistet, nie zusammengefügt."),
           list.x + S(18.0f), list.bottom() - S(24.0f), S(9.5f), theme_.faint);
}

// ---------------------------------------------------------------- lora

void UiRenderer::draw_lora(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float left_w = area.w * 0.62f;
    const Rect list{area.x, area.y, left_w, area.h};
    card(c, list);
    section_label(c, Rect{list.x + S(18.0f), list.y + S(16.0f), list.w, S(12.0f)}, "ADAPTERS");
    button(c, Rect{list.right() - S(112.0f), list.y + S(10.0f), S(96.0f), S(28.0f)}, T("Import", "Importieren"), false);
    badge(c, Rect{list.x + S(100.0f), list.y + S(14.0f), S(96.0f), S(20.0f)}, T("none installed", "keine installiert"), 3);
    empty_state(c, Rect{list.x, list.y + S(40.0f), list.w, list.h - S(40.0f)}, T("No LoRA adapters", "Keine LoRA-Adapter"),
                T("Drop .safetensors or GGUF LoRA files into loras/llm or loras/image. Matching is checked against the base model.",
                  "Lege .safetensors- oder GGUF-LoRA-Dateien in loras/llm oder loras/image ab. Die Zuordnung wird gegen das Basismodell geprüft."));

    const Rect side{list.right() + gap, area.y, area.w - left_w - gap, area.h};
    card(c, side);
    section_label(c, Rect{side.x + S(18.0f), side.y + S(16.0f), side.w, S(12.0f)}, T("SUPPORTED FORMATS", "UNTERSTÜTZTE FORMATE"));
    const std::vector<std::string> items = {T("GGUF LoRA (llama-family)", "GGUF LoRA (Llama-Familie)"),
                                            T("safetensors (data-only)", "safetensors (nur Daten)"),
                                            T("multiple strengths per model", "mehrere Stärken pro Modell"),
                                            T("presets for chat and image", "Presets für Chat und Bild")};
    float y = side.y + S(40.0f);
    for (int i = 0; i < 4; ++i) {
        c.fill_circle(side.x + S(22.0f), y + S(6.0f), S(2.5f), theme_.teal);
        c.text(font_, font_.ellipsize(items[i], S(10.5f), side.w - S(48.0f)), side.x + S(32.0f), y, S(10.5f), theme_.muted);
        y += S(24.0f);
    }
    y += S(10.0f);
    c.fill_rect(Rect{side.x + S(18.0f), y, side.w - S(36.0f), 1.0f}, theme_.border);
    y += S(14.0f);
    c.text(font_, T("Pickle (.pt/.ckpt) files are treated as untrusted", "Pickle-Dateien (.pt/.ckpt) gelten als unsicher"), side.x + S(18.0f), y,
           S(10.0f), theme_.warn);
    c.text(font_, T("and never unpickled on the console.", "und werden auf der Konsole nie entpackt."), side.x + S(18.0f),
           y + S(16.0f), S(10.0f), theme_.warn);
    y += S(46.0f);
    c.text(font_, T("M8 · loader implemented with the LLM LoRA path,", "M8 · Loader zusammen mit dem LLM-LoRA-Pfad implementiert,"),
           side.x + S(18.0f), y, S(9.5f), theme_.faint);
    c.text(font_, T("image LoRAs follow the M7 diffusion engine.", "Bild-LoRAs folgen mit der M7-Diffusion-Engine."), side.x + S(18.0f),
           y + S(15.0f), S(9.5f), theme_.faint);
}

// ---------------------------------------------------------------- extensions

void UiRenderer::draw_extensions(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float top_h = S(168.0f);
    const float w = (area.w - gap * 4.0f) / 5.0f;
    const std::vector<std::string> kinds = {T("DATA", "DATEN"), T("NATIVE", "NATIV"), T("PORTABLE", "PORTIERBAR"),
                                            T("CONVERT", "KONVERTIEREN"), T("UNSUPPORTED", "NICHT UNTERSTÜTZT")};
    const std::vector<std::string> descs = {T("safetensors, JSON workflows", "safetensors, JSON-Workflows"),
                                            T("built into the runtime", "im Runtime integriert"),
                                            T("needs adaptation", "braucht Anpassung"),
                                            T("host-side script", "Host-seitiges Skript"),
                                            T("ComfyUI Python nodes", "ComfyUI-Python-Nodes")};
    for (int i = 0; i < 5; ++i) {
        const Rect r{area.x + static_cast<float>(i) * (w + gap), area.y, w, top_h};
        card(c, r);
        badge(c, Rect{r.x + S(14.0f), r.y + S(14.0f), r.w - S(28.0f), S(20.0f)}, kinds[i], i == 4 ? 4 : (i == 0 ? 2 : 1));
        c.push_clip(Rect{r.x + S(14.0f), r.y + S(44.0f), r.w - S(28.0f), r.h - S(54.0f)});
        const auto lines = font_.wrap(descs[i], S(10.0f), r.w - S(28.0f));
        float y = r.y + S(46.0f);
        for (const auto& line : lines) {
            c.text(font_, line, r.x + S(14.0f), y, S(10.0f), theme_.muted);
            y += S(14.0f);
        }
        c.pop_clip();
    }

    const Rect panel{area.x, area.y + top_h + gap, area.w, area.h - top_h - gap};
    card(c, panel);
    section_label(c, Rect{panel.x + S(18.0f), panel.y + S(16.0f), panel.w, S(12.0f)}, "INSTALLED EXTENSIONS");
    empty_state(c, Rect{panel.x, panel.y + S(36.0f), panel.w, panel.h - S(120.0f)},
                T("No extensions installed", "Keine Erweiterungen installiert"),
                T("TegraNova loads declarative manifests only: no downloaded Python, shell scripts or native binaries.",
                  "TegraNova lädt nur deklarative Manifeste: kein heruntergeladenes Python, keine Shell-Skripte, keine Binaries."));
    const Rect spec{panel.x + S(18.0f), panel.bottom() - S(76.0f), panel.w - S(36.0f), S(60.0f)};
    c.fill_round_rect(spec, S(8.0f), theme_.bg);
    c.text(font_, "tegranova-extension.json", spec.x + S(12.0f), spec.y + S(8.0f), S(9.5f), theme_.faint);
    c.text(font_, "{ id, version, license, runtime, families[], backends[], memory_mb, files[{path,sha256}], permissions[] }",
           spec.x + S(12.0f), spec.y + S(24.0f), S(9.5f), theme_.muted);
    c.text(font_, T("Unknown fields are rejected; workflow nodes are translated to native ops or flagged.",
                    "Unbekannte Felder werden abgelehnt; Workflow-Nodes werden in native Ops übersetzt oder markiert."),
           spec.x + S(12.0f), spec.y + S(42.0f), S(9.0f), theme_.faint);
}

// ---------------------------------------------------------------- hardware

void UiRenderer::draw_hardware(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(14.0f);
    const float card_w = (area.w - gap * 2.0f) / 3.0f;
    const float card_h = S(112.0f);
    const auto& stats = state_.hardware_stats;
    const int count = std::max<int>(6, static_cast<int>(stats.size()));
    for (int i = 0; i < count && i < 9; ++i) {
        const int col = i % 3;
        const int row = i / 3;
        const Rect r{area.x + static_cast<float>(col) * (card_w + gap), area.y + static_cast<float>(row) * (card_h + gap),
                     card_w, card_h};
        card(c, r);
        const std::string label = i < static_cast<int>(stats.size()) ? stats[static_cast<size_t>(i)].label
                                                                     : T("NOT PROBED", "NICHT GEPRÜFT");
        const std::string value = i < static_cast<int>(stats.size()) ? stats[static_cast<size_t>(i)].value : "—";
        const std::string note = i < static_cast<int>(stats.size()) ? stats[static_cast<size_t>(i)].note : "";
        section_label(c, Rect{r.x + S(16.0f), r.y + S(14.0f), r.w - S(90.0f), S(12.0f)}, label);
        badge(c, Rect{r.right() - S(88.0f), r.y + S(11.0f), S(74.0f), S(18.0f)},
              state_.hardware_measured ? T("measured", "gemessen") : T("host", "host"), state_.hardware_measured ? 2 : 1);
        c.text(font_, font_.ellipsize(value, S(16.0f), r.w - S(32.0f)), r.x + S(16.0f), r.y + S(34.0f), S(16.0f),
               theme_.text);
        c.push_clip(Rect{r.x + S(16.0f), r.y + S(62.0f), r.w - S(32.0f), r.h - S(70.0f)});
        const auto lines = font_.wrap(note, S(9.5f), r.w - S(32.0f));
        float y = r.y + S(62.0f);
        for (size_t k = 0; k < lines.size() && k < 2; ++k) {
            c.text(font_, lines[k], r.x + S(16.0f), y, S(9.5f), theme_.faint);
            y += S(13.0f);
        }
        c.pop_clip();
    }
    const float bench_y = area.y + 3 * (card_h + gap);
    const Rect bench{area.x, bench_y, area.w, area.bottom() - bench_y};
    if (bench.h > S(80.0f)) {
        card(c, bench);
        section_label(c, Rect{bench.x + S(18.0f), bench.y + S(14.0f), bench.w, S(12.0f)}, T("LATEST MEASUREMENTS", "LETZTE MESSUNGEN"));
        if (state_.benchmarks.empty()) {
            c.text(font_, T("No measurements yet. Run `tegranova bench` on the host or open Benchmark Center.",
                            "Noch keine Messungen. Starte `tegranova bench` auf dem Host oder öffne das Benchmark Center."),
                   bench.x + S(18.0f), bench.y + S(38.0f), S(10.5f), theme_.faint);
        } else {
            const auto& b = state_.benchmarks.front();
            c.text(font_, b.model + "  ·  " + b.quant + "  ·  " + std::to_string(b.threads) + " threads",
                   bench.x + S(18.0f), bench.y + S(36.0f), S(11.5f), theme_.muted);
            c.text(font_, std::to_string(static_cast<int>(b.pp_tps)) + " tok/s prompt", bench.x + S(18.0f),
                   bench.y + S(58.0f), S(13.0f), theme_.teal);
            c.text(font_, std::to_string(static_cast<int>(b.tg_tps)) + " tok/s generate", bench.x + S(190.0f),
                   bench.y + S(58.0f), S(13.0f), theme_.accent_hi);
        }
        button(c, Rect{bench.right() - S(120.0f), bench.y + S(16.0f), S(102.0f), S(30.0f)},
               T("Export JSON", "JSON export"), false);
    }
}

// ---------------------------------------------------------------- benchmarks

void UiRenderer::draw_benchmarks(Canvas& c) {
    const Rect area = content_area();
    const Rect table{area.x, area.y, area.w, area.h - S(64.0f)};
    card(c, table);
    section_label(c, Rect{table.x + S(18.0f), table.y + S(16.0f), table.w, S(12.0f)}, "RUNS");
    badge(c, Rect{table.right() - S(196.0f), table.y + S(12.0f), S(178.0f), S(20.0f)},
          T("host measurements · no Switch yet", "Host-Messungen · noch keine Switch"), 3);
    const std::vector<std::string> cols = {"MODEL", "QUANT", "BACKEND", "THREADS", "PROMPT T/S", "GEN T/S", "MEMORY"};
    const std::vector<float> weights = {0.30f, 0.10f, 0.12f, 0.10f, 0.13f, 0.12f, 0.13f};
    table_header(c, Rect{table.x + S(18.0f), table.y + S(44.0f), table.w - S(36.0f), S(14.0f)}, cols, weights);
    c.fill_rect(Rect{table.x + S(12.0f), table.y + S(62.0f), table.w - S(24.0f), 1.0f}, theme_.border);
    float y = table.y + S(72.0f);
    if (state_.benchmarks.empty()) {
        empty_state(c, Rect{table.x, table.y + S(60.0f), table.w, table.h - S(60.0f)}, T("No benchmark runs", "Keine Benchmark-Läufe"),
                    T("Benchmarks record hardware, revision, hash, threads and peak memory. Nothing is estimated.",
                      "Benchmarks erfassen Hardware, Revision, Hash, Threads und Peak-Speicher. Nichts wird geschätzt."));
    }
    for (const auto& b : state_.benchmarks) {
        if (y + S(40.0f) > table.bottom() - S(10.0f)) break;
        const Rect r{table.x + S(12.0f), y, table.w - S(24.0f), S(36.0f)};
        if (static_cast<int>(&b - &state_.benchmarks.front()) == state_.selection)
            c.fill_round_rect(r, S(7.0f), theme_.surface_hi.with_alpha(120));
        float x = table.x + S(18.0f);
        const float total = table.w - S(36.0f);
        c.text(font_, font_.ellipsize(b.model, S(11.0f), total * 0.28f), x, r.y + S(11.0f), S(11.0f), theme_.text);
        x += total * 0.30f;
        c.text(font_, b.quant, x, r.y + S(11.0f), S(10.5f), theme_.muted);
        x += total * 0.10f;
        c.text(font_, b.backend, x, r.y + S(11.0f), S(10.5f), theme_.muted);
        x += total * 0.12f;
        c.text(font_, std::to_string(b.threads), x, r.y + S(11.0f), S(10.5f), theme_.muted);
        x += total * 0.10f;
        char pp[32], tg[32];
        std::snprintf(pp, sizeof(pp), "%.1f", b.pp_tps);
        std::snprintf(tg, sizeof(tg), "%.1f", b.tg_tps);
        c.text(font_, pp, x, r.y + S(11.0f), S(11.0f), theme_.teal);
        x += total * 0.13f;
        c.text(font_, tg, x, r.y + S(11.0f), S(11.0f), theme_.accent_hi);
        x += total * 0.12f;
        c.text(font_, b.memory, x, r.y + S(11.0f), S(10.5f), theme_.muted);
        y += S(40.0f);
    }
    const Rect note{area.x, table.bottom() + S(12.0f), area.w, S(52.0f)};
    c.fill_round_rect(note, S(9.0f), theme_.warn.with_alpha(18));
    c.text(font_, T("These numbers come from the development laptop (i5-1245U). Switch V1 timings require hardware.",
                    "Diese Werte stammen vom Entwicklungs-Laptop (i5-1245U). Switch-V1-Zeiten erfordern Hardware."),
           note.x + S(14.0f), note.y + S(10.0f), S(10.5f), theme_.warn);
    c.text(font_, T("Run: tegranova bench -m model.gguf -p \"Hello\" -n 32 -t 4",
                    "Aufruf: tegranova bench -m model.gguf -p \"Hallo\" -n 32 -t 4"),
           note.x + S(14.0f), note.y + S(28.0f), S(10.0f), theme_.faint);
}

// ---------------------------------------------------------------- settings

void UiRenderer::draw_settings(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float col_w = (area.w - gap) * 0.5f;
    const float row_h = S(46.0f);

    const auto panel = [&](Rect r, const std::string& label) {
        card(c, r);
        section_label(c, Rect{r.x + S(18.0f), r.y + S(14.0f), r.w, S(12.0f)}, label);
    };
    const auto row = [&](Rect panel_rect, int index, const std::string& key, const std::string& value, int type) {
        const Rect r{panel_rect.x + S(10.0f), panel_rect.y + S(34.0f) + static_cast<float>(index) * row_h,
                     panel_rect.w - S(20.0f), row_h - S(4.0f)};
        if (index > 0) c.fill_rect(Rect{r.x + S(8.0f), r.y - S(2.0f), r.w - S(16.0f), 1.0f}, theme_.border.with_alpha(120));
        c.text(font_, key, r.x + S(10.0f), r.y + S(13.0f), S(11.5f), theme_.text);
        if (type == 0) {
            const float w = font_.measure(value, S(10.5f)) + S(20.0f);
            chip(c, Rect{r.right() - w - S(4.0f), r.y + S(7.0f), w, S(24.0f)}, value, true);
        } else if (type == 1) {
            // toggle
            const Rect t{r.right() - S(46.0f), r.y + S(9.0f), S(38.0f), S(20.0f)};
            const bool on = value == "on" || value == "On" || value == "An";
            c.fill_round_rect(t, S(10.0f), on ? theme_.accent : theme_.surface_hi);
            c.fill_circle(on ? t.right() - S(10.0f) : t.x + S(10.0f), t.cy(), S(7.0f), on ? theme_.on_accent : theme_.faint);
        } else {
            c.text_right(font_, value, Rect{r.x, r.y + S(12.0f), r.w - S(10.0f), S(18.0f)}, S(10.5f), theme_.muted);
        }
    };

    // Left column
    const Rect general{area.x, area.y, col_w, S(214.0f)};
    panel(general, T("GENERAL", "ALLGEMEIN"));
    row(general, 0, T("Language", "Sprache"), state_.lang == Lang::De ? "Deutsch" : "English", 0);
    row(general, 1, T("Theme", "Design"), state_.theme_name, 0);
    row(general, 2, T("Simple mode", "Einfacher Modus"), state_.simple_mode ? "on" : "off", 1);
    row(general, 3, T("Docked layout", "Docked-Layout"), state_.docked ? "on" : "off", 1);

    const Rect perf{area.x, general.bottom() + gap, col_w, S(214.0f)};
    panel(perf, T("PERFORMANCE", "LEISTUNG"));
    row(perf, 0, T("Profile", "Profil"), state_.profile, 0);
    row(perf, 1, T("CPU threads", "CPU-Threads"), state_.threads > 0 ? std::to_string(state_.threads) : "auto", 2);
    row(perf, 2, T("Context", "Kontext"), std::to_string(state_.context), 2);
    row(perf, 3, T("Backend", "Backend"), state_.backend_name, 2);

    // Right column
    const Rect net{area.x + col_w + gap, area.y, col_w, S(214.0f)};
    panel(net, T("LOCAL API", "LOKALE API"));
    row(net, 0, T("Server", "Server"), state_.api_running ? "on" : "off", 1);
    row(net, 1, "Port", "11434", 2);
    row(net, 2, T("LAN access", "LAN-Zugriff"), "off", 1);
    row(net, 3, T("Bearer token", "Bearer-Token"), "required", 0);

    const Rect data{area.x + col_w + gap, net.bottom() + gap, col_w, S(214.0f)};
    panel(data, T("STORAGE", "SPEICHER"));
    row(data, 0, T("Data root", "Datenpfad"), "sdmc:/switch/TegraNova", 2);
    row(data, 1, T("Free space", "Freier Platz"), state_.storage_text, 2);
    row(data, 2, T("Atomic writes", "Atomare Writes"), "on", 1);
    row(data, 3, T("Log redaction", "Log-Zensierung"), "on", 1);

    const float footer_y = perf.bottom() + gap;
    const Rect footer{area.x, footer_y, area.w, area.bottom() - footer_y};
    if (footer.h > S(46.0f)) {
        c.fill_round_rect(footer, S(9.0f), theme_.surface);
        c.stroke_round_rect(footer, S(9.0f), 1.0f, theme_.border);
        c.text(font_, T("Settings are written atomically to config/settings.json. API tokens are stored in config/credentials.json.",
                        "Einstellungen werden atomar in config/settings.json gespeichert. API-Tokens liegen in config/credentials.json."),
               footer.x + S(16.0f), footer.y + S(12.0f), S(10.0f), theme_.muted);
        c.text(font_, T("SD cards are removable: credentials are obfuscated, not encrypted at rest.",
                        "SD-Karten sind entfernbar: Zugangsdaten sind obfuskiert, nicht verschlüsselt."),
               footer.x + S(16.0f), footer.y + S(28.0f), S(9.5f), theme_.faint);
    }
}

// ---------------------------------------------------------------- logs

void UiRenderer::draw_logs(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(14.0f);
    const float list_w = area.w * 0.64f;
    const Rect list{area.x, area.y, list_w, area.h};
    const Rect detail{list.right() + gap, area.y, area.w - list_w - gap, area.h};

    card(c, list);
    section_label(c, Rect{list.x + S(16.0f), list.y + S(14.0f), list.w, S(12.0f)}, "EVENTS");
    const std::vector<std::string> filters = {T("All", "Alle"), "Info", "Warn", "Error"};
    float cx = list.x + S(70.0f);
    for (int i = 0; i < 4; ++i) {
        const float w = font_.measure(filters[i], S(9.5f)) + S(20.0f);
        chip(c, Rect{cx, list.y + S(10.0f), w, S(22.0f)}, filters[i], i == 0, true);
        cx += w + S(6.0f);
    }
    float y = list.y + S(44.0f);
    c.push_clip(list.inset(S(1.0f)));
    if (state_.logs.empty()) {
        c.text(font_, T("No log entries in this session.", "Keine Log-Einträge in dieser Sitzung."), list.x + S(18.0f), y,
               S(11.0f), theme_.faint);
    }
    for (size_t i = 0; i < state_.logs.size(); ++i) {
        if (y + S(22.0f) > list.bottom() - S(8.0f)) break;
        const auto& l = state_.logs[i];
        Color level = theme_.muted;
        if (l.level == "warn") level = theme_.warn;
        if (l.level == "error") level = theme_.danger;
        if (l.level == "info") level = theme_.teal;
        c.text(font_, l.time, list.x + S(18.0f), y, S(9.5f), theme_.faint);
        c.fill_circle(list.x + S(92.0f), y + S(6.0f), S(2.5f), level);
        c.text(font_, l.level, list.x + S(100.0f), y, S(9.5f), level);
        c.text(font_, font_.ellipsize(l.message, S(10.5f), list.w - S(190.0f)), list.x + S(142.0f), y, S(10.5f),
               theme_.muted);
        y += S(22.0f);
    }
    c.pop_clip();

    card(c, detail);
    section_label(c, Rect{detail.x + S(16.0f), detail.y + S(14.0f), detail.w, S(12.0f)}, T("SESSION", "SITZUNG"));
    const UiStat rows[] = {
        UiStat{T("Log file", "Log-Datei"), "logs/tegranova.log", "", 0},
        UiStat{T("Level", "Stufe"), "info", "", 0},
        UiStat{T("Redaction", "Zensierung"), "tokens, keys, paths", "", 0},
        UiStat{T("Ring buffer", "Ringpuffer"), "512 entries", "", 0},
    };
    float ry = detail.y + S(40.0f);
    for (const auto& r : rows) {
        c.text(font_, r.label, detail.x + S(16.0f), ry, S(10.0f), theme_.faint);
        c.text(font_, r.value, detail.x + S(16.0f), ry + S(14.0f), S(10.5f), theme_.muted);
        ry += S(38.0f);
    }
    const Rect note{detail.x + S(14.0f), detail.bottom() - S(92.0f), detail.w - S(28.0f), S(78.0f)};
    c.fill_round_rect(note, S(8.0f), theme_.bg);
    c.text(font_, T("DIAGNOSTIC EXPORT", "DIAGNOSE-EXPORT"), note.x + S(10.0f), note.y + S(8.0f), S(9.0f), theme_.faint);
    c.text(font_, "diagnostics/report.json", note.x + S(10.0f), note.y + S(23.0f), S(10.5f), theme_.muted);
    c.text(font_, T("Hardware probe + capability matrix", "Hardware-Probe + Capability-Matrix"), note.x + S(10.0f),
           note.y + S(39.0f), S(9.0f), theme_.faint);
    button(c, Rect{note.x + S(10.0f), note.bottom() - S(27.0f), note.w - S(20.0f), S(19.0f)},
           T("Open Diagnostics", "Diagnose öffnen"), false);
}

// ---------------------------------------------------------------- diagnostics

void UiRenderer::draw_diagnostics(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(14.0f);
    const float left_w = area.w * 0.55f;
    const Rect facts{area.x, area.y, left_w, area.h};
    const Rect evidence{facts.right() + gap, area.y, area.w - left_w - gap, area.h};

    card(c, facts);
    section_label(c, Rect{facts.x + S(18.0f), facts.y + S(16.0f), facts.w, S(12.0f)}, T("M0 PLATFORM REPORT", "M0 PLATTFORM-BERICHT"));
    badge(c, Rect{facts.right() - S(116.0f), facts.y + S(12.0f), S(98.0f), S(20.0f)},
          state_.hardware_measured ? T("on device", "am Gerät") : T("host build", "Host-Build"), state_.hardware_measured ? 2 : 1);
    float y = facts.y + S(44.0f);
    const auto& rows = state_.diagnostic_stats;
    for (size_t i = 0; i < rows.size() && y + S(34.0f) < facts.bottom() - S(60.0f); ++i) {
        c.text(font_, rows[i].label, facts.x + S(18.0f), y, S(10.0f), theme_.faint);
        c.text(font_, font_.ellipsize(rows[i].value, S(11.0f), facts.w * 0.52f), facts.x + facts.w * 0.36f, y, S(11.0f),
               theme_.text);
        if (!rows[i].note.empty())
            c.text(font_, rows[i].note, facts.x + S(18.0f), y + S(14.0f), S(8.5f), theme_.faint);
        y += S(34.0f);
    }
    button(c, Rect{facts.x + S(18.0f), facts.bottom() - S(44.0f), S(150.0f), S(30.0f)},
           T("Export JSON", "JSON exportieren"), true);
    c.text(font_, "diagnostics/report.json", facts.x + S(180.0f), facts.bottom() - S(36.0f), S(9.5f), theme_.faint);

    card(c, evidence);
    section_label(c, Rect{evidence.x + S(18.0f), evidence.y + S(16.0f), evidence.w, S(12.0f)}, T("EVIDENCE LEVELS", "EVIDENZSTUFEN"));
    const char* levels[] = {"RESEARCHED", "IMPLEMENTED", "HOST_TESTED", "CROSS_COMPILED", "HARDWARE_TESTED",
                            "VERIFIED", "EXPERIMENTAL", "UNSUPPORTED", "BLOCKED"};
    const int tones[] = {0, 1, 2, 3, 3, 2, 3, 4, 4};
    float ly = evidence.y + S(42.0f);
    for (int i = 0; i < 9; ++i) {
        badge(c, Rect{evidence.x + S(18.0f), ly, S(124.0f), S(20.0f)}, levels[i], tones[i]);
        ly += S(26.0f);
    }
    const float note_y = ly + S(8.0f);
    c.text(font_,
           T("Compiling is not running. Emulation is not hardware. A rendered UI is not a working engine.",
             "Kompilieren ist nicht Ausführen. Emulation ist keine Hardware. Eine gerenderte UI ist keine funktionierende Engine."),
           evidence.x + S(18.0f), note_y, S(10.0f), theme_.muted);
    c.text(font_, T("Every claim in these docs cites its level.", "Jede Aussage in den Docs nennt ihre Stufe."),
           evidence.x + S(18.0f), note_y + S(30.0f), S(9.5f), theme_.faint);
}

}  // namespace tn
