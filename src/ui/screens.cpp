// Screen renderers (part 2 of the UI) and controller/touch navigation.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "tn/ui.hpp"
#include "tn/studio_image.hpp"

namespace tn {
namespace {

constexpr int kBullet = 3;

}  // namespace

// ---------------------------------------------------------------- input

bool UiRenderer::handle_input(const InputState& in, float width, float height) {
    width_ = width;
    height_ = height;
    scale_ = std::clamp(height_ / 720.0f, 0.75f, 1.75f);
    if (state_.screen == Screen::Dashboard && in.x) {
        state_.screen = Screen::Setup;
        state_.setup_page = 0;
        return true;
    }
    if (state_.screen == Screen::Setup && in.x) {
        state_.screen = Screen::HuggingFace;
        return true;
    }
    if (state_.screen == Screen::Setup) {
        if (in.b) state_.screen = Screen::Dashboard;
        else if (in.a) {
            const Screen destinations[] = {Screen::Models, state_.model_loaded ? Screen::Chat : Screen::Models,
                                           Screen::Cloud, Screen::Image};
            state_.screen = destinations[state_.setup_page];
        } else if (in.left || in.right || in.l || in.r) {
            state_.setup_page = std::clamp(state_.setup_page + (in.left || in.l ? -1 : 1), 0, 3);
        }
        if (in.a || in.b || in.left || in.right || in.l || in.r) return true;
    }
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
        const auto available = visible_screens(state_);
        if (std::find(available.begin(), available.end(), state_.screen) == available.end()) {
            state_.screen = Screen::Dashboard;
        }
        changed = true;
    }
    if (in.plus) {
        state_.dialog = state_.dialog == 2 ? 0 : 2;
        changed = true;
    }
    if (in.touch_down && (state_.screen == Screen::HuggingFace || state_.screen == Screen::Civitai)) {
        const Rect area = content_area();
        const auto& rows = state_.hub_files_open ? state_.hub_files :
                           state_.screen == Screen::Civitai ? state_.civitai_results : state_.hf_results;
        const Rect list{area.x, area.y + S(70.0f), area.w, S(440.0f)};
        const Rect action{area.x, area.bottom() - S(42.0f), S(139.0f), S(36.0f)};
        if (action.contains(in.touch_x, in.touch_y) && !rows.empty()) {
            state_.activate_requested = true;
            return true;
        }
        if (list.contains(in.touch_x, in.touch_y) && !rows.empty()) {
            const size_t first = (std::min(state_.library_selection, rows.size() - 1) / 8) * 8;
            const size_t row = first + static_cast<size_t>((in.touch_y - list.y) / S(55.0f));
            if (row < rows.size() && state_.library_selection != row) {
                state_.library_selection = row;
                return true;
            }
        }
    }
    if (in.touch_down) {
        if (state_.can_exit && exit_button().contains(in.touch_x, in.touch_y)) {
            state_.exit_requested = true;
            return true;
        }
        if (state_.screen == Screen::Dashboard) {
            const auto area = content_area();
            const Rect library{area.x + S(28.0f), area.y + S(193.0f), S(225.0f), S(42.0f)};
            const Rect models{library.x + S(237.0f), library.y, S(190.0f), library.h};
            const Rect setup{library.x + S(439.0f), library.y, S(172.0f), library.h};
            if (library.contains(in.touch_x, in.touch_y)) state_.screen = Screen::HuggingFace;
            else if (models.contains(in.touch_x, in.touch_y)) state_.screen = Screen::Models;
            else if (setup.contains(in.touch_x, in.touch_y)) {
                state_.setup_page = 0;
                state_.screen = Screen::Setup;
            }
            if (state_.screen != Screen::Dashboard) return true;
        }
        // Sidebar hit test mirrors draw_sidebar().
        const float sidebar_w = S(216.0f);
        if (in.touch_x < sidebar_w && in.touch_y > S(78.0f)) {
            float y = S(74.0f);
            size_t index = 0;
            // Section labels precede each group; the per-group counts mirror draw_sidebar().
            const int groups = state_.simple_mode ? 2 : 3;
            for (int g = 0; g < groups && index < screens.size(); ++g) {
                y += S(18.0f);  // section label
                const int per_group = state_.simple_mode ? (g == 0 ? 6 : 1) : (g == 0 ? 5 : (g == 1 ? 6 : 4));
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

void UiRenderer::draw_setup(Canvas& c) {
    const Rect area = content_area();
    const Rect hero{area.x, area.y, area.w, S(160.0f)};
    paint_chat_background(c, hero);
    c.gradient_rect_h(hero, Color::rgb(0x0b1020, 245), Color::rgb(0x0b1020, 36));
    c.text(font_, T("Set up TegraNova", "TegraNova einrichten"), hero.x + S(28.0f), hero.y + S(51.0f),
           S(31.0f), Color::rgb(0xffffff));
    c.text(font_, T("Step ", "Schritt ") + std::to_string(state_.setup_page + 1) + " / 4",
           hero.x + S(30.0f), hero.y + S(105.0f), S(15.0f), Color::rgb(0xe0ebff));

    const Rect panel{area.x, hero.bottom() + S(18.0f), area.w, area.bottom() - hero.bottom() - S(18.0f)};
    card(c, panel);
    const auto heading = Rect{panel.x + S(26.0f), panel.y + S(27.0f), panel.w - S(52.0f), S(44.0f)};
    const auto text_box = Rect{heading.x, heading.bottom() + S(14.0f), heading.w, S(200.0f)};
    std::string action;
    switch (state_.setup_page) {
        case 0:
            title(c, heading, T("Copy a local model to SD", "Lokales Modell auf die SD-Karte kopieren"), 24.0f);
            paragraph(c, text_box,
                T("Start with a small GGUF, for example Qwen2.5 0.5B Q4 or SmolLM2 135M Q8. Copy it to "
                  "switch/TegraNova/models/llm on your SD card. In Models, press X to rescan, L/R to select and A to load.",
                  "Starte mit einem kleinen GGUF, etwa Qwen2.5 0.5B Q4 oder SmolLM2 135M Q8. Kopiere es auf der "
                  "SD-Karte nach switch/TegraNova/models/llm. In Modelle aktualisierst du mit X, wählst mit L/R und lädst mit A."),
                theme_.muted, S(17.0f));
            action = T("A  Open models", "A  Modelle öffnen");
            break;
        case 1:
            title(c, heading, T("Write your first offline message", "Erste Nachricht offline schreiben"), 24.0f);
            paragraph(c, text_box,
                T("Once a model has passed its load test, press X in Local chat and write a question. B cancels "
                  "generation. Browse GGUF adapters under LoRA and text prompts under Extensions in the full menu (−).",
                  "Nach dem Ladetest öffnest du mit X im lokalen Chat die Tastatur. B stoppt die Generierung. "
                  "GGUF-Adapter findest du unter LoRA, Textvorlagen unter Erweiterungen im vollständigen Menü (−)."),
                theme_.muted, S(17.0f));
            action = state_.model_loaded ? T("A  Open local chat", "A  Lokalen Chat öffnen")
                                         : T("A  Open models", "A  Modelle öffnen");
            break;
        case 2:
            title(c, heading, T("Connect an optional provider", "Online-Anbieter verbinden"), 24.0f);
            paragraph(c, text_box,
                T("Cloud Chat starts with Kilo Auto Free. Use L/R to switch providers. NVIDIA NIM and other providers "
                  "read their keys from cloud_keys in config/credentials.json on the SD card. Cloud sessions send prompts "
                  "to the selected provider. The local chat stays separate.",
                  "Cloud Chat startet mit Kilo Auto Free. Mit L/R wechselst du den Anbieter. NVIDIA NIM und andere "
                  "Anbieter lesen ihre Schlüssel aus cloud_keys in config/credentials.json auf der SD-Karte. "
                  "Cloud-Nachrichten gehen an den gewählten Anbieter. Der lokale Chat bleibt getrennt."),
                theme_.muted, S(17.0f));
            action = T("A  Open Cloud Chat", "A  Cloud Chat öffnen");
            break;
        default:
            title(c, heading, T("Bring your images into the studio", "Bilder im Studio ansehen"), 24.0f);
            paragraph(c, text_box,
                T("Copy PNG or JPEG files to outputs/images. Browse them offline with L/R. To generate through "
                  "Google Nano Banana online, add gemini_api_key to credentials.json, then press X in Images.",
                  "Kopiere PNG- oder JPEG-Dateien nach outputs/images. Blättere offline mit L/R. Für Bilder mit "
                  "Google Nano Banana hinterlegst du gemini_api_key in credentials.json und drückst X unter Bilder."),
                theme_.muted, S(17.0f));
            action = T("A  Open image studio", "A  Bildstudio öffnen");
            break;
    }
    const float y = panel.bottom() - S(70.0f);
    button(c, Rect{heading.x, y, S(244.0f), S(42.0f)}, action, true);
    c.text(font_, T("L / R   Change step     X   Library     B   Back", "L / R   Schritt wechseln     X   Bibliothek     B   Zurück"),
           heading.x + S(270.0f), y + S(12.0f), S(14.0f), theme_.muted);
}

void UiRenderer::draw_image(Canvas& c) {
    const Rect area = content_area();
    const Rect controls{area.x, area.y, S(300.0f), area.h};
    const Rect gallery{controls.right() + S(16.0f), area.y, area.w - controls.w - S(16.0f), area.h};
    card(c, controls);
    card(c, gallery);
    const Rect heading{controls.x + S(18.0f), controls.y + S(24.0f), controls.w - S(36.0f), S(28.0f)};
    title(c, heading, T("Image gallery", "Bildergalerie"), 20.0f);
    paragraph(c, Rect{heading.x, heading.bottom() + S(14.0f), heading.w, S(120.0f)},
              T("PNG and JPEG on the SD card\nL / R   Browse images\nA   Rescan outputs/images",
                "PNG und JPEG auf der SD-Karte\nL / R   Bilder wechseln\nA   outputs/images neu einlesen"),
              theme_.muted, S(13.0f));

    const Rect button_box{heading.x, controls.y + S(191.0f), heading.w, S(40.0f)};
    button(c, button_box, T("X  Generate with Nano Banana", "X  Mit Nano Banana generieren"), true);
    paragraph(c, Rect{heading.x, button_box.bottom() + S(13.0f), heading.w, S(138.0f)},
              T("Uses the Google Gemini API. Requires a key and internet access. Google may charge for generation.",
                "Nutzt die Google Gemini API. Erfordert einen Schlüssel und Internetzugang. Google kann die Generierung berechnen."),
              theme_.muted, S(13.0f));

    const Rect preview = gallery.inset(S(18.0f));
    const Rect media{preview.x, preview.y, preview.w, preview.h - S(49.0f)};
    c.fill_round_rect(media, S(10.0f), theme_.bg);
    if (state_.image_preview) {
        draw_studio_image(c, *state_.image_preview, media.inset(S(5.0f)));
    } else {
        empty_state(c, media, T("Image preview", "Bildvorschau"),
                    T("Copy locally generated images to outputs/images or create one with Google.",
                      "Kopiere lokal erzeugte Bilder nach outputs/images oder erstelle eines mit Google."));
    }
    if (state_.image_count > 0) {
        const std::string index = std::to_string(state_.image_index + 1) + " / " + std::to_string(state_.image_count);
        c.text(font_, font_.ellipsize(state_.image_filename, S(13.0f), preview.w - S(74.0f)),
               preview.x, preview.bottom() - S(31.0f), S(13.0f), theme_.text);
        c.text_right(font_, index, Rect{preview.x, preview.bottom() - S(32.0f), preview.w, S(18.0f)},
                     S(12.0f), theme_.muted);
    }
}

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
    const auto& rows = state_.hub_files_open ? state_.hub_files :
                       civitai ? state_.civitai_results : state_.hf_results;
    const auto heading = state_.hub_files_open ? state_.hub_title :
                         !civitai && state_.hub_query.empty() ? T("Starter models", "Einstiegsmodelle") :
                         T("Search results", "Suchergebnisse");
    c.text(font_, font_.ellipsize(heading, S(22.0f), area.w), area.x, area.y + S(5.0f), S(22.0f), theme_.text);
    const auto context = state_.hub_files_open ?
        (civitai ? T("Local image assets", "Lokale Bilddateien") : "GGUF") : state_.hub_query;
    c.text(font_, font_.ellipsize(context, S(13.0f), area.w), area.x, area.y + S(35.0f), S(13.0f), theme_.muted);
    const Rect list{area.x, area.y + S(62.0f), area.w, area.h - S(118.0f)};
    card(c, list);
    if (rows.empty()) {
        empty_state(c, list, T("No results", "Keine Ergebnisse"),
            state_.hub_files_open ? T("No single file with a supported format and digest.",
                                     "Keine Einzeldatei mit unterstütztem Format und Prüfsumme.") :
                                    T("Press X to search the online library.", "Drücke X für die Online-Suche."));
    }
    constexpr size_t per_page = 8;
    const size_t selected = rows.empty() ? 0 : std::min(state_.library_selection, rows.size() - 1);
    const size_t first = (selected / per_page) * per_page;
    for (size_t i = first; i < std::min(first + per_page, rows.size()); ++i) {
        const auto& row = rows[i];
        const Rect r{list.x + S(10.0f), list.y + S(8.0f + static_cast<float>(i - first) * 55.0f),
                     list.w - S(20.0f), S(53.0f)};
        if (i == selected) {
            c.fill_round_rect(r, S(7.0f), theme_.surface_hi);
            c.fill_rect(Rect{r.x, r.y + S(8.0f), S(2.0f), r.h - S(16.0f)}, theme_.accent);
        }
        c.text(font_, font_.ellipsize(row.id, S(14.0f), r.w - S(232.0f)), r.x + S(14.0f), r.y + S(7.0f), S(14.0f), theme_.text);
        c.text(font_, font_.ellipsize(row.meta, S(11.0f), r.w - S(232.0f)), r.x + S(14.0f), r.y + S(29.0f), S(11.0f), theme_.faint);
        c.text_right(font_, row.size_text, Rect{r.right() - S(103.0f), r.y + S(16.0f), S(85.0f), S(16.0f)}, S(12.0f), theme_.text);
        c.text_right(font_, font_.ellipsize(row.badge, S(11.0f), S(104.0f)),
                     Rect{r.right() - S(221.0f), r.y + S(16.0f), S(110.0f), S(16.0f)}, S(11.0f), theme_.muted);
    }
    const float footer = list.bottom() + S(14.0f);
    button(c, Rect{area.x, footer, S(139.0f), S(36.0f)},
           state_.hub_files_open ? T("A  Download", "A  Herunterladen") : T("A  Files", "A  Dateien"), true, !rows.empty());
    const auto tools = T("L / R  Select", "L / R  Wählen") + "    " + T("X  Search", "X  Suchen") + "    " +
                       T("ZL  Refresh", "ZL  Aktualisieren") + "    " + T("Y  Recommended", "Y  Empfehlungen") +
                       "    " + T("B  Back", "B  Zurück");
    c.text(font_, tools, area.x + S(156.0f), footer + S(9.0f), S(13.0f), theme_.muted);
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
    const int page_size = std::max(1, static_cast<int>((table.bottom() - S(8.0f) - y) / row_h));
    const size_t first = static_cast<size_t>(std::max(0, state_.selection) / page_size * page_size);
    for (size_t i = first; i < state_.models.size(); ++i) {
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
    c.text_right(font_, T("L/R: Select   A: Load/unload   X: Rescan", "L/R: Wählen   A: Laden/entladen   X: Neu scannen"),
                 bar.inset(S(18.0f)), S(10.5f), theme_.muted);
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
    c.text_right(font_, T("L/R  Select    A  Resume", "L/R  Wählen    A  Fortsetzen"),
                 Rect{list.x, list.y + S(13.0f), list.w - S(18.0f), S(18.0f)}, S(12.0f), theme_.muted);
    if (state_.downloads.empty()) {
        empty_state(c, list.inset(S(1.0f)), T("Download queue is empty", "Download-Warteschlange ist leer"),
                    T("Picks from Hugging Face and Civitai land here with resume, range requests and hash checks.",
                      "Downloads von Hugging Face und Civitai landen hier mit Resume, Range-Requests und Hash-Prüfung."));
        return;
    }
    float y = list.y + S(40.0f);
    const size_t page = std::max(1, static_cast<int>((list.h - S(52.0f)) / S(66.0f)));
    const size_t first = state_.library_selection / page * page;
    for (size_t i = first; i < std::min(first + page, state_.downloads.size()); ++i) {
        const auto& d = state_.downloads[i];
        if (y + S(66.0f) > list.bottom() - S(12.0f)) break;
        const Rect row{list.x + S(14.0f), y, list.w - S(28.0f), S(58.0f)};
        c.fill_round_rect(row, S(9.0f), i == state_.library_selection ? theme_.surface_hi :
                                                           theme_.surface_hi.with_alpha(90));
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
    if (state_.lora_files.empty()) {
        empty_state(c, list, T("No LoRA adapters", "Keine LoRA-Adapter"),
                    T("Copy GGUF adapters to loras/llm.", "Kopiere GGUF-Adapter nach loras/llm."));
    } else {
        const size_t page = std::max(1, static_cast<int>((list.h - S(60.0f)) / S(32.0f)));
        const size_t first = state_.lora_selection / page * page;
        float row_y = list.y + S(40.0f);
        for (size_t i = first; i < std::min(state_.lora_files.size(), first + page); ++i) {
            const Rect row{list.x + S(12.0f), row_y, list.w - S(24.0f), S(28.0f)};
            if (i == state_.lora_selection) c.fill_round_rect(row, S(6.0f), theme_.surface_hi);
            c.text(font_, font_.ellipsize(state_.lora_files[i], S(11.5f), row.w - S(20.0f)),
                   row.x + S(10.0f), row.y + S(6.0f), S(11.5f), theme_.text);
            row_y += S(32.0f);
        }
    }

    const Rect side{list.right() + gap, area.y, area.w - left_w - gap, area.h};
    card(c, side);
    section_label(c, Rect{side.x + S(18.0f), side.y + S(16.0f), side.w, S(12.0f)}, T("SUPPORTED FORMATS", "UNTERSTÜTZTE FORMATE"));
    const std::vector<std::string> items = {T("GGUF LLM LoRA (llama/qwen)", "GGUF LLM-LoRA (llama/qwen)"),
                                            T("CLI activation (--lora)", "CLI-Aktivierung (--lora)"),
                                            T("L/R: select · A: apply/remove", "L/R: wählen · A: anwenden/entfernen"),
                                            T("image LoRA not implemented", "Bild-LoRA nicht implementiert")};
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
        c.text(font_, T("M8 · CPU LLM path implemented and host-tested,", "M8 · CPU-LLM-Pfad implementiert und host-getestet,"),
           side.x + S(18.0f), y, S(9.5f), theme_.faint);
    const std::string active = state_.active_lora.empty() ? T("Active: base model", "Aktiv: Basismodell") : state_.active_lora;
    c.text(font_, font_.ellipsize(active, S(9.5f), side.w - S(36.0f)), side.x + S(18.0f), y + S(15.0f),
           S(9.5f), theme_.faint);
}

// ---------------------------------------------------------------- extensions

void UiRenderer::draw_extensions(Canvas& c) {
    const Rect area = content_area();
    card(c, area);
    section_label(c, Rect{area.x + S(18.0f), area.y + S(16.0f), area.w, S(12.0f)},
                  T("PROMPT TEMPLATES", "PROMPTVORLAGEN"));
    c.text_right(font_, T("L/R: Select   A: Edit in chat   X: Lua sandbox", "L/R: Wählen   A: Im Chat bearbeiten   X: Lua-Sandbox"),
                 Rect{area.x, area.y + S(14.0f), area.w - S(18.0f), S(16.0f)}, S(10.0f), theme_.muted);
    if (state_.prompt_templates.empty()) {
        empty_state(c, area, T("No prompt templates", "Keine Promptvorlagen"),
                    T("Copy UTF-8 .txt files of up to 512 bytes to extensions/.",
                      "Kopiere UTF-8-Textdateien bis 512 Byte nach extensions/."));
        return;
    }
    const size_t page = std::max(1, static_cast<int>((area.h - S(56.0f)) / S(32.0f)));
    const size_t first = state_.template_selection / page * page;
    float y = area.y + S(42.0f);
    for (size_t i = first; i < std::min(state_.prompt_templates.size(), first + page); ++i) {
        const Rect row{area.x + S(12.0f), y, area.w - S(24.0f), S(28.0f)};
        if (i == state_.template_selection) c.fill_round_rect(row, S(6.0f), theme_.surface_hi);
        c.text(font_, font_.ellipsize(state_.prompt_templates[i], S(11.5f), row.w - S(20.0f)),
               row.x + S(10.0f), row.y + S(6.0f), S(11.5f), theme_.text);
        y += S(32.0f);
    }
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
    row(general, 0, T("A  Change language", "A  Sprache wechseln"), language_name(state_.lang), 0);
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
    row(net, 1, "Port", std::to_string(state_.api_port), 2);
    row(net, 2, T("LAN access", "LAN-Zugriff"), state_.api_lan ? "on" : "off", 1);
    row(net, 3, T("Bearer token", "Bearer-Token"), state_.api_token_required ? "required" : "off", 0);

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
        c.text(font_, T("SD cards are removable: credentials are stored in plain text in credentials.json.",
                        "SD-Karten sind entfernbar: Zugangsdaten liegen im Klartext in credentials.json."),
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
    float y = list.y + S(44.0f);
    c.push_clip(list.inset(S(1.0f)));
    if (state_.logs.empty()) {
        c.text(font_, T("No log entries in this session.", "Keine Log-Einträge in dieser Sitzung."), list.x + S(18.0f), y,
               S(11.0f), theme_.faint);
    }
    for (auto entry = state_.logs.rbegin(); entry != state_.logs.rend(); ++entry) {
        if (y + S(22.0f) > list.bottom() - S(8.0f)) break;
        const auto& l = *entry;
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
        UiStat{T("Disk logging", "SD-Protokoll"),
               state_.log_on_disk ? T("Active", "Aktiv") : T("Inactive", "Inaktiv"), "", 0},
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
           T("A  Diagnostics", "A  Diagnose"), false);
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
    button(c, Rect{facts.x + S(18.0f), facts.bottom() - S(44.0f), S(217.0f), S(30.0f)},
           T("A  Export hardware report", "A  Hardwarebericht speichern"), true);
    card(c, evidence);
    title(c, Rect{evidence.x + S(18.0f), evidence.y + S(20.0f), evidence.w - S(36.0f), S(34.0f)},
          T("GPU compute probe", "GPU-Rechentest"), 20.0f);
    paragraph(c, Rect{evidence.x + S(18.0f), evidence.y + S(71.0f), evidence.w - S(36.0f), S(134.0f)},
              T("Compares a floating-point matrix operation on CPU and GPU. Results are saved to diagnostics/gpu-probe.json.",
                "Vergleicht eine Gleitkomma-Matrixoperation auf CPU und GPU. Das Ergebnis steht in diagnostics/gpu-probe.json."),
              theme_.muted, S(14.0f));
    button(c, Rect{evidence.x + S(18.0f), evidence.y + S(194.0f), S(180.0f), S(34.0f)},
           T("Y  Run GPU probe", "Y  GPU-Test starten"), false);
}

void UiRenderer::draw_sandbox(Canvas& c) {
    const Rect area = content_area();
    const float width = (area.w - S(14.0f)) * 0.5f;
    const Rect code{area.x, area.y + S(44.0f), width, area.h - S(104.0f)};
    const Rect output{code.right() + S(14.0f), code.y, width, code.h};
    c.text(font_, T("Source stays on SD. The interpreter is offline.", "Der Quelltext bleibt auf SD. Der Interpreter läuft offline."),
           area.x, area.y + S(10.0f), S(15.0f), theme_.muted);
    card(c, code);
    card(c, output);
    c.text(font_, T("Lua workspace", "Lua-Arbeitsbereich"), code.x + S(16.0f), code.y + S(14.0f), S(16.0f), theme_.text);
    c.text(font_, T("Output", "Ausgabe"), output.x + S(16.0f), output.y + S(14.0f), S(16.0f), theme_.text);
    paragraph(c, Rect{code.x + S(16.0f), code.y + S(48.0f), code.w - S(32.0f), code.h - S(58.0f)},
              state_.sandbox_source, theme_.muted, S(14.0f));
    paragraph(c, Rect{output.x + S(16.0f), output.y + S(48.0f), output.w - S(32.0f), output.h - S(58.0f)},
              state_.sandbox_output, theme_.text, S(14.0f));
    button(c, Rect{area.x, code.bottom() + S(12.0f), S(160.0f), S(36.0f)}, T("X  Edit code", "X  Code bearbeiten"), false);
    button(c, Rect{area.x + S(174.0f), code.bottom() + S(12.0f), S(160.0f), S(36.0f)}, T("A  Run Lua", "A  Lua ausführen"), true);
    button(c, Rect{area.x + S(348.0f), code.bottom() + S(12.0f), S(190.0f), S(36.0f)},
           T("Y  Draft with local model", "Y  Mit lokalem Modell entwerfen"), false, state_.model_loaded);
}

}  // namespace tn
