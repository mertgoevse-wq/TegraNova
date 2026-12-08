// Screen renderers (part 2 of the UI) and controller/touch navigation.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdio>

#include "tn/fs.hpp"
#include "tn/renderers.hpp"
#include "tn/studio_image.hpp"
#include "tn/ui.hpp"
#include "tn/vkb.hpp"

namespace tn {
namespace {

constexpr int kBullet = 3;

}  // namespace

// ---------------------------------------------------------------- input

bool UiRenderer::handle_input(const InputState& in, float width, float height) {
    width_ = width;
    height_ = height;
    scale_ = std::clamp(height_ / 720.0f, 0.75f, 1.75f);
    if (state_.vkb && state_.vkb->is_open()) {
        return state_.vkb->handle_input(in, width_, height_);
    }
    if (state_.screen == Screen::Tools && state_.viewer_open) {
        if (in.b) {
            state_.viewer_open = false;
            return true;
        }
        if (in.zl || in.up) {
            state_.viewer_scroll = std::max(0.0f, state_.viewer_scroll - S(160.0f));
            return true;
        }
        if (in.zr || in.down) {
            const float max_s = state_.viewer_doc ? std::max(0.0f, state_.viewer_doc->content_height - S(300.0f)) : 800.0f;
            state_.viewer_scroll = std::min(max_s, state_.viewer_scroll + S(160.0f));
            return true;
        }
        if (in.touch_down) {
            const Rect area = content_area();
            const Rect close_btn{area.right() - S(114.0f), area.y + S(12.0f), S(96.0f), S(28.0f)};
            if (close_btn.contains(in.touch_x, in.touch_y)) {
                state_.viewer_open = false;
                return true;
            }
        }
    }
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
        if (state_.screen == Screen::Connectors && !state_.connectors.empty()) {
            const Rect area = content_area();
            const Rect list{area.x, area.y, area.w * 0.56f, area.h};
            if (list.contains(in.touch_x, in.touch_y) && in.touch_y >= list.y + S(44.0f)) {
                const size_t idx = static_cast<size_t>((in.touch_y - (list.y + S(44.0f))) / S(56.0f));
                if (idx < state_.connectors.size() && state_.connector_selection != idx) {
                    state_.connector_selection = idx;
                    return true;
                }
            }
        }
        if (state_.screen == Screen::Dashboard) {
            const auto area = content_area();
            const Rect library{area.x + S(26.0f), area.y + S(170.0f), S(225.0f), S(40.0f)};
            const Rect models{library.x + S(237.0f), library.y, S(190.0f), library.h};
            const Rect setup{library.x + S(439.0f), library.y, S(172.0f), library.h};
            if (library.contains(in.touch_x, in.touch_y)) state_.screen = Screen::HuggingFace;
            else if (models.contains(in.touch_x, in.touch_y)) state_.screen = Screen::Models;
            else if (setup.contains(in.touch_x, in.touch_y)) {
                state_.setup_page = 0;
                state_.screen = Screen::Setup;
            }
            const float tile_gap = S(12.0f);
            const float tiles_y = area.y + S(242.0f);
            const float tile_w = (area.w - tile_gap * 5.0f) / 6.0f;
            const float tile_h = S(108.0f);
            const Screen targets[6] = {Screen::Chat, Screen::Video, Screen::Image, Screen::Audio,
                                       Screen::Connectors, Screen::Tools};
            for (int i = 0; i < 6; ++i) {
                const Rect tr{area.x + static_cast<float>(i) * (tile_w + tile_gap), tiles_y, tile_w, tile_h};
                if (tr.contains(in.touch_x, in.touch_y)) state_.screen = targets[i];
            }
            if (state_.screen != Screen::Dashboard) return true;
        }
        // Sidebar hit test mirrors draw_sidebar().
        const float sidebar_w = S(216.0f);
        if (in.touch_x < sidebar_w && in.touch_y > S(74.0f)) {
            float y = S(74.0f);
            size_t index = 0;
            // Section labels precede each group; the per-group counts mirror draw_sidebar().
            const int groups = state_.simple_mode ? 2 : 3;
            const float sec_step = state_.simple_mode ? S(16.0f) : S(15.0f);
            const float item_h = state_.simple_mode ? S(30.0f) : S(25.0f);
            const float item_step = state_.simple_mode ? S(32.0f) : S(27.0f);
            for (int g = 0; g < groups && index < screens.size(); ++g) {
                y += sec_step;  // section label
                const int per_group = state_.simple_mode ? (g == 0 ? 9 : 1) : (g == 0 ? 8 : (g == 1 ? 6 : 4));
                for (int i = 0; i < per_group && index < screens.size(); ++i, ++index) {
                    const Rect r{S(14.0f), y, sidebar_w - S(26.0f), item_h};
                    if (in.touch_y >= r.y && in.touch_y < r.bottom()) {
                        if (state_.screen != screens[index]) {
                            state_.screen = screens[index];
                            state_.scroll = 0;
                            changed = true;
                        }
                        return changed;
                    }
                    y += item_step;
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
    paragraph(c, Rect{heading.x, heading.bottom() + S(12.0f), heading.w, S(100.0f)},
              T("PNG and JPEG on the SD card\nL / R   Browse images\nA   Rescan outputs/images",
                "PNG und JPEG auf der SD-Karte\nL / R   Bilder wechseln\nA   outputs/images neu einlesen"),
              theme_.muted, S(13.0f));

    const Rect local_btn{heading.x, controls.y + S(156.0f), heading.w, S(38.0f)};
    button(c, local_btn, T("Y  Offline procedural art", "Y  Offline Prozedurales Bild"), true);
    const Rect button_box{heading.x, local_btn.bottom() + S(12.0f), heading.w, S(38.0f)};
    button(c, button_box, T("X  Generate with Nano Banana", "X  Mit Nano Banana generieren"), false);
    paragraph(c, Rect{heading.x, button_box.bottom() + S(14.0f), heading.w, S(140.0f)},
              T("Y runs offline on Switch (aurora, sunset, fractal, circuit, poster, chart). X calls Google Gemini API (key + internet required).",
                "Y läuft offline auf der Switch (Aurora, Sunset, Fraktal, Schaltkreis, Poster, Diagramm). X nutzt die Google Gemini API (Key + Internet nötig)."),
              theme_.muted, S(12.0f));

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
    const Rect controls{area.x, area.y, S(330.0f), area.h};
    const Rect stage{controls.right() + S(16.0f), area.y, area.w - controls.w - S(16.0f), area.h};
    card(c, controls);
    card(c, stage);

    const Rect heading{controls.x + S(18.0f), controls.y + S(18.0f), controls.w - S(36.0f), S(28.0f)};
    title(c, heading, T("Cinema Studio", "Kino-Studio"), 20.0f);
    badge(c, Rect{controls.right() - S(116.0f), controls.y + S(18.0f), S(98.0f), S(20.0f)}, "CINEMA AVI", 5);
    paragraph(c, Rect{heading.x, heading.bottom() + S(6.0f), heading.w, S(54.0f)},
              T("Higgsfield-style offline 2.5D camera kinematics, LUT looks & MJPEG .avi + .gif.",
                "Higgsfield-Style Offline-Kamera-Kinematik, LUT-Looks & MJPEG-.avi + .gif."),
              theme_.muted, S(11.0f));

    // Active MCSLA chips
    const Rect cam_chip{heading.x, controls.y + S(92.0f), heading.w, S(24.0f)};
    chip(c, cam_chip, "ZL  Camera: " + state_.cinema_camera, true, false);
    const Rect look_chip{heading.x, cam_chip.bottom() + S(6.0f), heading.w, S(24.0f)};
    chip(c, look_chip, "ZR  Look: " + state_.cinema_look + "  ·  " + state_.cinema_scene, false, false);

    const Rect btn_gen{heading.x, look_chip.bottom() + S(12.0f), heading.w, S(36.0f)};
    button(c, btn_gen, T("X  Render Cinema (.avi + .gif)", "X  Kino-Video rendern (.avi/.gif)"), true);
    const Rect btn_kb{heading.x, btn_gen.bottom() + S(8.0f), heading.w, S(34.0f)};
    button(c, btn_kb, T("Y  Animate Gallery Image", "Y  Galeriebild animieren"), false);
    const Rect btn_play{heading.x, btn_kb.bottom() + S(8.0f), heading.w, S(34.0f)};
    button(c, btn_play,
           state_.video_playing ? T("A  Pause preview", "A  Vorschau pausieren")
                                : T("A  Play preview", "A  Vorschau abspielen"),
           false, !state_.video_clips.empty());

    section_label(c, Rect{heading.x, btn_play.bottom() + S(14.0f), heading.w, S(12.0f)},
                  T("CLIPS (L / R)", "CLIPS (L / R)"));
    float ly = btn_play.bottom() + S(32.0f);
    if (state_.video_clips.empty()) {
        c.text(font_, T("No clips generated yet.", "Noch keine Clips erstellt."), heading.x, ly, S(11.0f),
               theme_.faint);
    } else {
        const size_t page = std::max<size_t>(1, static_cast<size_t>((controls.bottom() - S(16.0f) - ly) / S(27.0f)));
        const size_t first = (state_.video_selection / page) * page;
        for (size_t i = first; i < std::min(state_.video_clips.size(), first + page); ++i) {
            const Rect r{heading.x - S(4.0f), ly, heading.w + S(8.0f), S(24.0f)};
            if (i == state_.video_selection) {
                c.fill_round_rect(r, S(6.0f), theme_.surface_hi);
                c.fill_rect(Rect{r.x + S(2.0f), r.y + S(4.0f), S(3.0f), r.h - S(8.0f)}, theme_.teal);
            }
            c.text(font_, font_.ellipsize(state_.video_clips[i], S(11.0f), r.w - S(16.0f)), r.x + S(10.0f),
                   r.y + S(5.0f), S(11.0f), i == state_.video_selection ? theme_.text : theme_.muted);
            ly += S(27.0f);
        }
    }

    const Rect preview = stage.inset(S(18.0f));
    const Rect media{preview.x, preview.y, preview.w, preview.h - S(52.0f)};
    c.fill_round_rect(media, S(10.0f), theme_.bg);
    if (state_.video_preview) {
        draw_studio_image(c, *state_.video_preview, media.inset(S(6.0f)));
    } else {
        empty_state(c, media, T("Offline Cinema Stage (2.5D + AVI/GIF)", "Offline Kino-Stage (2.5D + AVI/GIF)"),
                    T("Cycle Camera (ZL) & Look (ZR), then press X for procedural 3D Cinema or Y to animate an image.",
                      "Wähle Kamera (ZL) & Look (ZR), drücke X für 3D-Kino oder Y zum Animieren eines Bildes."));
    }
    const std::string clip_label =
        state_.video_clips.empty()
            ? T("No clip selected", "Kein Clip gewählt")
            : state_.video_clips[std::min(state_.video_selection, state_.video_clips.size() - 1)];
    c.text(font_, font_.ellipsize(clip_label, S(13.0f), preview.w - S(190.0f)), preview.x,
           preview.bottom() - S(32.0f), S(13.0f), theme_.text);
    const std::string frame_info =
        state_.video_frame_count > 0
            ? ("Frame " + std::to_string(state_.video_frame_index + 1) + "/" + std::to_string(state_.video_frame_count))
            : "0 frames";
    badge(c, Rect{preview.right() - S(176.0f), preview.bottom() - S(34.0f), S(176.0f), S(24.0f)},
          frame_info + " · " + state_.cinema_camera, state_.video_playing ? 2 : 1);
}

void UiRenderer::draw_audio(Canvas& c) {
    const Rect area = content_area();
    const Rect controls{area.x, area.y, S(310.0f), area.h};
    const Rect tracks{controls.right() + S(16.0f), area.y, area.w - controls.w - S(16.0f), area.h};
    card(c, controls);
    card(c, tracks);

    const Rect heading{controls.x + S(18.0f), controls.y + S(20.0f), controls.w - S(36.0f), S(28.0f)};
    title(c, heading, T("Audio Studio", "Audiostudio"), 20.0f);
    badge(c, Rect{controls.right() - S(110.0f), controls.y + S(20.0f), S(92.0f), S(20.0f)}, "WAV PCM", 5);
    paragraph(c, Rect{heading.x, heading.bottom() + S(10.0f), heading.w, S(82.0f)},
              T("Offline DSP synthesizer (melody, SFX, ambient, formant speech) + Switch audout playback.",
                "Offline DSP-Synthesizer (Melodie, SFX, Ambient, Formant-Sprache) + Switch-Audio-Wiedergabe."),
              theme_.muted, S(11.5f));

    const Rect btn_compose{heading.x, controls.y + S(128.0f), heading.w, S(36.0f)};
    button(c, btn_compose, T("X  Compose / Synth WAV", "X  WAV komponieren"), true);
    const Rect btn_quick{heading.x, btn_compose.bottom() + S(10.0f), heading.w, S(36.0f)};
    button(c, btn_quick, T("Y  Quick preset WAV", "Y  Schnell-Preset WAV"), false);
    const Rect btn_play{heading.x, btn_quick.bottom() + S(10.0f), heading.w, S(36.0f)};
    button(c, btn_play,
           state_.audio_playing ? T("A  Playing on Switch...", "A  Spielt auf Switch...")
                                : T("A  Play on Switch (audout)", "A  Auf Switch abspielen"),
           false, !state_.audio_files.empty());

    paragraph(c, Rect{heading.x, btn_play.bottom() + S(18.0f), heading.w, S(160.0f)},
              T("Inputs:\n- melody: C4 E4 G4 C5\n- sfx: coin | laser | jump | chime\n- ambient: rain | cyber_drone\n- speech: hello tegranova\n\nL / R  Select WAV track",
                "Eingaben:\n- melody: C4 E4 G4 C5\n- sfx: coin | laser | jump | chime\n- ambient: rain | cyber_drone\n- speech: hallo tegranova\n\nL / R  WAV-Track wählen"),
              theme_.faint, S(11.0f));

    section_label(c, Rect{tracks.x + S(18.0f), tracks.y + S(18.0f), tracks.w, S(12.0f)},
                  T("GENERATED AUDIO (outputs/audio/)", "ERZEUGTE AUDIODATEIEN (outputs/audio/)"));
    const Rect wave_box{tracks.x + S(18.0f), tracks.bottom() - S(96.0f), tracks.w - S(36.0f), S(74.0f)};
    c.fill_round_rect(wave_box, S(10.0f), theme_.bg);
    const size_t bars = state_.audio_waveform_peaks.empty() ? 48 : state_.audio_waveform_peaks.size();
    const float bw = (wave_box.w - S(24.0f)) / static_cast<float>(bars);
    for (size_t i = 0; i < bars; ++i) {
        float h_frac = 0.14f;
        if (!state_.audio_waveform_peaks.empty()) {
            h_frac = std::clamp(state_.audio_waveform_peaks[i], 0.08f, 1.0f);
        } else if (!state_.audio_files.empty()) {
            const float phase = static_cast<float>(i + state_.audio_selection * 5) * 0.45f;
            h_frac = 0.25f + 0.65f * std::fabs(std::sin(phase));
        }
        const float bh = (wave_box.h - S(18.0f)) * h_frac;
        const Rect bar{wave_box.x + S(12.0f) + static_cast<float>(i) * bw + bw * 0.15f,
                       wave_box.cy() - bh * 0.5f, std::max(S(2.5f), bw * 0.68f), bh};
        c.fill_round_rect(bar, S(2.0f), state_.audio_playing ? theme_.teal : theme_.accent.with_alpha(185));
    }

    const Rect list_box{tracks.x + S(18.0f), tracks.y + S(42.0f), tracks.w - S(36.0f), wave_box.y - tracks.y - S(54.0f)};
    if (state_.audio_files.empty()) {
        empty_state(c, list_box, T("No audio tracks yet", "Noch keine Audiodateien"),
                    T("Press X to synthesize a melody, SFX, ambient soundscape or formant speech.",
                      "Drücke X für Melodie, SFX, Ambient oder Formant-Sprache."));
        return;
    }
    float y = list_box.y;
    const size_t page = std::max<size_t>(1, static_cast<size_t>(list_box.h / S(36.0f)));
    const size_t first = (state_.audio_selection / page) * page;
    for (size_t i = first; i < std::min(state_.audio_files.size(), first + page); ++i) {
        const Rect r{list_box.x, y, list_box.w, S(32.0f)};
        if (i == state_.audio_selection) {
            c.fill_round_rect(r, S(8.0f), theme_.surface_hi);
            c.fill_rect(Rect{r.x + S(2.0f), r.y + S(6.0f), S(3.0f), r.h - S(12.0f)}, theme_.teal);
        }
        c.text(font_, font_.ellipsize(state_.audio_files[i], S(12.0f), r.w - S(100.0f)), r.x + S(14.0f), r.y + S(8.0f),
               S(12.0f), theme_.text);
        badge(c, Rect{r.right() - S(72.0f), r.y + S(6.0f), S(60.0f), S(20.0f)}, "44.1k", 5);
        y += S(36.0f);
    }
}

void UiRenderer::draw_tools(Canvas& c) {
    const Rect area = content_area();
    if (state_.viewer_open && state_.viewer_doc) {
        card(c, area, true);
        const RenderedDocument& doc = *state_.viewer_doc;
        c.text(font_, font_.ellipsize(doc.filename, S(16.0f), area.w - S(380.0f)), area.x + S(18.0f),
               area.y + S(14.0f), S(16.0f), theme_.text);
        badge(c, Rect{area.right() - S(238.0f), area.y + S(14.0f), S(112.0f), S(24.0f)},
              file_render_kind_name(doc.kind), 5);
        button(c, Rect{area.right() - S(114.0f), area.y + S(12.0f), S(96.0f), S(28.0f)}, T("B  Close", "B  Zu"), false);
        c.text(font_, doc.summary, area.x + S(18.0f), area.y + S(37.0f), S(10.5f), theme_.muted);

        const Rect view_box{area.x + S(14.0f), area.y + S(56.0f), area.w - S(28.0f), area.h - S(86.0f)};
        render_document_canvas(c, font_, theme_, doc, view_box, state_.viewer_scroll);
        c.text(font_, T("Up/Down or ZL/ZR: Scroll   B: Close viewer", "Hoch/Runter oder ZL/ZR: Scrollen   B: Schließen"),
               area.x + S(18.0f), area.bottom() - S(22.0f), S(10.0f), theme_.faint);
        return;
    }

    const float gap = S(16.0f);
    const Rect actions{area.x, area.y, S(310.0f), area.h};
    const float right_w = area.w - actions.w - gap;
    const Rect docs{actions.right() + gap, area.y, right_w, area.h * 0.56f - gap * 0.5f};
    const Rect mem{actions.right() + gap, docs.bottom() + gap, right_w, area.bottom() - docs.bottom() - gap};
    card(c, actions);
    card(c, docs);
    card(c, mem);

    const Rect heading{actions.x + S(18.0f), actions.y + S(20.0f), actions.w - S(36.0f), S(28.0f)};
    title(c, heading, T("Tools & Viewer", "Tools & Viewer"), 20.0f);
    paragraph(c, Rect{heading.x, heading.bottom() + S(8.0f), heading.w, S(54.0f)},
              T("PDF 1.4, 10-format Viewer (MD, Code, JSON, CSV, SVG, WAV, PDF, Hex), memory & sandbox.",
                "PDF 1.4, 10-Format-Viewer (MD, Code, JSON, CSV, SVG, WAV, PDF, Hex), Speicher & Sandbox."),
              theme_.muted, S(11.0f));

    float by = actions.y + S(106.0f);
    const float bh = S(34.0f);
    const float bstep = S(42.0f);
    button(c, Rect{heading.x, by, heading.w, bh}, T("X  Create PDF document", "X  PDF-Dokument erstellen"), true);
    by += bstep;
    button(c, Rect{heading.x, by, heading.w, bh}, T("Y  Export chat to PDF", "Y  Chat als PDF exportieren"), false);
    by += bstep;
    button(c, Rect{heading.x, by, heading.w, bh}, T("A  Add persistent memory", "A  Erinnerung speichern"), false);
    by += bstep;
    button(c, Rect{heading.x, by, heading.w, bh}, T("R  Open file in Viewer", "R  Datei im Viewer öffnen"), false);
    by += bstep;
    button(c, Rect{heading.x, by, heading.w, bh}, T("ZL  Open Lua sandbox", "ZL  Lua-Sandbox öffnen"), false);
    by += bstep;
    button(c, Rect{heading.x, by, heading.w, bh}, T("ZR  Write workspace note", "ZR  Workspace-Notiz"), false);

    c.text(font_, T("Slash: /pdf /cinema /img /audio /mcp /lua /calc",
                    "Slash: /pdf /cinema /img /audio /mcp /lua /calc"),
           heading.x, actions.bottom() - S(26.0f), S(9.5f), theme_.faint);

    section_label(c, Rect{docs.x + S(18.0f), docs.y + S(16.0f), docs.w, S(12.0f)},
                  T("DOCUMENTS & FILES (L/R select, R view)", "DOKUMENTE & DATEIEN (L/R wählen, R ansehen)"));
    badge(c, Rect{docs.right() - S(130.0f), docs.y + S(12.0f), S(112.0f), S(20.0f)},
          std::to_string(state_.artifact_files.size()) + T(" artifacts", " Artefakte"), 1);
    float dy = docs.y + S(42.0f);
    if (state_.doc_files.empty()) {
        c.text(font_, T("No PDF or Markdown documents yet. Press X or Y.",
                        "Noch keine PDF- oder Markdown-Dokumente. Drücke X oder Y."),
               docs.x + S(18.0f), dy, S(11.5f), theme_.faint);
    } else {
        const size_t page = std::max<size_t>(1, static_cast<size_t>((docs.h - S(52.0f)) / S(30.0f)));
        const size_t first = (state_.doc_selection / page) * page;
        for (size_t i = first; i < std::min(state_.doc_files.size(), first + page); ++i) {
            const Rect r{docs.x + S(14.0f), dy, docs.w - S(28.0f), S(26.0f)};
            if (i == state_.doc_selection) c.fill_round_rect(r, S(6.0f), theme_.surface_hi);
            c.text(font_, font_.ellipsize(state_.doc_files[i], S(11.5f), r.w - S(90.0f)), r.x + S(10.0f),
                   r.y + S(5.0f), S(11.5f), theme_.text);
            badge(c, Rect{r.right() - S(76.0f), r.y + S(3.0f), S(68.0f), S(20.0f)},
                  file_render_kind_name(detect_file_render_kind(state_.doc_files[i])), 2);
            dy += S(30.0f);
        }
    }

    section_label(c, Rect{mem.x + S(18.0f), mem.y + S(16.0f), mem.w, S(12.0f)},
                  T("PERSISTENT MEMORY (config/memory.json)", "DAUERSPEICHER (config/memory.json)"));
    float my = mem.y + S(42.0f);
    if (state_.memory_items.empty()) {
        c.text(font_, T("No saved memories yet. Press A or use /remember in Chat.",
                        "Noch keine Erinnerungen. Drücke A oder nutze /remember im Chat."),
               mem.x + S(18.0f), my, S(11.5f), theme_.faint);
    } else {
        for (size_t i = 0; i < state_.memory_items.size() && my + S(24.0f) < mem.bottom() - S(10.0f); ++i) {
            c.fill_circle(mem.x + S(22.0f), my + S(7.0f), S(2.5f), theme_.teal);
            c.text(font_, font_.ellipsize(state_.memory_items[i], S(11.0f), mem.w - S(48.0f)),
                   mem.x + S(34.0f), my, S(11.0f), theme_.muted);
            my += S(24.0f);
        }
    }
}

void UiRenderer::draw_connectors(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float list_w = area.w * 0.56f;
    const Rect list{area.x, area.y, list_w, area.h};
    const Rect inspector{list.right() + gap, area.y, area.w - list_w - gap, area.h};
    card(c, list);
    card(c, inspector);

    section_label(c, Rect{list.x + S(18.0f), list.y + S(16.0f), list.w, S(12.0f)},
                  T("MCP CONNECTORS (JSON-RPC 2.0 / SSE)", "MCP-KONNEKTOREN (JSON-RPC 2.0 / SSE)"));
    size_t on_count = 0;
    for (const auto& m : state_.connectors) if (m.enabled) ++on_count;
    badge(c, Rect{list.right() - S(128.0f), list.y + S(12.0f), S(110.0f), S(20.0f)},
          std::to_string(on_count) + " / " + std::to_string(state_.connectors.size()) + " ON", on_count > 0 ? 2 : 0);

    if (state_.connectors.empty()) {
        empty_state(c, list, T("No MCP servers configured", "Keine MCP-Server konfiguriert"),
                    T("Press ZR to add ChatGPT, YouTube, GitHub, Notion, Higgsfield LAN or custom MCP.",
                      "Drücke ZR für ChatGPT, YouTube, GitHub, Notion, Higgsfield-LAN oder eigene MCPs."));
    } else {
        const size_t page = std::max<size_t>(1, static_cast<size_t>((list.h - S(80.0f)) / S(56.0f)));
        const size_t sel = std::min(state_.connector_selection, state_.connectors.size() - 1);
        const size_t first = (sel / page) * page;
        float ry = list.y + S(44.0f);
        for (size_t i = first; i < std::min(state_.connectors.size(), first + page); ++i) {
            const auto& row = state_.connectors[i];
            const Rect r{list.x + S(12.0f), ry, list.w - S(24.0f), S(50.0f)};
            if (i == sel) {
                c.fill_round_rect(r, S(8.0f), theme_.surface_hi);
                c.fill_rect(Rect{r.x + S(2.0f), r.y + S(8.0f), S(3.0f), r.h - S(16.0f)},
                            row.enabled ? theme_.teal : theme_.accent);
            }
            c.text(font_, font_.ellipsize(row.name, S(13.0f), r.w - S(160.0f)), r.x + S(14.0f), r.y + S(7.0f),
                   S(13.0f), theme_.text);
            c.text(font_, font_.ellipsize(row.url, S(10.0f), r.w - S(160.0f)), r.x + S(14.0f), r.y + S(27.0f),
                   S(10.0f), theme_.faint);
            badge(c, Rect{r.right() - S(142.0f), r.y + S(14.0f), S(68.0f), S(20.0f)},
                  std::to_string(row.tool_count) + " tools", row.tool_count > 0 ? 1 : 0);
            badge(c, Rect{r.right() - S(66.0f), r.y + S(14.0f), S(54.0f), S(20.0f)},
                  row.enabled ? "ON" : "OFF", row.enabled ? 2 : 0);
            ry += S(56.0f);
        }
    }
    c.text(font_, T("L / R or Tap: Select Connector", "L / R oder Tippen: Konnektor wählen"),
           list.x + S(18.0f), list.bottom() - S(24.0f), S(10.0f), theme_.faint);

    const Rect head{inspector.x + S(18.0f), inspector.y + S(18.0f), inspector.w - S(36.0f), S(28.0f)};
    title(c, head, T("Inspector & Controls", "Inspektor & Steuerung"), 18.0f);

    float cy = inspector.y + S(54.0f);
    if (!state_.connectors.empty()) {
        const auto& sel_row = state_.connectors[std::min(state_.connector_selection, state_.connectors.size() - 1)];
        c.text(font_, sel_row.name + (sel_row.has_token ? "  [Token OK]" : "  [No Token]"), head.x, cy, S(12.5f),
               theme_.accent_hi);
        cy += S(20.0f);
        c.text(font_, font_.ellipsize(sel_row.status, S(10.5f), head.w), head.x, cy, S(10.5f), theme_.muted);
        cy += S(22.0f);
        section_label(c, Rect{head.x, cy, head.w, S(12.0f)}, T("DISCOVERED TOOLS", "ERKANNTE TOOLS"));
        cy += S(16.0f);
        if (sel_row.tool_names.empty()) {
            c.text(font_, T("Press X to sync tools from server.", "Drücke X zum Synchronisieren der Tools."),
                   head.x, cy, S(10.5f), theme_.faint);
            cy += S(22.0f);
        } else {
            for (size_t t = 0; t < sel_row.tool_names.size() && t < 4; ++t) {
                c.fill_circle(head.x + S(4.0f), cy + S(6.0f), S(2.5f), theme_.teal);
                c.text(font_, font_.ellipsize("mcp_" + sel_row.id + "_" + sel_row.tool_names[t], S(10.5f), head.w - S(16.0f)),
                       head.x + S(14.0f), cy, S(10.5f), theme_.text);
                cy += S(18.0f);
            }
        }
    }

    float by = inspector.bottom() - S(220.0f);
    button(c, Rect{head.x, by, head.w, S(34.0f)}, T("A  Toggle Enable / Disable", "A  Aktivieren / Deaktivieren"), true);
    by += S(40.0f);
    button(c, Rect{head.x, by, head.w, S(34.0f)}, T("X  Sync MCP Tools (online)", "X  MCP-Tools laden (online)"), false);
    by += S(40.0f);
    button(c, Rect{head.x, by, head.w, S(34.0f)}, T("Y  Edit Endpoint URL (Keyboard)", "Y  Server-URL ändern (Tastatur)"), false);
    by += S(40.0f);
    button(c, Rect{head.x, by, head.w, S(34.0f)}, T("ZL  Set Bearer Token", "ZL  API-Token setzen"), false);
    by += S(40.0f);
    button(c, Rect{head.x, by, head.w, S(34.0f)}, T("ZR  Add Preset (ChatGPT/YT/...)", "ZR  Preset hinzufügen (ChatGPT/YT)"), false);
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
    row(general, 1, T("Y  Theme", "Y  Design"), state_.theme_name, 0);
    row(general, 2, T("-  Simple mode", "-  Einfacher Modus"), state_.simple_mode ? "on" : "off", 1);
    row(general, 3, T("< / >  On-Screen Keyboard", "< / >  Bildschirmtastatur"),
        state_.use_builtin_keyboard ? "Built-in VKB" : "System swkbd", 0);

    const Rect perf{area.x, general.bottom() + gap, col_w, S(214.0f)};
    panel(perf, T("COMPUTE & AGENT", "RECHENWERK & AGENT"));
    row(perf, 0, T("R  Compute mode", "R  Rechenmodus"), state_.compute_mode, 0);
    row(perf, 1, T("ZL  Persona", "ZL  Persona"), state_.persona, 0);
    row(perf, 2, T("ZR  Agent tools", "ZR  Agenten-Tools"), state_.tools_enabled ? "on" : "off", 1);
    row(perf, 3, T("Ctx / Threads", "Ctx / Threads"),
        std::to_string(state_.context) + " / " + (state_.threads > 0 ? std::to_string(state_.threads) : "auto"), 2);

    // Right column
    const Rect net{area.x + col_w + gap, area.y, col_w, S(214.0f)};
    panel(net, T("LOCAL API", "LOKALE API"));
    row(net, 0, T("X  Server", "X  Server"), state_.api_running ? "on" : "off", 1);
    row(net, 1, "Port", std::to_string(state_.api_port), 2);
    row(net, 2, T("L  LAN access", "L  LAN-Zugriff"), state_.api_lan ? "on" : "off", 1);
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
