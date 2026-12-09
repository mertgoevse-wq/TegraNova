// Screen renderers (part 2 of the UI) and controller/touch navigation.
// Styled according to unslop-anything monochrome + brand accent principles.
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
            const Rect library{area.x + S(20.0f), area.y + S(116.0f), S(215.0f), S(36.0f)};
            const Rect models{library.right() + S(12.0f), library.y, S(182.0f), library.h};
            const Rect setup{models.right() + S(12.0f), library.y, S(162.0f), library.h};
            const Rect autotune{setup.right() + S(12.0f), library.y, S(178.0f), library.h};
            if (library.contains(in.touch_x, in.touch_y)) state_.screen = Screen::HuggingFace;
            else if (models.contains(in.touch_x, in.touch_y)) state_.screen = Screen::Models;
            else if (setup.contains(in.touch_x, in.touch_y)) {
                state_.setup_page = 0;
                state_.screen = Screen::Setup;
            } else if (autotune.contains(in.touch_x, in.touch_y)) {
                state_.autotune_requested = true;
                return true;
            }
            const float tile_gap = S(12.0f);
            const float tiles_y = area.y + S(184.0f);
            const float tile_w = (area.w - tile_gap * 5.0f) / 6.0f;
            const float tile_h = S(98.0f);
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
            const int groups = state_.simple_mode ? 2 : 3;
            const float sec_step = state_.simple_mode ? S(16.0f) : S(15.0f);
            const float item_h = state_.simple_mode ? S(30.0f) : S(25.0f);
            const float item_step = state_.simple_mode ? S(32.0f) : S(27.0f);
            for (int g = 0; g < groups && index < screens.size(); ++g) {
                y += sec_step;
                const int per_group = state_.simple_mode ? (g == 0 ? 9 : 1) : (g == 0 ? 8 : (g == 1 ? 6 : 4));
                for (int i = 0; i < per_group && index < screens.size(); ++i, ++index) {
                    const Rect r{S(12.0f), y, sidebar_w - S(24.0f), item_h};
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
            changed = true;
        }
    }
    return changed;
}

// ---------------------------------------------------------------- setup

void UiRenderer::draw_setup(Canvas& c) {
    const Rect area = content_area();
    const Rect panel{area.x, area.y, area.w, area.h};
    card(c, panel);

    const float px = panel.x + S(28.0f);
    const float pw = panel.w - S(56.0f);
    c.text(font_, T("Setup Guide", "Einrichtungsassistent") + std::string("  ") + std::to_string(state_.setup_page + 1) + " / 4",
           px, panel.y + S(24.0f), S(12.5f), theme_.accent_hi);
    c.text(font_, T("Set up TegraNova", "TegraNova einrichten"), px, panel.y + S(46.0f), S(26.0f), theme_.text);
    hline(c, px, panel.y + S(92.0f), pw);

    const Rect heading{px, panel.y + S(116.0f), pw, S(36.0f)};
    const Rect text_box{px, heading.bottom() + S(16.0f), pw, S(210.0f)};
    std::string action;
    switch (state_.setup_page) {
        case 0:
            title(c, heading, T("Copy a local model to SD", "Lokales Modell auf die SD-Karte kopieren"), 22.0f);
            paragraph(c, text_box,
                      T("Start with a small GGUF, for example Qwen2.5 0.5B Q4 or SmolLM2 135M Q8. Copy it to "
                        "switch/TegraNova/models/llm on your SD card. In Models, press X to rescan, L/R to select and A to load.",
                        "Starte mit einem kleinen GGUF, etwa Qwen2.5 0.5B Q4 oder SmolLM2 135M Q8. Kopiere es auf der "
                        "SD-Karte nach switch/TegraNova/models/llm. In Modelle aktualisierst du mit X, wählst mit L/R und lädst mit A."),
                      theme_.muted, S(16.0f));
            action = T("A  Open models", "A  Modelle öffnen");
            break;
        case 1:
            title(c, heading, T("Write your first offline message", "Erste Nachricht offline schreiben"), 22.0f);
            paragraph(c, text_box,
                      T("Once a model has passed its load test, press X in Local chat and write a question. B cancels "
                        "generation. Browse GGUF adapters under LoRA and text prompts under Extensions in the full menu (-).",
                        "Nach dem Ladetest öffnest du mit X im lokalen Chat die Tastatur. B stoppt die Generierung. "
                        "GGUF-Adapter findest du unter LoRA, Textvorlagen unter Erweiterungen im vollständigen Menü (-)."),
                      theme_.muted, S(16.0f));
            action = state_.model_loaded ? T("A  Open local chat", "A  Lokalen Chat öffnen")
                                         : T("A  Open models", "A  Modelle öffnen");
            break;
        case 2:
            title(c, heading, T("Connect an optional provider", "Online-Anbieter verbinden"), 22.0f);
            paragraph(c, text_box,
                      T("Cloud Chat starts with Kilo Auto Free. Use L/R to switch providers. NVIDIA NIM and other providers "
                        "read their keys from cloud_keys in config/credentials.json on the SD card. Cloud sessions send prompts "
                        "to the selected provider. The local chat stays separate.",
                        "Cloud Chat startet mit Kilo Auto Free. Mit L/R wechselst du den Anbieter. NVIDIA NIM und andere "
                        "Anbieter lesen ihre Schlüssel aus cloud_keys in config/credentials.json auf der SD-Karte. "
                        "Cloud-Nachrichten gehen an den gewählten Anbieter. Der lokale Chat bleibt getrennt."),
                      theme_.muted, S(16.0f));
            action = T("A  Open Cloud Chat", "A  Cloud Chat öffnen");
            break;
        default:
            title(c, heading, T("Bring your images into the studio", "Bilder im Studio ansehen"), 22.0f);
            paragraph(c, text_box,
                      T("Copy PNG or JPEG files to outputs/images. Browse them offline with L/R. To generate through "
                        "Google Nano Banana online, add gemini_api_key to credentials.json, then press X in Images.",
                        "Kopiere PNG- oder JPEG-Dateien nach outputs/images. Blättere offline mit L/R. Für Bilder mit "
                        "Google Nano Banana hinterlegst du gemini_api_key in credentials.json und drückst X unter Bilder."),
                      theme_.muted, S(16.0f));
            action = T("A  Open image studio", "A  Bildstudio öffnen");
            break;
    }

    const float y = panel.bottom() - S(68.0f);
    hline(c, px, y - S(18.0f), pw);
    button(c, Rect{px, y, S(244.0f), S(40.0f)}, action, true);
    c.text(font_, T("L / R  Change step     X  Library     B  Back", "L / R  Schritt wechseln     X  Bibliothek     B  Zurück"),
           px + S(268.0f), y + S(12.0f), S(13.0f), theme_.muted);
}

// ---------------------------------------------------------------- image

void UiRenderer::draw_image(Canvas& c) {
    const Rect area = content_area();
    const Rect controls{area.x, area.y, S(300.0f), area.h};
    const Rect gallery{controls.right() + S(16.0f), area.y, area.w - controls.w - S(16.0f), area.h};
    card(c, controls);
    card(c, gallery);
    const Rect heading{controls.x + S(18.0f), controls.y + S(22.0f), controls.w - S(36.0f), S(28.0f)};
    title(c, heading, T("Image gallery", "Bildergalerie"), 19.0f);
    paragraph(c, Rect{heading.x, heading.bottom() + S(10.0f), heading.w, S(96.0f)},
              T("PNG & JPEG on SD card\nL / R  Browse images\nA  Rescan outputs/images",
                "PNG & JPEG auf SD-Karte\nL / R  Bilder wechseln\nA  outputs/images neu einlesen"),
              theme_.muted, S(12.5f));

    const Rect local_btn{heading.x, controls.y + S(148.0f), heading.w, S(38.0f)};
    button(c, local_btn, T("Y  Offline procedural art", "Y  Prozedurales Bild"), true);
    const Rect button_box{heading.x, local_btn.bottom() + S(10.0f), heading.w, S(38.0f)};
    button(c, button_box, T("X  Generate Nano Banana", "X  Nano Banana (Cloud)"), false);
    hline(c, heading.x, button_box.bottom() + S(18.0f), heading.w);
    paragraph(c, Rect{heading.x, button_box.bottom() + S(32.0f), heading.w, S(140.0f)},
              T("Y runs offline on Switch (aurora, sunset, fractal, circuit, poster, chart). X calls Google Gemini API (key + internet).",
                "Y läuft offline auf der Switch (Aurora, Sunset, Fraktal, Schaltkreis, Poster, Diagramm). X nutzt Google Gemini API."),
              theme_.muted, S(11.5f));

    const Rect preview = gallery.inset(S(18.0f));
    const Rect media{preview.x, preview.y, preview.w, preview.h - S(48.0f)};
    c.fill_round_rect(media, S(6.0f), theme_.bg);
    c.stroke_round_rect(media, S(6.0f), 1.0f, theme_.border);
    if (state_.image_preview) {
        draw_studio_image(c, *state_.image_preview, media.inset(S(5.0f)));
    } else {
        empty_state(c, media, T("Image preview", "Bildvorschau"),
                    T("Copy locally generated images to outputs/images or press Y for procedural art.",
                      "Kopiere Bilder nach outputs/images oder drücke Y für prozedurale Kunst."));
    }
    if (state_.image_count > 0) {
        const std::string index = std::to_string(state_.image_index + 1) + " / " + std::to_string(state_.image_count);
        c.text(font_, font_.ellipsize(state_.image_filename, S(12.5f), preview.w - S(74.0f)),
               preview.x, preview.bottom() - S(30.0f), S(12.5f), theme_.text);
        c.text_right(font_, index, Rect{preview.x, preview.bottom() - S(30.0f), preview.w, S(18.0f)},
                     S(12.0f), theme_.muted);
    }
}

// ---------------------------------------------------------------- video / cinema

void UiRenderer::draw_video(Canvas& c) {
    const Rect area = content_area();
    const Rect controls{area.x, area.y, S(330.0f), area.h};
    const Rect stage{controls.right() + S(16.0f), area.y, area.w - controls.w - S(16.0f), area.h};
    card(c, controls);
    card(c, stage);

    const Rect heading{controls.x + S(18.0f), controls.y + S(18.0f), controls.w - S(36.0f), S(28.0f)};
    title(c, heading, T("Cinema Studio", "Kino-Studio"), 19.0f);
    badge(c, Rect{controls.right() - S(104.0f), controls.y + S(18.0f), S(86.0f), S(20.0f)}, "AVI + GIF", 1);

    const Rect cam_chip{heading.x, controls.y + S(58.0f), heading.w, S(26.0f)};
    chip(c, cam_chip, "ZL  Camera: " + state_.cinema_camera, true, false);
    const Rect look_chip{heading.x, cam_chip.bottom() + S(8.0f), heading.w, S(26.0f)};
    chip(c, look_chip, "ZR  Look: " + state_.cinema_look + " / " + state_.cinema_scene, false, false);

    const Rect btn_gen{heading.x, look_chip.bottom() + S(14.0f), heading.w, S(36.0f)};
    button(c, btn_gen, T("X  Render Cinema (.avi/.gif)", "X  Kino-Video rendern (.avi/.gif)"), true);
    const Rect btn_kb{heading.x, btn_gen.bottom() + S(8.0f), heading.w, S(34.0f)};
    button(c, btn_kb, T("Y  Animate Gallery Image", "Y  Galeriebild animieren"), false);
    const Rect btn_play{heading.x, btn_kb.bottom() + S(8.0f), heading.w, S(34.0f)};
    button(c, btn_play,
           state_.video_playing ? T("A  Pause preview", "A  Vorschau pausieren")
                                : T("A  Play preview", "A  Vorschau abspielen"),
           false, !state_.video_clips.empty());

    hline(c, heading.x, btn_play.bottom() + S(14.0f), heading.w);
    section_label(c, Rect{heading.x, btn_play.bottom() + S(24.0f), heading.w, S(14.0f)},
                  T("Clips (L / R select)", "Clips (L / R wählen)"));
    float ly = btn_play.bottom() + S(46.0f);
    if (state_.video_clips.empty()) {
        c.text(font_, T("No clips generated yet.", "Noch keine Clips erstellt."), heading.x, ly, S(11.5f),
               theme_.muted);
    } else {
        const size_t page = std::max<size_t>(1, static_cast<size_t>((controls.bottom() - S(16.0f) - ly) / S(28.0f)));
        const size_t first = (state_.video_selection / page) * page;
        for (size_t i = first; i < std::min(state_.video_clips.size(), first + page); ++i) {
            const Rect r{heading.x - S(4.0f), ly, heading.w + S(8.0f), S(25.0f)};
            if (i == state_.video_selection) {
                c.fill_round_rect(r, S(5.0f), theme_.surface_hi);
                c.fill_rect(Rect{r.x, r.y + S(4.0f), S(2.5f), r.h - S(8.0f)}, theme_.accent);
            }
            c.text(font_, font_.ellipsize(state_.video_clips[i], S(11.5f), r.w - S(16.0f)), r.x + S(10.0f),
                   r.y + S(5.0f), S(11.5f), i == state_.video_selection ? theme_.text : theme_.muted);
            ly += S(28.0f);
        }
    }

    const Rect preview = stage.inset(S(18.0f));
    const Rect media{preview.x, preview.y, preview.w, preview.h - S(50.0f)};
    c.fill_round_rect(media, S(6.0f), theme_.bg);
    c.stroke_round_rect(media, S(6.0f), 1.0f, theme_.border);
    if (state_.video_preview) {
        draw_studio_image(c, *state_.video_preview, media.inset(S(6.0f)));
    } else {
        empty_state(c, media, T("Offline Cinema Stage (2.5D + AVI/GIF)", "Offline Kino-Stage (2.5D + AVI/GIF)"),
                    T("Cycle Camera (ZL) & Look (ZR), then press X for 2.5D Cinema or Y to animate an image.",
                      "Wähle Kamera (ZL) & Look (ZR), drücke X für 3D-Kino oder Y zum Animieren eines Bildes."));
    }
    const std::string clip_label =
        state_.video_clips.empty()
            ? T("No clip selected", "Kein Clip gewählt")
            : state_.video_clips[std::min(state_.video_selection, state_.video_clips.size() - 1)];
    c.text(font_, font_.ellipsize(clip_label, S(13.0f), preview.w - S(196.0f)), preview.x,
           preview.bottom() - S(30.0f), S(13.0f), theme_.text);
    const std::string frame_info =
        state_.video_frame_count > 0
            ? ("Frame " + std::to_string(state_.video_frame_index + 1) + "/" + std::to_string(state_.video_frame_count))
            : "0 frames";
    badge(c, Rect{preview.right() - S(180.0f), preview.bottom() - S(33.0f), S(180.0f), S(24.0f)},
          frame_info + " / " + state_.cinema_camera, state_.video_playing ? 2 : 1);
}

// ---------------------------------------------------------------- audio

void UiRenderer::draw_audio(Canvas& c) {
    const Rect area = content_area();
    const Rect controls{area.x, area.y, S(310.0f), area.h};
    const Rect tracks{controls.right() + S(16.0f), area.y, area.w - controls.w - S(16.0f), area.h};
    card(c, controls);
    card(c, tracks);

    const Rect heading{controls.x + S(18.0f), controls.y + S(18.0f), controls.w - S(36.0f), S(28.0f)};
    title(c, heading, T("Audio Studio", "Audiostudio"), 19.0f);
    badge(c, Rect{controls.right() - S(104.0f), controls.y + S(18.0f), S(86.0f), S(20.0f)}, "PCM WAV", 1);
    paragraph(c, Rect{heading.x, heading.bottom() + S(8.0f), heading.w, S(68.0f)},
              T("Offline DSP synth (melody, SFX, ambient, speech) + Switch audout playback.",
                "Offline DSP-Synthesizer (Melodie, SFX, Ambient, Sprache) + Switch-Audio."),
              theme_.muted, S(12.0f));

    const Rect btn_compose{heading.x, controls.y + S(120.0f), heading.w, S(36.0f)};
    button(c, btn_compose, T("X  Compose / Synth WAV", "X  WAV komponieren"), true);
    const Rect btn_quick{heading.x, btn_compose.bottom() + S(10.0f), heading.w, S(36.0f)};
    button(c, btn_quick, T("Y  Quick preset WAV", "Y  Schnell-Preset WAV"), false);
    const Rect btn_play{heading.x, btn_quick.bottom() + S(10.0f), heading.w, S(36.0f)};
    button(c, btn_play,
           state_.audio_playing ? T("A  Playing on Switch...", "A  Spielt auf Switch...")
                                : T("A  Play on Switch (audout)", "A  Auf Switch abspielen"),
           false, !state_.audio_files.empty());

    hline(c, heading.x, btn_play.bottom() + S(18.0f), heading.w);
    paragraph(c, Rect{heading.x, btn_play.bottom() + S(30.0f), heading.w, S(160.0f)},
              T("Syntax:\n- melody: C4 E4 G4 C5\n- sfx: coin | laser | jump | chime\n- ambient: rain | cyber_drone\n- speech: hello tegranova\n\nL / R  Select WAV track",
                "Eingaben:\n- melody: C4 E4 G4 C5\n- sfx: coin | laser | jump | chime\n- ambient: rain | cyber_drone\n- speech: hallo tegranova\n\nL / R  WAV-Track wählen"),
              theme_.muted, S(11.5f));

    section_label(c, Rect{tracks.x + S(18.0f), tracks.y + S(18.0f), tracks.w - S(36.0f), S(14.0f)},
                  T("Audio Tracks (outputs/audio/)", "Audiodateien (outputs/audio/)"));
    hline(c, tracks.x + S(18.0f), tracks.y + S(38.0f), tracks.w - S(36.0f));
    const Rect wave_box{tracks.x + S(18.0f), tracks.bottom() - S(96.0f), tracks.w - S(36.0f), S(74.0f)};
    c.fill_round_rect(wave_box, S(6.0f), theme_.bg);
    c.stroke_round_rect(wave_box, S(6.0f), 1.0f, theme_.border);
    const size_t bars = state_.audio_waveform_peaks.empty() ? 48 : state_.audio_waveform_peaks.size();
    const float bw = (wave_box.w - S(24.0f)) / static_cast<float>(bars);
    const bool has_wave = !state_.audio_waveform_peaks.empty() || !state_.audio_files.empty();
    for (size_t i = 0; i < bars; ++i) {
        float h_frac = 0.08f;
        if (!state_.audio_waveform_peaks.empty()) {
            h_frac = std::clamp(state_.audio_waveform_peaks[i], 0.08f, 1.0f);
        } else if (!state_.audio_files.empty()) {
            const float phase = static_cast<float>(i + state_.audio_selection * 5) * 0.45f;
            h_frac = 0.25f + 0.65f * std::fabs(std::sin(phase));
        }
        const float bh = (wave_box.h - S(18.0f)) * h_frac;
        const Rect bar{wave_box.x + S(12.0f) + static_cast<float>(i) * bw + bw * 0.15f,
                       wave_box.cy() - bh * 0.5f, std::max(S(2.5f), bw * 0.68f), bh};
        c.fill_round_rect(bar, S(2.0f),
                          state_.audio_playing ? theme_.success : (has_wave ? theme_.accent : theme_.border));
    }

    const Rect list_box{tracks.x + S(18.0f), tracks.y + S(44.0f), tracks.w - S(36.0f), wave_box.y - tracks.y - S(56.0f)};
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
            c.fill_round_rect(r, S(5.0f), theme_.surface_hi);
            c.fill_rect(Rect{r.x, r.y + S(5.0f), S(2.5f), r.h - S(10.0f)}, theme_.accent);
        } else if (i > first) {
            hline(c, r.x + S(8.0f), r.y - S(2.0f), r.w - S(16.0f));
        }
        c.text(font_, font_.ellipsize(state_.audio_files[i], S(12.5f), r.w - S(110.0f)), r.x + S(12.0f), r.y + S(7.5f),
               S(12.5f), theme_.text);
        if (state_.audio_playing && i == state_.audio_selection) {
            badge(c, Rect{r.right() - S(72.0f), r.y + S(6.0f), S(60.0f), S(20.0f)}, "Playing", 2);
        } else {
            c.text_right(font_, "44.1 kHz", Rect{r.x, r.y + S(8.0f), r.w - S(10.0f), S(16.0f)}, S(11.0f), theme_.muted);
        }
        y += S(36.0f);
    }
}

// ---------------------------------------------------------------- tools & viewer

void UiRenderer::draw_tools(Canvas& c) {
    const Rect area = content_area();
    if (state_.viewer_open && state_.viewer_doc) {
        card(c, area, true);
        const RenderedDocument& doc = *state_.viewer_doc;
        c.text(font_, font_.ellipsize(doc.filename, S(16.0f), area.w - S(380.0f)), area.x + S(18.0f),
               area.y + S(14.0f), S(16.0f), theme_.text);
        badge(c, Rect{area.right() - S(238.0f), area.y + S(14.0f), S(112.0f), S(24.0f)},
              file_render_kind_name(doc.kind), 1);
        button(c, Rect{area.right() - S(114.0f), area.y + S(12.0f), S(96.0f), S(28.0f)}, T("B  Close", "B  Zu"), false);
        c.text(font_, doc.summary, area.x + S(18.0f), area.y + S(37.0f), S(11.0f), theme_.muted);

        const Rect view_box{area.x + S(14.0f), area.y + S(56.0f), area.w - S(28.0f), area.h - S(86.0f)};
        render_document_canvas(c, font_, theme_, doc, view_box, state_.viewer_scroll);
        c.text(font_, T("Up/Down or ZL/ZR: Scroll   B: Close viewer", "Hoch/Runter oder ZL/ZR: Scrollen   B: Schließen"),
               area.x + S(18.0f), area.bottom() - S(22.0f), S(11.0f), theme_.muted);
        return;
    }

    const float gap = S(16.0f);
    const Rect actions{area.x, area.y, S(310.0f), area.h};
    const float right_w = area.w - actions.w - gap;
    const Rect right_panel{actions.right() + gap, area.y, right_w, area.h};
    card(c, actions);
    card(c, right_panel);

    const Rect heading{actions.x + S(18.0f), actions.y + S(18.0f), actions.w - S(36.0f), S(28.0f)};
    title(c, heading, T("Tools & Viewer", "Tools & Viewer"), 19.0f);
    paragraph(c, Rect{heading.x, heading.bottom() + S(8.0f), heading.w, S(54.0f)},
              T("PDF 1.4, 10-format Viewer (MD, Code, JSON, CSV, SVG, WAV, PDF, Hex), memory & sandbox.",
                "PDF 1.4, 10-Format-Viewer (MD, Code, JSON, CSV, SVG, WAV, PDF, Hex), Speicher & Sandbox."),
              theme_.muted, S(11.5f));

    float by = actions.y + S(104.0f);
    const float bh = S(36.0f);
    const float bstep = S(43.0f);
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

    c.text(font_, T("Slash: /pdf /cinema /img /audio /mcp /lua", "Slash: /pdf /cinema /img /audio /mcp /lua"),
           heading.x, actions.bottom() - S(26.0f), S(10.5f), theme_.faint);

    // Unified right column split by clean hairline (no double nested boxes)
    const float docs_h = right_panel.h * 0.56f;
    const float rx = right_panel.x + S(18.0f);
    const float rw = right_panel.w - S(36.0f);

    section_label(c, Rect{rx, right_panel.y + S(18.0f), rw, S(14.0f)},
                  T("Documents & Files (L/R select, R view)", "Dokumente & Dateien (L/R wählen, R ansehen)"));
    c.text_right(font_, std::to_string(state_.artifact_files.size()) + T(" artifacts", " Artefakte"),
                 Rect{rx, right_panel.y + S(18.0f), rw, S(14.0f)}, S(11.0f), theme_.muted);
    float dy = right_panel.y + S(44.0f);
    if (state_.doc_files.empty()) {
        c.text(font_, T("No PDF or Markdown documents yet. Press X or Y.",
                        "Noch keine PDF- oder Markdown-Dokumente. Drücke X oder Y."),
               rx, dy, S(12.0f), theme_.muted);
    } else {
        const size_t page = std::max<size_t>(1, static_cast<size_t>((docs_h - S(58.0f)) / S(30.0f)));
        const size_t first = (state_.doc_selection / page) * page;
        for (size_t i = first; i < std::min(state_.doc_files.size(), first + page); ++i) {
            const Rect r{rx, dy, rw, S(27.0f)};
            if (i == state_.doc_selection) {
                c.fill_round_rect(r, S(5.0f), theme_.surface_hi);
                c.fill_rect(Rect{r.x, r.y + S(4.0f), S(2.5f), r.h - S(8.0f)}, theme_.accent);
            }
            c.text(font_, font_.ellipsize(state_.doc_files[i], S(12.0f), r.w - S(90.0f)), r.x + S(10.0f),
                   r.y + S(5.5f), S(12.0f), theme_.text);
            c.text_right(font_, file_render_kind_name(detect_file_render_kind(state_.doc_files[i])),
                         Rect{r.x, r.y + S(6.0f), r.w - S(10.0f), S(16.0f)}, S(11.0f), theme_.muted);
            dy += S(30.0f);
        }
    }

    const float mem_top = right_panel.y + docs_h;
    hline(c, rx, mem_top, rw);
    section_label(c, Rect{rx, mem_top + S(16.0f), rw, S(14.0f)},
                  T("Persistent Memory (config/memory.json)", "Dauerspeicher (config/memory.json)"));
    float my = mem_top + S(42.0f);
    if (state_.memory_items.empty()) {
        c.text(font_, T("No saved memories yet. Press A or use /remember in Chat.",
                        "Noch keine Erinnerungen. Drücke A oder nutze /remember im Chat."),
               rx, my, S(12.0f), theme_.muted);
    } else {
        for (size_t i = 0; i < state_.memory_items.size() && my + S(26.0f) < right_panel.bottom() - S(12.0f); ++i) {
            if (i > 0) hline(c, rx, my - S(3.0f), rw);
            c.text(font_, font_.ellipsize("- " + state_.memory_items[i], S(12.0f), rw), rx, my + S(2.0f), S(12.0f),
                   theme_.text);
            my += S(26.0f);
        }
    }
}

// ---------------------------------------------------------------- connectors

void UiRenderer::draw_connectors(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float list_w = area.w * 0.56f;
    const Rect list{area.x, area.y, list_w, area.h};
    const Rect inspector{list.right() + gap, area.y, area.w - list_w - gap, area.h};
    card(c, list);
    card(c, inspector);

    section_label(c, Rect{list.x + S(18.0f), list.y + S(16.0f), list.w - S(160.0f), S(14.0f)},
                  T("MCP Connectors (JSON-RPC 2.0 / SSE)", "MCP-Konnektoren (JSON-RPC 2.0 / SSE)"));
    size_t on_count = 0;
    for (const auto& m : state_.connectors) if (m.enabled) ++on_count;
    c.text_right(font_, std::to_string(on_count) + " / " + std::to_string(state_.connectors.size()) + T(" enabled", " aktiv"),
                 Rect{list.x, list.y + S(16.0f), list.w - S(18.0f), S(14.0f)}, S(11.0f),
                 on_count > 0 ? theme_.success : theme_.muted);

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
                c.fill_round_rect(r, S(5.0f), theme_.surface_hi);
                c.fill_rect(Rect{r.x, r.y + S(6.0f), S(2.5f), r.h - S(12.0f)}, theme_.accent);
            } else if (i > first) {
                hline(c, r.x + S(6.0f), r.y - S(3.0f), r.w - S(12.0f));
            }
            c.text(font_, font_.ellipsize(row.name, S(13.0f), r.w - S(160.0f)), r.x + S(12.0f), r.y + S(6.5f),
                   S(13.0f), theme_.text);
            c.text(font_, font_.ellipsize(row.url, S(10.5f), r.w - S(160.0f)), r.x + S(12.0f), r.y + S(27.0f),
                   S(10.5f), theme_.faint);
            c.text_right(font_, std::to_string(row.tool_count) + " tools",
                         Rect{r.right() - S(146.0f), r.y + S(16.0f), S(70.0f), S(16.0f)}, S(11.0f), theme_.muted);
            if (row.enabled) {
                badge(c, Rect{r.right() - S(64.0f), r.y + S(14.0f), S(52.0f), S(22.0f)}, "ON", 2);
            } else {
                c.text_right(font_, "Off", Rect{r.right() - S(64.0f), r.y + S(16.0f), S(48.0f), S(16.0f)}, S(11.0f),
                             theme_.faint);
            }
            ry += S(56.0f);
        }
    }
    c.text(font_,
           T("L / R: Select  ·  L3: Install GitHub Plugin (Claude/Codex/MCP)",
             "L / R: Wählen  ·  L3: GitHub-Plugin installieren (Claude/Codex/MCP)") +
               std::string(" [") + std::to_string(state_.plugins.size()) + "]",
           list.x + S(18.0f), list.bottom() - S(24.0f), S(11.0f), theme_.faint);

    const Rect head{inspector.x + S(18.0f), inspector.y + S(18.0f), inspector.w - S(36.0f), S(28.0f)};
    title(c, head, T("Inspector & Controls", "Inspektor & Steuerung"), 18.5f);

    float cy = inspector.y + S(54.0f);
    if (!state_.connectors.empty()) {
        const auto& sel_row = state_.connectors[std::min(state_.connector_selection, state_.connectors.size() - 1)];
        c.text(font_, sel_row.name, head.x, cy, S(13.0f), theme_.text);
        c.text_right(font_, sel_row.has_token ? "Token OK" : "No Token",
                     Rect{head.x, cy, head.w, S(16.0f)}, S(11.0f), sel_row.has_token ? theme_.success : theme_.muted);
        cy += S(22.0f);
        c.text(font_, font_.ellipsize(sel_row.status, S(11.5f), head.w), head.x, cy, S(11.5f), theme_.muted);
        cy += S(22.0f);
        hline(c, head.x, cy, head.w);
        cy += S(12.0f);
        section_label(c, Rect{head.x, cy, head.w, S(14.0f)}, T("Discovered Tools", "Erkannte Tools"));
        cy += S(20.0f);
        if (sel_row.tool_names.empty()) {
            c.text(font_, T("Press X to sync tools from server.", "Drücke X zum Synchronisieren der Tools."),
                   head.x, cy, S(11.5f), theme_.muted);
        } else {
            for (size_t t = 0; t < sel_row.tool_names.size() && t < 4; ++t) {
                c.text(font_,
                       font_.ellipsize("> mcp_" + sel_row.id + "_" + sel_row.tool_names[t], S(11.5f), head.w),
                       head.x, cy, S(11.5f), theme_.text);
                cy += S(20.0f);
            }
        }
    }

    float by = inspector.bottom() - S(218.0f);
    button(c, Rect{head.x, by, head.w, S(35.0f)}, T("A  Toggle Enable / Disable", "A  Aktivieren / Deaktivieren"), true);
    by += S(41.0f);
    button(c, Rect{head.x, by, head.w, S(35.0f)}, T("X  Sync MCP Tools (online)", "X  MCP-Tools laden (online)"), false);
    by += S(41.0f);
    button(c, Rect{head.x, by, head.w, S(35.0f)}, T("Y  Edit Endpoint URL", "Y  Server-URL ändern"), false);
    by += S(41.0f);
    button(c, Rect{head.x, by, head.w, S(35.0f)}, T("ZL  Set Bearer Token", "ZL  API-Token setzen"), false);
    by += S(41.0f);
    button(c, Rect{head.x, by, head.w, S(35.0f)}, T("ZR  Add Preset (ChatGPT/YT/...)", "ZR  Preset hinzufügen (ChatGPT/YT)"), false);
}

// ---------------------------------------------------------------- hub

void UiRenderer::draw_hub(Canvas& c, bool civitai) {
    // Keep list{area.x, area.y + S(70), area.w, S(440)} & action footer bounds synced with test_library_install.cpp!
    const Rect area = content_area();
    const auto& rows = state_.hub_files_open ? state_.hub_files :
                       civitai ? state_.civitai_results : state_.hf_results;
    const auto heading = state_.hub_files_open ? state_.hub_title :
                         !civitai && state_.hub_query.empty() ? T("Starter models", "Einstiegsmodelle") :
                         T("Search results", "Suchergebnisse");
    c.text(font_, font_.ellipsize(heading, S(22.0f), area.w), area.x, area.y + S(5.0f), S(22.0f), theme_.text);
    const auto context = state_.hub_files_open
                             ? (civitai ? T("Assets, LoRAs & Extensions", "Assets, LoRAs & Erweiterungen")
                                        : T("GGUF Models, LoRAs & Extensions (RAM wall lifted for Hybrid+Stream)",
                                            "GGUF-Modelle, LoRAs & Erweiterungen (Hybrid+Stream aktiviert)"))
                             : (std::string("Category: ") + state_.library_category +
                                (state_.allow_unfiltered_hub ? " [Unfiltered]" : "") +
                                (state_.hub_query.empty() ? "" : "  |  Query: " + state_.hub_query));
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
            c.fill_round_rect(r, S(5.0f), theme_.surface_hi);
            c.fill_rect(Rect{r.x, r.y + S(6.0f), S(2.5f), r.h - S(12.0f)}, theme_.accent);
        } else if (i > first) {
            hline(c, r.x + S(8.0f), r.y - S(1.0f), r.w - S(16.0f));
        }
        c.text(font_, font_.ellipsize(row.id, S(14.0f), r.w - S(232.0f)), r.x + S(14.0f), r.y + S(7.0f), S(14.0f), theme_.text);
        c.text(font_, font_.ellipsize(row.meta, S(11.0f), r.w - S(232.0f)), r.x + S(14.0f), r.y + S(29.0f), S(11.0f), theme_.faint);
        c.text_right(font_, row.size_text, Rect{r.right() - S(103.0f), r.y + S(16.0f), S(85.0f), S(16.0f)}, S(12.0f), theme_.text);
        c.text_right(font_, font_.ellipsize(row.badge, S(11.5f), S(104.0f)),
                     Rect{r.right() - S(221.0f), r.y + S(16.0f), S(110.0f), S(16.0f)}, S(11.5f), theme_.muted);
    }
    const float footer = list.bottom() + S(14.0f);
    button(c, Rect{area.x, footer, S(139.0f), S(36.0f)},
           state_.hub_files_open ? T("A  Download", "A  Herunterladen") : T("A  Files", "A  Dateien"), true, !rows.empty());
    const auto tools = T("L/R  Select", "L/R  Wahl") + "   " + T("X  Search", "X  Suchen") + "   " +
                       T("ZR  Category", "ZR  Kategorie") + "   " + T("Y  Recommended", "Y  Starter") +
                       "   " + T("B  Back", "B  Zurück");
    c.text(font_, tools, area.x + S(156.0f), footer + S(9.0f), S(12.0f), theme_.muted);
}

// ---------------------------------------------------------------- models

void UiRenderer::draw_models(Canvas& c) {
    const Rect area = content_area();
    const Rect table{area.x, area.y, area.w, area.h - S(72.0f)};
    card(c, table);
    const std::vector<std::string> cols = {T("Model", "Modell"), T("Arch", "Arch"), "Quant", T("Size", "Größe"),
                                           T("Compatibility", "Kompatibilität"), T("State", "Status")};
    const std::vector<float> weights = {0.40f, 0.12f, 0.10f, 0.10f, 0.20f, 0.10f};
    table_header(c, Rect{table.x + S(18.0f), table.y + S(16.0f), table.w - S(36.0f), S(16.0f)}, cols, weights);
    hline(c, table.x + S(12.0f), table.y + S(36.0f), table.w - S(24.0f));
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
        if (static_cast<int>(i) == state_.selection) {
            c.fill_round_rect(r, S(5.0f), theme_.surface_hi);
            c.fill_rect(Rect{r.x, r.y + S(6.0f), S(2.5f), r.h - S(12.0f)}, theme_.accent);
        } else if (i > first) {
            hline(c, r.x + S(6.0f), y - S(2.0f), r.w - S(12.0f));
        }
        float x = table.x + S(18.0f);
        const float total = table.w - S(36.0f);
        c.text(font_, font_.ellipsize(m.name, S(12.5f), total * 0.36f), x, r.y + S(11.0f), S(12.5f), theme_.text);
        c.text(font_, font_.ellipsize(m.path, S(10.0f), total * 0.38f), x, r.y + S(29.0f), S(10.0f), theme_.faint);
        x += total * 0.40f;
        c.text(font_, m.arch, x, r.y + S(15.0f), S(11.5f), theme_.muted);
        x += total * 0.12f;
        c.text(font_, font_.ellipsize(m.quant, S(11.5f), total * 0.09f), x, r.y + S(15.0f), S(11.5f), theme_.text);
        x += total * 0.10f;
        c.text(font_, m.size_text, x, r.y + S(15.0f), S(11.5f), theme_.muted);
        x += total * 0.10f;
        const float bw = std::min(font_.measure(m.compat, S(10.5f)) + S(22.0f), total * 0.19f);
        badge(c, Rect{x, r.y + S(13.0f), bw, S(21.0f)}, m.compat, m.compat_level);
        x += total * 0.20f;
        c.text(font_, m.state, x, r.y + S(15.0f), S(11.5f), m.state == "ready" ? theme_.success : theme_.muted);
        y += row_h;
    }
    c.pop_clip();

    const Rect bar{area.x, table.bottom() + S(12.0f), area.w, S(60.0f)};
    card(c, bar);
    c.text(font_, T("Model directory", "Modellverzeichnis"), bar.x + S(18.0f), bar.y + S(11.0f), S(10.5f), theme_.faint);
    c.text(font_, "sdmc:/switch/TegraNova/models/llm", bar.x + S(18.0f), bar.y + S(29.0f), S(12.0f), theme_.muted);
    c.text(font_, T("Free space", "Freier Speicher"), bar.x + bar.w * 0.52f, bar.y + S(11.0f), S(10.5f), theme_.faint);
    c.text(font_, state_.storage_text, bar.x + bar.w * 0.52f, bar.y + S(29.0f), S(12.0f), theme_.text);
    c.text_right(font_, T("L/R: Select   A: Load/unload   X: Rescan", "L/R: Wählen   A: Laden/entladen   X: Neu scannen"),
                 bar.inset(S(18.0f)), S(11.0f), theme_.muted);
}

// ---------------------------------------------------------------- downloads

void UiRenderer::draw_downloads(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float summary_h = S(88.0f);
    const Rect summary{area.x, area.y, area.w, summary_h};
    card(c, summary);

    const std::vector<std::string> labels = {T("Active", "Aktiv"), T("Queued", "Warteschlange"),
                                             T("Completed", "Fertig"), T("Free space", "Freier Platz")};
    int active = 0, queued = 0, done = 0;
    for (const auto& d : state_.downloads) {
        if (d.state == "running" || d.state == "downloading") ++active;
        else if (d.state == "queued" || d.state == "paused") ++queued;
        else if (d.state == "completed") ++done;
    }
    const std::string values[4] = {std::to_string(active), std::to_string(queued), std::to_string(done),
                                   state_.storage_text};
    const float col_w = area.w / 4.0f;
    for (int i = 0; i < 4; ++i) {
        const float cx = summary.x + static_cast<float>(i) * col_w;
        if (i > 0) vline(c, cx, summary.y + S(16.0f), summary.h - S(32.0f));
        c.text(font_, labels[i], cx + S(18.0f), summary.y + S(14.0f), S(11.5f), theme_.muted);
        c.text(font_, values[i], cx + S(18.0f), summary.y + S(38.0f), S(24.0f),
               (i == 0 && active > 0) ? theme_.accent : theme_.text);
    }

    const Rect list{area.x, area.y + summary_h + gap, area.w, area.h - summary_h - gap};
    card(c, list);
    section_label(c, Rect{list.x + S(18.0f), list.y + S(16.0f), list.w, S(14.0f)}, T("Queue", "Warteschlange"));
    c.text_right(font_, T("L/R  Select    A  Resume", "L/R  Wählen    A  Fortsetzen"),
                 Rect{list.x, list.y + S(14.0f), list.w - S(18.0f), S(18.0f)}, S(11.5f), theme_.muted);
    if (state_.downloads.empty()) {
        empty_state(c, list.inset(S(1.0f)), T("Download queue is empty", "Download-Warteschlange ist leer"),
                    T("Picks from Hugging Face and Civitai land here with resume, range requests and hash checks.",
                      "Downloads von Hugging Face und Civitai landen hier mit Resume, Range-Requests und Hash-Prüfung."));
        return;
    }
    float y = list.y + S(42.0f);
    const size_t page = std::max(1, static_cast<int>((list.h - S(54.0f)) / S(66.0f)));
    const size_t first = state_.library_selection / page * page;
    for (size_t i = first; i < std::min(first + page, state_.downloads.size()); ++i) {
        const auto& d = state_.downloads[i];
        if (y + S(66.0f) > list.bottom() - S(12.0f)) break;
        const Rect row{list.x + S(14.0f), y, list.w - S(28.0f), S(58.0f)};
        if (i == state_.library_selection) {
            c.fill_round_rect(row, S(5.0f), theme_.surface_hi);
            c.fill_rect(Rect{row.x, row.y + S(6.0f), S(2.5f), row.h - S(12.0f)}, theme_.accent);
        } else if (i > first) {
            hline(c, row.x + S(6.0f), row.y - S(3.0f), row.w - S(12.0f));
        }
        c.text(font_, font_.ellipsize(d.name, S(12.5f), row.w * 0.55f), row.x + S(12.0f), row.y + S(8.0f), S(12.5f),
               theme_.text);
        c.text(font_, d.detail, row.x + S(12.0f), row.y + S(26.0f), S(10.5f), theme_.faint);
        const float t = d.total > 0 ? static_cast<float>(static_cast<double>(d.done) / static_cast<double>(d.total)) : 0.0f;
        progress(c, Rect{row.x + S(12.0f), row.y + S(44.0f), row.w - S(210.0f), S(5.0f)}, t,
                 d.state == "completed" ? theme_.success : theme_.accent);
        char detail[96];
        std::snprintf(detail, sizeof(detail), "%.1f / %.1f MB  (%.1f MB/s)", static_cast<double>(d.done) / 1048576.0,
                      static_cast<double>(d.total) / 1048576.0, d.speed_bps / 1048576.0);
        c.text(font_, detail, row.x + S(12.0f), row.y + S(52.0f), S(9.5f), theme_.muted);
        badge(c, Rect{row.right() - S(176.0f), row.y + S(18.0f), S(72.0f), S(20.0f)}, d.state,
              d.state == "completed" ? 2 : (d.state == "paused" ? 3 : 1));
        button(c, Rect{row.right() - S(96.0f), row.y + S(16.0f), S(38.0f), S(24.0f)}, "II", false);
        button(c, Rect{row.right() - S(52.0f), row.y + S(16.0f), S(38.0f), S(24.0f)}, "X", false);
        y += S(66.0f);
    }
    c.text(font_, T("FAT32 max file size 4 GiB: sharded models stay per shard.",
                    "FAT32 max. 4 GiB pro Datei: geshardete Modelle bleiben je Shard."),
           list.x + S(18.0f), list.bottom() - S(24.0f), S(10.5f), theme_.faint);
}

// ---------------------------------------------------------------- lora

void UiRenderer::draw_lora(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float left_w = area.w * 0.62f;
    const Rect list{area.x, area.y, left_w, area.h};
    card(c, list);
    section_label(c, Rect{list.x + S(18.0f), list.y + S(16.0f), list.w - S(36.0f), S(14.0f)}, T("Adapters", "Adapter"));
    if (state_.lora_files.empty()) {
        empty_state(c, list, T("No LoRA adapters", "Keine LoRA-Adapter"),
                    T("Copy GGUF adapters to loras/llm.", "Kopiere GGUF-Adapter nach loras/llm."));
    } else {
        const size_t page = std::max(1, static_cast<int>((list.h - S(60.0f)) / S(32.0f)));
        const size_t first = state_.lora_selection / page * page;
        float row_y = list.y + S(42.0f);
        for (size_t i = first; i < std::min(state_.lora_files.size(), first + page); ++i) {
            const Rect row{list.x + S(12.0f), row_y, list.w - S(24.0f), S(28.0f)};
            if (i == state_.lora_selection) {
                c.fill_round_rect(row, S(5.0f), theme_.surface_hi);
                c.fill_rect(Rect{row.x, row.y + S(4.0f), S(2.5f), row.h - S(8.0f)}, theme_.accent);
            }
            c.text(font_, font_.ellipsize(state_.lora_files[i], S(12.0f), row.w - S(20.0f)),
                   row.x + S(10.0f), row.y + S(6.0f), S(12.0f), theme_.text);
            row_y += S(32.0f);
        }
    }

    const Rect side{list.right() + gap, area.y, area.w - left_w - gap, area.h};
    card(c, side);
    section_label(c, Rect{side.x + S(18.0f), side.y + S(16.0f), side.w - S(36.0f), S(14.0f)},
                  T("Supported formats", "Unterstützte Formate"));
    const std::vector<std::string> items = {T("GGUF LLM LoRA (llama / qwen)", "GGUF LLM-LoRA (llama / qwen)"),
                                            T("CLI activation (--lora)", "CLI-Aktivierung (--lora)"),
                                            T("L/R: select / A: apply or remove", "L/R: wählen / A: anwenden"),
                                            T("Image LoRA not implemented", "Bild-LoRA nicht implementiert")};
    float y = side.y + S(44.0f);
    for (int i = 0; i < 4; ++i) {
        c.text(font_, font_.ellipsize("- " + items[i], S(11.5f), side.w - S(36.0f)), side.x + S(18.0f), y, S(11.5f),
               theme_.muted);
        y += S(25.0f);
    }
    y += S(10.0f);
    hline(c, side.x + S(18.0f), y, side.w - S(36.0f));
    y += S(16.0f);
    paragraph(c, Rect{side.x + S(18.0f), y, side.w - S(36.0f), S(48.0f)},
              T("Pickle (.pt/.ckpt) files are treated as untrusted and never unpickled on the console.",
                "Pickle-Dateien (.pt/.ckpt) gelten als unsicher und werden auf der Konsole nie entpackt."),
              theme_.warn, S(11.0f));
    y += S(58.0f);
    const std::string active = state_.active_lora.empty() ? T("Active: base model", "Aktiv: Basismodell") : state_.active_lora;
    c.text(font_, font_.ellipsize(active, S(11.0f), side.w - S(36.0f)), side.x + S(18.0f), y, S(11.0f), theme_.muted);
}

// ---------------------------------------------------------------- extensions

void UiRenderer::draw_extensions(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float left_w = area.w * 0.56f;
    const Rect left{area.x, area.y, left_w, area.h};
    const Rect right{left.right() + gap, area.y, area.w - left_w - gap, area.h};

    card(c, left);
    section_label(c, Rect{left.x + S(18.0f), left.y + S(16.0f), left.w - S(160.0f), S(14.0f)},
                  T("Offline workflows", "Offline-Workflows"));
    c.text_right(font_, T("ZL/ZR  Select", "ZL/ZR  Wählen"),
                 Rect{left.x, left.y + S(14.0f), left.w - S(18.0f), S(16.0f)}, S(11.0f), theme_.muted);

    const float footer_h = S(52.0f);
    const float wf_top = left.y + S(44.0f);
    const float wf_bottom = left.bottom() - footer_h;
    if (state_.workflows.empty()) {
        empty_state(c, Rect{left.x, wf_top, left.w, wf_bottom - wf_top},
                    T("No workflows found", "Keine Workflows gefunden"),
                    T("Workflow specs live in workflows/*.json on SD.",
                      "Workflow-Spezifikationen liegen in workflows/*.json."));
    } else {
        const size_t selected = std::min(state_.workflow_selection, state_.workflows.size() - 1);
        const size_t page = std::max<size_t>(1, static_cast<size_t>((wf_bottom - wf_top) / S(62.0f)));
        const size_t first = (selected / page) * page;
        float wy = wf_top;
        for (size_t i = first; i < std::min(state_.workflows.size(), first + page); ++i) {
            const auto& wf = state_.workflows[i];
            const Rect row{left.x + S(12.0f), wy, left.w - S(24.0f), S(56.0f)};
            if (i == selected) {
                c.fill_round_rect(row, S(5.0f), theme_.surface_hi);
                c.fill_rect(Rect{row.x, row.y + S(8.0f), S(2.5f), row.h - S(16.0f)}, theme_.accent);
            } else if (i > first) {
                hline(c, row.x + S(6.0f), wy - S(3.0f), row.w - S(12.0f));
            }
            const std::string step_badge =
                std::to_string(wf.step_count) + (wf.step_count == 1 ? T(" step", " Schritt") : T(" steps", " Schritte"));
            const float bw = font_.measure(step_badge, S(10.5f)) + S(18.0f);
            badge(c, Rect{row.right() - bw - S(10.0f), row.y + S(8.0f), bw, S(19.0f)}, step_badge,
                  i == selected ? 1 : 0);
            c.text(font_, font_.ellipsize(wf.name + "  [" + wf.id + "]", S(12.5f), row.w - bw - S(34.0f)),
                   row.x + S(12.0f), row.y + S(8.0f), S(12.5f), theme_.text);
            c.text(font_, font_.ellipsize(wf.description, S(10.5f), row.w - S(24.0f)),
                   row.x + S(12.0f), row.y + S(31.0f), S(10.5f), theme_.muted);
            wy += S(62.0f);
        }
    }
    hline(c, left.x + S(16.0f), wf_bottom, left.w - S(32.0f));
    button(c, Rect{left.x + S(16.0f), wf_bottom + S(9.0f), S(178.0f), S(32.0f)},
           T("Y  Run workflow", "Y  Workflow starten"), true, !state_.workflows.empty());
    c.text_right(font_, "workflows/*.json",
                 Rect{left.x + S(200.0f), wf_bottom + S(16.0f), left.w - S(218.0f), S(16.0f)}, S(10.5f),
                 theme_.faint);

    card(c, right);
    section_label(c, Rect{right.x + S(18.0f), right.y + S(16.0f), right.w - S(36.0f), S(14.0f)},
                  T("Prompt templates", "Promptvorlagen"));
    c.text_right(font_, T("L/R  A: Chat  X: Lua", "L/R  A: Chat  X: Lua"),
                 Rect{right.x, right.y + S(14.0f), right.w - S(18.0f), S(16.0f)}, S(10.5f), theme_.muted);
    const float footer_plug_h = S(96.0f);
    const float tpl_bottom = right.bottom() - footer_plug_h;
    if (state_.prompt_templates.empty()) {
        empty_state(c, Rect{right.x, right.y + S(44.0f), right.w, tpl_bottom - (right.y + S(44.0f))},
                    T("No prompt templates", "Keine Promptvorlagen"),
                    T("Copy UTF-8 .txt files of up to 512 bytes to extensions/.",
                      "Kopiere UTF-8-Textdateien bis 512 Byte nach extensions/."));
    } else {
        const size_t page = std::max(1, static_cast<int>((tpl_bottom - (right.y + S(48.0f))) / S(32.0f)));
        const size_t first = state_.template_selection / page * page;
        float y = right.y + S(44.0f);
        for (size_t i = first; i < std::min(state_.prompt_templates.size(), first + page); ++i) {
            const Rect row{right.x + S(12.0f), y, right.w - S(24.0f), S(28.0f)};
            if (i == state_.template_selection) {
                c.fill_round_rect(row, S(5.0f), theme_.surface_hi);
                c.fill_rect(Rect{row.x, row.y + S(4.0f), S(2.5f), row.h - S(8.0f)}, theme_.accent);
            }
            c.text(font_, font_.ellipsize(state_.prompt_templates[i], S(12.0f), row.w - S(20.0f)),
                   row.x + S(12.0f), row.y + S(6.0f), S(12.0f), theme_.text);
            y += S(32.0f);
        }
    }
    hline(c, right.x + S(16.0f), tpl_bottom, right.w - S(32.0f));
    const std::string plug_line = state_.plugins.empty()
                                      ? T("No GitHub plugins installed yet (Claude Code / Codex / MCP).",
                                          "Noch keine GitHub-Plugins installiert (Claude / Codex / MCP).")
                                      : (std::to_string(state_.plugins.size()) +
                                         T(" plugin(s): ", " Plugin(s): ") + state_.plugins[0].name +
                                         " [" + state_.plugins[0].format + ", " +
                                         std::to_string(state_.plugins[0].skills) + " skills]");
    c.text(font_, font_.ellipsize(plug_line, S(11.0f), right.w - S(32.0f)), right.x + S(16.0f),
           tpl_bottom + S(12.0f), S(11.0f), theme_.muted);
    button(c, Rect{right.x + S(16.0f), tpl_bottom + S(38.0f), S(264.0f), S(32.0f)},
           T("L3  Install GitHub Plugin", "L3  GitHub-Plugin installieren"), false);
}

// ---------------------------------------------------------------- hardware

void UiRenderer::draw_hardware(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(14.0f);
    const float matrix_h = S(356.0f);
    const Rect matrix{area.x, area.y, area.w, matrix_h};
    card(c, matrix);

    const float cell_w = matrix.w / 3.0f;
    const float cell_h = matrix.h / 3.0f;
    vline(c, matrix.x + cell_w, matrix.y + S(12.0f), matrix.h - S(24.0f));
    vline(c, matrix.x + cell_w * 2.0f, matrix.y + S(12.0f), matrix.h - S(24.0f));
    hline(c, matrix.x + S(12.0f), matrix.y + cell_h, matrix.w - S(24.0f));
    hline(c, matrix.x + S(12.0f), matrix.y + cell_h * 2.0f, matrix.w - S(24.0f));

    const auto& stats = state_.hardware_stats;
    const int count = std::max<int>(6, static_cast<int>(stats.size()));
    for (int i = 0; i < count && i < 9; ++i) {
        const int col = i % 3;
        const int row = i / 3;
        const Rect r{matrix.x + static_cast<float>(col) * cell_w, matrix.y + static_cast<float>(row) * cell_h,
                     cell_w, cell_h};
        const std::string label = i < static_cast<int>(stats.size()) ? stats[static_cast<size_t>(i)].label
                                                                     : T("Not probed", "Nicht geprüft");
        const std::string value = i < static_cast<int>(stats.size()) ? stats[static_cast<size_t>(i)].value : "—";
        const std::string note = i < static_cast<int>(stats.size()) ? stats[static_cast<size_t>(i)].note : "";
        c.text(font_, label, r.x + S(18.0f), r.y + S(14.0f), S(11.5f), theme_.muted);
        c.text_right(font_, state_.hardware_measured ? T("measured", "gemessen") : T("host", "host"),
                     Rect{r.x + S(18.0f), r.y + S(14.0f), r.w - S(36.0f), S(14.0f)}, S(10.5f),
                     state_.hardware_measured ? theme_.success : theme_.faint);
        c.text(font_, font_.ellipsize(value, S(16.0f), r.w - S(36.0f)), r.x + S(18.0f), r.y + S(38.0f), S(16.0f),
               theme_.text);
        c.push_clip(Rect{r.x + S(18.0f), r.y + S(66.0f), r.w - S(36.0f), r.h - S(74.0f)});
        const auto lines = font_.wrap(note, S(10.5f), r.w - S(36.0f));
        float y = r.y + S(66.0f);
        for (size_t k = 0; k < lines.size() && k < 2; ++k) {
            c.text(font_, lines[k], r.x + S(18.0f), y, S(10.5f), theme_.faint);
            y += S(14.0f);
        }
        c.pop_clip();
    }

    const float bench_y = matrix.bottom() + gap;
    const Rect bench{area.x, bench_y, area.w, area.bottom() - bench_y};
    if (bench.h > S(80.0f)) {
        card(c, bench);
        section_label(c, Rect{bench.x + S(18.0f), bench.y + S(14.0f), bench.w, S(14.0f)},
                      T("Latest measurements", "Letzte Messungen"));
        if (state_.benchmarks.empty()) {
            c.text(font_, T("No measurements yet. Run `tegranova bench` on the host or open Benchmark Center.",
                            "Noch keine Messungen. Starte `tegranova bench` auf dem Host oder öffne das Benchmark Center."),
                   bench.x + S(18.0f), bench.y + S(42.0f), S(11.5f), theme_.muted);
        } else {
            const auto& b = state_.benchmarks.front();
            c.text(font_, b.model + " / " + b.quant + " / " + std::to_string(b.threads) + " threads",
                   bench.x + S(18.0f), bench.y + S(40.0f), S(12.0f), theme_.muted);
            c.text(font_, std::to_string(static_cast<int>(b.pp_tps)) + " tok/s prompt", bench.x + S(18.0f),
                   bench.y + S(64.0f), S(13.5f), theme_.teal);
            c.text(font_, std::to_string(static_cast<int>(b.tg_tps)) + " tok/s generate", bench.x + S(190.0f),
                   bench.y + S(64.0f), S(13.5f), theme_.accent_hi);
        }
        button(c, Rect{bench.right() - S(264.0f), bench.y + S(16.0f), S(132.0f), S(30.0f)},
               T("R  Auto-Tune", "R  Auto-Tune"), true);
        button(c, Rect{bench.right() - S(120.0f), bench.y + S(16.0f), S(102.0f), S(30.0f)},
               T("Export JSON", "JSON export"), false);
    }
}

// ---------------------------------------------------------------- benchmarks

void UiRenderer::draw_benchmarks(Canvas& c) {
    const Rect area = content_area();
    const Rect table{area.x, area.y, area.w, area.h - S(64.0f)};
    card(c, table);
    section_label(c, Rect{table.x + S(18.0f), table.y + S(16.0f), table.w, S(14.0f)},
                  T("Benchmark runs", "Benchmark-Läufe"));
    badge(c, Rect{table.right() - S(204.0f), table.y + S(12.0f), S(186.0f), S(20.0f)},
          T("host runs (no Switch yet)", "Host-Läufe (ohne Switch)"), 3);
    const std::vector<std::string> cols = {"Model", "Quant", "Backend", "Threads", "Prompt t/s", "Gen t/s", "Memory"};
    const std::vector<float> weights = {0.30f, 0.10f, 0.12f, 0.10f, 0.13f, 0.12f, 0.13f};
    table_header(c, Rect{table.x + S(18.0f), table.y + S(44.0f), table.w - S(36.0f), S(16.0f)}, cols, weights);
    hline(c, table.x + S(12.0f), table.y + S(64.0f), table.w - S(24.0f));
    float y = table.y + S(74.0f);
    if (state_.benchmarks.empty()) {
        empty_state(c, Rect{table.x, table.y + S(62.0f), table.w, table.h - S(62.0f)},
                    T("No benchmark runs", "Keine Benchmark-Läufe"),
                    T("Benchmarks record hardware, revision, hash, threads and peak memory. Nothing is estimated.",
                      "Benchmarks erfassen Hardware, Revision, Hash, Threads und Peak-Speicher. Nichts wird geschätzt."));
    }
    for (const auto& b : state_.benchmarks) {
        if (y + S(40.0f) > table.bottom() - S(10.0f)) break;
        const Rect r{table.x + S(12.0f), y, table.w - S(24.0f), S(36.0f)};
        if (static_cast<int>(&b - &state_.benchmarks.front()) == state_.selection) {
            c.fill_round_rect(r, S(5.0f), theme_.surface_hi);
        } else if (&b != &state_.benchmarks.front()) {
            hline(c, r.x + S(6.0f), y - S(2.0f), r.w - S(12.0f));
        }
        float x = table.x + S(18.0f);
        const float total = table.w - S(36.0f);
        c.text(font_, font_.ellipsize(b.model, S(11.5f), total * 0.28f), x, r.y + S(10.0f), S(11.5f), theme_.text);
        x += total * 0.30f;
        c.text(font_, b.quant, x, r.y + S(10.0f), S(11.0f), theme_.muted);
        x += total * 0.10f;
        c.text(font_, b.backend, x, r.y + S(10.0f), S(11.0f), theme_.muted);
        x += total * 0.12f;
        c.text(font_, std::to_string(b.threads), x, r.y + S(10.0f), S(11.0f), theme_.muted);
        x += total * 0.10f;
        char pp[32], tg[32];
        std::snprintf(pp, sizeof(pp), "%.1f", b.pp_tps);
        std::snprintf(tg, sizeof(tg), "%.1f", b.tg_tps);
        c.text(font_, pp, x, r.y + S(10.0f), S(11.5f), theme_.teal);
        x += total * 0.13f;
        c.text(font_, tg, x, r.y + S(10.0f), S(11.5f), theme_.accent_hi);
        x += total * 0.12f;
        c.text(font_, b.memory, x, r.y + S(10.0f), S(11.0f), theme_.muted);
        y += S(40.0f);
    }
    const Rect note{area.x, table.bottom() + S(12.0f), area.w, S(52.0f)};
    card(c, note);
    c.text(font_, T("Host development measurements only; Switch V1 numbers require on-device execution.",
                    "Host-Messwerte; Switch-V1-Werte erfordern Ausführung auf dem Gerät."),
           note.x + S(16.0f), note.y + S(10.0f), S(11.0f), theme_.warn);
    c.text(font_, T("Run: tegranova bench -m model.gguf -p \"Hello\" -n 32 -t 4",
                    "Aufruf: tegranova bench -m model.gguf -p \"Hallo\" -n 32 -t 4"),
           note.x + S(16.0f), note.y + S(28.0f), S(10.5f), theme_.muted);
}

// ---------------------------------------------------------------- settings

void UiRenderer::draw_settings(Canvas& c) {
    const Rect area = content_area();
    const float gap = S(16.0f);
    const float col_w = (area.w - gap) * 0.5f;
    const float col_h = S(444.0f);
    const Rect left_col{area.x, area.y, col_w, col_h};
    const Rect right_col{area.x + col_w + gap, area.y, col_w, col_h};
    card(c, left_col);
    card(c, right_col);

    const float row_h = S(42.0f);
    const auto draw_row = [&](Rect col, float start_y, int index, const std::string& cap, const std::string& label,
                              const std::string& value, int type) {
        const Rect r{col.x + S(12.0f), start_y + static_cast<float>(index) * row_h, col.w - S(24.0f), row_h - S(2.0f)};
        if (index > 0) hline(c, r.x + S(6.0f), r.y - S(1.0f), r.w - S(12.0f));
        float kx = r.x + S(8.0f);
        if (!cap.empty()) {
            kx += keycap(c, kx, r.cy(), cap, false) + S(8.0f);
        }
        c.text(font_, label, kx, r.y + S(12.0f), S(12.0f), theme_.text);
        if (type == 0) {
            const float w = font_.measure(value, S(11.0f)) + S(20.0f);
            chip(c, Rect{r.right() - w - S(4.0f), r.y + S(7.0f), w, S(24.0f)}, value, true);
        } else if (type == 1) {
            const Rect t{r.right() - S(44.0f), r.y + S(9.0f), S(38.0f), S(20.0f)};
            const bool on = value == "on" || value == "On" || value == "An";
            c.fill_round_rect(t, S(10.0f), on ? theme_.accent : theme_.bg);
            if (!on) c.stroke_round_rect(t, S(10.0f), 1.0f, theme_.border);
            c.fill_circle(on ? t.right() - S(10.0f) : t.x + S(10.0f), t.cy(), S(6.5f), on ? theme_.on_accent : theme_.muted);
        } else {
            c.text_right(font_, value, Rect{r.x, r.y + S(12.0f), r.w - S(8.0f), S(18.0f)}, S(11.5f), theme_.muted);
        }
    };

    // Left column: General + Compute & agent separated by hairline
    section_label(c, Rect{left_col.x + S(18.0f), left_col.y + S(14.0f), col_w - S(36.0f), S(14.0f)},
                  T("General", "Allgemein"));
    draw_row(left_col, left_col.y + S(36.0f), 0, "A", T("Change language", "Sprache wechseln"), language_name(state_.lang), 0);
    draw_row(left_col, left_col.y + S(36.0f), 1, "Y", T("Theme", "Design"), state_.theme_name, 0);
    draw_row(left_col, left_col.y + S(36.0f), 2, "-", T("Simple mode", "Einfacher Modus"), state_.simple_mode ? "on" : "off", 1);
    draw_row(left_col, left_col.y + S(36.0f), 3, "L/R", T("On-Screen Keyboard", "Bildschirmtastatur"),
             state_.use_builtin_keyboard ? "Built-in VKB" : "System swkbd", 0);

    const float mid_y = left_col.y + S(218.0f);
    hline(c, left_col.x + S(18.0f), mid_y, left_col.w - S(36.0f));
    section_label(c, Rect{left_col.x + S(18.0f), mid_y + S(14.0f), col_w - S(36.0f), S(14.0f)},
                  T("Compute & agent", "Rechenwerk & Agent"));
    draw_row(left_col, mid_y + S(36.0f), 0, "R", T("Compute mode", "Rechenmodus"), state_.compute_mode, 0);
    draw_row(left_col, mid_y + S(36.0f), 1, "ZL", T("Persona", "Persona"), state_.persona, 0);
    draw_row(left_col, mid_y + S(36.0f), 2, "ZR", T("Agent tools", "Agenten-Tools"), state_.tools_enabled ? "on" : "off", 1);
    draw_row(left_col, mid_y + S(36.0f), 3, "U/D", T("KV cache / Ctx", "KV-Cache / Ctx"),
             state_.kv_quant + " / " + std::to_string(state_.context), 0);

    // Right column: Local API + Storage separated by hairline
    section_label(c, Rect{right_col.x + S(18.0f), right_col.y + S(14.0f), col_w - S(36.0f), S(14.0f)},
                  T("Local API", "Lokale API"));
    draw_row(right_col, right_col.y + S(36.0f), 0, "X", T("Server", "Server"), state_.api_running ? "on" : "off", 1);
    draw_row(right_col, right_col.y + S(36.0f), 1, "", "Port", std::to_string(state_.api_port), 2);
    draw_row(right_col, right_col.y + S(36.0f), 2, "L", T("LAN access", "LAN-Zugriff"), state_.api_lan ? "on" : "off", 1);
    draw_row(right_col, right_col.y + S(36.0f), 3, "", T("Bearer token", "Bearer-Token"),
             state_.api_token_required ? "required" : "off", 0);

    hline(c, right_col.x + S(18.0f), mid_y, right_col.w - S(36.0f));
    section_label(c, Rect{right_col.x + S(18.0f), mid_y + S(14.0f), col_w - S(36.0f), S(14.0f)},
                  T("Storage", "Speicher"));
    draw_row(right_col, mid_y + S(36.0f), 0, "", T("Data root", "Datenpfad"), "sdmc:/switch/TegraNova", 2);
    draw_row(right_col, mid_y + S(36.0f), 1, "", T("Free space", "Freier Platz"), state_.storage_text, 2);
    draw_row(right_col, mid_y + S(36.0f), 2, "", T("Atomic writes", "Atomare Writes"), "on", 1);
    draw_row(right_col, mid_y + S(36.0f), 3, "", T("Log redaction", "Log-Zensierung"), "on", 1);

    const float footer_y = left_col.bottom() + gap;
    if (area.bottom() - footer_y > S(40.0f)) {
        hline(c, area.x, footer_y, area.w);
        c.text(font_, T("ChatGPT Action Schema: GET /openapi.json  |  L3: Toggle Unfiltered HF/Civitai  |  config/credentials.json",
                        "ChatGPT Action-Schema: GET /openapi.json  |  L3: Ungefilterter Hub  |  config/credentials.json"),
               area.x + S(4.0f), footer_y + S(14.0f), S(11.5f), theme_.muted);
        c.text(font_,
               state_.autotune_summary.empty()
                   ? T("Note: credentials.json stays on SD card. Run Auto-Tuner from Dashboard/Hardware (R).",
                       "Hinweis: credentials.json liegt auf SD. Auto-Tuner über Übersicht/Hardware (R) starten.")
                   : ("Auto-Tuner: " + state_.autotune_summary + (state_.allow_unfiltered_hub ? "  |  Hub: Unfiltered" : "")),
               area.x + S(4.0f), footer_y + S(34.0f), S(11.0f), theme_.faint);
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
    section_label(c, Rect{list.x + S(18.0f), list.y + S(16.0f), list.w, S(14.0f)}, T("Events", "Ereignisse"));
    float y = list.y + S(44.0f);
    c.push_clip(list.inset(S(1.0f)));
    if (state_.logs.empty()) {
        c.text(font_, T("No log entries in this session.", "Keine Log-Einträge in dieser Sitzung."), list.x + S(18.0f), y,
               S(12.0f), theme_.muted);
    }
    for (auto entry = state_.logs.rbegin(); entry != state_.logs.rend(); ++entry) {
        if (y + S(24.0f) > list.bottom() - S(8.0f)) break;
        const auto& l = *entry;
        Color level = theme_.muted;
        if (l.level == "warn") level = theme_.warn;
        if (l.level == "error") level = theme_.danger;
        if (l.level == "info") level = theme_.success;
        c.text(font_, l.time, list.x + S(18.0f), y, S(10.5f), theme_.faint);
        c.text(font_, l.level, list.x + S(92.0f), y, S(10.5f), level);
        c.text(font_, font_.ellipsize(l.message, S(11.0f), list.w - S(156.0f)), list.x + S(138.0f), y, S(11.0f),
               theme_.text);
        y += S(23.0f);
    }
    c.pop_clip();

    card(c, detail);
    section_label(c, Rect{detail.x + S(18.0f), detail.y + S(16.0f), detail.w, S(14.0f)}, T("Session", "Sitzung"));
    const UiStat rows[] = {
        UiStat{T("Log file", "Log-Datei"), "logs/tegranova.log", "", 0},
        UiStat{T("Disk logging", "SD-Protokoll"),
               state_.log_on_disk ? T("Active", "Aktiv") : T("Inactive", "Inaktiv"), "", 0},
    };
    float ry = detail.y + S(44.0f);
    for (const auto& r : rows) {
        c.text(font_, r.label, detail.x + S(18.0f), ry, S(11.0f), theme_.faint);
        c.text(font_, r.value, detail.x + S(18.0f), ry + S(16.0f), S(12.0f), theme_.text);
        ry += S(44.0f);
    }
    hline(c, detail.x + S(18.0f), detail.bottom() - S(110.0f), detail.w - S(36.0f));
    const float ny = detail.bottom() - S(94.0f);
    c.text(font_, T("Diagnostic export", "Diagnose-Export"), detail.x + S(18.0f), ny, S(11.5f), theme_.muted);
    c.text(font_, "diagnostics/report.json", detail.x + S(18.0f), ny + S(18.0f), S(11.5f), theme_.text);
    c.text(font_, T("Hardware probe + capability matrix", "Hardware-Probe + Capability-Matrix"), detail.x + S(18.0f),
           ny + S(36.0f), S(10.5f), theme_.faint);
    button(c, Rect{detail.x + S(18.0f), detail.bottom() - S(44.0f), detail.w - S(36.0f), S(32.0f)},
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
    section_label(c, Rect{facts.x + S(18.0f), facts.y + S(16.0f), facts.w, S(14.0f)},
                  T("M0 Platform report", "M0 Plattform-Bericht"));
    badge(c, Rect{facts.right() - S(116.0f), facts.y + S(12.0f), S(98.0f), S(20.0f)},
          state_.hardware_measured ? T("on device", "am Gerät") : T("host build", "Host-Build"),
          state_.hardware_measured ? 2 : 1);
    float y = facts.y + S(46.0f);
    const auto& rows = state_.diagnostic_stats;
    for (size_t i = 0; i < rows.size() && y + S(34.0f) < facts.bottom() - S(60.0f); ++i) {
        if (i > 0) hline(c, facts.x + S(18.0f), y - S(4.0f), facts.w - S(36.0f));
        c.text(font_, rows[i].label, facts.x + S(18.0f), y, S(11.0f), theme_.muted);
        c.text(font_, font_.ellipsize(rows[i].value, S(11.5f), facts.w * 0.52f), facts.x + facts.w * 0.36f, y, S(11.5f),
               theme_.text);
        if (!rows[i].note.empty())
            c.text(font_, rows[i].note, facts.x + S(18.0f), y + S(15.0f), S(9.5f), theme_.faint);
        y += S(36.0f);
    }
    button(c, Rect{facts.x + S(18.0f), facts.bottom() - S(46.0f), S(217.0f), S(32.0f)},
           T("A  Export hardware report", "A  Hardwarebericht speichern"), true);

    card(c, evidence);
    title(c, Rect{evidence.x + S(18.0f), evidence.y + S(20.0f), evidence.w - S(36.0f), S(34.0f)},
          T("GPU compute probe", "GPU-Rechentest"), 19.0f);
    paragraph(c, Rect{evidence.x + S(18.0f), evidence.y + S(66.0f), evidence.w - S(36.0f), S(134.0f)},
              T("Compares a floating-point matrix operation on CPU and GPU. Results are saved to diagnostics/gpu-probe.json.",
                "Vergleicht eine Gleitkomma-Matrixoperation auf CPU und GPU. Das Ergebnis steht in diagnostics/gpu-probe.json."),
              theme_.muted, S(13.5f));
    button(c, Rect{evidence.x + S(18.0f), evidence.y + S(188.0f), S(188.0f), S(36.0f)},
           T("Y  Run GPU probe", "Y  GPU-Test starten"), false);
}

void UiRenderer::draw_sandbox(Canvas& c) {
    const Rect area = content_area();
    const float width = (area.w - S(14.0f)) * 0.5f;
    const Rect code{area.x, area.y + S(42.0f), width, area.h - S(100.0f)};
    const Rect output{code.right() + S(14.0f), code.y, width, code.h};
    c.text(font_, T("Source stays on SD. The Lua interpreter is sandboxed and offline.",
                    "Quelltext bleibt auf SD. Der Lua-Interpreter läuft isoliert offline."),
           area.x, area.y + S(10.0f), S(13.5f), theme_.muted);
    card(c, code);
    card(c, output);
    c.text(font_, T("Lua workspace", "Lua-Arbeitsbereich"), code.x + S(16.0f), code.y + S(14.0f), S(15.0f), theme_.text);
    c.text(font_, T("Output", "Ausgabe"), output.x + S(16.0f), output.y + S(14.0f), S(15.0f), theme_.text);
    hline(c, code.x + S(16.0f), code.y + S(38.0f), code.w - S(32.0f));
    hline(c, output.x + S(16.0f), output.y + S(38.0f), output.w - S(32.0f));
    paragraph(c, Rect{code.x + S(16.0f), code.y + S(50.0f), code.w - S(32.0f), code.h - S(60.0f)},
              state_.sandbox_source, theme_.text, S(13.0f));
    paragraph(c, Rect{output.x + S(16.0f), output.y + S(50.0f), output.w - S(32.0f), output.h - S(60.0f)},
              state_.sandbox_output, theme_.text, S(13.0f));
    button(c, Rect{area.x, code.bottom() + S(12.0f), S(160.0f), S(36.0f)}, T("X  Edit code", "X  Code bearbeiten"), false);
    button(c, Rect{area.x + S(174.0f), code.bottom() + S(12.0f), S(160.0f), S(36.0f)}, T("A  Run Lua", "A  Lua ausführen"), true);
    button(c, Rect{area.x + S(348.0f), code.bottom() + S(12.0f), S(210.0f), S(36.0f)},
           T("Y  Draft with local model", "Y  Mit lokalem Modell entwerfen"), false, state_.model_loaded);
}

}  // namespace tn
