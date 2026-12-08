// UI themes. Colours are tuned for the Switch panel (720p handheld) and for
// docked 1080p output; contrast targets WCAG AA for body text.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "tn/canvas.hpp"

namespace tn {

struct Theme {
    const char* name;
    Color bg;
    Color sidebar;
    Color surface;
    Color surface_hi;
    Color border;
    Color text;
    Color muted;
    Color faint;
    Color accent;
    Color accent_hi;
    Color teal;
    Color warn;
    Color danger;
    Color success;
    Color on_accent;
    float radius;
};

inline Theme theme_by_name(const char* name) {
    Theme t{};
    t.radius = 12.0f;
    if (name && (name[0] == 'a' || name[0] == 'A')) {  // aurora
        t.name = "aurora";
        t.bg = Color::rgb(0x050E0C);
        t.sidebar = Color::rgb(0x081512);
        t.surface = Color::rgb(0x0E221D);
        t.surface_hi = Color::rgb(0x15352D);
        t.border = Color::rgb(0x1F443B);
        t.text = Color::rgb(0xE9F7F2);
        t.muted = Color::rgb(0x94B9AE);
        t.faint = Color::rgb(0x5E8278);
        t.accent = Color::rgb(0x3EE39C);
        t.accent_hi = Color::rgb(0x74F2BC);
        t.teal = Color::rgb(0x36DCE8);
        t.warn = Color::rgb(0xF6C25E);
        t.danger = Color::rgb(0xFF7B8C);
        t.success = Color::rgb(0x3EE39C);
        t.on_accent = Color::rgb(0x04140F);
        return t;
    }
    if (name && (name[0] == 'p' || name[0] == 'P')) {  // paper
        t.name = "paper";
        t.bg = Color::rgb(0xF4F5F8);
        t.sidebar = Color::rgb(0xFFFFFF);
        t.surface = Color::rgb(0xFFFFFF);
        t.surface_hi = Color::rgb(0xEEF1F6);
        t.border = Color::rgb(0xE0E4EC);
        t.text = Color::rgb(0x121722);
        t.muted = Color::rgb(0x5A6474);
        t.faint = Color::rgb(0x8A93A3);
        t.accent = Color::rgb(0x2563EB);
        t.accent_hi = Color::rgb(0x1D4ED8);
        t.teal = Color::rgb(0x0E9F8A);
        t.warn = Color::rgb(0xB7791F);
        t.danger = Color::rgb(0xC03A4B);
        t.success = Color::rgb(0x17803D);
        t.on_accent = Color::rgb(0xFFFFFF);
        return t;
    }
    if (name && (name[0] == 'c' || name[0] == 'C')) {  // contrast
        t.name = "contrast";
        t.bg = Color::rgb(0x000000);
        t.sidebar = Color::rgb(0x000000);
        t.surface = Color::rgb(0x0C0C0C);
        t.surface_hi = Color::rgb(0x181818);
        t.border = Color::rgb(0x5A5A5A);
        t.text = Color::rgb(0xFFFFFF);
        t.muted = Color::rgb(0xCFCFCF);
        t.faint = Color::rgb(0x9A9A9A);
        t.accent = Color::rgb(0xFFD400);
        t.accent_hi = Color::rgb(0xFFE55C);
        t.teal = Color::rgb(0x00E5FF);
        t.warn = Color::rgb(0xFFD400);
        t.danger = Color::rgb(0xFF5C5C);
        t.success = Color::rgb(0x00E676);
        t.on_accent = Color::rgb(0x000000);
        return t;
    }
    // midnight (default)
    t.name = "midnight";
    t.bg = Color::rgb(0x080B12);
    t.sidebar = Color::rgb(0x0C101B);
    t.surface = Color::rgb(0x131928);
    t.surface_hi = Color::rgb(0x1B2438);
    t.border = Color::rgb(0x27334C);
    t.text = Color::rgb(0xEEF3FB);
    t.muted = Color::rgb(0x9EABC2);
    t.faint = Color::rgb(0x667591);
    t.accent = Color::rgb(0x5E8BFF);
    t.accent_hi = Color::rgb(0x86A9FF);
    t.teal = Color::rgb(0x2AE2B2);
    t.warn = Color::rgb(0xF5B64C);
    t.danger = Color::rgb(0xFF6B81);
    t.success = Color::rgb(0x38D989);
    t.on_accent = Color::rgb(0x070A11);
    return t;
}

}  // namespace tn
