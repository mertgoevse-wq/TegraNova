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
        t.bg = Color::rgb(0x06100E);
        t.sidebar = Color::rgb(0x081613);
        t.surface = Color::rgb(0x0D1F1B);
        t.surface_hi = Color::rgb(0x123029);
        t.border = Color::rgb(0x1C3A33);
        t.text = Color::rgb(0xE6F5EF);
        t.muted = Color::rgb(0x8FB3A8);
        t.faint = Color::rgb(0x5A7A70);
        t.accent = Color::rgb(0x3DDC97);
        t.accent_hi = Color::rgb(0x6BEBb4);
        t.teal = Color::rgb(0x38D6E0);
        t.warn = Color::rgb(0xF3BF5C);
        t.danger = Color::rgb(0xFF7A8A);
        t.success = Color::rgb(0x3DDC97);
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
    t.bg = Color::rgb(0x0A0C10);
    t.sidebar = Color::rgb(0x0D1017);
    t.surface = Color::rgb(0x131822);
    t.surface_hi = Color::rgb(0x1A2130);
    t.border = Color::rgb(0x232B3A);
    t.text = Color::rgb(0xE9EEF7);
    t.muted = Color::rgb(0x98A3B8);
    t.faint = Color::rgb(0x5E6A80);
    t.accent = Color::rgb(0x5B8CFF);
    t.accent_hi = Color::rgb(0x7CA4FF);
    t.teal = Color::rgb(0x2BD9A6);
    t.warn = Color::rgb(0xF2B24C);
    t.danger = Color::rgb(0xFF6B7D);
    t.success = Color::rgb(0x35D07F);
    t.on_accent = Color::rgb(0x0A0C10);
    return t;
}

}  // namespace tn
