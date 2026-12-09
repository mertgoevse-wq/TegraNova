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
    t.radius = 6.0f;
    if (name && (name[0] == 'a' || name[0] == 'A')) {  // aurora
        t.name = "aurora";
        t.bg = Color::rgb(0x070B0A);
        t.sidebar = Color::rgb(0x0B110F);
        t.surface = Color::rgb(0x101916);
        t.surface_hi = Color::rgb(0x182520);
        t.border = Color::rgb(0x22362F);
        t.text = Color::rgb(0xEDF5F2);
        t.muted = Color::rgb(0x9DB8B0);
        t.faint = Color::rgb(0x82ACA0);
        t.accent = Color::rgb(0x36D993);
        t.accent_hi = Color::rgb(0x6EEBB5);
        t.teal = Color::rgb(0x36DCE8);
        t.warn = Color::rgb(0xF0BA4E);
        t.danger = Color::rgb(0xF26D7D);
        t.success = Color::rgb(0x36D993);
        t.on_accent = Color::rgb(0x05140E);
        return t;
    }
    if (name && (name[0] == 'p' || name[0] == 'P')) {  // paper
        t.name = "paper";
        t.bg = Color::rgb(0xFAFAFA);
        t.sidebar = Color::rgb(0xF3F4F6);
        t.surface = Color::rgb(0xFFFFFF);
        t.surface_hi = Color::rgb(0xECEEF2);
        t.border = Color::rgb(0xDCDFE6);
        t.text = Color::rgb(0x0F1115);
        t.muted = Color::rgb(0x4B525E);
        t.faint = Color::rgb(0x646C79);
        t.accent = Color::rgb(0x0066CC);
        t.accent_hi = Color::rgb(0x0052A3);
        t.teal = Color::rgb(0x0C8572);
        t.warn = Color::rgb(0xA16207);
        t.danger = Color::rgb(0xBE123C);
        t.success = Color::rgb(0x15803D);
        t.on_accent = Color::rgb(0xFFFFFF);
        return t;
    }
    if (name && (name[0] == 'o' || name[0] == 'O')) {  // oled (Switch OLED pure black + sapphire cyan)
        t.name = "oled";
        t.bg = Color::rgb(0x000000);
        t.sidebar = Color::rgb(0x040507);
        t.surface = Color::rgb(0x0B0D11);
        t.surface_hi = Color::rgb(0x161920);
        t.border = Color::rgb(0x272C36);
        t.text = Color::rgb(0xF5F7FA);
        t.muted = Color::rgb(0xAAB3C2);
        t.faint = Color::rgb(0x8E97A8);
        t.accent = Color::rgb(0x3EA6FF);
        t.accent_hi = Color::rgb(0x70BDFF);
        t.teal = Color::rgb(0x2FD4A0);
        t.warn = Color::rgb(0xF0B429);
        t.danger = Color::rgb(0xF25C6E);
        t.success = Color::rgb(0x2FD486);
        t.on_accent = Color::rgb(0x000000);
        return t;
    }
    if (name && (name[0] == 'c' || name[0] == 'C')) {  // contrast
        t.name = "contrast";
        t.bg = Color::rgb(0x000000);
        t.sidebar = Color::rgb(0x000000);
        t.surface = Color::rgb(0x0C0C0C);
        t.surface_hi = Color::rgb(0x1A1A1A);
        t.border = Color::rgb(0x666666);
        t.text = Color::rgb(0xFFFFFF);
        t.muted = Color::rgb(0xD4D4D4);
        t.faint = Color::rgb(0xA3A3A3);
        t.accent = Color::rgb(0xFFD400);
        t.accent_hi = Color::rgb(0xFFE55C);
        t.teal = Color::rgb(0x00E5FF);
        t.warn = Color::rgb(0xFFD400);
        t.danger = Color::rgb(0xFF5C5C);
        t.success = Color::rgb(0x00E676);
        t.on_accent = Color::rgb(0x000000);
        return t;
    }
    // midnight (default — Graphite Instrument: true neutral ramp, >= 4.5:1 text, brand azure-cyan CTA)
    t.name = "midnight";
    t.bg = Color::rgb(0x0B0C0E);
    t.sidebar = Color::rgb(0x101215);
    t.surface = Color::rgb(0x16181D);
    t.surface_hi = Color::rgb(0x1F2229);
    t.border = Color::rgb(0x282C34);
    t.text = Color::rgb(0xF0F2F5);
    t.muted = Color::rgb(0xA4ABB6);
    t.faint = Color::rgb(0x878F9C);
    t.accent = Color::rgb(0x3EA6FF);
    t.accent_hi = Color::rgb(0x6BBFFF);
    t.teal = Color::rgb(0x2FD4A0);
    t.warn = Color::rgb(0xEAB33B);
    t.danger = Color::rgb(0xF25C6E);
    t.success = Color::rgb(0x2FD486);
    t.on_accent = Color::rgb(0x090B0E);
    return t;
}

}  // namespace tn
