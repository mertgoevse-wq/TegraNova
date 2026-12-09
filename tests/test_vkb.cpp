// Unit tests for built-in Pop-Up VirtualKeyboard (controller navigation, UTF-8 umlauts,
// symbols/shift cycling, suggestion chips, direct touch keycaps, submit/cancel, rendering).
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>

#include "test_framework.hpp"
#include "tn/canvas.hpp"
#include "tn/font.hpp"
#include "tn/theme.hpp"
#include "tn/ui.hpp"
#include "tn/vkb.hpp"

using namespace tn;

TEST_CASE(vkb_controller_navigation_typing_layers_and_umlauts) {
    VirtualKeyboard vkb;
    CHECK(!vkb.is_open());

    vkb.open("Chat prompt", "Hi", {"/cinema ", "/pdf "}, 256, true);
    CHECK(vkb.is_open());
    CHECK_EQ(vkb.text(), std::string("Hi"));

    // X triggers UTF-8 backspace
    InputState bs;
    bs.x = true;
    CHECK(vkb.handle_input(bs, 1280.0f, 720.0f));
    CHECK_EQ(vkb.text(), std::string("H"));

    // Y inserts space
    InputState sp;
    sp.y = true;
    CHECK(vkb.handle_input(sp, 1280.0f, 720.0f));
    CHECK_EQ(vkb.text(), std::string("H "));

    // R cycles Lower -> Upper -> Symbols -> Lower
    InputState cycle_r;
    cycle_r.r = true;
    CHECK(vkb.handle_input(cycle_r, 1280.0f, 720.0f));
    CHECK(vkb.layer() == VkbLayer::Upper);
    CHECK(vkb.handle_input(cycle_r, 1280.0f, 720.0f));
    CHECK(vkb.layer() == VkbLayer::Symbols);
    InputState cycle_l;
    cycle_l.l = true;
    CHECK(vkb.handle_input(cycle_l, 1280.0f, 720.0f));
    CHECK(vkb.layer() == VkbLayer::Upper);
    CHECK(vkb.handle_input(cycle_l, 1280.0f, 720.0f));
    CHECK(vkb.layer() == VkbLayer::Lower);

    // Find German umlaut key 'ä' in layout, navigate or tap it, then verify UTF-8 single-press backspace!
    const auto keys = vkb.layout(1280.0f, 720.0f);
    const VkbKeyRect* ae_key = nullptr;
    for (const auto& k : keys) {
        if (k.insert == "\xC3\xA4") {
            ae_key = &k;
            break;
        }
    }
    CHECK(ae_key != nullptr);
    if (ae_key) {
        InputState tap;
        tap.touch_down = true;
        tap.touch_x = ae_key->rect.cx();
        tap.touch_y = ae_key->rect.cy();
        CHECK(vkb.handle_input(tap, 1280.0f, 720.0f));
        CHECK_EQ(vkb.text(), std::string("H \xC3\xA4"));
        // Single X press must erase both UTF-8 bytes of 'ä'
        CHECK(vkb.handle_input(bs, 1280.0f, 720.0f));
        CHECK_EQ(vkb.text(), std::string("H "));
    }

    // D-Pad moves focus & A types focused key
    InputState mv;
    mv.right = true;
    mv.down = true;
    CHECK(vkb.handle_input(mv, 1280.0f, 720.0f));
    const size_t before_len = vkb.text().size();
    InputState press_a;
    press_a.a = true;
    CHECK(vkb.handle_input(press_a, 1280.0f, 720.0f));
    CHECK(vkb.text().size() >= before_len);

    // Tap suggestion chip "/pdf "
    const VkbKeyRect* pdf_chip = nullptr;
    for (const auto& k : vkb.layout(1280.0f, 720.0f)) {
        if (k.is_suggestion && k.insert == "/pdf ") {
            pdf_chip = &k;
            break;
        }
    }
    CHECK(pdf_chip != nullptr);
    if (pdf_chip) {
        InputState tap_chip;
        tap_chip.touch_down = true;
        tap_chip.touch_x = pdf_chip->rect.cx();
        tap_chip.touch_y = pdf_chip->rect.cy();
        CHECK(vkb.handle_input(tap_chip, 1280.0f, 720.0f));
        CHECK(vkb.text().find("/pdf ") != std::string::npos);
    }

    // Submit with ZR
    InputState submit;
    submit.zr = true;
    CHECK(vkb.handle_input(submit, 1280.0f, 720.0f));
    CHECK(!vkb.is_open());
    std::string out;
    CHECK(vkb.consume_submitted(&out));
    CHECK(out.find("/pdf ") != std::string::npos);
    CHECK(!vkb.consume_submitted(&out));  // consumed once

    // Cancel with B
    vkb.open("Cancel Test", "abc");
    CHECK(vkb.is_open());
    InputState cancel;
    cancel.b = true;
    CHECK(vkb.handle_input(cancel, 1280.0f, 720.0f));
    CHECK(!vkb.is_open());
    CHECK(vkb.consume_cancelled());
}

TEST_CASE(vkb_masks_sensitive_text_but_submits_original_unicode_value) {
    VirtualKeyboard vkb;
    vkb.open("API key", "ab\xC3\xA4", {}, 128, true, true);
    CHECK(vkb.sensitive());
    CHECK_EQ(vkb.display_text(), std::string("\xE2\x80\xA2\xE2\x80\xA2\xE2\x80\xA2"));
    CHECK(vkb.display_text().find("ab") == std::string::npos);

    const auto keys = vkb.layout(1280.0f, 720.0f);
    for (const auto& key : keys) {
        if (key.insert == "x") {
            InputState tap;
            tap.touch_down = true;
            tap.touch_x = key.rect.cx();
            tap.touch_y = key.rect.cy();
            CHECK(vkb.handle_input(tap, 1280.0f, 720.0f));
            break;
        }
    }
    CHECK_EQ(vkb.text(), std::string("ab\xC3\xA4x"));
    CHECK(vkb.display_text().find('x') == std::string::npos);

    InputState submit;
    submit.zr = true;
    CHECK(vkb.handle_input(submit, 1280.0f, 720.0f));
    std::string submitted;
    CHECK(vkb.consume_submitted(&submitted));
    CHECK_EQ(submitted, std::string("ab\xC3\xA4x"));
}

TEST_CASE(vkb_renders_non_blank_overlay_dock) {
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font.ok());
    if (!font.ok()) return;

    VirtualKeyboard vkb;
    vkb.open("Enter Prompt", "Hallo Switch", {"/cinema ", "/img ", "/mcp "}, 512, true);
    Canvas c(1280, 720);
    c.clear(Color::rgb(0x0A0C10));
    vkb.render(c, *font, theme_by_name("midnight"), 1280.0f, 720.0f);

    // Check pixels inside keyboard dock region are visibly drawn
    int lit = 0;
    for (int y = 380; y < 690; y += 8) {
        for (int x = 120; x < 1160; x += 16) {
            const size_t i = (static_cast<size_t>(y) * 1280 + x) * 4;
            if (c.pixels()[i] > 35 || c.pixels()[i + 1] > 35 || c.pixels()[i + 2] > 50) ++lit;
        }
    }
    CHECK(lit > 50);
}
