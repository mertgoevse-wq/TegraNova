// Built-in Pop-Up On-Screen Virtual Keyboard supporting BOTH Switch controller navigation
// (D-Pad/Stick + A/X/Y/L/R/ZL/ZR/+/B) and direct touchscreen tapping on 1280x720 / 1080p.
// Supports German QWERTZ + umlauts (ae/oe/ue/ss), English QWERTY, and Symbols layers.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "tn/canvas.hpp"
#include "tn/font.hpp"
#include "tn/theme.hpp"
#include "tn/ui.hpp"

namespace tn {

enum class VkbLayer { Lower = 0, Upper = 1, Symbols = 2 };

struct VkbKeyRect {
    Rect rect;
    std::string label;
    std::string insert;
    int action = 0;  // 0=insert text, 1=cycle layer, 2=backspace, 3=space, 4=clear, 5=toggle layout, 6=cancel, 7=send
    int row = 0;
    int col = 0;
    bool is_suggestion = false;
};

class VirtualKeyboard {
public:
    void open(const std::string& title, const std::string& initial = "",
              const std::vector<std::string>& suggestions = {}, size_t max_len = 512, bool german_layout = true,
              bool sensitive = false);
    void close();

    bool is_open() const { return open_; }
    bool consume_submitted(std::string* out);
    bool consume_cancelled();

    const std::string& text() const { return buffer_; }
    std::string display_text() const;
    bool sensitive() const { return sensitive_; }
    const std::string& title() const { return title_; }
    VkbLayer layer() const { return layer_; }
    bool german_layout() const { return german_layout_; }
    int focus_row() const { return focus_row_; }
    int focus_col() const { return focus_col_; }

    // Computes exact button rects for both touch hit-testing and canvas drawing.
    std::vector<VkbKeyRect> layout(float width, float height) const;

    // Returns true when state changed and canvas needs redraw.
    bool handle_input(const InputState& in, float width, float height);

    void render(Canvas& c, const Font& font, const Theme& theme, float width, float height) const;

private:
    void append_text(const std::string& utf8);
    void backspace_utf8();
    void trigger_key(const VkbKeyRect& key);
    int row_count(const std::vector<VkbKeyRect>& keys) const;
    int cols_in_row(const std::vector<VkbKeyRect>& keys, int r) const;

    bool open_ = false;
    bool submitted_ = false;
    bool cancelled_ = false;
    std::string title_;
    std::string buffer_;
    std::vector<std::string> suggestions_;
    size_t max_len_ = 512;
    bool german_layout_ = true;
    bool sensitive_ = false;
    VkbLayer layer_ = VkbLayer::Lower;
    int focus_row_ = 1;
    int focus_col_ = 0;
};

}  // namespace tn
