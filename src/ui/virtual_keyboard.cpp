// Built-in Pop-Up On-Screen Virtual Keyboard implementation.
// Shared layout calculation guarantees 1:1 parity between controller focus and touch hit-testing.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/vkb.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <vector>

namespace tn {
namespace {

constexpr int kActInsert = 0;
constexpr int kActLayer = 1;
constexpr int kActBack = 2;
constexpr int kActSpace = 3;
constexpr int kActClear = 4;
constexpr int kActLayout = 5;
constexpr int kActCancel = 6;
constexpr int kActSend = 7;

struct KeySpec {
    const char* label;
    const char* insert;
    float weight = 1.0f;
    int action = kActInsert;
};

}  // namespace

void VirtualKeyboard::open(const std::string& title, const std::string& initial,
                           const std::vector<std::string>& suggestions, size_t max_len, bool german_layout, bool sensitive) {
    open_ = true;
    submitted_ = false;
    cancelled_ = false;
    title_ = title;
    buffer_ = initial;
    max_len_ = std::max<size_t>(8, max_len);
    if (buffer_.size() > max_len_) buffer_.resize(max_len_);
    suggestions_ = suggestions;
    if (suggestions_.size() > 6) suggestions_.resize(6);
    german_layout_ = german_layout;
    sensitive_ = sensitive;
    layer_ = VkbLayer::Lower;
    focus_row_ = suggestions_.empty() ? 0 : 1;
    focus_col_ = 0;
}

void VirtualKeyboard::close() {
    open_ = false;
    if (sensitive_) {
        buffer_.clear();
        sensitive_ = false;
    }
}

std::string VirtualKeyboard::display_text() const {
    if (!sensitive_) return buffer_;
    std::string masked;
    for (const unsigned char byte : buffer_) {
        if ((byte & 0xC0u) != 0x80u) masked += "\xE2\x80\xA2";
    }
    return masked;
}

bool VirtualKeyboard::consume_submitted(std::string* out) {
    if (!submitted_) return false;
    submitted_ = false;
    if (out) *out = buffer_;
    if (sensitive_) {
        buffer_.clear();
        sensitive_ = false;
    }
    return true;
}

bool VirtualKeyboard::consume_cancelled() {
    if (!cancelled_) return false;
    cancelled_ = false;
    if (sensitive_) {
        buffer_.clear();
        sensitive_ = false;
    }
    return true;
}

void VirtualKeyboard::append_text(const std::string& utf8) {
    if (utf8.empty()) return;
    if (buffer_.size() + utf8.size() <= max_len_) {
        buffer_ += utf8;
    }
}

void VirtualKeyboard::backspace_utf8() {
    if (buffer_.empty()) return;
    // Step backward past UTF-8 continuation bytes (10xxxxxx)
    size_t i = buffer_.size() - 1;
    while (i > 0 && (static_cast<unsigned char>(buffer_[i]) & 0xC0u) == 0x80u) {
        --i;
    }
    buffer_.resize(i);
}

void VirtualKeyboard::trigger_key(const VkbKeyRect& key) {
    switch (key.action) {
        case kActInsert: append_text(key.insert); break;
        case kActLayer:
            layer_ = static_cast<VkbLayer>((static_cast<int>(layer_) + 1) % 3);
            break;
        case kActBack: backspace_utf8(); break;
        case kActSpace: append_text(" "); break;
        case kActClear: buffer_.clear(); break;
        case kActLayout: german_layout_ = !german_layout_; break;
        case kActCancel:
            open_ = false;
            cancelled_ = true;
            submitted_ = false;
            break;
        case kActSend:
            open_ = false;
            submitted_ = true;
            cancelled_ = false;
            break;
        default: break;
    }
}

std::vector<VkbKeyRect> VirtualKeyboard::layout(float width, float height) const {
    const float S = std::clamp(height / 720.0f, 0.75f, 1.75f);
    const float dock_w = std::min(width - 56.0f * S, 1140.0f * S);
    const float dock_h = suggestions_.empty() ? 394.0f * S : 434.0f * S;
    const float dock_x = (width - dock_w) * 0.5f;
    const float dock_y = height - dock_h - 14.0f * S;

    std::vector<VkbKeyRect> out;
    int cur_row = 0;

    float y = dock_y + 92.0f * S;
    if (!suggestions_.empty()) {
        float sx = dock_x + 18.0f * S;
        const float gap = 8.0f * S;
        const float chip_h = 30.0f * S;
        const float max_x = dock_x + dock_w - 18.0f * S;
        int col = 0;
        for (const auto& sg : suggestions_) {
            const float cw = std::clamp((static_cast<float>(sg.size()) * 8.5f + 26.0f) * S, 84.0f * S, 210.0f * S);
            if (sx + cw > max_x) break;
            out.push_back({Rect{sx, y, cw, chip_h}, sg, sg, kActInsert, cur_row, col++, true});
            sx += cw + gap;
        }
        ++cur_row;
        y += 38.0f * S;
    }

    auto add_row = [&](const std::vector<KeySpec>& row_specs, float row_h) {
        float total_w = 0.0f;
        for (const auto& k : row_specs) total_w += k.weight;
        const float inner_x = dock_x + 18.0f * S;
        const float inner_w = dock_w - 36.0f * S;
        const float gap = 6.0f * S;
        const float avail = inner_w - gap * static_cast<float>(row_specs.size() - 1);
        float kx = inner_x;
        for (size_t i = 0; i < row_specs.size(); ++i) {
            const float kw = avail * (row_specs[i].weight / total_w);
            out.push_back({Rect{kx, y, kw, row_h}, row_specs[i].label, row_specs[i].insert, row_specs[i].action,
                           cur_row, static_cast<int>(i), false});
            kx += kw + gap;
        }
        ++cur_row;
        y += row_h + 7.0f * S;
    };

    const float key_h = 46.0f * S;
    if (layer_ == VkbLayer::Symbols) {
        add_row({{"1", "1"}, {"2", "2"}, {"3", "3"}, {"4", "4"}, {"5", "5"}, {"6", "6"},
                 {"7", "7"}, {"8", "8"}, {"9", "9"}, {"0", "0"}, {"-", "-"}, {"=", "="}},
                key_h);
        add_row({{"/", "/"}, {":", ":"}, {";", ";"}, {"(", "("}, {")", ")"}, {"\"", "\""},
                 {"'", "'"}, {"@", "@"}, {"#", "#"}, {"_", "_"}, {"+", "+"}, {"*", "*"}},
                key_h);
        add_row({{"{", "{"}, {"}", "}"}, {"[", "["}, {"]", "]"}, {"<", "<"}, {">", ">"},
                 {"!", "!"}, {"?", "?"}, {",", ","}, {".", "."}, {"\\", "\\"}, {"|", "|"}},
                key_h);
        add_row({{"~", "~"}, {"`", "`"}, {"$", "$"}, {"%", "%"}, {"^", "^"}, {"&", "&"},
                 {"\xE2\x82\xAC", "\xE2\x82\xAC"}, {"^2", "^2"}, {"-> ", "-> "}, {"\n", "\n", 1.5f}},
                key_h);
    } else if (layer_ == VkbLayer::Upper) {
        add_row({{"1", "1"}, {"2", "2"}, {"3", "3"}, {"4", "4"}, {"5", "5"}, {"6", "6"},
                 {"7", "7"}, {"8", "8"}, {"9", "9"}, {"0", "0"}, {"/", "/"}, {"_", "_"}},
                key_h);
        if (german_layout_) {
            add_row({{"Q", "Q"}, {"W", "W"}, {"E", "E"}, {"R", "R"}, {"T", "T"}, {"Z", "Z"},
                     {"U", "U"}, {"I", "I"}, {"O", "O"}, {"P", "P"}, {"\xC3\x9C", "\xC3\x9C"}},
                    key_h);
            add_row({{"A", "A"}, {"S", "S"}, {"D", "D"}, {"F", "F"}, {"G", "G"}, {"H", "H"},
                     {"J", "J"}, {"K", "K"}, {"L", "L"}, {"\xC3\x96", "\xC3\x96"}, {"\xC3\x84", "\xC3\x84"}},
                    key_h);
            add_row({{"Y", "Y"}, {"X", "X"}, {"C", "C"}, {"V", "V"}, {"B", "B"}, {"N", "N"},
                     {"M", "M"}, {"?", "?"}, {"!", "!"}, {":", ":"}, {"-", "-"}},
                    key_h);
        } else {
            add_row({{"Q", "Q"}, {"W", "W"}, {"E", "E"}, {"R", "R"}, {"T", "T"}, {"Y", "Y"},
                     {"U", "U"}, {"I", "I"}, {"O", "O"}, {"P", "P"}, {"+", "+"}},
                    key_h);
            add_row({{"A", "A"}, {"S", "S"}, {"D", "D"}, {"F", "F"}, {"G", "G"}, {"H", "H"},
                     {"J", "J"}, {"K", "K"}, {"L", "L"}, {":", ":"}, {"\"", "\""}},
                    key_h);
            add_row({{"Z", "Z"}, {"X", "X"}, {"C", "C"}, {"V", "V"}, {"B", "B"}, {"N", "N"},
                     {"M", "M"}, {"?", "?"}, {"!", "!"}, {",", ","}, {".", "."}},
                    key_h);
        }
    } else {  // Lower
        add_row({{"1", "1"}, {"2", "2"}, {"3", "3"}, {"4", "4"}, {"5", "5"}, {"6", "6"},
                 {"7", "7"}, {"8", "8"}, {"9", "9"}, {"0", "0"}, {"/", "/"}, {"-", "-"}},
                key_h);
        if (german_layout_) {
            add_row({{"q", "q"}, {"w", "w"}, {"e", "e"}, {"r", "r"}, {"t", "t"}, {"z", "z"},
                     {"u", "u"}, {"i", "i"}, {"o", "o"}, {"p", "p"}, {"\xC3\xBC", "\xC3\xBC"}},
                    key_h);
            add_row({{"a", "a"}, {"s", "s"}, {"d", "d"}, {"f", "f"}, {"g", "g"}, {"h", "h"},
                     {"j", "j"}, {"k", "k"}, {"l", "l"}, {"\xC3\xB6", "\xC3\xB6"}, {"\xC3\xA4", "\xC3\xA4"}},
                    key_h);
            add_row({{"y", "y"}, {"x", "x"}, {"c", "c"}, {"v", "v"}, {"b", "b"}, {"n", "n"},
                     {"m", "m"}, {"\xC3\x9F", "\xC3\x9F"}, {",", ","}, {".", "."}, {"_", "_"}},
                    key_h);
        } else {
            add_row({{"q", "q"}, {"w", "w"}, {"e", "e"}, {"r", "r"}, {"t", "t"}, {"y", "y"},
                     {"u", "u"}, {"i", "i"}, {"o", "o"}, {"p", "p"}, {"=", "="}},
                    key_h);
            add_row({{"a", "a"}, {"s", "s"}, {"d", "d"}, {"f", "f"}, {"g", "g"}, {"h", "h"},
                     {"j", "j"}, {"k", "k"}, {"l", "l"}, {";", ";"}, {"'", "'"}},
                    key_h);
            add_row({{"z", "z"}, {"x", "x"}, {"c", "c"}, {"v", "v"}, {"b", "b"}, {"n", "n"},
                     {"m", "m"}, {",", ","}, {".", "."}, {"?", "?"}, {"!", "!"}},
                    key_h);
        }
    }

    const char* layer_lbl = (layer_ == VkbLayer::Lower) ? "abc->ABC" : (layer_ == VkbLayer::Upper ? "ABC->123" : "123->abc");
    add_row({{layer_lbl, "", 1.4f, kActLayer},
             {german_layout_ ? "DE" : "EN", "", 0.9f, kActLayout},
             {"Space", " ", 3.6f, kActSpace},
             {"Clear", "", 1.1f, kActClear},
             {"Del", "", 1.2f, kActBack},
             {"Cancel", "", 1.2f, kActCancel},
             {"OK / Send", "", 1.6f, kActSend}},
            44.0f * S);

    return out;
}

int VirtualKeyboard::row_count(const std::vector<VkbKeyRect>& keys) const {
    int mx = 0;
    for (const auto& k : keys) mx = std::max(mx, k.row + 1);
    return mx;
}

int VirtualKeyboard::cols_in_row(const std::vector<VkbKeyRect>& keys, int r) const {
    int count = 0;
    for (const auto& k : keys) {
        if (k.row == r) count = std::max(count, k.col + 1);
    }
    return std::max(1, count);
}

bool VirtualKeyboard::handle_input(const InputState& in, float width, float height) {
    if (!open_) return false;
    const auto keys = layout(width, height);
    const int rows = row_count(keys);
    focus_row_ = std::clamp(focus_row_, 0, std::max(0, rows - 1));
    focus_col_ = std::clamp(focus_col_, 0, cols_in_row(keys, focus_row_) - 1);

    if (in.b) {
        open_ = false;
        cancelled_ = true;
        submitted_ = false;
        return true;
    }
    if (in.plus || in.zr) {
        open_ = false;
        submitted_ = true;
        cancelled_ = false;
        return true;
    }
    if (in.x) {
        backspace_utf8();
        return true;
    }
    if (in.y) {
        append_text(" ");
        return true;
    }
    if (in.l || in.r) {
        const int delta = in.r ? 1 : 2;
        layer_ = static_cast<VkbLayer>((static_cast<int>(layer_) + delta) % 3);
        return true;
    }
    if (in.zl) {
        german_layout_ = !german_layout_;
        return true;
    }

    bool moved = false;
    const bool go_up = in.up || (in.ly > 0.65f);
    const bool go_down = in.down || (in.ly < -0.65f);
    const bool go_left = in.left || (in.lx < -0.65f);
    const bool go_right = in.right || (in.lx > 0.65f);

    if (go_up && rows > 0) {
        focus_row_ = (focus_row_ + rows - 1) % rows;
        focus_col_ = std::clamp(focus_col_, 0, cols_in_row(keys, focus_row_) - 1);
        moved = true;
    }
    if (go_down && rows > 0) {
        focus_row_ = (focus_row_ + 1) % rows;
        focus_col_ = std::clamp(focus_col_, 0, cols_in_row(keys, focus_row_) - 1);
        moved = true;
    }
    if (go_left) {
        const int cols = cols_in_row(keys, focus_row_);
        focus_col_ = (focus_col_ + cols - 1) % cols;
        moved = true;
    }
    if (go_right) {
        const int cols = cols_in_row(keys, focus_row_);
        focus_col_ = (focus_col_ + 1) % cols;
        moved = true;
    }

    if (in.a) {
        for (const auto& k : keys) {
            if (k.row == focus_row_ && k.col == focus_col_) {
                trigger_key(k);
                return true;
            }
        }
    }

    if (in.touch_down) {
        for (const auto& k : keys) {
            if (k.rect.contains(in.touch_x, in.touch_y)) {
                focus_row_ = k.row;
                focus_col_ = k.col;
                trigger_key(k);
                return true;
            }
        }
        // Tapping outside the keyboard dock cancels/dismisses
        const float S = std::clamp(height / 720.0f, 0.75f, 1.75f);
        const float dock_w = std::min(width - 56.0f * S, 1140.0f * S);
        const float dock_h = suggestions_.empty() ? 394.0f * S : 434.0f * S;
        const Rect dock{(width - dock_w) * 0.5f, height - dock_h - 14.0f * S, dock_w, dock_h};
        if (!dock.contains(in.touch_x, in.touch_y)) {
            open_ = false;
            cancelled_ = true;
            return true;
        }
        return true;
    }

    return moved;
}

void VirtualKeyboard::render(Canvas& c, const Font& font, const Theme& theme, float width, float height) const {
    if (!open_) return;
    const float S = std::clamp(height / 720.0f, 0.75f, 1.75f);

    // Dim underlying screen
    c.fill_rect(Rect{0, 0, width, height}, Color(4, 5, 7, 178));

    const float dock_w = std::min(width - 56.0f * S, 1140.0f * S);
    const float dock_h = suggestions_.empty() ? 394.0f * S : 434.0f * S;
    const Rect dock{(width - dock_w) * 0.5f, height - dock_h - 14.0f * S, dock_w, dock_h};

    // Floating modal overlay keeps subtle drop shadow per unslop-anything depth rule
    c.shadow(dock, 8.0f * S, 14.0f * S, Color(0, 0, 0, 125));
    c.fill_round_rect(dock, 8.0f * S, theme.surface);
    c.stroke_round_rect(dock, 8.0f * S, 1.5f, theme.border);

    // Top instrument header
    c.text(font, title_.empty() ? std::string("TegraNova Keyboard") : title_, dock.x + 20.0f * S, dock.y + 12.0f * S,
           13.0f * S, theme.text);
    char meta[48];
    if (sensitive_) {
        std::snprintf(meta, sizeof(meta), "%s  |  private", german_layout_ ? "DE QWERTZ" : "EN QWERTY");
    } else {
        std::snprintf(meta, sizeof(meta), "%s  |  %zu / %zu", german_layout_ ? "DE QWERTZ" : "EN QWERTY",
                      buffer_.size(), max_len_);
    }
    c.text_right(font, meta, Rect{dock.x + 20.0f * S, dock.y + 12.0f * S, dock.w - 40.0f * S, 18.0f * S}, 11.0f * S,
                 theme.muted);

    // Live text field with visible caret
    const Rect input_box{dock.x + 18.0f * S, dock.y + 38.0f * S, dock.w - 36.0f * S, 42.0f * S};
    c.fill_round_rect(input_box, 6.0f * S, theme.bg);
    c.stroke_round_rect(input_box, 6.0f * S, 1.0f, theme.accent.with_alpha(130));
    const std::string visible_text = display_text();
    std::string shown = visible_text.empty() ? std::string("|") : (visible_text + "|");
    const std::string el = font.ellipsize(shown, 15.0f * S, input_box.w - 28.0f * S);
    c.text(font, el, input_box.x + 14.0f * S, input_box.y + 11.0f * S, 15.0f * S, theme.text);

    // Keys + suggestion chips
    const auto keys = layout(width, height);
    for (const auto& k : keys) {
        const bool focused = (k.row == focus_row_ && k.col == focus_col_);
        Color bg = theme.surface_hi;
        Color fg = theme.text;
        Color border = theme.border;
        if (k.action == kActSend) {
            bg = theme.accent;
            fg = theme.on_accent;
            border = theme.accent;
        } else if (k.action == kActCancel) {
            bg = theme.danger.with_alpha(30);
            fg = theme.danger;
            border = theme.danger.with_alpha(90);
        } else if (k.is_suggestion) {
            bg = theme.bg;
            fg = theme.text;
            border = theme.border;
        } else if (k.action != kActInsert) {
            bg = theme.bg;
            fg = theme.muted;
        }
        if (focused) {
            bg = (k.action == kActSend) ? theme.accent_hi : theme.accent.with_alpha(64);
            fg = (k.action == kActSend) ? theme.on_accent : theme.text;
            border = theme.accent_hi;
        }
        const float rad = k.is_suggestion ? (5.0f * S) : (6.0f * S);
        c.fill_round_rect(k.rect, rad, bg);
        c.stroke_round_rect(k.rect, rad, focused ? 2.0f : 1.0f, border);
        c.text_center(font, k.label, k.rect, k.is_suggestion ? 11.0f * S : 14.0f * S, fg);
    }

    // High-contrast hardware control legend
    c.text_center(font,
                  "Touch / D-Pad: Type   A: Key   X: Del   Y: Space   L/R: Shift/123   ZL: DE/EN   +/ZR: Send   B: Cancel",
                  Rect{dock.x + 16.0f * S, dock.bottom() - 22.0f * S, dock.w - 32.0f * S, 16.0f * S}, 10.5f * S,
                  theme.muted);
}

}  // namespace tn
