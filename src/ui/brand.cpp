// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/ui.hpp"

#include <algorithm>
#include <cmath>

namespace tn {
namespace {

#include "brand_data.inc"

void paint_indexed(Canvas& canvas, Rect box, const uint8_t* pixels, const uint8_t* palette,
                   int width, int height) {
    const int left = static_cast<int>(std::ceil(box.x));
    const int top = static_cast<int>(std::ceil(box.y));
    const int right = static_cast<int>(std::ceil(box.right()));
    const int bottom = static_cast<int>(std::ceil(box.bottom()));
    if (left >= right || top >= bottom) return;

    const Rect clip = canvas.clip();
    const int start_x = std::max(left, static_cast<int>(std::ceil(clip.x)));
    const int start_y = std::max(top, static_cast<int>(std::ceil(clip.y)));
    const int stop_x = std::min(right, static_cast<int>(std::ceil(clip.right())));
    const int stop_y = std::min(bottom, static_cast<int>(std::ceil(clip.bottom())));
    for (int y = start_y; y < stop_y; ++y) {
        const auto* row = pixels + ((y - top) * height / (bottom - top)) * width;
        for (int x = start_x; x < stop_x; ++x) {
            const auto* rgb = palette + row[(x - left) * width / (right - left)] * 3;
            canvas.blend_pixel(x, y, Color(rgb[0], rgb[1], rgb[2]));
        }
    }
}

}  // namespace

void paint_brand_mark(Canvas& canvas, Rect box) {
    paint_indexed(canvas, box, kMarkPixels, kMarkPalette, kMarkWidth, kMarkHeight);
}

void paint_chat_background(Canvas& canvas, Rect box) {
    paint_indexed(canvas, box, kChatPixels, kChatPalette, kChatWidth, kChatHeight);
}

}  // namespace tn
