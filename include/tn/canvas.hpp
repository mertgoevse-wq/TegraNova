// Minimal software rasterizer shared by the Switch UI and host screenshots.
//
// RGBA8, premultiplied-free source-over blending, no third-party dependency.
// The same draw calls feed the Deko3D texture upload on hardware and the PNG
// writer used for host-side visual verification.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tn {

struct Color {
    uint8_t r = 0, g = 0, b = 0, a = 255;
    constexpr Color() = default;
    constexpr Color(uint8_t rr, uint8_t gg, uint8_t bb, uint8_t aa = 255) : r(rr), g(gg), b(bb), a(aa) {}
    static constexpr Color rgb(uint32_t hex, uint8_t alpha = 255) {
        return Color(static_cast<uint8_t>((hex >> 16) & 0xFF), static_cast<uint8_t>((hex >> 8) & 0xFF),
                     static_cast<uint8_t>(hex & 0xFF), alpha);
    }
    Color with_alpha(uint8_t alpha) const { return Color(r, g, b, alpha); }
    Color mix(const Color& other, float t) const {
        const float it = 1.0f - t;
        return Color(static_cast<uint8_t>(r * it + other.r * t), static_cast<uint8_t>(g * it + other.g * t),
                     static_cast<uint8_t>(b * it + other.b * t), static_cast<uint8_t>(a * it + other.a * t));
    }
};

struct Rect {
    float x = 0, y = 0, w = 0, h = 0;
    float right() const { return x + w; }
    float bottom() const { return y + h; }
    float cx() const { return x + w * 0.5f; }
    float cy() const { return y + h * 0.5f; }
    bool contains(float px, float py) const { return px >= x && py >= y && px < x + w && py < y + h; }
    bool intersects(const Rect& o) const {
        return x < o.right() && right() > o.x && y < o.bottom() && bottom() > o.y;
    }
    Rect inset(float d) const { return Rect{x + d, y + d, w - 2 * d, h - 2 * d}; }
    Rect inset(float dx, float dy) const { return Rect{x + dx, y + dy, w - 2 * dx, h - 2 * dy}; }
    Rect offset(float dx, float dy) const { return Rect{x + dx, y + dy, w, h}; }
    Rect intersect(const Rect& o) const {
        const float x0 = x > o.x ? x : o.x;
        const float y0 = y > o.y ? y : o.y;
        const float x1 = right() < o.right() ? right() : o.right();
        const float y1 = bottom() < o.bottom() ? bottom() : o.bottom();
        return Rect{x0, y0, x1 > x0 ? x1 - x0 : 0.0f, y1 > y0 ? y1 - y0 : 0.0f};
    }
};

class Font;

class Canvas {
public:
    Canvas() = default;
    Canvas(int width, int height);

    int width() const { return width_; }
    int height() const { return height_; }
    const std::vector<uint8_t>& pixels() const { return pixels_; }
    std::vector<uint8_t>& pixels() { return pixels_; }
    void resized(int w, int h);

    void clear(Color c);
    void fill_rect(Rect r, Color c);
    void fill_round_rect(Rect r, float radius, Color c);
    void stroke_round_rect(Rect r, float radius, float thickness, Color c);
    void fill_circle(float cx, float cy, float radius, Color c);
    void fill_ring(float cx, float cy, float outer, float inner, Color c);
    void fill_ellipse(float cx, float cy, float rx, float ry, Color c);
    void line(float x0, float y0, float x1, float y1, float thickness, Color c);
    void gradient_rect(Rect r, Color top, Color bottom);
    void gradient_rect_h(Rect r, Color left, Color right);
    void shadow(Rect r, float radius, float spread, Color c);
    void fill_triangle(float x0, float y0, float x1, float y1, float x2, float y2, Color c);
    void blit(const Canvas& src, float x, float y);
    void blit(const std::vector<uint8_t>& rgba, int sw, int sh, float x, float y, float alpha = 1.0f);

    // Push a clipping rectangle; every draw is intersected until pop_clip().
    void push_clip(Rect r);
    void pop_clip();
    Rect clip() const { return clip_; }

    // Text helpers implemented in font.cpp to keep stb_truetype out of here.
    void text(const Font& font, const std::string& utf8, float x, float y, float size, Color c);
    void text_center(const Font& font, const std::string& utf8, Rect box, float size, Color c);
    void text_right(const Font& font, const std::string& utf8, Rect box, float size, Color c);

    void blend_pixel(int x, int y, Color c);
    bool write_png(const std::string& path, std::string* error = nullptr) const;
    std::vector<uint8_t> encode_jpeg(int quality = 85) const;

private:
    void blend_span(int x0, int x1, int y, Color c);
    int width_ = 0;
    int height_ = 0;
    std::vector<uint8_t> pixels_;
    Rect clip_;
    std::vector<Rect> clip_stack_;
};

}  // namespace tn
