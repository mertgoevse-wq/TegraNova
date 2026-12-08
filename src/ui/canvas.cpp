// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/canvas.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"

#include "tn/font.hpp"

namespace tn {
namespace {

inline uint8_t clamp8(float v) { return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

inline float sd_round_box(float px, float py, float cx, float cy, float hw, float hh, float r) {
    const float qx = std::fabs(px - cx) - (hw - r);
    const float qy = std::fabs(py - cy) - (hh - r);
    const float ax = qx > 0 ? qx : 0.0f;
    const float ay = qy > 0 ? qy : 0.0f;
    return std::sqrt(ax * ax + ay * ay) + std::min(std::max(qx, qy), 0.0f) - r;
}

void png_write_callback(void* context, void* data, int size) {
    auto* out = static_cast<std::vector<uint8_t>*>(context);
    const uint8_t* bytes = static_cast<const uint8_t*>(data);
    out->insert(out->end(), bytes, bytes + size);
}

}  // namespace

Canvas::Canvas(int width, int height) : width_(width > 0 ? width : 1), height_(height > 0 ? height : 1) {
    pixels_.assign(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 4, 0);
    clip_ = Rect{0, 0, static_cast<float>(width_), static_cast<float>(height_)};
}

void Canvas::resized(int w, int h) {
    width_ = w > 0 ? w : 1;
    height_ = h > 0 ? h : 1;
    pixels_.assign(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 4, 0);
    clip_ = Rect{0, 0, static_cast<float>(width_), static_cast<float>(height_)};
    clip_stack_.clear();
}

void Canvas::clear(Color c) {
    for (int y = 0; y < height_; ++y) {
        uint8_t* row = pixels_.data() + static_cast<size_t>(y) * static_cast<size_t>(width_) * 4;
        for (int x = 0; x < width_; ++x) {
            row[x * 4 + 0] = c.r;
            row[x * 4 + 1] = c.g;
            row[x * 4 + 2] = c.b;
            row[x * 4 + 3] = 255;
        }
    }
}

void Canvas::blend_pixel(int x, int y, Color c) {
    if (c.a == 0) return;
    if (x < static_cast<int>(clip_.x) || y < static_cast<int>(clip_.y) || x >= static_cast<int>(clip_.right()) ||
        y >= static_cast<int>(clip_.bottom()))
        return;
    if (x < 0 || y < 0 || x >= width_ || y >= height_) return;
    uint8_t* p = pixels_.data() + (static_cast<size_t>(y) * static_cast<size_t>(width_) + static_cast<size_t>(x)) * 4;
    const uint32_t a = c.a;
    const uint32_t ia = 255 - a;
    p[0] = static_cast<uint8_t>((c.r * a + p[0] * ia + 127) / 255);
    p[1] = static_cast<uint8_t>((c.g * a + p[1] * ia + 127) / 255);
    p[2] = static_cast<uint8_t>((c.b * a + p[2] * ia + 127) / 255);
    p[3] = 255;
}

void Canvas::blend_span(int x0, int x1, int y, Color c) {
    if (x0 < x1) line(static_cast<float>(x0), static_cast<float>(y) + 0.5f, static_cast<float>(x1),
                      static_cast<float>(y) + 0.5f, 1.0f, c);
}

void Canvas::fill_rect(Rect r, Color c) {
    if (c.a == 0) return;
    const Rect area = r.intersect(clip_);
    if (area.w <= 0 || area.h <= 0) return;
    const int x0 = static_cast<int>(std::floor(area.x));
    const int y0 = static_cast<int>(std::floor(area.y));
    const int x1 = static_cast<int>(std::ceil(area.right()));
    const int y1 = static_cast<int>(std::ceil(area.bottom()));
    for (int y = y0; y < y1; ++y) {
        if (y < 0 || y >= height_) continue;
        uint8_t* row = pixels_.data() + static_cast<size_t>(y) * static_cast<size_t>(width_) * 4;
        for (int x = std::max(0, x0); x < std::min(width_, x1); ++x) {
            const uint8_t* p = row + x * 4;
            row[x * 4 + 0] = static_cast<uint8_t>((c.r * c.a + p[0] * (255 - c.a) + 127) / 255);
            row[x * 4 + 1] = static_cast<uint8_t>((c.g * c.a + p[1] * (255 - c.a) + 127) / 255);
            row[x * 4 + 2] = static_cast<uint8_t>((c.b * c.a + p[2] * (255 - c.a) + 127) / 255);
            row[x * 4 + 3] = 255;
        }
    }
}

void Canvas::fill_round_rect(Rect r, float radius, Color c) {
    if (c.a == 0 || r.w <= 0 || r.h <= 0) return;
    const float max_r = std::min(r.w, r.h) * 0.5f;
    const float rad = std::min(std::max(radius, 0.0f), max_r);
    const Rect area = r.intersect(clip_);
    if (area.w <= 0 || area.h <= 0) return;
    const int x0 = static_cast<int>(std::floor(area.x));
    const int y0 = static_cast<int>(std::floor(area.y));
    const int x1 = static_cast<int>(std::ceil(area.right()));
    const int y1 = static_cast<int>(std::ceil(area.bottom()));
    for (int y = y0; y < y1; ++y) {
        if (y < 0 || y >= height_) continue;
        for (int x = std::max(0, x0); x < std::min(width_, x1); ++x) {
            const float d = sd_round_box(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f, r.cx(), r.cy(),
                                         r.w * 0.5f, r.h * 0.5f, rad);
            const float coverage = std::clamp(0.5f - d, 0.0f, 1.0f);
            if (coverage <= 0.0f) continue;
            blend_pixel(x, y, c.with_alpha(static_cast<uint8_t>(c.a * coverage)));
        }
    }
}

void Canvas::stroke_round_rect(Rect r, float radius, float thickness, Color c) {
    if (c.a == 0 || r.w <= 0 || r.h <= 0 || thickness <= 0) return;
    const float max_r = std::min(r.w, r.h) * 0.5f;
    const float rad = std::min(std::max(radius, 0.0f), max_r);
    const Rect area = r.inset(-thickness - 1.0f).intersect(clip_);
    const int x0 = static_cast<int>(std::floor(area.x));
    const int y0 = static_cast<int>(std::floor(area.y));
    const int x1 = static_cast<int>(std::ceil(area.right()));
    const int y1 = static_cast<int>(std::ceil(area.bottom()));
    for (int y = y0; y < y1; ++y) {
        if (y < 0 || y >= height_) continue;
        for (int x = std::max(0, x0); x < std::min(width_, x1); ++x) {
            const float d = sd_round_box(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f, r.cx(), r.cy(),
                                         r.w * 0.5f, r.h * 0.5f, rad);
            const float edge = std::fabs(d) - thickness * 0.5f;
            const float coverage = std::clamp(0.5f - edge, 0.0f, 1.0f);
            if (coverage <= 0.0f) continue;
            blend_pixel(x, y, c.with_alpha(static_cast<uint8_t>(c.a * coverage)));
        }
    }
}

void Canvas::fill_circle(float cx, float cy, float radius, Color c) {
    fill_ellipse(cx, cy, radius, radius, c);
}

void Canvas::fill_ellipse(float cx, float cy, float rx, float ry, Color c) {
    if (c.a == 0 || rx <= 0 || ry <= 0) return;
    const Rect area =
        Rect{cx - rx - 1, cy - ry - 1, 2 * rx + 2, 2 * ry + 2}.intersect(clip_);
    for (int y = static_cast<int>(std::floor(area.y)); y < static_cast<int>(std::ceil(area.bottom())); ++y) {
        if (y < 0 || y >= height_) continue;
        for (int x = static_cast<int>(std::floor(area.x)); x < static_cast<int>(std::ceil(area.right())); ++x) {
            if (x < 0 || x >= width_) continue;
            const float dx = (static_cast<float>(x) + 0.5f - cx) / rx;
            const float dy = (static_cast<float>(y) + 0.5f - cy) / ry;
            const float d = std::sqrt(dx * dx + dy * dy);
            const float coverage = std::clamp((1.0f - d) * std::min(rx, ry), 0.0f, 1.0f);
            if (coverage <= 0) continue;
            blend_pixel(x, y, c.with_alpha(static_cast<uint8_t>(c.a * coverage)));
        }
    }
}

void Canvas::fill_ring(float cx, float cy, float outer, float inner, Color c) {
    const Rect area = Rect{cx - outer - 1, cy - outer - 1, 2 * outer + 2, 2 * outer + 2}.intersect(clip_);
    for (int y = static_cast<int>(std::floor(area.y)); y < static_cast<int>(std::ceil(area.bottom())); ++y) {
        if (y < 0 || y >= height_) continue;
        for (int x = static_cast<int>(std::floor(area.x)); x < static_cast<int>(std::ceil(area.right())); ++x) {
            if (x < 0 || x >= width_) continue;
            const float dx = static_cast<float>(x) + 0.5f - cx;
            const float dy = static_cast<float>(y) + 0.5f - cy;
            const float d = std::sqrt(dx * dx + dy * dy);
            const float mid = (outer + inner) * 0.5f;
            const float half = (outer - inner) * 0.5f;
            const float coverage = std::clamp(0.5f - (std::fabs(d - mid) - half), 0.0f, 1.0f);
            if (coverage <= 0) continue;
            blend_pixel(x, y, c.with_alpha(static_cast<uint8_t>(c.a * coverage)));
        }
    }
}

void Canvas::line(float x0, float y0, float x1, float y1, float thickness, Color c) {
    if (c.a == 0) return;
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float len = std::sqrt(dx * dx + dy * dy);
    const float half = std::max(thickness, 0.5f) * 0.5f;
    if (len < 0.0001f) {
        fill_circle(x0, y0, half, c);
        return;
    }
    const Rect area = Rect{std::min(x0, x1) - half - 1, std::min(y0, y1) - half - 1, std::fabs(dx) + 2 * half + 2,
                           std::fabs(dy) + 2 * half + 2}
                          .intersect(clip_);
    const float nx = dx / len;
    const float ny = dy / len;
    for (int y = static_cast<int>(std::floor(area.y)); y < static_cast<int>(std::ceil(area.bottom())); ++y) {
        if (y < 0 || y >= height_) continue;
        for (int x = static_cast<int>(std::floor(area.x)); x < static_cast<int>(std::ceil(area.right())); ++x) {
            if (x < 0 || x >= width_) continue;
            const float px = static_cast<float>(x) + 0.5f - x0;
            const float py = static_cast<float>(y) + 0.5f - y0;
            const float t = std::clamp(px * nx + py * ny, 0.0f, len);
            const float ex = px - nx * t;
            const float ey = py - ny * t;
            const float d = std::sqrt(ex * ex + ey * ey);
            const float coverage = std::clamp(half - d + 0.5f, 0.0f, 1.0f);
            if (coverage <= 0) continue;
            blend_pixel(x, y, c.with_alpha(static_cast<uint8_t>(c.a * coverage)));
        }
    }
}

void Canvas::gradient_rect(Rect r, Color top, Color bottom) {
    const Rect area = r.intersect(clip_);
    if (area.w <= 0 || area.h <= 0) return;
    const float inv_h = 1.0f / std::max(1.0f, r.h);
    for (int y = static_cast<int>(std::floor(area.y)); y < static_cast<int>(std::ceil(area.bottom())); ++y) {
        if (y < 0 || y >= height_) continue;
        const float t = std::clamp((static_cast<float>(y) + 0.5f - r.y) * inv_h, 0.0f, 1.0f);
        const Color c = top.mix(bottom, t);
        uint8_t* row = pixels_.data() + static_cast<size_t>(y) * static_cast<size_t>(width_) * 4;
        const int x0 = std::max(0, static_cast<int>(std::floor(area.x)));
        const int x1 = std::min(width_, static_cast<int>(std::ceil(area.right())));
        for (int x = x0; x < x1; ++x) {
            uint8_t* p = row + x * 4;
            p[0] = static_cast<uint8_t>((c.r * c.a + p[0] * (255 - c.a) + 127) / 255);
            p[1] = static_cast<uint8_t>((c.g * c.a + p[1] * (255 - c.a) + 127) / 255);
            p[2] = static_cast<uint8_t>((c.b * c.a + p[2] * (255 - c.a) + 127) / 255);
            p[3] = 255;
        }
    }
}

void Canvas::gradient_rect_h(Rect r, Color left, Color right) {
    const Rect area = r.intersect(clip_);
    if (area.w <= 0 || area.h <= 0) return;
    const float inv_w = 1.0f / std::max(1.0f, r.w);
    for (int y = static_cast<int>(std::floor(area.y)); y < static_cast<int>(std::ceil(area.bottom())); ++y) {
        if (y < 0 || y >= height_) continue;
        for (int x = static_cast<int>(std::floor(area.x)); x < static_cast<int>(std::ceil(area.right())); ++x) {
            if (x < 0 || x >= width_) continue;
            const float t = std::clamp((static_cast<float>(x) + 0.5f - r.x) * inv_w, 0.0f, 1.0f);
            blend_pixel(x, y, left.mix(right, t));
        }
    }
}

void Canvas::shadow(Rect r, float radius, float spread, Color c) {
    const int steps = std::max(2, static_cast<int>(spread / 2.0f));
    for (int i = steps; i >= 1; --i) {
        const float t = static_cast<float>(i) / static_cast<float>(steps);
        const Rect rr = r.inset(-spread * t);
        const Color cc = c.with_alpha(static_cast<uint8_t>(c.a * (1.0f - t) * 0.5f));
        fill_round_rect(rr, radius + spread * t, cc);
    }
}

void Canvas::fill_triangle(float x0, float y0, float x1, float y1, float x2, float y2, Color c) {
    const float minx = std::min({x0, x1, x2});
    const float maxx = std::max({x0, x1, x2});
    const float miny = std::min({y0, y1, y2});
    const float maxy = std::max({y0, y1, y2});
    const Rect area = Rect{minx, miny, maxx - minx, maxy - miny}.intersect(clip_);
    auto edge = [](float ax, float ay, float bx, float by, float px, float py) {
        return (bx - ax) * (py - ay) - (by - ay) * (px - ax);
    };
    for (int y = static_cast<int>(std::floor(area.y)); y < static_cast<int>(std::ceil(area.bottom())); ++y) {
        if (y < 0 || y >= height_) continue;
        for (int x = static_cast<int>(std::floor(area.x)); x < static_cast<int>(std::ceil(area.right())); ++x) {
            if (x < 0 || x >= width_) continue;
            const float px = static_cast<float>(x) + 0.5f;
            const float py = static_cast<float>(y) + 0.5f;
            const float w0 = edge(x0, y0, x1, y1, px, py);
            const float w1 = edge(x1, y1, x2, y2, px, py);
            const float w2 = edge(x2, y2, x0, y0, px, py);
            if ((w0 >= 0 && w1 >= 0 && w2 >= 0) || (w0 <= 0 && w1 <= 0 && w2 <= 0)) blend_pixel(x, y, c);
        }
    }
}

void Canvas::blit(const Canvas& src, float x, float y) {
    blit(src.pixels(), src.width(), src.height(), x, y, 1.0f);
}

void Canvas::blit(const std::vector<uint8_t>& rgba, int sw, int sh, float x, float y, float alpha) {
    const int ox = static_cast<int>(x);
    const int oy = static_cast<int>(y);
    const Rect area = Rect{static_cast<float>(ox), static_cast<float>(oy), static_cast<float>(sw), static_cast<float>(sh)}
                          .intersect(clip_);
    for (int yy = static_cast<int>(area.y); yy < static_cast<int>(area.bottom()); ++yy) {
        for (int xx = static_cast<int>(area.x); xx < static_cast<int>(area.right()); ++xx) {
            const int sx = xx - ox;
            const int sy = yy - oy;
            if (sx < 0 || sy < 0 || sx >= sw || sy >= sh) continue;
            const uint8_t* p = rgba.data() + (static_cast<size_t>(sy) * static_cast<size_t>(sw) + static_cast<size_t>(sx)) * 4;
            const uint8_t a = static_cast<uint8_t>(p[3] * alpha);
            blend_pixel(xx, yy, Color(p[0], p[1], p[2], a));
        }
    }
}

void Canvas::push_clip(Rect r) {
    clip_stack_.push_back(clip_);
    clip_ = clip_.intersect(r);
}

void Canvas::pop_clip() {
    if (clip_stack_.empty()) return;
    clip_ = clip_stack_.back();
    clip_stack_.pop_back();
}

void Canvas::text(const Font& font, const std::string& utf8, float x, float y, float size, Color c) {
    font.draw(*this, utf8, x, y, size, c);
}

void Canvas::text_center(const Font& font, const std::string& utf8, Rect box, float size, Color c) {
    const float w = font.measure(utf8, size);
    font.draw(*this, utf8, box.x + (box.w - w) * 0.5f, box.y + (box.h - font.line_height(size)) * 0.5f, size, c);
}

void Canvas::text_right(const Font& font, const std::string& utf8, Rect box, float size, Color c) {
    const float w = font.measure(utf8, size);
    font.draw(*this, utf8, box.right() - w, box.y + (box.h - font.line_height(size)) * 0.5f, size, c);
}

bool Canvas::write_png(const std::string& path, std::string* error) const {
    std::vector<uint8_t> png;
    // stb compresses with its own deflate; the callback collects the bytes so
    // the console build does not need stdio inside the encoder.
    if (!stbi_write_png_to_func(png_write_callback, &png, width_, height_, 4, pixels_.data(), width_ * 4)) {
        if (error) *error = "png encoding failed";
        return false;
    }
    std::FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        if (error) *error = "cannot open " + path + " for writing";
        return false;
    }
    const size_t written = std::fwrite(png.data(), 1, png.size(), fp);
    std::fclose(fp);
    if (written != png.size()) {
        if (error) *error = "short write to " + path;
        return false;
    }
    return true;
}

std::vector<uint8_t> Canvas::encode_jpeg(int quality) const {
    std::vector<uint8_t> jpg;
    if (width_ <= 0 || height_ <= 0 || pixels_.empty()) return jpg;
    const int q = std::clamp(quality, 1, 100);
    std::vector<uint8_t> rgb(static_cast<size_t>(width_) * static_cast<size_t>(height_) * 3);
    const size_t total = static_cast<size_t>(width_) * static_cast<size_t>(height_);
    for (size_t i = 0; i < total; ++i) {
        rgb[i * 3 + 0] = pixels_[i * 4 + 0];
        rgb[i * 3 + 1] = pixels_[i * 4 + 1];
        rgb[i * 3 + 2] = pixels_[i * 4 + 2];
    }
    stbi_write_jpg_to_func(png_write_callback, &jpg, width_, height_, 3, rgb.data(), q);
    return jpg;
}

}  // namespace tn
