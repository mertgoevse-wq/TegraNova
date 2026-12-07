// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/font.hpp"

#include <cmath>
#include <cstring>
#include <new>

#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#if defined(__GNUC__)
// The single-header library exposes many static helpers we do not use; do not
// let vendored noise hide warnings from our own code.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "stb_truetype.h"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace tn {

std::vector<uint32_t> utf8_decode(const std::string& text) {
    std::vector<uint32_t> out;
    out.reserve(text.size());
    size_t i = 0;
    while (i < text.size()) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        uint32_t cp = 0xFFFD;
        size_t len = 1;
        if (c < 0x80) {
            cp = c;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < text.size()) {
            cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3F);
            len = 2;
        } else if ((c & 0xF0) == 0xE0 && i + 2 < text.size()) {
            cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(text[i + 2]) & 0x3F);
            len = 3;
        } else if ((c & 0xF8) == 0xF0 && i + 3 < text.size()) {
            cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
                 ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
                 (static_cast<unsigned char>(text[i + 3]) & 0x3F);
            len = 4;
        }
        out.push_back(cp);
        i += len;
    }
    return out;
}

size_t utf8_codepoint_count(const std::string& text) { return utf8_decode(text).size(); }

std::string utf8_encode(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

Font::~Font() { destroy(); }

void Font::destroy() {
    delete static_cast<stbtt_fontinfo*>(info_);
    info_ = nullptr;
    cache_.clear();
}

Font::Font(Font&& other) noexcept
    : info_(other.info_), data_(other.data_), size_(other.size_), cache_(std::move(other.cache_)) {
    other.info_ = nullptr;
    other.cache_.clear();
}

Font& Font::operator=(Font&& other) noexcept {
    if (this == &other) return *this;
    destroy();
    info_ = other.info_;
    data_ = other.data_;
    size_ = other.size_;
    cache_ = std::move(other.cache_);
    other.info_ = nullptr;
    other.cache_.clear();
    return *this;
}

Result<Font> Font::from_memory(const unsigned char* data, size_t size) {
    if (!data || size < 12) return Result<Font>::failure(Code::ParseError, "font data is empty");
    auto* info = new (std::nothrow) stbtt_fontinfo();
    if (!info) return Result<Font>::failure(Code::Exhausted, "out of memory for font");
    const int offset = stbtt_GetFontOffsetForIndex(data, 0);
    if (offset < 0 || !stbtt_InitFont(info, data, offset)) {
        delete info;
        return Result<Font>::failure(Code::ParseError, "not a supported TrueType font");
    }
    Font font;
    font.info_ = info;
    font.data_ = data;
    font.size_ = size;
    return Result<Font>::success(std::move(font));
}

float Font::ascent(float size) const {
    auto* info = static_cast<stbtt_fontinfo*>(info_);
    if (!info) return size * 0.8f;
    int ascent = 0, descent = 0, line_gap = 0;
    stbtt_GetFontVMetrics(info, &ascent, &descent, &line_gap);
    return stbtt_ScaleForPixelHeight(info, size) * static_cast<float>(ascent);
}

float Font::descent(float size) const {
    auto* info = static_cast<stbtt_fontinfo*>(info_);
    if (!info) return size * 0.2f;
    int ascent = 0, descent = 0, line_gap = 0;
    stbtt_GetFontVMetrics(info, &ascent, &descent, &line_gap);
    return stbtt_ScaleForPixelHeight(info, size) * static_cast<float>(-descent);
}

float Font::line_height(float size) const {
    auto* info = static_cast<stbtt_fontinfo*>(info_);
    if (!info) return size * 1.2f;
    int ascent = 0, descent = 0, line_gap = 0;
    stbtt_GetFontVMetrics(info, &ascent, &descent, &line_gap);
    return stbtt_ScaleForPixelHeight(info, size) * static_cast<float>(ascent - descent + line_gap);
}

const Font::Glyph* Font::glyph(uint32_t cp, float size) const {
    auto* info = static_cast<stbtt_fontinfo*>(info_);
    if (!info) return nullptr;
    const uint32_t key_size = static_cast<uint32_t>(size * 4.0f + 0.5f);
    const uint64_t key = (static_cast<uint64_t>(key_size) << 32) | cp;
    auto it = cache_.find(key);
    if (it != cache_.end()) return &it->second;
    const float px = static_cast<float>(key_size) * 0.25f;
    const int glyph_index = stbtt_FindGlyphIndex(info, static_cast<int>(cp));
    if (glyph_index == 0 && cp != ' ') return nullptr;
    const float scale = stbtt_ScaleForPixelHeight(info, px);
    int advance = 0, lsb = 0;
    stbtt_GetGlyphHMetrics(info, glyph_index, &advance, &lsb);
    Glyph g;
    g.advance = static_cast<float>(advance) * scale;
    int x0 = 0, y0 = 0, x1 = 0, y1 = 0;
    stbtt_GetGlyphBitmapBox(info, glyph_index, scale, scale, &x0, &y0, &x1, &y1);
    g.w = x1 - x0;
    g.h = y1 - y0;
    g.xoff = x0;
    g.yoff = y0;
    if (g.w > 0 && g.h > 0) {
        g.bitmap.assign(static_cast<size_t>(g.w) * static_cast<size_t>(g.h), 0);
        stbtt_MakeGlyphBitmap(info, g.bitmap.data(), g.w, g.h, g.w, scale, scale, glyph_index);
    }
    auto res = cache_.emplace(key, std::move(g));
    return &res.first->second;
}

float Font::measure(const std::string& utf8, float size) const {
    const auto cps = utf8_decode(utf8);
    float width = 0.0f;
    for (uint32_t cp : cps) {
        if (cp == '\n') continue;
        const Glyph* g = glyph(cp, size);
        width += g ? g->advance : size * 0.3f;
    }
    return width;
}

void Font::draw(Canvas& canvas, const std::string& utf8, float x, float y, float size, Color color) const {
    if (!info_) return;
    const auto cps = utf8_decode(utf8);
    const float baseline = y + ascent(size);
    float pen = x;
    for (uint32_t cp : cps) {
        const Glyph* g = glyph(cp, size);
        if (!g) {
            pen += size * 0.3f;
            continue;
        }
        for (int gy = 0; gy < g->h; ++gy) {
            const int dest_y = static_cast<int>(std::floor(baseline + static_cast<float>(g->yoff + gy)));
            for (int gx = 0; gx < g->w; ++gx) {
                const uint8_t a = g->bitmap[static_cast<size_t>(gy) * static_cast<size_t>(g->w) +
                                            static_cast<size_t>(gx)];
                if (a == 0) continue;
                const int dest_x = static_cast<int>(std::floor(pen + static_cast<float>(g->xoff + gx)));
                canvas.blend_pixel(dest_x, dest_y,
                                   color.with_alpha(static_cast<uint8_t>(static_cast<uint32_t>(color.a) * a / 255)));
            }
        }
        pen += g->advance;
    }
}

std::string Font::ellipsize(const std::string& utf8, float size, float max_width) const {
    if (measure(utf8, size) <= max_width) return utf8;
    const auto cps = utf8_decode(utf8);
    std::string out;
    float width = 0.0f;
    const float ellipsis_w = measure("\xE2\x80\xA6", size);
    for (uint32_t cp : cps) {
        const Glyph* g = glyph(cp, size);
        const float adv = g ? g->advance : size * 0.3f;
        if (width + adv + ellipsis_w > max_width) break;
        out += utf8_encode(cp);
        width += adv;
    }
    return out + "\xE2\x80\xA6";
}

std::vector<std::string> Font::wrap(const std::string& utf8, float size, float max_width) const {
    std::vector<std::string> lines;
    std::string line;
    std::string word;
    auto flush_word = [&]() {
        if (word.empty()) return;
        const float w = measure(word, size);
        const float lw = measure(line, size);
        if (!line.empty() && lw + measure(" ", size) + w > max_width) {
            lines.push_back(line);
            line.clear();
        }
        if (!line.empty()) line += " ";
        line += word;
        word.clear();
    };
    const auto cps = utf8_decode(utf8);
    for (uint32_t cp : cps) {
        if (cp == '\n') {
            flush_word();
            lines.push_back(line);
            line.clear();
            continue;
        }
        if (cp == ' ') {
            flush_word();
            continue;
        }
        word += utf8_encode(cp);
    }
    flush_word();
    if (!line.empty()) lines.push_back(line);
    return lines;
}

}  // namespace tn
