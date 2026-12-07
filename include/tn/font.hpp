// TrueType text rendering via stb_truetype, with a rasterized glyph cache.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "tn/canvas.hpp"
#include "tn/status.hpp"

namespace tn {

class Font {
public:
    Font() = default;
    ~Font();
    Font(const Font&) = delete;
    Font& operator=(const Font&) = delete;
    Font(Font&& other) noexcept;
    Font& operator=(Font&& other) noexcept;

    // The data must outlive the Font (the embedded font array is static).
    static Result<Font> from_memory(const unsigned char* data, size_t size);

    bool valid() const { return info_ != nullptr; }
    float ascent(float size) const;
    float descent(float size) const;
    float line_height(float size) const;
    float measure(const std::string& utf8, float size) const;
    // Draws with (x, y) at the top-left of the line box.
    void draw(Canvas& canvas, const std::string& utf8, float x, float y, float size, Color color) const;
    std::string ellipsize(const std::string& utf8, float size, float max_width) const;
    std::vector<std::string> wrap(const std::string& utf8, float size, float max_width) const;

private:
    struct Glyph {
        int w = 0;
        int h = 0;
        int xoff = 0;
        int yoff = 0;
        float advance = 0.0f;
        std::vector<uint8_t> bitmap;
    };
    const Glyph* glyph(uint32_t codepoint, float size) const;
    void destroy();

    void* info_ = nullptr;  // stbtt_fontinfo*
    const unsigned char* data_ = nullptr;
    size_t size_ = 0;
    mutable std::unordered_map<uint64_t, Glyph> cache_;
};

const unsigned char* embedded_font_data();
size_t embedded_font_size();

// UTF-8 helpers shared with the UI text stack.
std::vector<uint32_t> utf8_decode(const std::string& text);
size_t utf8_codepoint_count(const std::string& text);
std::string utf8_encode(uint32_t codepoint);

}  // namespace tn
