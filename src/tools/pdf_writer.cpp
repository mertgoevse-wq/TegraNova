// Pure-C++17 PDF 1.4 writer with Markdown layout, inline styles, code blocks,
// German/European WinAnsi encoding and exact byte-offset xref generation.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/pdf.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "tn/fs.hpp"

namespace tn {
namespace {

constexpr float kPageW = 595.0f;
constexpr float kPageH = 842.0f;
constexpr float kMarginX = 50.0f;
constexpr float kMarginTop = 55.0f;
constexpr float kMarginBottom = 55.0f;
constexpr float kContentW = kPageW - 2.0f * kMarginX;

enum class PdfFontId { Regular = 1, Bold = 2, Mono = 3 };

struct ColorRgb {
    float r = 0.10f;
    float g = 0.12f;
    float b = 0.16f;
};

struct StyledSpan {
    std::string text;
    PdfFontId font = PdfFontId::Regular;
};

std::string fmt_num(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", static_cast<double>(v));
    std::string s(buf);
    while (s.size() > 1 && s.back() == '0') s.pop_back();
    if (!s.empty() && s.back() == '.') s.pop_back();
    return s;
}

std::vector<uint32_t> decode_utf8(const std::string& utf8) {
    std::vector<uint32_t> out;
    out.reserve(utf8.size());
    size_t i = 0;
    while (i < utf8.size()) {
        const unsigned char c = static_cast<unsigned char>(utf8[i]);
        if (c < 0x80) {
            out.push_back(c);
            ++i;
        } else if ((c & 0xE0u) == 0xC0u && i + 1 < utf8.size()) {
            const unsigned char c1 = static_cast<unsigned char>(utf8[i + 1]);
            if ((c1 & 0xC0u) == 0x80u) {
                out.push_back(((c & 0x1Fu) << 6) | (c1 & 0x3Fu));
                i += 2;
            } else {
                out.push_back('?');
                ++i;
            }
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < utf8.size()) {
            const unsigned char c1 = static_cast<unsigned char>(utf8[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(utf8[i + 2]);
            if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
                out.push_back(((c & 0x0Fu) << 12) | ((c1 & 0x3Fu) << 6) | (c2 & 0x3Fu));
                i += 3;
            } else {
                out.push_back('?');
                ++i;
            }
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < utf8.size()) {
            const unsigned char c1 = static_cast<unsigned char>(utf8[i + 1]);
            const unsigned char c2 = static_cast<unsigned char>(utf8[i + 2]);
            const unsigned char c3 = static_cast<unsigned char>(utf8[i + 3]);
            if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
                out.push_back(((c & 0x07u) << 18) | ((c1 & 0x3Fu) << 12) | ((c2 & 0x3Fu) << 6) | (c3 & 0x3Fu));
                i += 4;
            } else {
                out.push_back('?');
                ++i;
            }
        } else {
            out.push_back('?');
            ++i;
        }
    }
    return out;
}

unsigned char unicode_to_winansi(uint32_t cp) {
    if (cp >= 0x20 && cp <= 0x7E) return static_cast<unsigned char>(cp);
    if (cp >= 0xA0 && cp <= 0xFF) return static_cast<unsigned char>(cp);
    switch (cp) {
        case 0x20AC: return 0x80;  // Euro sign
        case 0x201A: return 0x82;
        case 0x0192: return 0x83;
        case 0x201E: return 0x84;
        case 0x2026: return 0x85;  // Ellipsis
        case 0x2020: return 0x86;
        case 0x2021: return 0x87;
        case 0x02C6: return 0x88;
        case 0x2030: return 0x89;
        case 0x0160: return 0x8A;
        case 0x2039: return 0x8B;
        case 0x0152: return 0x8C;
        case 0x017D: return 0x8E;
        case 0x2018: return 0x91;
        case 0x2019: return 0x92;
        case 0x201C: return 0x93;
        case 0x201D: return 0x94;
        case 0x2022: return 0x95;  // Bullet
        case 0x2013: return 0x96;  // En dash
        case 0x2014: return 0x97;  // Em dash
        case 0x02DC: return 0x98;
        case 0x2122: return 0x99;  // Trademark
        case 0x0161: return 0x9A;
        case 0x203A: return 0x9B;
        case 0x0153: return 0x9C;
        case 0x017E: return 0x9E;
        case 0x0178: return 0x9F;
        case '\t': return ' ';
        default: return '?';
    }
}

std::string pdf_escape_winansi(const std::string& utf8) {
    const auto cps = decode_utf8(utf8);
    std::string out;
    out.reserve(cps.size() + 8);
    for (uint32_t cp : cps) {
        if (cp == '\t') {
            out += "    ";
            continue;
        }
        if (cp == '\r' || cp == '\n') continue;
        const unsigned char b = unicode_to_winansi(cp);
        if (b == '(' || b == ')' || b == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(b));
        } else if (b >= 0x20 && b <= 0x7E) {
            out.push_back(static_cast<char>(b));
        } else {
            char oct[8];
            std::snprintf(oct, sizeof(oct), "\\%03o", static_cast<unsigned>(b));
            out += oct;
        }
    }
    return out;
}

float char_width_em(uint32_t cp, PdfFontId font) {
    if (font == PdfFontId::Mono) return 0.60f;
    const float bold_scale = font == PdfFontId::Bold ? 1.07f : 1.0f;
    if (cp == ' ') return 0.28f * bold_scale;
    if (cp == 'i' || cp == 'l' || cp == 'I' || cp == 'j' || cp == 't' || cp == 'f' || cp == '.' || cp == ',' ||
        cp == ':' || cp == ';' || cp == '!' || cp == '|' || cp == '\'' || cp == '`') {
        return 0.28f * bold_scale;
    }
    if (cp == 'm' || cp == 'w' || cp == 'M' || cp == 'W' || cp == '@' || cp == '%' || cp == '&') {
        return 0.80f * bold_scale;
    }
    if (cp >= 'A' && cp <= 'Z') return 0.64f * bold_scale;
    if (cp >= '0' && cp <= '9') return 0.56f * bold_scale;
    return 0.52f * bold_scale;
}

float measure_text_pt(const std::string& utf8, PdfFontId font, float size) {
    const auto cps = decode_utf8(utf8);
    float total = 0.0f;
    for (uint32_t cp : cps) {
        total += (cp == '\t' ? 4.0f * char_width_em(' ', font) : char_width_em(cp, font)) * size;
    }
    return total;
}

std::vector<std::string> wrap_text_pt(const std::string& utf8, PdfFontId font, float size, float max_w) {
    std::vector<std::string> lines;
    if (utf8.empty()) {
        lines.emplace_back();
        return lines;
    }
    // Split preserving spaces as word boundaries.
    std::vector<std::string> words;
    size_t i = 0;
    while (i < utf8.size()) {
        while (i < utf8.size() && utf8[i] == ' ') ++i;
        if (i >= utf8.size()) break;
        const size_t start = i;
        while (i < utf8.size() && utf8[i] != ' ') ++i;
        words.push_back(utf8.substr(start, i - start));
    }
    if (words.empty()) {
        lines.emplace_back();
        return lines;
    }

    std::string current;
    for (const auto& w : words) {
        const std::string candidate = current.empty() ? w : current + " " + w;
        if (measure_text_pt(candidate, font, size) <= max_w) {
            current = candidate;
            continue;
        }
        if (!current.empty()) {
            lines.push_back(std::move(current));
            current.clear();
        }
        if (measure_text_pt(w, font, size) <= max_w) {
            current = w;
            continue;
        }
        // Hard-break an overly long token by UTF-8 codepoint boundaries.
        const auto cps = decode_utf8(w);
        std::string chunk;
        float chunk_w = 0.0f;
        for (uint32_t cp : cps) {
            std::string encoded;
            if (cp < 0x80) {
                encoded.push_back(static_cast<char>(cp));
            } else if (cp < 0x800) {
                encoded.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                encoded.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else if (cp < 0x10000) {
                encoded.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                encoded.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                encoded.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            } else {
                encoded.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                encoded.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                encoded.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                encoded.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            const float cw = char_width_em(cp, font) * size;
            if (!chunk.empty() && chunk_w + cw > max_w) {
                lines.push_back(std::move(chunk));
                chunk.clear();
                chunk_w = 0.0f;
            }
            chunk += encoded;
            chunk_w += cw;
        }
        current = std::move(chunk);
    }
    if (!current.empty()) lines.push_back(std::move(current));
    return lines;
}

std::vector<StyledSpan> parse_inline_spans(const std::string& line, PdfFontId base_font) {
    std::vector<StyledSpan> spans;
    if (base_font != PdfFontId::Regular) {
        spans.push_back({line, base_font});
        return spans;
    }
    size_t i = 0;
    std::string cur;
    auto flush = [&](PdfFontId f) {
        if (!cur.empty()) {
            spans.push_back({std::move(cur), f});
            cur.clear();
        }
    };
    while (i < line.size()) {
        if (i + 1 < line.size() && line[i] == '*' && line[i + 1] == '*') {
            const size_t close = line.find("**", i + 2);
            if (close != std::string::npos) {
                flush(PdfFontId::Regular);
                spans.push_back({line.substr(i + 2, close - (i + 2)), PdfFontId::Bold});
                i = close + 2;
                continue;
            }
        }
        if (line[i] == '`') {
            const size_t close = line.find('`', i + 1);
            if (close != std::string::npos) {
                flush(PdfFontId::Regular);
                spans.push_back({line.substr(i + 1, close - (i + 1)), PdfFontId::Mono});
                i = close + 1;
                continue;
            }
        }
        cur.push_back(line[i]);
        ++i;
    }
    flush(PdfFontId::Regular);
    if (spans.empty()) spans.push_back({"", PdfFontId::Regular});
    return spans;
}

struct PageBuffer {
    std::string bg;
    std::string fg;
};

class PdfLayout {
public:
    explicit PdfLayout(const PdfOptions& opts) : opts_(opts) { new_page(); }

    void render_header() {
        if (opts_.title.empty()) return;
        draw_text_line(kMarginX, y_, opts_.title, PdfFontId::Bold, 18.0f, ColorRgb{0.08f, 0.11f, 0.18f});
        y_ -= 22.0f;
        if (!opts_.subtitle.empty()) {
            draw_text_line(kMarginX, y_, opts_.subtitle, PdfFontId::Regular, 10.0f, ColorRgb{0.38f, 0.43f, 0.52f});
            y_ -= 14.0f;
        }
        draw_rule(kMarginX, y_ + 4.0f, kMarginX + kContentW, y_ + 4.0f, 1.0f, ColorRgb{0.28f, 0.48f, 0.90f});
        y_ -= 14.0f;
    }

    void render_markdown(const std::string& markdown) {
        std::vector<std::string> raw_lines;
        {
            size_t start = 0;
            while (start <= markdown.size()) {
                const size_t nl = markdown.find('\n', start);
                std::string line = (nl == std::string::npos) ? markdown.substr(start) : markdown.substr(start, nl - start);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                raw_lines.push_back(std::move(line));
                if (nl == std::string::npos) break;
                start = nl + 1;
            }
        }

        bool in_code = false;
        for (const auto& line : raw_lines) {
            if (line.rfind("```", 0) == 0) {
                in_code = !in_code;
                y_ -= 4.0f;
                continue;
            }
            if (in_code) {
                const float code_size = std::max(8.0f, opts_.font_size - 1.5f);
                const float line_h = code_size * 1.45f;
                const auto wrapped = wrap_text_pt(line, PdfFontId::Mono, code_size, kContentW - 18.0f);
                for (const auto& wl : wrapped) {
                    ensure_space(line_h + 4.0f);
                    draw_rect(kMarginX, y_ - 3.5f, kContentW, line_h, ColorRgb{0.94f, 0.95f, 0.97f});
                    draw_rect(kMarginX, y_ - 3.5f, 2.5f, line_h, ColorRgb{0.36f, 0.55f, 1.0f});
                    draw_text_line(kMarginX + 10.0f, y_, wl, PdfFontId::Mono, code_size,
                                   ColorRgb{0.12f, 0.16f, 0.24f});
                    y_ -= line_h;
                }
                continue;
            }

            if (line.empty()) {
                y_ -= opts_.font_size * 0.65f;
                continue;
            }

            if (line == "---" || line == "***" || line == "___") {
                ensure_space(16.0f);
                draw_rule(kMarginX, y_, kMarginX + kContentW, y_, 0.6f, ColorRgb{0.82f, 0.85f, 0.90f});
                y_ -= 14.0f;
                continue;
            }

            if (line.rfind("### ", 0) == 0) {
                render_heading(line.substr(4), opts_.font_size + 2.0f, false);
                continue;
            }
            if (line.rfind("## ", 0) == 0) {
                render_heading(line.substr(3), opts_.font_size + 4.0f, false);
                continue;
            }
            if (line.rfind("# ", 0) == 0) {
                render_heading(line.substr(2), opts_.font_size + 7.0f, true);
                continue;
            }

            if (line.rfind("- ", 0) == 0 || line.rfind("* ", 0) == 0) {
                render_paragraph(line.substr(2), true);
                continue;
            }

            render_paragraph(line, false);
        }
    }

    std::vector<PageBuffer> finish() {
        if (opts_.page_numbers) {
            const size_t total = pages_.size();
            for (size_t i = 0; i < total; ++i) {
                current_ = i;
                draw_rule(kMarginX, 40.0f, kMarginX + kContentW, 40.0f, 0.5f, ColorRgb{0.85f, 0.87f, 0.91f});
                const std::string left = opts_.author.empty() ? std::string("TegraNova AI Studio") : opts_.author;
                draw_text_line(kMarginX, 26.0f, left, PdfFontId::Regular, 8.5f, ColorRgb{0.48f, 0.53f, 0.62f});
                const std::string right =
                    "Page " + std::to_string(i + 1) + " / " + std::to_string(total);
                const float rw = measure_text_pt(right, PdfFontId::Regular, 8.5f);
                draw_text_line(kMarginX + kContentW - rw, 26.0f, right, PdfFontId::Regular, 8.5f,
                               ColorRgb{0.48f, 0.53f, 0.62f});
            }
        }
        return std::move(pages_);
    }

private:
    void new_page() {
        pages_.push_back(PageBuffer{});
        current_ = pages_.size() - 1;
        y_ = kPageH - kMarginTop;
    }

    void ensure_space(float need) {
        if (y_ - need < kMarginBottom) new_page();
    }

    void draw_rect(float x, float y, float w, float h, ColorRgb col) {
        pages_[current_].bg += fmt_num(col.r) + " " + fmt_num(col.g) + " " + fmt_num(col.b) + " rg\n";
        pages_[current_].bg +=
            fmt_num(x) + " " + fmt_num(y) + " " + fmt_num(w) + " " + fmt_num(h) + " re f\n";
    }

    void draw_rule(float x0, float y0, float x1, float y1, float width, ColorRgb col) {
        pages_[current_].bg += fmt_num(col.r) + " " + fmt_num(col.g) + " " + fmt_num(col.b) + " RG\n";
        pages_[current_].bg += fmt_num(width) + " w\n";
        pages_[current_].bg +=
            fmt_num(x0) + " " + fmt_num(y0) + " m " + fmt_num(x1) + " " + fmt_num(y1) + " l S\n";
    }

    void draw_text_line(float x, float y, const std::string& text, PdfFontId font, float size, ColorRgb col) {
        const std::string escaped = pdf_escape_winansi(text);
        const char* fname = font == PdfFontId::Bold ? "/F2" : (font == PdfFontId::Mono ? "/F3" : "/F1");
        pages_[current_].fg += "BT\n";
        pages_[current_].fg += fmt_num(col.r) + " " + fmt_num(col.g) + " " + fmt_num(col.b) + " rg\n";
        pages_[current_].fg += std::string(fname) + " " + fmt_num(size) + " Tf\n";
        pages_[current_].fg += "1 0 0 1 " + fmt_num(x) + " " + fmt_num(y) + " Tm\n";
        pages_[current_].fg += "(" + escaped + ") Tj\n";
        pages_[current_].fg += "ET\n";
    }

    void render_heading(const std::string& text, float size, bool rule) {
        y_ -= 4.0f;
        const float line_h = size * 1.35f;
        const auto wrapped = wrap_text_pt(text, PdfFontId::Bold, size, kContentW);
        for (const auto& wl : wrapped) {
            ensure_space(line_h + 4.0f);
            draw_text_line(kMarginX, y_, wl, PdfFontId::Bold, size, ColorRgb{0.08f, 0.11f, 0.18f});
            y_ -= line_h;
        }
        if (rule) {
            draw_rule(kMarginX, y_ + 5.0f, kMarginX + kContentW, y_ + 5.0f, 0.6f, ColorRgb{0.82f, 0.85f, 0.90f});
            y_ -= 6.0f;
        }
    }

    void render_paragraph(const std::string& line, bool bullet) {
        const float size = opts_.font_size;
        const float line_h = size * 1.45f;
        const float indent = bullet ? 16.0f : 0.0f;
        const auto spans = parse_inline_spans(line, PdfFontId::Regular);

        // Flatten spans into display tokens so we can render mixed Regular/Bold/Mono cleanly.
        struct WordTok {
            std::string text;
            PdfFontId font;
            bool space_before;
        };
        std::vector<WordTok> tokens;
        for (const auto& sp : spans) {
            size_t i = 0;
            bool leading_space = !sp.text.empty() && sp.text[0] == ' ';
            while (i < sp.text.size()) {
                while (i < sp.text.size() && sp.text[i] == ' ') {
                    leading_space = true;
                    ++i;
                }
                if (i >= sp.text.size()) break;
                const size_t start = i;
                while (i < sp.text.size() && sp.text[i] != ' ') ++i;
                tokens.push_back({sp.text.substr(start, i - start), sp.font,
                                  !tokens.empty() && (leading_space || sp.font == PdfFontId::Regular)});
                leading_space = false;
            }
        }
        if (tokens.empty()) {
            y_ -= line_h * 0.5f;
            return;
        }

        // Pack tokens into visual lines.
        std::vector<std::vector<WordTok>> lines;
        std::vector<WordTok> cur_line;
        float cur_w = 0.0f;
        const float max_w = kContentW - indent;
        for (const auto& tok : tokens) {
            const float sp_w = (!cur_line.empty() && tok.space_before)
                                   ? measure_text_pt(" ", PdfFontId::Regular, size)
                                   : 0.0f;
            const float tw = measure_text_pt(tok.text, tok.font, size);
            if (!cur_line.empty() && cur_w + sp_w + tw > max_w) {
                lines.push_back(std::move(cur_line));
                cur_line.clear();
                cur_w = 0.0f;
            }
            if (cur_line.empty() && tw > max_w) {
                const auto broken = wrap_text_pt(tok.text, tok.font, size, max_w);
                for (size_t bi = 0; bi < broken.size(); ++bi) {
                    if (bi + 1 < broken.size()) {
                        lines.push_back({WordTok{broken[bi], tok.font, false}});
                    } else {
                        cur_line.push_back(WordTok{broken[bi], tok.font, false});
                        cur_w = measure_text_pt(broken[bi], tok.font, size);
                    }
                }
                continue;
            }
            const float add_sp = cur_line.empty() ? 0.0f : sp_w;
            cur_line.push_back(WordTok{tok.text, tok.font, !cur_line.empty() && tok.space_before});
            cur_w += add_sp + tw;
        }
        if (!cur_line.empty()) lines.push_back(std::move(cur_line));

        for (size_t li = 0; li < lines.size(); ++li) {
            ensure_space(line_h + 2.0f);
            if (bullet && li == 0) {
                draw_text_line(kMarginX + 4.0f, y_, "-", PdfFontId::Bold, size, ColorRgb{0.25f, 0.45f, 0.85f});
            }
            float x = kMarginX + indent;
            for (size_t ti = 0; ti < lines[li].size(); ++ti) {
                const auto& tok = lines[li][ti];
                if (ti > 0 && tok.space_before) {
                    x += measure_text_pt(" ", PdfFontId::Regular, size);
                }
                const float tsize = tok.font == PdfFontId::Mono ? std::max(8.0f, size - 1.0f) : size;
                const ColorRgb col = tok.font == PdfFontId::Mono ? ColorRgb{0.18f, 0.30f, 0.56f}
                                                                 : ColorRgb{0.12f, 0.14f, 0.19f};
                draw_text_line(x, y_, tok.text, tok.font, tsize, col);
                x += measure_text_pt(tok.text, tok.font, tsize);
            }
            y_ -= line_h;
        }
    }

    PdfOptions opts_;
    std::vector<PageBuffer> pages_;
    size_t current_ = 0;
    float y_ = kPageH - kMarginTop;
};

}  // namespace

Result<std::string> generate_pdf_bytes(const std::string& markdown, const PdfOptions& opts) {
    using Out = Result<std::string>;
    if (markdown.empty()) return Out::failure(Code::InvalidArgument, "PDF content cannot be empty.");
    if (markdown.size() > 2 * 1024 * 1024)
        return Out::failure(Code::Exhausted, "PDF markdown exceeds 2 MiB limit.");
    if (opts.font_size < 6.0f || opts.font_size > 24.0f)
        return Out::failure(Code::InvalidArgument, "PDF font size must be between 6 and 24 pt.");

    PdfLayout layout(opts);
    layout.render_header();
    layout.render_markdown(markdown);
    const std::vector<PageBuffer> pages = layout.finish();

    // Object numbering:
    // 1: Catalog
    // 2: Pages
    // 3: Font /F1 Helvetica
    // 4: Font /F2 Helvetica-Bold
    // 5: Font /F3 Courier
    // 6: Info dictionary
    // 7 + 2*i: Page i content stream
    // 8 + 2*i: Page i dictionary
    const size_t total_objs = 6 + pages.size() * 2;
    std::vector<size_t> offsets(total_objs + 1, 0);

    std::string pdf = "%PDF-1.4\n%\xE2\xE3\xCF\xD3\n";
    auto begin_obj = [&](size_t id, const std::string& body) {
        offsets[id] = pdf.size();
        pdf += std::to_string(id) + " 0 obj\n" + body + "\nendobj\n";
    };

    std::string kids;
    for (size_t i = 0; i < pages.size(); ++i) {
        if (i > 0) kids += " ";
        kids += std::to_string(8 + 2 * i) + " 0 R";
    }

    begin_obj(1, "<< /Type /Catalog /Pages 2 0 R >>");
    begin_obj(2, "<< /Type /Pages /Kids [ " + kids + " ] /Count " + std::to_string(pages.size()) + " >>");
    begin_obj(3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>");
    begin_obj(4, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>");
    begin_obj(5, "<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>");
    const std::string info_title = pdf_escape_winansi(opts.title.empty() ? std::string("TegraNova Document") : opts.title);
    const std::string info_author =
        pdf_escape_winansi(opts.author.empty() ? std::string("TegraNova AI Studio") : opts.author);
    begin_obj(6, "<< /Title (" + info_title + ") /Author (" + info_author + ") /Creator (TegraNova AI Studio) >>");

    for (size_t i = 0; i < pages.size(); ++i) {
        const size_t stream_id = 7 + 2 * i;
        const size_t page_id = 8 + 2 * i;
        const std::string content = pages[i].bg + pages[i].fg;
        begin_obj(stream_id,
                  "<< /Length " + std::to_string(content.size()) + " >>\nstream\n" + content + "endstream");
        begin_obj(page_id,
                  "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
                  "/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> "
                  "/Contents " +
                      std::to_string(stream_id) + " 0 R >>");
    }

    const size_t xref_offset = pdf.size();
    pdf += "xref\n0 " + std::to_string(total_objs + 1) + "\n";
    pdf += "0000000000 65535 f \n";
    for (size_t i = 1; i <= total_objs; ++i) {
        char entry[32];
        std::snprintf(entry, sizeof(entry), "%010zu 00000 n \n", offsets[i]);
        pdf += entry;
    }
    pdf += "trailer\n<< /Size " + std::to_string(total_objs + 1) + " /Root 1 0 R /Info 6 0 R >>\n";
    pdf += "startxref\n" + std::to_string(xref_offset) + "\n%%EOF\n";

    return Out::success(std::move(pdf));
}

Result<PdfSummary> write_pdf_file(const std::string& path, const std::string& markdown, const PdfOptions& opts) {
    using Out = Result<PdfSummary>;
    if (path.empty()) return Out::failure(Code::InvalidArgument, "PDF output path is empty.");
    auto bytes = generate_pdf_bytes(markdown, opts);
    if (!bytes.ok()) return Out::failure(bytes.status);
    const std::string dir = fs::dirname(path);
    if (!dir.empty()) {
        const Status mk = fs::ensure_dirs(dir);
        if (!mk.ok()) return Out::failure(mk);
    }
    const Status st = fs::write_file_atomic(path, *bytes);
    if (!st.ok()) return Out::failure(st);

    uint32_t pages = 1;
    const auto p = bytes->find("/Count ");
    if (p != std::string::npos) {
        pages = static_cast<uint32_t>(std::strtoul(bytes->c_str() + p + 7, nullptr, 10));
    }
    return Out::success(PdfSummary{path, pages, static_cast<uint64_t>(bytes->size())});
}

Result<PdfSummary> export_chat_to_pdf(const std::string& path, const std::string& title,
                                      const std::vector<std::pair<std::string, std::string>>& messages) {
    if (messages.empty())
        return Result<PdfSummary>::failure(Code::InvalidArgument, "Cannot export an empty chat.");
    std::string md;
    for (const auto& m : messages) {
        std::string role = m.first;
        if (!role.empty()) role[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(role[0])));
        md += "## " + role + "\n\n" + m.second + "\n\n---\n\n";
    }
    PdfOptions opts;
    opts.title = title.empty() ? std::string("TegraNova Chat Transcript") : title;
    opts.subtitle = std::to_string(messages.size()) + " messages";
    return write_pdf_file(path, md, opts);
}

Result<uint64_t> export_chat_to_markdown(const std::string& path, const std::string& title,
                                         const std::vector<std::pair<std::string, std::string>>& messages) {
    using Out = Result<uint64_t>;
    if (path.empty()) return Out::failure(Code::InvalidArgument, "Markdown output path is empty.");
    if (messages.empty()) return Out::failure(Code::InvalidArgument, "Cannot export an empty chat.");
    std::string md = "# " + (title.empty() ? std::string("TegraNova Chat Transcript") : title) + "\n\n";
    for (const auto& m : messages) {
        std::string role = m.first;
        if (!role.empty()) role[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(role[0])));
        md += "## " + role + "\n\n" + m.second + "\n\n---\n\n";
    }
    const std::string dir = fs::dirname(path);
    if (!dir.empty()) {
        const Status mk = fs::ensure_dirs(dir);
        if (!mk.ok()) return Out::failure(mk);
    }
    const Status st = fs::write_file_atomic(path, md);
    if (!st.ok()) return Out::failure(st);
    return Out::success(static_cast<uint64_t>(md.size()));
}

}  // namespace tn
