// Native multi-format file renderer suite for TegraNova AI Studio.
// Pure C++17, exception-free, deterministic canvas drawing for 10 file categories.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/renderers.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include "tn/fs.hpp"
#include "tn/json.hpp"
#include "tn/media.hpp"
#include "tn/studio_image.hpp"

namespace tn {
namespace {

constexpr uint64_t kMaxRenderFileBytes = 4ull * 1024ull * 1024ull;

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

std::string trim_copy(std::string s) {
    auto is_sp = [](unsigned char c) { return std::isspace(c) != 0; };
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && is_sp(static_cast<unsigned char>(s.back()))) s.pop_back();
    return s;
}

std::vector<std::string> split_lines_bounded(const std::string& raw, size_t max_lines = 400) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos <= raw.size() && out.size() < max_lines) {
        const size_t nl = raw.find('\n', pos);
        std::string line = (nl == std::string::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        out.push_back(std::move(line));
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return out;
}

bool is_keyword(const std::string& w) {
    static const char* kWords[] = {
        "if", "else", "for", "while", "return", "break", "continue", "switch", "case", "default",
        "int", "float", "double", "char", "void", "bool", "auto", "const", "struct", "class", "enum",
        "namespace", "using", "true", "false", "nullptr", "null", "true", "def", "import", "from",
        "function", "local", "then", "end", "do", "repeat", "until", "in", "and", "or", "not", "let",
        "var", "async", "await", "export", "public", "private", "static", "include", "define", "pragma",
    };
    for (const char* kw : kWords) {
        if (w == kw) return true;
    }
    return false;
}

std::vector<RenderSpan> tokenize_code_line(const std::string& line) {
    std::vector<RenderSpan> spans;
    size_t i = 0;
    const size_t n = line.size();
    auto push = [&](int role, const std::string& s) {
        if (s.empty()) return;
        if (!spans.empty() && spans.back().role == role) spans.back().text += s;
        else spans.push_back({role, s});
    };

    while (i < n) {
        if ((i + 1 < n && line[i] == '/' && line[i + 1] == '/') ||
            (i + 1 < n && line[i] == '-' && line[i + 1] == '-') || line[i] == '#') {
            if (line[i] == '#') {
                // Distinguish C preprocessor vs Python/shell comment
                const bool c_pp = line.find("include") != std::string::npos || line.find("define") != std::string::npos ||
                                  line.find("pragma") != std::string::npos;
                push(c_pp ? 4 : 3, line.substr(i));
            } else {
                push(3, line.substr(i));
            }
            break;
        }
        if (line[i] == '"' || line[i] == '\'') {
            const char q = line[i];
            size_t j = i + 1;
            while (j < n) {
                if (line[j] == '\\' && j + 1 < n) {
                    j += 2;
                    continue;
                }
                if (line[j] == q) {
                    ++j;
                    break;
                }
                ++j;
            }
            push(2, line.substr(i, j - i));
            i = j;
            continue;
        }
        const unsigned char ch = static_cast<unsigned char>(line[i]);
        if (std::isdigit(ch)) {
            size_t j = i + 1;
            while (j < n && (std::isalnum(static_cast<unsigned char>(line[j])) || line[j] == '.' || line[j] == '_')) {
                ++j;
            }
            push(5, line.substr(i, j - i));
            i = j;
            continue;
        }
        if (std::isalpha(ch) || ch == '_') {
            size_t j = i + 1;
            while (j < n && (std::isalnum(static_cast<unsigned char>(line[j])) || line[j] == '_')) ++j;
            const std::string word = line.substr(i, j - i);
            push(is_keyword(word) ? 4 : 0, word);
            i = j;
            continue;
        }
        size_t j = i + 1;
        while (j < n) {
            const unsigned char c2 = static_cast<unsigned char>(line[j]);
            if (std::isalnum(c2) || c2 == '_' || c2 == '"' || c2 == '\'' || c2 == '/' || c2 == '#' || c2 == '-') break;
            ++j;
        }
        push(0, line.substr(i, j - i));
        i = j;
    }
    return spans;
}

void parse_markdown_doc(const std::string& raw, RenderedDocument& doc) {
    bool in_fence = false;
    for (const auto& line : split_lines_bounded(raw)) {
        const std::string t = trim_copy(line);
        if (t.rfind("```", 0) == 0) {
            in_fence = !in_fence;
            doc.lines.push_back({6, "", ""});
            continue;
        }
        if (in_fence) {
            RenderLine rl;
            rl.style = 5;
            rl.text = line;
            rl.spans = tokenize_code_line(line);
            doc.lines.push_back(std::move(rl));
            continue;
        }
        if (t == "---" || t == "***" || t == "___") {
            doc.lines.push_back({6, "", ""});
        } else if (t.rfind("### ", 0) == 0) {
            doc.lines.push_back({3, "", t.substr(4)});
        } else if (t.rfind("## ", 0) == 0) {
            doc.lines.push_back({2, "", t.substr(3)});
        } else if (t.rfind("# ", 0) == 0) {
            doc.lines.push_back({1, "", t.substr(2)});
        } else if (t.rfind("- ", 0) == 0 || t.rfind("* ", 0) == 0) {
            doc.lines.push_back({4, "• ", t.substr(2)});
        } else {
            doc.lines.push_back({0, "", line});
        }
    }
    doc.content_height = static_cast<float>(doc.lines.size()) * 22.0f + 24.0f;
}

void parse_json_doc(const std::string& raw, RenderedDocument& doc) {
    std::string pretty = raw;
    auto parsed = Json::parse(raw);
    if (parsed.ok()) pretty = parsed->dump(2);
    for (const auto& line : split_lines_bounded(pretty)) {
        RenderLine rl;
        rl.style = 5;
        rl.text = line;
        const size_t colon = line.find("\":");
        if (colon != std::string::npos) {
            const size_t q = line.find('"');
            if (q != std::string::npos && q < colon) {
                rl.spans.push_back({0, line.substr(0, q)});
                rl.spans.push_back({1, line.substr(q, colon - q + 1)});
                rl.spans.push_back({0, ":"});
                const std::string val = line.substr(colon + 2);
                const int role = val.find('"') != std::string::npos
                                     ? 2
                                     : ((val.find("true") != std::string::npos || val.find("false") != std::string::npos ||
                                         val.find("null") != std::string::npos)
                                            ? 4
                                            : 5);
                rl.spans.push_back({role, val});
            }
        }
        if (rl.spans.empty()) rl.spans.push_back({0, line});
        doc.lines.push_back(std::move(rl));
    }
    doc.content_height = static_cast<float>(doc.lines.size()) * 19.0f + 24.0f;
}

void parse_csv_doc(const std::string& raw, char sep, RenderedDocument& doc) {
    for (const auto& line : split_lines_bounded(raw, 200)) {
        if (trim_copy(line).empty()) continue;
        std::vector<std::string> cols;
        std::string cur;
        bool in_q = false;
        for (size_t i = 0; i < line.size() && cols.size() < 16; ++i) {
            const char ch = line[i];
            if (ch == '"') {
                if (in_q && i + 1 < line.size() && line[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_q = !in_q;
                }
            } else if (ch == sep && !in_q) {
                cols.push_back(trim_copy(cur));
                cur.clear();
            } else {
                cur.push_back(ch);
            }
        }
        cols.push_back(trim_copy(cur));
        doc.table_rows.push_back(std::move(cols));
    }
    doc.content_height = static_cast<float>(doc.table_rows.size()) * 26.0f + 24.0f;
}

bool parse_svg_color(const std::string& raw_val, Color* out) {
    const std::string v = to_lower(trim_copy(raw_val));
    if (v.empty() || v == "none" || v == "transparent") return false;
    if (v[0] == '#') {
        const std::string hex = v.substr(1);
        if (hex.size() == 6) {
            const uint32_t rgb = static_cast<uint32_t>(std::strtoul(hex.c_str(), nullptr, 16));
            *out = Color::rgb(rgb);
            return true;
        }
        if (hex.size() == 3) {
            const uint32_t nib = static_cast<uint32_t>(std::strtoul(hex.c_str(), nullptr, 16));
            const int r = static_cast<int>(((nib >> 8) & 0xFu) * 17u);
            const int g = static_cast<int>(((nib >> 4) & 0xFu) * 17u);
            const int b = static_cast<int>((nib & 0xFu) * 17u);
            *out = Color(static_cast<uint8_t>(r), static_cast<uint8_t>(g), static_cast<uint8_t>(b));
            return true;
        }
    }
    if (v == "white") { *out = Color::rgb(0xFFFFFF); return true; }
    if (v == "black") { *out = Color::rgb(0x000000); return true; }
    if (v == "red") { *out = Color::rgb(0xEF4444); return true; }
    if (v == "green") { *out = Color::rgb(0x22C55E); return true; }
    if (v == "blue") { *out = Color::rgb(0x3B82F6); return true; }
    if (v == "yellow") { *out = Color::rgb(0xEAB308); return true; }
    if (v == "cyan") { *out = Color::rgb(0x06B6D4); return true; }
    if (v == "orange") { *out = Color::rgb(0xF97316); return true; }
    return false;
}

std::string svg_attr(const std::string& tag, const std::string& attr) {
    const std::string ltag = to_lower(tag);
    const std::string key = to_lower(attr) + "=";
    size_t pos = 0;
    while ((pos = ltag.find(key, pos)) != std::string::npos) {
        if (pos > 0 && std::isalnum(static_cast<unsigned char>(ltag[pos - 1]))) {
            pos += key.size();
            continue;
        }
        size_t vstart = pos + key.size();
        while (vstart < tag.size() && std::isspace(static_cast<unsigned char>(tag[vstart]))) ++vstart;
        if (vstart >= tag.size()) break;
        const char q = tag[vstart];
        if (q == '"' || q == '\'') {
            const size_t vend = tag.find(q, vstart + 1);
            if (vend != std::string::npos) return tag.substr(vstart + 1, vend - (vstart + 1));
        }
        break;
    }
    return "";
}

float svg_num(const std::string& tag, const std::string& attr, float fallback = 0.0f) {
    const std::string v = svg_attr(tag, attr);
    if (v.empty()) return fallback;
    return static_cast<float>(std::strtod(v.c_str(), nullptr));
}

void parse_svg_points(const std::string& pts_str, std::vector<std::pair<float, float>>& out) {
    std::vector<float> nums;
    const char* p = pts_str.c_str();
    while (*p) {
        if (std::isdigit(static_cast<unsigned char>(*p)) || *p == '-' || *p == '+' || *p == '.') {
            char* end = nullptr;
            const float val = std::strtof(p, &end);
            if (end != p) {
                nums.push_back(val);
                p = end;
                continue;
            }
        }
        ++p;
    }
    for (size_t i = 0; i + 1 < nums.size(); i += 2) {
        out.push_back({nums[i], nums[i + 1]});
    }
}

void parse_svg_doc(const std::string& raw, RenderedDocument& doc) {
    doc.svg_vb_x = 0.0f;
    doc.svg_vb_y = 0.0f;
    doc.svg_vb_w = 100.0f;
    doc.svg_vb_h = 100.0f;

    size_t pos = 0;
    while (pos < raw.size() && doc.svg_shapes.size() < 256) {
        const size_t lt = raw.find('<', pos);
        if (lt == std::string::npos) break;
        const size_t gt = raw.find('>', lt + 1);
        if (gt == std::string::npos) break;
        const std::string tag = raw.substr(lt + 1, gt - lt - 1);
        pos = gt + 1;

        if (tag.empty() || tag[0] == '/' || tag[0] == '?' || tag[0] == '!') continue;
        size_t name_end = 0;
        while (name_end < tag.size() && !std::isspace(static_cast<unsigned char>(tag[name_end])) &&
               tag[name_end] != '/') {
            ++name_end;
        }
        const std::string name = to_lower(tag.substr(0, name_end));

        if (name == "svg") {
            const std::string vb = svg_attr(tag, "viewBox");
            if (!vb.empty()) {
                std::vector<std::pair<float, float>> pairs;
                parse_svg_points(vb, pairs);
                if (pairs.size() >= 2) {
                    doc.svg_vb_x = pairs[0].first;
                    doc.svg_vb_y = pairs[0].second;
                    doc.svg_vb_w = std::max(1.0f, pairs[1].first);
                    doc.svg_vb_h = std::max(1.0f, pairs[1].second);
                }
            } else {
                const float w = svg_num(tag, "width", 100.0f);
                const float h = svg_num(tag, "height", 100.0f);
                if (w > 1.0f && h > 1.0f) {
                    doc.svg_vb_w = w;
                    doc.svg_vb_h = h;
                }
            }
            continue;
        }

        SvgPrimitive prim;
        prim.has_fill = parse_svg_color(svg_attr(tag, "fill"), &prim.fill);
        prim.has_stroke = parse_svg_color(svg_attr(tag, "stroke"), &prim.stroke);
        prim.stroke_w = std::max(1.0f, svg_num(tag, "stroke-width", 1.0f));

        if (name == "rect") {
            prim.type = SvgPrimitive::RectShape;
            prim.x = svg_num(tag, "x");
            prim.y = svg_num(tag, "y");
            prim.w = svg_num(tag, "width");
            prim.h = svg_num(tag, "height");
            if (!prim.has_fill && !prim.has_stroke) {
                prim.has_fill = true;
                prim.fill = Color::rgb(0x5B8CFF);
            }
            doc.svg_shapes.push_back(std::move(prim));
        } else if (name == "circle") {
            prim.type = SvgPrimitive::CircleShape;
            prim.x = svg_num(tag, "cx");
            prim.y = svg_num(tag, "cy");
            prim.w = svg_num(tag, "r");
            if (!prim.has_fill && !prim.has_stroke) {
                prim.has_fill = true;
                prim.fill = Color::rgb(0x2BD9A6);
            }
            doc.svg_shapes.push_back(std::move(prim));
        } else if (name == "ellipse") {
            prim.type = SvgPrimitive::EllipseShape;
            prim.x = svg_num(tag, "cx");
            prim.y = svg_num(tag, "cy");
            prim.w = svg_num(tag, "rx");
            prim.h = svg_num(tag, "ry");
            if (!prim.has_fill && !prim.has_stroke) {
                prim.has_fill = true;
                prim.fill = Color::rgb(0x5B8CFF);
            }
            doc.svg_shapes.push_back(std::move(prim));
        } else if (name == "line") {
            prim.type = SvgPrimitive::LineShape;
            prim.x = svg_num(tag, "x1");
            prim.y = svg_num(tag, "y1");
            prim.x2 = svg_num(tag, "x2");
            prim.y2 = svg_num(tag, "y2");
            if (!prim.has_stroke) {
                prim.has_stroke = true;
                prim.stroke = Color::rgb(0xE9EEF7);
            }
            doc.svg_shapes.push_back(std::move(prim));
        } else if (name == "polygon" || name == "polyline") {
            prim.type = (name == "polygon") ? SvgPrimitive::PolygonShape : SvgPrimitive::PolylineShape;
            parse_svg_points(svg_attr(tag, "points"), prim.points);
            if (!prim.has_stroke && name == "polyline") {
                prim.has_stroke = true;
                prim.stroke = Color::rgb(0x2BD9A6);
            }
            if (!prim.has_fill && name == "polygon" && !prim.has_stroke) {
                prim.has_fill = true;
                prim.fill = Color::rgb(0x5B8CFF);
            }
            if (!prim.points.empty()) doc.svg_shapes.push_back(std::move(prim));
        } else if (name == "text") {
            prim.type = SvgPrimitive::TextShape;
            prim.x = svg_num(tag, "x");
            prim.y = svg_num(tag, "y");
            prim.w = svg_num(tag, "font-size", 12.0f);
            if (!prim.has_fill) {
                prim.has_fill = true;
                prim.fill = Color::rgb(0xE9EEF7);
            }
            const size_t close = raw.find("</text>", pos);
            if (close != std::string::npos) {
                prim.text = trim_copy(raw.substr(pos, close - pos));
                pos = close + 7;
            }
            if (!prim.text.empty()) doc.svg_shapes.push_back(std::move(prim));
        }
    }
    doc.content_height = 480.0f;
}

uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}
uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}
int32_t read_i32_le(const uint8_t* p) {
    return static_cast<int32_t>(read_le32(p));
}

bool decode_bmp_to_canvas(const std::string& bytes, Canvas* out) {
    if (bytes.size() < 54 || bytes[0] != 'B' || bytes[1] != 'M') return false;
    const auto* d = reinterpret_cast<const uint8_t*>(bytes.data());
    const uint32_t data_off = read_le32(d + 10);
    const int32_t w = read_i32_le(d + 18);
    const int32_t h_raw = read_i32_le(d + 22);
    const uint16_t bpp = read_le16(d + 28);
    const uint32_t comp = read_le32(d + 30);
    if (w <= 0 || w > 2048 || h_raw == 0 || std::abs(h_raw) > 2048 || comp != 0 || (bpp != 24 && bpp != 32)) {
        return false;
    }
    const int h = std::abs(h_raw);
    const bool top_down = (h_raw < 0);
    const size_t row_bytes = static_cast<size_t>(w) * (bpp / 8);
    const size_t stride = (row_bytes + 3u) & ~3u;
    if (static_cast<uint64_t>(data_off) + static_cast<uint64_t>(stride) * h > bytes.size()) return false;

    out->resized(w, h);
    auto& px = out->pixels();
    for (int y = 0; y < h; ++y) {
        const int src_y = top_down ? y : (h - 1 - y);
        const uint8_t* row = d + data_off + static_cast<size_t>(src_y) * stride;
        for (int x = 0; x < w; ++x) {
            const size_t si = static_cast<size_t>(x) * (bpp / 8);
            const size_t di = (static_cast<size_t>(y) * w + x) * 4;
            px[di + 0] = row[si + 2];
            px[di + 1] = row[si + 1];
            px[di + 2] = row[si + 0];
            px[di + 3] = (bpp == 32) ? row[si + 3] : 255;
        }
    }
    return true;
}

bool decode_ppm_to_canvas(const std::string& bytes, Canvas* out) {
    if (bytes.size() < 9 || bytes[0] != 'P' || (bytes[1] != '6' && bytes[1] != '3')) return false;
    const bool binary = (bytes[1] == '6');
    size_t i = 2;
    auto next_tok = [&](std::string& tok) -> bool {
        tok.clear();
        while (i < bytes.size()) {
            const unsigned char ch = static_cast<unsigned char>(bytes[i]);
            if (std::isspace(ch)) {
                ++i;
                continue;
            }
            if (ch == '#') {
                while (i < bytes.size() && bytes[i] != '\n') ++i;
                continue;
            }
            break;
        }
        while (i < bytes.size() && !std::isspace(static_cast<unsigned char>(bytes[i]))) {
            tok.push_back(bytes[i++]);
        }
        return !tok.empty();
    };
    std::string sw, sh, smax;
    if (!next_tok(sw) || !next_tok(sh) || !next_tok(smax)) return false;
    const int w = std::atoi(sw.c_str());
    const int h = std::atoi(sh.c_str());
    const int maxv = std::atoi(smax.c_str());
    if (w <= 0 || w > 2048 || h <= 0 || h > 2048 || maxv <= 0 || maxv > 255) return false;
    if (i < bytes.size() && std::isspace(static_cast<unsigned char>(bytes[i]))) ++i;

    out->resized(w, h);
    auto& px = out->pixels();
    const size_t total = static_cast<size_t>(w) * h;
    if (binary) {
        if (i + total * 3 > bytes.size()) return false;
        const auto* src = reinterpret_cast<const uint8_t*>(bytes.data() + i);
        for (size_t k = 0; k < total; ++k) {
            px[k * 4 + 0] = static_cast<uint8_t>(src[k * 3 + 0] * 255 / maxv);
            px[k * 4 + 1] = static_cast<uint8_t>(src[k * 3 + 1] * 255 / maxv);
            px[k * 4 + 2] = static_cast<uint8_t>(src[k * 3 + 2] * 255 / maxv);
            px[k * 4 + 3] = 255;
        }
        return true;
    }
    std::string tr, tg, tb;
    for (size_t k = 0; k < total; ++k) {
        if (!next_tok(tr) || !next_tok(tg) || !next_tok(tb)) return false;
        px[k * 4 + 0] = static_cast<uint8_t>(std::atoi(tr.c_str()) * 255 / maxv);
        px[k * 4 + 1] = static_cast<uint8_t>(std::atoi(tg.c_str()) * 255 / maxv);
        px[k * 4 + 2] = static_cast<uint8_t>(std::atoi(tb.c_str()) * 255 / maxv);
        px[k * 4 + 3] = 255;
    }
    return true;
}

std::string decode_pdf_literal_string(const std::string& raw, size_t start, size_t* end_out) {
    std::string out;
    int depth = 1;
    size_t i = start;
    while (i < raw.size() && depth > 0) {
        const char ch = raw[i];
        if (ch == '\\' && i + 1 < raw.size()) {
            const char nx = raw[i + 1];
            if (nx == 'n') { out.push_back('\n'); i += 2; continue; }
            if (nx == 'r') { out.push_back('\r'); i += 2; continue; }
            if (nx == 't') { out.push_back('\t'); i += 2; continue; }
            if (nx == '(' || nx == ')' || nx == '\\') { out.push_back(nx); i += 2; continue; }
            if (nx >= '0' && nx <= '7') {
                int oct = 0;
                size_t k = 0;
                while (k < 3 && i + 1 + k < raw.size() && raw[i + 1 + k] >= '0' && raw[i + 1 + k] <= '7') {
                    oct = oct * 8 + (raw[i + 1 + k] - '0');
                    ++k;
                }
                const uint32_t cp = static_cast<uint32_t>(oct);
                if (cp < 128) out.push_back(static_cast<char>(cp));
                else out += utf8_encode(cp);
                i += 1 + k;
                continue;
            }
            i += 2;
            continue;
        }
        if (ch == '(') {
            ++depth;
            out.push_back(ch);
        } else if (ch == ')') {
            --depth;
            if (depth == 0) {
                ++i;
                break;
            }
            out.push_back(ch);
        } else {
            const uint8_t b = static_cast<uint8_t>(ch);
            if (b < 128) out.push_back(ch);
            else out += utf8_encode(b);  // WinAnsi 0xA0..0xFF == Unicode U+00A0..U+00FF
        }
        ++i;
    }
    if (end_out) *end_out = i;
    return out;
}

void parse_pdf_doc(const std::string& raw, RenderedDocument& doc) {
    const size_t tpos = raw.find("/Title");
    if (tpos != std::string::npos) {
        const size_t lp = raw.find('(', tpos);
        if (lp != std::string::npos && lp - tpos < 16) {
            doc.pdf_title = decode_pdf_literal_string(raw, lp + 1, nullptr);
        }
    }
    const size_t cpos = raw.find("/Count ");
    if (cpos != std::string::npos) {
        doc.pdf_pages = std::max(1, std::atoi(raw.c_str() + cpos + 7));
    }

    if (!doc.pdf_title.empty()) {
        doc.lines.push_back({1, "", doc.pdf_title});
        doc.lines.push_back({6, "", ""});
    }

    // Extract text runs emitted via `(...) Tj` operators inside content streams
    size_t pos = 0;
    int page_idx = 0;
    while (pos < raw.size() && doc.lines.size() < 300) {
        const size_t stream_pos = raw.find("stream", pos);
        if (stream_pos == std::string::npos) break;
        const size_t end_stream = raw.find("endstream", stream_pos);
        if (end_stream == std::string::npos) break;
        ++page_idx;
        if (page_idx > 1) doc.lines.push_back({7, "", "Page " + std::to_string(page_idx)});

        const std::string body = raw.substr(stream_pos + 6, end_stream - (stream_pos + 6));
        size_t s = 0;
        while (s < body.size() && doc.lines.size() < 300) {
            const size_t lp = body.find('(', s);
            if (lp == std::string::npos) break;
            size_t next_s = lp + 1;
            const std::string text = decode_pdf_literal_string(body, lp + 1, &next_s);
            const size_t tj = body.find("Tj", next_s);
            if (tj != std::string::npos && tj - next_s <= 4 && !trim_copy(text).empty()) {
                doc.lines.push_back({0, "", text});
            }
            s = next_s;
        }
        pos = end_stream + 9;
    }
    if (doc.pdf_pages == 0) doc.pdf_pages = std::max(1, page_idx);
    doc.content_height = static_cast<float>(doc.lines.size()) * 22.0f + 24.0f;
}

void build_hex_dump(const std::string& raw, RenderedDocument& doc) {
    const size_t limit = std::min<size_t>(raw.size(), 4096);
    for (size_t off = 0; off < limit; off += 16) {
        char buf[128];
        int p = std::snprintf(buf, sizeof(buf), "%04zX  ", off);
        for (size_t j = 0; j < 16; ++j) {
            if (off + j < limit) {
                p += std::snprintf(buf + p, sizeof(buf) - p, "%02X ",
                                   static_cast<unsigned char>(raw[off + j]));
            } else {
                p += std::snprintf(buf + p, sizeof(buf) - p, "   ");
            }
        }
        p += std::snprintf(buf + p, sizeof(buf) - p, " ");
        for (size_t j = 0; j < 16 && off + j < limit; ++j) {
            const unsigned char ch = static_cast<unsigned char>(raw[off + j]);
            buf[p++] = (ch >= 0x20 && ch < 0x7F) ? static_cast<char>(ch) : '.';
        }
        buf[p] = '\0';
        doc.lines.push_back({5, "", std::string(buf)});
    }
    doc.content_height = static_cast<float>(doc.lines.size()) * 19.0f + 24.0f;
}

}  // namespace

const char* file_render_kind_name(FileRenderKind kind) {
    switch (kind) {
        case FileRenderKind::Markdown: return "MARKDOWN";
        case FileRenderKind::Code: return "CODE";
        case FileRenderKind::Json: return "JSON";
        case FileRenderKind::CsvTable: return "TABLE";
        case FileRenderKind::Svg: return "SVG VECTOR";
        case FileRenderKind::Image: return "IMAGE";
        case FileRenderKind::AudioWav: return "AUDIO WAV";
        case FileRenderKind::PdfPreview: return "PDF 1.4";
        case FileRenderKind::HexDump: return "HEX DUMP";
        default: return "TEXT";
    }
}

FileRenderKind detect_file_render_kind(const std::string& path) {
    const std::string ext = to_lower(fs::extension(path));
    if (ext == "md" || ext == "markdown") return FileRenderKind::Markdown;
    if (ext == "c" || ext == "h" || ext == "cpp" || ext == "hpp" || ext == "lua" || ext == "py" ||
        ext == "js" || ext == "ts" || ext == "sh" || ext == "comp" || ext == "glsl" || ext == "css" ||
        ext == "html" || ext == "xml" || ext == "yaml" || ext == "yml" || ext == "toml") {
        return FileRenderKind::Code;
    }
    if (ext == "json") return FileRenderKind::Json;
    if (ext == "csv" || ext == "tsv") return FileRenderKind::CsvTable;
    if (ext == "svg") return FileRenderKind::Svg;
    if (ext == "png" || ext == "jpg" || ext == "jpeg" || ext == "bmp" || ext == "ppm") {
        return FileRenderKind::Image;
    }
    if (ext == "wav") return FileRenderKind::AudioWav;
    if (ext == "pdf") return FileRenderKind::PdfPreview;
    if (ext == "bin" || ext == "nro" || ext == "gguf" || ext == "avi" || ext == "dat" || ext == "gif") {
        return FileRenderKind::HexDump;
    }
    return FileRenderKind::PlainText;
}

Result<RenderedDocument> load_file_for_render(const std::string& path) {
    using Out = Result<RenderedDocument>;
    if (!fs::exists(path)) return Out::failure(Code::NotFound, "File not found: " + path);
    const uint64_t fsize = fs::file_size(path);
    if (fsize > kMaxRenderFileBytes && detect_file_render_kind(path) != FileRenderKind::HexDump) {
        return Out::failure(Code::Exhausted, "File exceeds 4 MiB preview cap.");
    }

    RenderedDocument doc;
    doc.path = path;
    doc.filename = fs::basename(path);
    doc.kind = detect_file_render_kind(path);
    doc.size_bytes = fsize;

    // For large binaries (> 64 KiB) read bounded 4 KiB header for instant hex preview
    std::string raw;
    if (doc.kind == FileRenderKind::HexDump && fsize > 65536) {
        fs::Reader reader;
        const Status st = reader.open(path);
        if (!st.ok()) return Out::failure(st);
        const size_t cap = 4096;
        raw.resize(cap);
        const Status rd = reader.read(&raw[0], cap);
        if (!rd.ok()) return Out::failure(rd);
    } else {
        auto read_res = fs::read_file(path);
        if (!read_res.ok()) return Out::failure(read_res.status);
        raw = std::move(*read_res);
    }

    // Fallback: detect NUL bytes in unknown files and inspect as Hex
    if (doc.kind == FileRenderKind::PlainText) {
        const size_t check_len = std::min<size_t>(raw.size(), 512);
        for (size_t i = 0; i < check_len; ++i) {
            if (raw[i] == '\0') {
                doc.kind = FileRenderKind::HexDump;
                break;
            }
        }
    }

    const std::string ext = to_lower(fs::extension(path));
    switch (doc.kind) {
        case FileRenderKind::Markdown:
            parse_markdown_doc(raw, doc);
            doc.summary = std::to_string(doc.lines.size()) + " lines Markdown";
            break;
        case FileRenderKind::Code: {
            for (const auto& line : split_lines_bounded(raw)) {
                RenderLine rl;
                rl.style = 5;
                rl.text = line;
                rl.spans = tokenize_code_line(line);
                doc.lines.push_back(std::move(rl));
            }
            doc.content_height = static_cast<float>(doc.lines.size()) * 19.0f + 24.0f;
            doc.summary = ext + " source (" + std::to_string(doc.lines.size()) + " lines)";
            break;
        }
        case FileRenderKind::Json:
            parse_json_doc(raw, doc);
            doc.summary = std::to_string(doc.lines.size()) + " lines JSON";
            break;
        case FileRenderKind::CsvTable:
            parse_csv_doc(raw, ext == "tsv" ? '\t' : ',', doc);
            doc.summary = std::to_string(doc.table_rows.size()) + " rows table";
            break;
        case FileRenderKind::Svg:
            parse_svg_doc(raw, doc);
            doc.summary = std::to_string(doc.svg_shapes.size()) + " SVG vector primitives";
            break;
        case FileRenderKind::Image: {
            bool ok = false;
            if (ext == "bmp") ok = decode_bmp_to_canvas(raw, &doc.image_canvas);
            else if (ext == "ppm") ok = decode_ppm_to_canvas(raw, &doc.image_canvas);
            if (!ok) {
                auto dec = decode_studio_image(raw);
                if (!dec.ok()) return Out::failure(dec.status);
                doc.image_canvas.resized(dec->width, dec->height);
                doc.image_canvas.pixels() = std::move(dec->pixels);
            }
            doc.content_height = 460.0f;
            doc.summary = std::to_string(doc.image_canvas.width()) + "x" +
                          std::to_string(doc.image_canvas.height()) + " image";
            break;
        }
        case FileRenderKind::AudioWav: {
            auto pcm = decode_wav_pcm16(raw);
            if (!pcm.ok()) return Out::failure(pcm.status);
            doc.wav_sample_rate = pcm->sample_rate;
            doc.wav_channels = pcm->channels;
            const size_t frames = pcm->samples.size() / std::max<uint16_t>(1, pcm->channels);
            doc.wav_duration_s =
                pcm->sample_rate > 0 ? static_cast<double>(frames) / static_cast<double>(pcm->sample_rate) : 0.0;
            const int cols = 160;
            doc.wav_peaks_min.assign(cols, 0.0f);
            doc.wav_peaks_max.assign(cols, 0.0f);
            if (frames > 0) {
                for (int c = 0; c < cols; ++c) {
                    const size_t f0 = (static_cast<size_t>(c) * frames) / cols;
                    const size_t f1 = std::max(f0 + 1, (static_cast<size_t>(c + 1) * frames) / cols);
                    float lo = 0.0f, hi = 0.0f;
                    for (size_t f = f0; f < f1 && f < frames; ++f) {
                        const float s = static_cast<float>(pcm->samples[f * pcm->channels]) / 32768.0f;
                        lo = std::min(lo, s);
                        hi = std::max(hi, s);
                    }
                    doc.wav_peaks_min[c] = lo;
                    doc.wav_peaks_max[c] = hi;
                }
            }
            doc.content_height = 360.0f;
            doc.summary = std::to_string(doc.wav_sample_rate) + " Hz, " + std::to_string(doc.wav_channels) + " ch";
            break;
        }
        case FileRenderKind::PdfPreview:
            parse_pdf_doc(raw, doc);
            doc.summary = "PDF 1.4 (" + std::to_string(doc.pdf_pages) + " pages)";
            break;
        case FileRenderKind::HexDump:
            build_hex_dump(raw, doc);
            doc.summary = std::to_string(fsize) + " bytes binary hex";
            break;
        case FileRenderKind::PlainText:
        default: {
            for (const auto& line : split_lines_bounded(raw)) {
                doc.lines.push_back({0, "", line});
            }
            doc.content_height = static_cast<float>(doc.lines.size()) * 20.0f + 24.0f;
            doc.summary = std::to_string(doc.lines.size()) + " lines text";
            break;
        }
    }
    return Out::success(std::move(doc));
}

void render_document_canvas(Canvas& c, const Font& font, const Theme& theme, const RenderedDocument& doc, Rect box,
                            float scroll_y) {
    c.push_clip(box);
    c.fill_round_rect(box, 10.0f, theme.bg.mix(theme.surface, 0.35f));

    if (doc.kind == FileRenderKind::Image && doc.image_canvas.width() > 0 && doc.image_canvas.height() > 0) {
        StudioRaster sr;
        sr.width = doc.image_canvas.width();
        sr.height = doc.image_canvas.height();
        sr.pixels = doc.image_canvas.pixels();
        draw_studio_image(c, sr, box.inset(12.0f));
        c.pop_clip();
        return;
    }

    if (doc.kind == FileRenderKind::Svg) {
        const Rect inner = box.inset(12.0f);
        const float sx = inner.w / std::max(1.0f, doc.svg_vb_w);
        const float sy = inner.h / std::max(1.0f, doc.svg_vb_h);
        const float scale = std::min(sx, sy);
        const float ox = inner.x + (inner.w - doc.svg_vb_w * scale) * 0.5f - doc.svg_vb_x * scale;
        const float oy = inner.y + (inner.h - doc.svg_vb_h * scale) * 0.5f - doc.svg_vb_y * scale;
        auto mx = [&](float vx) { return ox + vx * scale; };
        auto my = [&](float vy) { return oy + vy * scale; };

        for (const auto& s : doc.svg_shapes) {
            if (s.type == SvgPrimitive::RectShape) {
                const Rect r{mx(s.x), my(s.y), s.w * scale, s.h * scale};
                if (s.has_fill) c.fill_rect(r, s.fill);
                if (s.has_stroke) c.stroke_round_rect(r, 0.0f, std::max(1.0f, s.stroke_w * scale), s.stroke);
            } else if (s.type == SvgPrimitive::CircleShape) {
                const float rad = std::max(1.0f, s.w * scale);
                if (s.has_fill) c.fill_circle(mx(s.x), my(s.y), rad, s.fill);
                if (s.has_stroke) c.fill_ring(mx(s.x), my(s.y), rad, std::max(0.0f, rad - s.stroke_w * scale), s.stroke);
            } else if (s.type == SvgPrimitive::EllipseShape) {
                if (s.has_fill) c.fill_ellipse(mx(s.x), my(s.y), s.w * scale, s.h * scale, s.fill);
            } else if (s.type == SvgPrimitive::LineShape) {
                if (s.has_stroke) c.line(mx(s.x), my(s.y), mx(s.x2), my(s.y2), std::max(1.0f, s.stroke_w * scale), s.stroke);
            } else if (s.type == SvgPrimitive::PolygonShape && s.points.size() >= 3) {
                if (s.has_fill) {
                    const auto& p0 = s.points[0];
                    for (size_t i = 1; i + 1 < s.points.size(); ++i) {
                        c.fill_triangle(mx(p0.first), my(p0.second), mx(s.points[i].first), my(s.points[i].second),
                                        mx(s.points[i + 1].first), my(s.points[i + 1].second), s.fill);
                    }
                }
                if (s.has_stroke) {
                    for (size_t i = 0; i < s.points.size(); ++i) {
                        const auto& a = s.points[i];
                        const auto& b = s.points[(i + 1) % s.points.size()];
                        c.line(mx(a.first), my(a.second), mx(b.first), my(b.second), std::max(1.0f, s.stroke_w * scale), s.stroke);
                    }
                }
            } else if (s.type == SvgPrimitive::PolylineShape && s.points.size() >= 2) {
                for (size_t i = 0; i + 1 < s.points.size(); ++i) {
                    c.line(mx(s.points[i].first), my(s.points[i].second), mx(s.points[i + 1].first),
                           my(s.points[i + 1].second), std::max(1.0f, s.stroke_w * scale), s.stroke);
                }
            } else if (s.type == SvgPrimitive::TextShape) {
                c.text(font, s.text, mx(s.x), my(s.y), std::max(10.0f, s.w * scale), s.fill);
            }
        }
        c.pop_clip();
        return;
    }

    if (doc.kind == FileRenderKind::AudioWav) {
        const Rect wave = Rect{box.x + 18.0f, box.y + 48.0f, box.w - 36.0f, std::max(120.0f, box.h - 86.0f)};
        c.fill_round_rect(wave, 8.0f, theme.surface);
        c.line(wave.x + 8.0f, wave.cy(), wave.right() - 8.0f, wave.cy(), 1.0f, theme.border);
        const size_t n = doc.wav_peaks_max.size();
        if (n > 0) {
            const float step = (wave.w - 24.0f) / static_cast<float>(n);
            const float bw = std::max(2.0f, step * 0.68f);
            for (size_t i = 0; i < n; ++i) {
                const float amp = std::max(std::fabs(doc.wav_peaks_min[i]), std::fabs(doc.wav_peaks_max[i]));
                const float bh = std::max(3.0f, amp * (wave.h * 0.82f));
                const Color col = theme.teal.mix(theme.accent, static_cast<float>(i) / static_cast<float>(n));
                c.fill_round_rect(Rect{wave.x + 12.0f + i * step, wave.cy() - bh * 0.5f, bw, bh}, 1.5f, col);
            }
        }
        char info[128];
        std::snprintf(info, sizeof(info), "%u Hz  |  %u ch  |  %.2fs PCM16", doc.wav_sample_rate, doc.wav_channels,
                      doc.wav_duration_s);
        c.text(font, info, box.x + 18.0f, box.y + 16.0f, 13.0f, theme.text);
        c.pop_clip();
        return;
    }

    if (doc.kind == FileRenderKind::CsvTable) {
        size_t max_cols = 1;
        for (const auto& row : doc.table_rows) max_cols = std::max(max_cols, row.size());
        max_cols = std::min<size_t>(max_cols, 8);
        const float col_w = (box.w - 24.0f) / static_cast<float>(max_cols);
        float y = box.y + 12.0f - scroll_y;
        for (size_t r = 0; r < doc.table_rows.size(); ++r) {
            if (y + 26.0f >= box.y && y <= box.bottom()) {
                const Rect row_r{box.x + 12.0f, y, box.w - 24.0f, 24.0f};
                if (r == 0) c.fill_round_rect(row_r, 5.0f, theme.accent.with_alpha(55));
                else if (r % 2 == 1) c.fill_rect(row_r, theme.surface.with_alpha(150));
                for (size_t k = 0; k < doc.table_rows[r].size() && k < max_cols; ++k) {
                    const std::string cell = font.ellipsize(doc.table_rows[r][k], 11.5f, col_w - 10.0f);
                    c.text(font, cell, row_r.x + 6.0f + k * col_w, y + 5.0f, 11.5f,
                           r == 0 ? theme.accent_hi : theme.text);
                }
            }
            y += 26.0f;
        }
        c.pop_clip();
        return;
    }

    // Markdown, Code, JSON, PDF Preview, Hex, PlainText
    const bool is_code_like =
        (doc.kind == FileRenderKind::Code || doc.kind == FileRenderKind::Json || doc.kind == FileRenderKind::HexDump);
    float y = box.y + 12.0f - scroll_y;
    for (size_t i = 0; i < doc.lines.size(); ++i) {
        const auto& l = doc.lines[i];
        const float lh = (l.style == 1) ? 28.0f : ((l.style == 2 || l.style == 3) ? 23.0f : 19.0f);
        if (y + lh >= box.y && y <= box.bottom()) {
            float x = box.x + 14.0f;
            if (is_code_like) {
                char lno[24];
                std::snprintf(lno, sizeof(lno), "%3zu", i + 1);
                c.text(font, lno, x, y + 2.0f, 11.0f, theme.faint);
                x += 32.0f;
            }
            if (l.style == 6) {
                c.line(x, y + lh * 0.5f, box.right() - 14.0f, y + lh * 0.5f, 1.0f, theme.border);
            } else if (l.style == 7) {
                c.fill_round_rect(Rect{x, y + 2.0f, box.w - 28.0f, lh - 4.0f}, 4.0f, theme.surface_hi);
                c.text(font, l.text, x + 8.0f, y + 3.0f, 11.0f, theme.accent_hi);
            } else if (!l.spans.empty()) {
                for (const auto& sp : l.spans) {
                    Color col = theme.text;
                    if (sp.role == 1) col = theme.accent_hi;
                    else if (sp.role == 2) col = theme.teal;
                    else if (sp.role == 3) col = theme.faint;
                    else if (sp.role == 4) col = theme.warn;
                    else if (sp.role == 5) col = theme.success;
                    c.text(font, sp.text, x, y + 2.0f, 11.5f, col);
                    x += font.measure(sp.text, 11.5f);
                    if (x > box.right() - 10.0f) break;
                }
            } else {
                const float fsz = (l.style == 1) ? 18.0f : (l.style == 2 ? 15.0f : (l.style == 3 ? 13.5f : 12.0f));
                const Color col = (l.style == 1) ? theme.accent_hi
                                  : (l.style == 2 ? theme.teal : (l.style == 3 ? theme.text : theme.text));
                if (!l.prefix.empty()) {
                    c.text(font, l.prefix, x, y + 2.0f, fsz, theme.accent);
                    x += font.measure(l.prefix, fsz);
                }
                const std::string el = font.ellipsize(l.text, fsz, box.right() - x - 12.0f);
                c.text(font, el, x, y + 2.0f, fsz, col);
            }
        }
        y += lh;
    }
    c.pop_clip();
}

std::vector<float> extract_wav_waveform_peaks(const std::string& wav_path, int columns) {
    std::vector<float> peaks;
    if (columns <= 0 || !fs::exists(wav_path)) return peaks;
    auto doc = load_file_for_render(wav_path);
    if (!doc.ok() || doc->kind != FileRenderKind::AudioWav || doc->wav_peaks_max.empty()) return peaks;
    peaks.resize(static_cast<size_t>(columns));
    for (int i = 0; i < columns; ++i) {
        const size_t src = (static_cast<size_t>(i) * doc->wav_peaks_max.size()) / static_cast<size_t>(columns);
        peaks[static_cast<size_t>(i)] =
            std::max(std::fabs(doc->wav_peaks_min[src]), std::fabs(doc->wav_peaks_max[src]));
    }
    return peaks;
}

}  // namespace tn
