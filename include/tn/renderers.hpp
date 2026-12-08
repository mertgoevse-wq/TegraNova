// Native multi-format file renderer suite for Nintendo Switch & host previews.
// Renders Markdown, syntax-highlighted Code, JSON trees, CSV/TSV tables, SVG vector graphics,
// PNG/JPEG/BMP/PPM images, WAV PCM waveforms, PDF 1.4 text pages, Hex binary dumps, and text.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "tn/canvas.hpp"
#include "tn/font.hpp"
#include "tn/status.hpp"
#include "tn/theme.hpp"

namespace tn {

enum class FileRenderKind {
    Markdown,
    Code,
    Json,
    CsvTable,
    Svg,
    Image,
    AudioWav,
    PdfPreview,
    HexDump,
    PlainText,
};

const char* file_render_kind_name(FileRenderKind kind);
FileRenderKind detect_file_render_kind(const std::string& path);

struct RenderSpan {
    int role = 0;  // 0 normal, 1 accent/key, 2 string/teal, 3 comment/muted, 4 keyword/warn, 5 number/pink
    std::string text;
};

struct RenderLine {
    int style = 0;  // 0 body, 1 h1, 2 h2, 3 h3, 4 bullet, 5 code_block, 6 divider, 7 page_break
    std::string prefix;
    std::string text;
    std::vector<RenderSpan> spans;
};

struct SvgPrimitive {
    enum Type { RectShape = 0, CircleShape, EllipseShape, LineShape, PolygonShape, PolylineShape, TextShape };
    Type type = RectShape;
    float x = 0, y = 0, w = 0, h = 0, x2 = 0, y2 = 0;
    float stroke_w = 1.0f;
    Color fill{};
    Color stroke{};
    bool has_fill = false;
    bool has_stroke = false;
    std::string text;
    std::vector<std::pair<float, float>> points;
};

struct RenderedDocument {
    std::string path;
    std::string filename;
    std::string summary;
    FileRenderKind kind = FileRenderKind::PlainText;
    uint64_t size_bytes = 0;

    std::vector<RenderLine> lines;
    std::vector<std::vector<std::string>> table_rows;

    float svg_vb_x = 0.0f;
    float svg_vb_y = 0.0f;
    float svg_vb_w = 100.0f;
    float svg_vb_h = 100.0f;
    std::vector<SvgPrimitive> svg_shapes;

    Canvas image_canvas;

    std::vector<float> wav_peaks_min;
    std::vector<float> wav_peaks_max;
    uint32_t wav_sample_rate = 0;
    uint16_t wav_channels = 0;
    double wav_duration_s = 0.0;

    int pdf_pages = 0;
    std::string pdf_title;

    float content_height = 0.0f;
};

// Parses and prepares any supported file (bounded read <= 4 MiB) into a renderable document.
Result<RenderedDocument> load_file_for_render(const std::string& path);

// Draws the parsed document cleanly inside `box` scrolled vertically by `scroll_y` pixels.
void render_document_canvas(Canvas& c, const Font& font, const Theme& theme, const RenderedDocument& doc, Rect box,
                            float scroll_y);

// Decodes a WAV file into normalized [0..1] peak magnitudes per column for audio studio visualization.
std::vector<float> extract_wav_waveform_peaks(const std::string& wav_path, int columns = 120);

}  // namespace tn
