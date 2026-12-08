// Unit tests for Multi-Format Native File Renderer Suite (Markdown, Code, JSON, CSV,
// SVG, PNG/BMP/PPM Images, WAV waveform peaks, PDF 1.4 preview, and Hex binary dump).
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdint>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tn/canvas.hpp"
#include "tn/config.hpp"
#include "tn/font.hpp"
#include "tn/fs.hpp"
#include "tn/media.hpp"
#include "tn/pdf.hpp"
#include "tn/renderers.hpp"
#include "tn/theme.hpp"

using namespace tn;

namespace {

void cleanup_render_dir(const std::string& dir) {
    auto list = fs::list_dir(dir);
    if (!list.ok()) return;
    for (const auto& name : *list) {
        const std::string p = fs::join(dir, name);
        if (fs::is_dir(p)) cleanup_render_dir(p);
        else fs::remove_file(p);
    }
}

void write_le16_r(std::string& out, uint16_t v) {
    out.push_back(static_cast<char>(v & 0xFF));
    out.push_back(static_cast<char>((v >> 8) & 0xFF));
}
void write_le32_r(std::string& out, uint32_t v) {
    out.push_back(static_cast<char>(v & 0xFF));
    out.push_back(static_cast<char>((v >> 8) & 0xFF));
    out.push_back(static_cast<char>((v >> 16) & 0xFF));
    out.push_back(static_cast<char>((v >> 24) & 0xFF));
}

std::string make_test_bmp_2x2() {
    // 24-bit bottom-up 2x2 BMP: red, green, blue, white
    std::string bmp;
    bmp += "BM";
    write_le32_r(bmp, 54 + 16);
    write_le32_r(bmp, 0);
    write_le32_r(bmp, 54);
    write_le32_r(bmp, 40);
    write_le32_r(bmp, 2);
    write_le32_r(bmp, 2);
    write_le16_r(bmp, 1);
    write_le16_r(bmp, 24);
    write_le32_r(bmp, 0);
    write_le32_r(bmp, 16);
    write_le32_r(bmp, 2835);
    write_le32_r(bmp, 2835);
    write_le32_r(bmp, 0);
    write_le32_r(bmp, 0);
    // Row 0 (bottom, padded to 8 bytes): BGR blue, BGR white
    bmp += '\xFF'; bmp += '\x00'; bmp += '\x00';  // (0,1) blue
    bmp += '\xFF'; bmp += '\xFF'; bmp += '\xFF';  // (1,1) white
    bmp += '\x00'; bmp += '\x00';
    // Row 1 (top, padded to 8 bytes): BGR red, BGR green
    bmp += '\x00'; bmp += '\x00'; bmp += '\xFF';  // (0,0) red
    bmp += '\x00'; bmp += '\xFF'; bmp += '\x00';  // (1,0) green
    bmp += '\x00'; bmp += '\x00';
    return bmp;
}

}  // namespace

TEST_CASE(renderers_detect_all_supported_formats) {
    CHECK(detect_file_render_kind("readme.md") == FileRenderKind::Markdown);
    CHECK(detect_file_render_kind("agent.cpp") == FileRenderKind::Code);
    CHECK(detect_file_render_kind("script.lua") == FileRenderKind::Code);
    CHECK(detect_file_render_kind("config.json") == FileRenderKind::Json);
    CHECK(detect_file_render_kind("metrics.csv") == FileRenderKind::CsvTable);
    CHECK(detect_file_render_kind("logo.svg") == FileRenderKind::Svg);
    CHECK(detect_file_render_kind("photo.png") == FileRenderKind::Image);
    CHECK(detect_file_render_kind("sprite.bmp") == FileRenderKind::Image);
    CHECK(detect_file_render_kind("image.ppm") == FileRenderKind::Image);
    CHECK(detect_file_render_kind("melody.wav") == FileRenderKind::AudioWav);
    CHECK(detect_file_render_kind("report.pdf") == FileRenderKind::PdfPreview);
    CHECK(detect_file_render_kind("firmware.bin") == FileRenderKind::HexDump);
    CHECK(detect_file_render_kind("notes.txt") == FileRenderKind::PlainText);
}

TEST_CASE(renderers_parse_and_draw_text_code_json_csv_svg_pdf_wav_bmp) {
    const Paths paths = Paths::from_root("build/testdata_renderers");
    REQUIRE_OK(paths.ensure_all());
    cleanup_render_dir(paths.root);

    auto font_res = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font_res.ok());
    if (!font_res.ok()) return;
    const Theme theme = theme_by_name("midnight");

    // 1. Markdown
    const std::string md_path = fs::join(paths.root, "guide.md");
    REQUIRE_OK(fs::write_file_atomic(md_path, "# TegraNova\n## Overview\n- Bullet item\n---\n```lua\nprint(1)\n```\n"));
    auto md_doc = load_file_for_render(md_path);
    REQUIRE_OK(md_doc);
    CHECK(md_doc->kind == FileRenderKind::Markdown);
    CHECK(md_doc->lines.size() >= 5);

    // 2. Code (C++ / Lua)
    const std::string code_path = fs::join(paths.root, "demo.cpp");
    REQUIRE_OK(fs::write_file_atomic(code_path, "// Comment\nint main() { return 42; }\n"));
    auto code_doc = load_file_for_render(code_path);
    REQUIRE_OK(code_doc);
    CHECK(code_doc->kind == FileRenderKind::Code);
    CHECK(code_doc->lines.size() >= 2);
    CHECK(!code_doc->lines[1].spans.empty());

    // 3. JSON
    const std::string json_path = fs::join(paths.root, "data.json");
    REQUIRE_OK(fs::write_file_atomic(json_path, R"({"device":"Switch","cores":4,"ready":true})"));
    auto json_doc = load_file_for_render(json_path);
    REQUIRE_OK(json_doc);
    CHECK(json_doc->kind == FileRenderKind::Json);
    CHECK(json_doc->lines.size() >= 3);

    // 4. CSV table
    const std::string csv_path = fs::join(paths.root, "bench.csv");
    REQUIRE_OK(fs::write_file_atomic(csv_path, "Model,Quant,TPS\n\"Qwen3-0.6B\",Q4_K_M,2.4\nLlama,Q8_0,1.8\n"));
    auto csv_doc = load_file_for_render(csv_path);
    REQUIRE_OK(csv_doc);
    CHECK(csv_doc->kind == FileRenderKind::CsvTable);
    CHECK_EQ(csv_doc->table_rows.size(), static_cast<size_t>(3));
    CHECK_EQ(csv_doc->table_rows[1][0], std::string("Qwen3-0.6B"));

    // 5. SVG vector rendering + verify pixel color rendered onto canvas!
    const std::string svg_path = fs::join(paths.root, "badge.svg");
    REQUIRE_OK(fs::write_file_atomic(
        svg_path,
        R"(<svg viewBox="0 0 100 100"><rect x="0" y="0" width="100" height="100" fill="#102030"/><circle cx="50" cy="50" r="30" fill="#FF3344"/><line x1="0" y1="0" x2="100" y2="100" stroke="#00FF00" stroke-width="2"/></svg>)"));
    auto svg_doc = load_file_for_render(svg_path);
    REQUIRE_OK(svg_doc);
    CHECK(svg_doc->kind == FileRenderKind::Svg);
    CHECK(svg_doc->svg_shapes.size() >= 3);

    Canvas svg_canvas(320, 240);
    svg_canvas.clear(theme.bg);
    render_document_canvas(svg_canvas, *font_res, theme, *svg_doc, Rect{0, 0, 320, 240}, 0.0f);
    // (145, 120) is off the diagonal line and inside the #FF3344 red circle; (160, 120) is on the #00FF00 green line!
    const size_t circle_idx = (120 * 320 + 145) * 4;
    CHECK(svg_canvas.pixels()[circle_idx + 0] > 200);
    CHECK(svg_canvas.pixels()[circle_idx + 1] < 90);
    const size_t center_idx = (120 * 320 + 160) * 4;
    CHECK(svg_canvas.pixels()[center_idx + 1] > 200);

    // 6. BMP & PPM native image decoding
    const std::string bmp_path = fs::join(paths.root, "tiny.bmp");
    REQUIRE_OK(fs::write_file_atomic(bmp_path, make_test_bmp_2x2()));
    auto bmp_doc = load_file_for_render(bmp_path);
    REQUIRE_OK(bmp_doc);
    CHECK(bmp_doc->kind == FileRenderKind::Image);
    CHECK_EQ(bmp_doc->image_canvas.width(), 2);
    CHECK_EQ(bmp_doc->image_canvas.height(), 2);
    CHECK(bmp_doc->image_canvas.pixels()[0] > 200);  // top-left pixel is red!

    const std::string ppm_path = fs::join(paths.root, "tiny.ppm");
    REQUIRE_OK(fs::write_file_atomic(ppm_path, std::string("P6\n2 2\n255\n") + std::string("\x00\xFF\x00\x00\x00\xFF\xFF\x00\x00\xFF\xFF\xFF", 12)));
    auto ppm_doc = load_file_for_render(ppm_path);
    REQUIRE_OK(ppm_doc);
    CHECK_EQ(ppm_doc->image_canvas.width(), 2);
    CHECK(ppm_doc->image_canvas.pixels()[1] > 200);  // top-left pixel is green!

    // 7. WAV waveform peak extraction
    AudioGenRequest areq;
    areq.mode = "melody";
    areq.content = "C4 E4 G4";
    areq.duration_s = 0.5;
    areq.sample_rate = 22050;
    auto ares = generate_local_audio(paths, areq);
    REQUIRE_OK(ares);
    auto wav_doc = load_file_for_render(ares->path);
    REQUIRE_OK(wav_doc);
    CHECK(wav_doc->kind == FileRenderKind::AudioWav);
    CHECK(!wav_doc->wav_peaks_max.empty());
    float max_peak = 0.0f;
    for (float p : wav_doc->wav_peaks_max) max_peak = std::max(max_peak, p);
    CHECK(max_peak > 0.05f);

    // 8. PDF 1.4 preview of our own generate_pdf_bytes()
    PdfOptions pdf_opts;
    pdf_opts.title = "Switch Architecture";
    auto pdf_bytes = generate_pdf_bytes("# Chapter 1\n\nTegra X1 Erista runs offline.", pdf_opts);
    REQUIRE_OK(pdf_bytes);
    const std::string pdf_path = fs::join(paths.root, "arch.pdf");
    REQUIRE_OK(fs::write_file_atomic(pdf_path, *pdf_bytes));
    auto pdf_doc = load_file_for_render(pdf_path);
    REQUIRE_OK(pdf_doc);
    CHECK(pdf_doc->kind == FileRenderKind::PdfPreview);
    CHECK_EQ(pdf_doc->pdf_title, std::string("Switch Architecture"));
    bool saw_erista = false;
    for (const auto& l : pdf_doc->lines) {
        if (l.text.find("Erista") != std::string::npos) saw_erista = true;
    }
    CHECK(saw_erista);

    // 9. Hex binary inspector
    const std::string bin_path = fs::join(paths.root, "blob.bin");
    REQUIRE_OK(fs::write_file_atomic(bin_path, std::string("\x7F\x45\x4C\x46\x00\x01\x02\x03SWITCH!!", 16)));
    auto bin_doc = load_file_for_render(bin_path);
    REQUIRE_OK(bin_doc);
    CHECK(bin_doc->kind == FileRenderKind::HexDump);
    CHECK(!bin_doc->lines.empty());
    CHECK(bin_doc->lines[0].text.find("7F 45 4C 46") != std::string::npos);

    cleanup_render_dir(paths.root);
}
