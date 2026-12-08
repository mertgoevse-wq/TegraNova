// Unit tests for the pure-C++17 PDF 1.4 generator and chat exporters.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdlib>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "test_framework.hpp"
#include "tn/fs.hpp"
#include "tn/pdf.hpp"

using namespace tn;

namespace {

bool verify_pdf_structure(const std::string& pdf, uint32_t* out_pages = nullptr) {
    if (pdf.compare(0, 8, "%PDF-1.4") != 0) return false;
    const auto eof = pdf.rfind("%%EOF");
    if (eof == std::string::npos || eof + 10 < pdf.size()) return false;
    const auto startxref = pdf.rfind("startxref");
    if (startxref == std::string::npos || startxref >= eof) return false;

    const std::string offset_str = pdf.substr(startxref + 9, eof - (startxref + 9));
    size_t xref_offset = 0;
    {
        std::istringstream iss(offset_str);
        if (!(iss >> xref_offset)) return false;
    }
    if (xref_offset >= startxref) return false;
    if (pdf.compare(xref_offset, 4, "xref") != 0) return false;

    std::istringstream xss(pdf.substr(xref_offset + 4, startxref - (xref_offset + 4)));
    size_t first_obj = 0;
    size_t obj_count = 0;
    if (!(xss >> first_obj >> obj_count) || first_obj != 0 || obj_count < 6) return false;

    for (size_t i = 0; i < obj_count; ++i) {
        size_t off = 0;
        int gen = 0;
        char flag = 0;
        if (!(xss >> off >> gen >> flag)) return false;
        if (i == 0) {
            if (flag != 'f') return false;
            continue;
        }
        if (flag != 'n' || off >= xref_offset) return false;
        const std::string expected_prefix = std::to_string(i) + " 0 obj";
        if (pdf.compare(off, expected_prefix.size(), expected_prefix) != 0) return false;
    }

    if (out_pages) {
        const auto pos = pdf.find("/Type /Pages");
        if (pos == std::string::npos) return false;
        const auto count_pos = pdf.find("/Count ", pos);
        if (count_pos == std::string::npos) return false;
        *out_pages = static_cast<uint32_t>(std::strtoul(pdf.c_str() + count_pos + 7, nullptr, 10));
    }
    return true;
}

}  // namespace

TEST_CASE(pdf_rejects_empty_input_and_invalid_font_size) {
    CHECK(!generate_pdf_bytes("").ok());
    PdfOptions bad;
    bad.font_size = 2.0f;
    CHECK(!generate_pdf_bytes("Hello", bad).ok());
}

TEST_CASE(pdf_builds_valid_xref_and_markdown_elements) {
    const std::string md =
        "# TegraNova Report\n\n"
        "## Overview\n\n"
        "This document tests **bold** text, `inline code`, and lists.\n\n"
        "- Item one\n"
        "- Item two with (parentheses) and \\backslash\n\n"
        "---\n\n"
        "### Lua Sample\n\n"
        "```lua\n"
        "for i = 1, 3 do\n"
        "  print(\"hello\", i)\n"
        "end\n"
        "```\n";

    PdfOptions opts;
    opts.title = "TegraNova Test";
    opts.subtitle = "Offline PDF 1.4 Engine";
    auto pdf = generate_pdf_bytes(md, opts);
    REQUIRE_OK(pdf);

    uint32_t pages = 0;
    CHECK(verify_pdf_structure(*pdf, &pages));
    CHECK_EQ(pages, static_cast<uint32_t>(1));
    CHECK(pdf->find("/BaseFont /Helvetica") != std::string::npos);
    CHECK(pdf->find("/BaseFont /Helvetica-Bold") != std::string::npos);
    CHECK(pdf->find("/BaseFont /Courier") != std::string::npos);
    CHECK(pdf->find("/Encoding /WinAnsiEncoding") != std::string::npos);
    CHECK(pdf->find("\\(parentheses\\)") != std::string::npos);
    CHECK(pdf->find("\\\\backslash") != std::string::npos);
    CHECK(pdf->find("Page 1 / 1") != std::string::npos);
}

TEST_CASE(pdf_encodes_german_umlauts_to_winansi_octal) {
    const std::string md = "Gr\xC3\xBC\xC3\x9F\x65 aus M\xC3\xBCnchen: \xC3\xA4\xC3\xB6\xC3\xBC \xC3\x84\xC3\x96\xC3\x9C \xE2\x82\xAC";
    PdfOptions opts;
    opts.title = "Umlaut Test";
    auto pdf = generate_pdf_bytes(md, opts);
    REQUIRE_OK(pdf);
    CHECK(verify_pdf_structure(*pdf));
    // ü = 0xFC (octal 374), ß = 0xDF (octal 337), € = 0x80 (octal 200)
    CHECK(pdf->find("\\374") != std::string::npos);
    CHECK(pdf->find("\\337") != std::string::npos);
    CHECK(pdf->find("\\200") != std::string::npos);
}

TEST_CASE(pdf_paginates_long_documents_across_multiple_pages) {
    std::string md = "# Long Document\n\n";
    for (int i = 1; i <= 120; ++i) {
        md += "- Entry " + std::to_string(i) +
              ": Deterministic CPU inference on Nintendo Switch Horizon OS with bounded arena memory.\n";
    }
    PdfOptions opts;
    opts.title = "Multi-Page Report";
    auto pdf = generate_pdf_bytes(md, opts);
    REQUIRE_OK(pdf);

    uint32_t pages = 0;
    CHECK(verify_pdf_structure(*pdf, &pages));
    CHECK(pages >= 2);
    CHECK(pdf->find("Page 1 / " + std::to_string(pages)) != std::string::npos);
    CHECK(pdf->find("Page " + std::to_string(pages) + " / " + std::to_string(pages)) != std::string::npos);
}

TEST_CASE(pdf_writes_files_and_exports_chat_transcripts) {
    const std::string dir = "build/testdata_pdf";
    REQUIRE_OK(fs::ensure_dirs(dir));
    const std::string pdf_path = fs::join(dir, "chat_export.pdf");
    const std::string md_path = fs::join(dir, "chat_export.md");

    const std::vector<std::pair<std::string, std::string>> messages = {
        {"user", "Explain how Q8_0 quantization works on Cortex-A57."},
        {"assistant", "## Q8_0 Summary\n\nEach block stores 32 signed 8-bit weights and one FP16 scale."},
    };

    auto pdf_res = export_chat_to_pdf(pdf_path, "Quantization Notes", messages);
    REQUIRE_OK(pdf_res);
    CHECK(pdf_res->pages >= 1);
    CHECK(pdf_res->bytes > 400);
    auto pdf_bytes = fs::read_file(pdf_path);
    REQUIRE_OK(pdf_bytes);
    CHECK(verify_pdf_structure(*pdf_bytes));

    auto md_res = export_chat_to_markdown(md_path, "Quantization Notes", messages);
    REQUIRE_OK(md_res);
    auto md_bytes = fs::read_file(md_path);
    REQUIRE_OK(md_bytes);
    CHECK(md_bytes->find("# Quantization Notes") != std::string::npos);
    CHECK(md_bytes->find("## User") != std::string::npos);
    CHECK(md_bytes->find("## Assistant") != std::string::npos);

    fs::remove_file(pdf_path);
    fs::remove_file(md_path);
}
