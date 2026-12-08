// Pure-C++17 PDF 1.4 document writer and chat exporter.
// No external dependencies, exception-free, safe for Horizon OS and host builds.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "tn/status.hpp"

namespace tn {

struct PdfOptions {
    std::string title;
    std::string author = "TegraNova AI Studio";
    std::string subtitle;
    bool page_numbers = true;
    float font_size = 11.0f;
};

struct PdfSummary {
    std::string path;
    uint32_t pages = 0;
    uint64_t bytes = 0;
};

// Renders Markdown-formatted UTF-8 text into a standalone PDF 1.4 byte buffer.
Result<std::string> generate_pdf_bytes(const std::string& markdown, const PdfOptions& opts = {});

// Writes a PDF 1.4 file atomically to disk and returns page/byte summary.
Result<PdfSummary> write_pdf_file(const std::string& path, const std::string& markdown,
                                  const PdfOptions& opts = {});

// Exports a chat transcript (role, content pairs) as a styled PDF report.
Result<PdfSummary> export_chat_to_pdf(const std::string& path, const std::string& title,
                                      const std::vector<std::pair<std::string, std::string>>& messages);

// Exports a chat transcript (role, content pairs) as a Markdown document.
Result<uint64_t> export_chat_to_markdown(const std::string& path, const std::string& title,
                                         const std::vector<std::pair<std::string, std::string>>& messages);

}  // namespace tn
