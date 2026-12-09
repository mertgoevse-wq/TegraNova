// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "tn/download.hpp"
#include "tn/ui.hpp"

namespace tn {

enum class LibrarySource { HuggingFace, Civitai };
enum class LibraryKind { Text, TextAdapter, Image, ImageAdapter, Extension };
enum class LibraryCategory { All, Models, Abliterated, Loras, Extensions };

const char* library_category_name(LibraryCategory category);
LibraryCategory next_library_category(LibraryCategory category);

struct LibraryFile {
    LibrarySource source = LibrarySource::HuggingFace;
    LibraryKind kind = LibraryKind::Text;
    std::string name;
    std::string url;
    std::string sha256;
    uint64_t bytes = 0;
};

std::vector<UiHubRow> library_starters(const HardwareProfile& hw, uint32_t context);
std::vector<UiHubRow> library_catalog_starters(const HardwareProfile& hw, uint32_t context, LibrarySource source,
                                               LibraryCategory category);
Json save_library_rows(const std::vector<UiHubRow>& rows);
std::vector<UiHubRow> load_library_rows(const Json& value);
Result<std::vector<LibraryFile>> library_files(HttpTransport& transport, LibrarySource source,
                                              const std::string& token, const std::string& id,
                                              bool allow_unfiltered = false);
Result<DownloadTask> make_library_task(const LibraryFile& file, const Paths& paths);

}  // namespace tn
