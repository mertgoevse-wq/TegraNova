// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "tn/download.hpp"
#include "tn/ui.hpp"

namespace tn {

enum class LibrarySource { HuggingFace, Civitai };
enum class LibraryKind { Text, Image, ImageAdapter };

struct LibraryFile {
    LibrarySource source = LibrarySource::HuggingFace;
    LibraryKind kind = LibraryKind::Text;
    std::string name;
    std::string url;
    std::string sha256;
    uint64_t bytes = 0;
};

std::vector<UiHubRow> library_starters(const HardwareProfile& hw, uint32_t context);
Json save_library_rows(const std::vector<UiHubRow>& rows);
std::vector<UiHubRow> load_library_rows(const Json& value);
Result<std::vector<LibraryFile>> library_files(HttpTransport& transport, LibrarySource source,
                                              const std::string& token, const std::string& id);
Result<DownloadTask> make_library_task(const LibraryFile& file, const Paths& paths);

}  // namespace tn
