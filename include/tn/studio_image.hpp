// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "tn/canvas.hpp"
#include "tn/http.hpp"

namespace tn {

struct StudioImage {
    std::string bytes;
    std::string extension;
};

struct StudioRaster {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels;
};

Result<StudioImage> generate_studio_image(HttpTransport& transport, const std::string& key, const std::string& prompt);
Result<StudioRaster> decode_studio_image(const std::string& bytes);
Result<StudioRaster> load_studio_image(const std::string& path);
void draw_studio_image(Canvas& canvas, const StudioRaster& image, Rect box);

}  // namespace tn
