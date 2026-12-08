// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/studio_image.hpp"

#include <algorithm>
#include <memory>

#include "tn/fs.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_SIMD
#define STBI_MAX_DIMENSIONS 2048
#include "stb_image.h"

namespace tn {
namespace {

constexpr uint64_t kMaxImageBytes = 10 * 1024 * 1024;

}  // namespace

Result<StudioRaster> decode_studio_image(const std::string& bytes) {
    using Raster = Result<StudioRaster>;
    if (bytes.empty() || bytes.size() > kMaxImageBytes)
        return Raster::failure(Code::Exhausted, "Image size must be between 1 byte and 10 MiB.");
    StudioRaster raster;
    const auto* data = reinterpret_cast<const stbi_uc*>(bytes.data());
    const int size = static_cast<int>(bytes.size());
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load_from_memory(data, size, &raster.width, &raster.height, nullptr, STBI_rgb_alpha), &stbi_image_free);
    if (!pixels) return Raster::failure(Code::ParseError, "Cannot decode PNG or JPEG (maximum 2048 × 2048).");
    const auto count = static_cast<size_t>(raster.width) * raster.height * 4;
    raster.pixels.assign(pixels.get(), pixels.get() + count);
    return Raster::success(std::move(raster));
}

Result<StudioRaster> load_studio_image(const std::string& path) {
    fs::Reader reader;
    const auto opened = reader.open(path);
    if (!opened.ok()) return Result<StudioRaster>::failure(opened);
    if (reader.size() == 0 || reader.size() > kMaxImageBytes)
        return Result<StudioRaster>::failure(Code::Exhausted, "Image exceeds 10 MiB.");
    std::string bytes(static_cast<size_t>(reader.size()), '\0');
    const auto read = reader.read(bytes.data(), bytes.size());
    if (!read.ok()) return Result<StudioRaster>::failure(read);
    return decode_studio_image(bytes);
}

void draw_studio_image(Canvas& canvas, const StudioRaster& image, Rect box) {
    if (image.width <= 0 || image.height <= 0 || box.w < 1 || box.h < 1) return;
    const float scale = std::min(box.w / image.width, box.h / image.height);
    const int width = std::max(1, static_cast<int>(image.width * scale));
    const int height = std::max(1, static_cast<int>(image.height * scale));
    const int left = static_cast<int>(box.cx() - width * 0.5f);
    const int top = static_cast<int>(box.cy() - height * 0.5f);
    for (int y = 0; y < height; ++y) {
        const size_t row = static_cast<size_t>(y * image.height / height) * image.width;
        for (int x = 0; x < width; ++x) {
            const size_t i = (row + x * image.width / width) * 4;
            canvas.blend_pixel(left + x, top + y,
                               Color(image.pixels[i], image.pixels[i + 1], image.pixels[i + 2], image.pixels[i + 3]));
        }
    }
}

}  // namespace tn
