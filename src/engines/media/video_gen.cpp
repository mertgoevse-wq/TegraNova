// Offline Stage-A procedural video frame generator + pure-C++17 GIF89a encoder.
// Writes PNG frame sequences under outputs/frames/ and looping GIF89a clips
// under outputs/videos/ with atomic JSON metadata tagged "stage_a_procedural".
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/media.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "tn/font.hpp"
#include "tn/fs.hpp"
#include "tn/platform.hpp"

namespace tn {
namespace {

constexpr float kPi = 3.14159265358979323846f;

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

uint64_t fnv1a_64(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    return h;
}

void push_le16(std::string& out, uint16_t v) {
    out.push_back(static_cast<char>(v & 0xFFu));
    out.push_back(static_cast<char>((v >> 8) & 0xFFu));
}

// 256-entry RGB palette: indices 0..215 = 6x6x6 RGB cube, 216..255 = 40 grayscale levels.
struct GifPalette {
    std::array<uint8_t, 256 * 3> rgb{};

    GifPalette() {
        int idx = 0;
        for (int r = 0; r < 6; ++r) {
            for (int g = 0; g < 6; ++g) {
                for (int b = 0; b < 6; ++b) {
                    rgb[idx * 3 + 0] = static_cast<uint8_t>(r * 51);
                    rgb[idx * 3 + 1] = static_cast<uint8_t>(g * 51);
                    rgb[idx * 3 + 2] = static_cast<uint8_t>(b * 51);
                    ++idx;
                }
            }
        }
        for (int i = 0; i < 40; ++i) {
            const uint8_t v = static_cast<uint8_t>((i * 255 + 19) / 39);
            rgb[idx * 3 + 0] = v;
            rgb[idx * 3 + 1] = v;
            rgb[idx * 3 + 2] = v;
            ++idx;
        }
    }

    uint8_t quantize(int r, int g, int b, int x, int y) const {
        static constexpr int kBayer4x4[4][4] = {
            {-8, 0, -6, 2},
            {4, -4, 6, -2},
            {-5, 3, -7, 1},
            {7, -1, 5, -3},
        };
        const int dither = kBayer4x4[y & 3][x & 3] * 2;
        const int dr = std::clamp(r + dither, 0, 255);
        const int dg = std::clamp(g + dither, 0, 255);
        const int db = std::clamp(b + dither, 0, 255);

        const int ri = (dr + 25) / 51;
        const int gi = (dg + 25) / 51;
        const int bi = (db + 25) / 51;
        const uint8_t cube_idx = static_cast<uint8_t>(ri * 36 + gi * 6 + bi);

        const int cr = ri * 51 - r;
        const int cg = gi * 51 - g;
        const int cb = bi * 51 - b;
        const int cube_err = cr * cr + cg * cg + cb * cb;

        const int luma = (r * 77 + g * 150 + b * 29) >> 8;
        const int ki = std::clamp((luma * 39 + 127) / 255, 0, 39);
        const uint8_t gray_idx = static_cast<uint8_t>(216 + ki);
        const int gv = rgb[gray_idx * 3];
        const int gr = gv - r;
        const int gg = gv - g;
        const int gb = gv - b;
        const int gray_err = gr * gr + gg * gg + gb * gb;

        return gray_err < cube_err ? gray_idx : cube_idx;
    }
};

class GifLzwWriter {
public:
    explicit GifLzwWriter(std::string& out) : out_(out) {
        out_.push_back(8);  // minimum LZW code size = 8 bits
        reset_table();
        emit_code(256);  // clear code
    }

    void encode(const std::vector<uint8_t>& indices) {
        if (indices.empty()) {
            finish();
            return;
        }
        int prefix = indices[0];
        for (size_t i = 1; i < indices.size(); ++i) {
            const uint8_t ch = indices[i];
            const uint32_t key = (static_cast<uint32_t>(prefix) << 8) | ch;
            const int found = lookup(key);
            if (found >= 0) {
                prefix = found;
            } else {
                emit_code(prefix);
                if (next_code_ < 4096) {
                    insert(key, static_cast<int16_t>(next_code_));
                    if (next_code_ == max_code_ && code_size_ < 12) {
                        ++code_size_;
                        max_code_ <<= 1;
                    }
                    ++next_code_;
                } else {
                    emit_code(256);  // clear
                    reset_table();
                }
                prefix = ch;
            }
        }
        emit_code(prefix);
        finish();
    }

private:
    static constexpr size_t kTableSize = 8192;

    void reset_table() {
        keys_.fill(0xFFFFFFFFu);
        vals_.fill(-1);
        next_code_ = 258;
        code_size_ = 9;
        max_code_ = 512;
    }

    int lookup(uint32_t key) const {
        size_t slot = ((key * 2654435761u) >> 19) & (kTableSize - 1);
        for (size_t probe = 0; probe < kTableSize; ++probe) {
            if (keys_[slot] == key) return vals_[slot];
            if (keys_[slot] == 0xFFFFFFFFu) return -1;
            slot = (slot + 1) & (kTableSize - 1);
        }
        return -1;
    }

    void insert(uint32_t key, int16_t code) {
        size_t slot = ((key * 2654435761u) >> 19) & (kTableSize - 1);
        while (keys_[slot] != 0xFFFFFFFFu) slot = (slot + 1) & (kTableSize - 1);
        keys_[slot] = key;
        vals_[slot] = code;
    }

    void emit_code(int code) {
        bit_buf_ |= static_cast<uint32_t>(code) << bit_count_;
        bit_count_ += code_size_;
        while (bit_count_ >= 8) {
            subblock_.push_back(static_cast<uint8_t>(bit_buf_ & 0xFFu));
            bit_buf_ >>= 8;
            bit_count_ -= 8;
            if (subblock_.size() == 255) flush_subblock();
        }
    }

    void flush_subblock() {
        if (subblock_.empty()) return;
        out_.push_back(static_cast<char>(subblock_.size()));
        out_.append(reinterpret_cast<const char*>(subblock_.data()), subblock_.size());
        subblock_.clear();
    }

    void finish() {
        emit_code(257);  // EOI
        if (bit_count_ > 0) {
            subblock_.push_back(static_cast<uint8_t>(bit_buf_ & 0xFFu));
            bit_buf_ = 0;
            bit_count_ = 0;
        }
        flush_subblock();
        out_.push_back(0);  // block terminator
    }

    std::string& out_;
    std::array<uint32_t, kTableSize> keys_{};
    std::array<int16_t, kTableSize> vals_{};
    int next_code_ = 258;
    int code_size_ = 9;
    int max_code_ = 512;
    uint32_t bit_buf_ = 0;
    int bit_count_ = 0;
    std::vector<uint8_t> subblock_;
};

uint8_t clamp8(float v) { return static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255)); }

void set_rgb(Canvas& c, int x, int y, float r, float g, float b) {
    auto& px = c.pixels();
    const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(c.width()) + static_cast<size_t>(x)) * 4;
    px[i + 0] = clamp8(r);
    px[i + 1] = clamp8(g);
    px[i + 2] = clamp8(b);
    px[i + 3] = 255;
}

void render_ken_burns_frame(Canvas& out, const StudioRaster& src, float t) {
    const int dw = out.width();
    const int dh = out.height();
    const float zoom = 1.0f + 0.22f * t;
    const float pan_x = 0.08f * (t - 0.5f);
    const float pan_y = 0.05f * std::sin(t * kPi);
    const float sw = static_cast<float>(src.width);
    const float sh = static_cast<float>(src.height);

    for (int y = 0; y < dh; ++y) {
        const float ny = (static_cast<float>(y) / static_cast<float>(dh) - 0.5f) / zoom + 0.5f + pan_y;
        const float sy = std::clamp(ny * (sh - 1.0f), 0.0f, std::max(0.0f, sh - 1.0f));
        const int y0 = static_cast<int>(sy);
        const int y1 = std::min(src.height - 1, y0 + 1);
        const float fy = sy - static_cast<float>(y0);
        for (int x = 0; x < dw; ++x) {
            const float nx = (static_cast<float>(x) / static_cast<float>(dw) - 0.5f) / zoom + 0.5f + pan_x;
            const float sx = std::clamp(nx * (sw - 1.0f), 0.0f, std::max(0.0f, sw - 1.0f));
            const int x0 = static_cast<int>(sx);
            const int x1 = std::min(src.width - 1, x0 + 1);
            const float fx = sx - static_cast<float>(x0);
            const uint8_t* p00 = src.pixels.data() + (static_cast<size_t>(y0) * src.width + x0) * 4;
            const uint8_t* p10 = src.pixels.data() + (static_cast<size_t>(y0) * src.width + x1) * 4;
            const uint8_t* p01 = src.pixels.data() + (static_cast<size_t>(y1) * src.width + x0) * 4;
            const uint8_t* p11 = src.pixels.data() + (static_cast<size_t>(y1) * src.width + x1) * 4;
            float rgb[3];
            for (int ch = 0; ch < 3; ++ch) {
                const float top = p00[ch] * (1.0f - fx) + p10[ch] * fx;
                const float bot = p01[ch] * (1.0f - fx) + p11[ch] * fx;
                rgb[ch] = top * (1.0f - fy) + bot * fy;
            }
            set_rgb(out, x, y, rgb[0], rgb[1], rgb[2]);
        }
    }
}

void render_procedural_frame(Canvas& c, const std::string& preset, const std::string& title, int frame_idx,
                            int total_frames, uint64_t seed) {
    const int w = c.width();
    const int h = c.height();
    const float t = static_cast<float>(frame_idx) / static_cast<float>(std::max(1, total_frames));
    const float phase = t * 2.0f * kPi;

    if (preset == "plasma" || preset == "waves") {
        for (int y = 0; y < h; ++y) {
            const float ny = static_cast<float>(y) / static_cast<float>(h);
            for (int x = 0; x < w; ++x) {
                const float nx = static_cast<float>(x) / static_cast<float>(w);
                const float v = std::sin(nx * 7.0f + phase) + std::cos(ny * 6.0f - phase) +
                                std::sin((nx + ny) * 5.0f + phase * 0.5f);
                const float r = 127.5f + 127.5f * std::sin(v + 0.0f);
                const float g = 127.5f + 127.5f * std::sin(v + 2.1f);
                const float b = 127.5f + 127.5f * std::sin(v + 4.2f);
                set_rgb(c, x, y, r, g, b);
            }
        }
    } else if (preset == "starfield") {
        c.clear(Color::rgb(0x050812));
        for (int i = 0; i < 64; ++i) {
            const uint64_t h0 = seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
            const float angle = static_cast<float>((h0 & 0xFFFFu)) / 65535.0f * 2.0f * kPi;
            const float speed = 0.35f + static_cast<float>(((h0 >> 16) & 0xFFu)) / 255.0f;
            float dist = std::fmod(static_cast<float>(((h0 >> 24) & 0xFFu)) / 255.0f + t * speed, 1.0f);
            const float px = static_cast<float>(w) * 0.5f + std::cos(angle) * dist * static_cast<float>(w) * 0.58f;
            const float py = static_cast<float>(h) * 0.5f + std::sin(angle) * dist * static_cast<float>(h) * 0.58f;
            const Color col = (i % 4 == 0) ? Color::rgb(0x7CA4FF) : Color::rgb(0xE9EEF7);
            c.fill_circle(px, py, 0.8f + dist * 2.1f, col.with_alpha(static_cast<uint8_t>(90 + dist * 165)));
        }
    } else if (preset == "orbit") {
        c.gradient_rect(Rect{0, 0, static_cast<float>(w), static_cast<float>(h)},
                        Color::rgb(0x070B14), Color::rgb(0x0E1629));
        const float cx = static_cast<float>(w) * 0.5f;
        const float cy = static_cast<float>(h) * 0.5f;
        const float base_r = std::min(cx, cy) * 0.72f;
        c.fill_circle(cx, cy, base_r * 0.16f, Color::rgb(0xF2B24C));
        for (int p = 0; p < 3; ++p) {
            const float r = base_r * (0.38f + static_cast<float>(p) * 0.28f);
            c.fill_ring(cx, cy, r + 1.0f, r - 1.0f, Color::rgb(0x232B3A));
            const float a = phase * static_cast<float>(p + 1) + static_cast<float>(p) * 1.4f;
            const Color pc = p == 0 ? Color::rgb(0x2BD9A6) : (p == 1 ? Color::rgb(0x5B8CFF) : Color::rgb(0xFF6B7D));
            c.fill_circle(cx + std::cos(a) * r, cy + std::sin(a) * r, 4.5f + p * 1.2f, pc);
        }
    } else if (preset == "matrix") {
        c.clear(Color::rgb(0x040B07));
        const int cols = std::max(8, w / 10);
        for (int col = 0; col < cols; ++col) {
            const uint64_t ch = seed ^ (static_cast<uint64_t>(col) * 1315423911ULL);
            const float off = static_cast<float>((ch & 0xFFu)) / 255.0f;
            const float head = std::fmod(off + t * (1.0f + static_cast<float>((ch >> 8) & 3u) * 0.5f), 1.0f);
            for (int seg = 0; seg < 6; ++seg) {
                const float y = (head - static_cast<float>(seg) * 0.06f) * static_cast<float>(h);
                const uint8_t g = static_cast<uint8_t>(240 - seg * 34);
                c.fill_rect(Rect{static_cast<float>(col * 10 + 2), y, 5.0f, 6.0f}, Color(30, g, 110, 230));
            }
        }
    } else if (preset == "title_card") {
        c.gradient_rect(Rect{0, 0, static_cast<float>(w), static_cast<float>(h)},
                        Color::rgb(0x0A1020), Color::rgb(0x162444));
        const float sweep = -0.3f + 1.6f * t;
        c.fill_circle(sweep * static_cast<float>(w), static_cast<float>(h) * 0.45f,
                      static_cast<float>(std::min(w, h)) * 0.4f, Color::rgb(0x5B8CFF, 42));
        auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
        if (font.ok()) {
            const float sz = std::max(12.0f, static_cast<float>(h) * 0.14f);
            const std::string text = title.empty() ? std::string("TegraNova") : title;
            c.text_center(*font, font->ellipsize(text, sz, static_cast<float>(w) * 0.85f),
                          Rect{0, 0, static_cast<float>(w), static_cast<float>(h)}, sz, Color::rgb(0xE9EEF7));
        }
    } else {
        // aurora (default)
        for (int y = 0; y < h; ++y) {
            const float ny = static_cast<float>(y) / static_cast<float>(h);
            for (int x = 0; x < w; ++x) {
                const float nx = static_cast<float>(x) / static_cast<float>(w);
                const float wave = 0.36f + 0.14f * std::sin(nx * 6.0f + phase) + 0.08f * std::cos(nx * 10.0f - phase);
                const float glow = std::exp(-std::pow((ny - wave) * 7.5f, 2.0f));
                float r = 8.0f + glow * (50.0f + 70.0f * std::sin(nx * 3.0f + phase));
                float g = 14.0f + glow * 225.0f;
                float b = 30.0f + (1.0f - ny) * 28.0f + glow * 165.0f;
                if (ny > 0.78f + 0.04f * std::sin(nx * 9.0f)) {
                    r = 9.0f; g = 12.0f; b = 20.0f;
                }
                set_rgb(c, x, y, r, g, b);
            }
        }
    }
}

}  // namespace

Result<std::string> encode_gif_animation(const std::vector<StudioRaster>& frames, int delay_cs) {
    using Out = Result<std::string>;
    if (frames.empty()) return Out::failure(Code::InvalidArgument, "GIF encoder requires at least one frame.");
    const int w = frames.front().width;
    const int h = frames.front().height;
    if (w <= 0 || h <= 0 || w > 1280 || h > 1280)
        return Out::failure(Code::InvalidArgument, "GIF dimensions must be between 1 and 1280.");
    const size_t expected_rgba = static_cast<size_t>(w) * static_cast<size_t>(h) * 4;
    for (const auto& f : frames) {
        if (f.width != w || f.height != h || f.pixels.size() != expected_rgba)
            return Out::failure(Code::InvalidArgument, "All GIF frames must match dimensions and RGBA layout.");
    }

    const GifPalette pal;
    const uint16_t delay = static_cast<uint16_t>(std::clamp(delay_cs, 2, 600));
    std::string gif;
    gif.reserve(1024 + frames.size() * static_cast<size_t>(w) * static_cast<size_t>(h) / 2);

    // Header + Logical Screen Descriptor
    gif += "GIF89a";
    push_le16(gif, static_cast<uint16_t>(w));
    push_le16(gif, static_cast<uint16_t>(h));
    gif.push_back(static_cast<char>(0xF7u));  // GCT present, 8-bit color, 256 entries
    gif.push_back(0);
    gif.push_back(0);
    gif.append(reinterpret_cast<const char*>(pal.rgb.data()), pal.rgb.size());

    // NETSCAPE2.0 infinite loop extension
    const unsigned char loop_ext[] = {
        0x21, 0xFF, 0x0B, 'N', 'E', 'T', 'S', 'C', 'A', 'P', 'E', '2', '.', '0',
        0x03, 0x01, 0x00, 0x00, 0x00,
    };
    gif.append(reinterpret_cast<const char*>(loop_ext), sizeof(loop_ext));

    std::vector<uint8_t> indices(static_cast<size_t>(w) * static_cast<size_t>(h));
    for (const auto& frame : frames) {
        // Graphic Control Extension
        gif.push_back(0x21);
        gif.push_back(static_cast<char>(0xF9u));
        gif.push_back(0x04);
        gif.push_back(0x04);  // disposal method = do not dispose
        push_le16(gif, delay);
        gif.push_back(0x00);
        gif.push_back(0x00);

        // Image Descriptor
        gif.push_back(0x2C);
        push_le16(gif, 0);
        push_le16(gif, 0);
        push_le16(gif, static_cast<uint16_t>(w));
        push_le16(gif, static_cast<uint16_t>(h));
        gif.push_back(0x00);

        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 4;
                indices[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] =
                    pal.quantize(frame.pixels[i], frame.pixels[i + 1], frame.pixels[i + 2], x, y);
            }
        }
        GifLzwWriter writer(gif);
        writer.encode(indices);
    }
    gif.push_back(0x3B);  // GIF trailer
    return Out::success(std::move(gif));
}

Result<GeneratedVideoResult> generate_local_video(const Paths& paths, const VideoGenRequest& req) {
    using Out = Result<GeneratedVideoResult>;
    const std::string preset = to_lower(req.preset.empty() ? std::string("aurora") : req.preset);
    const int w = std::clamp(req.width, 32, 640);
    const int h = std::clamp(req.height, 32, 480);
    const int n_frames = std::clamp(req.frames, 2, 60);
    const int fps = std::clamp(req.fps, 1, 30);
    const uint64_t seed =
        req.seed != 0 ? req.seed : (static_cast<uint64_t>(Clock::monotonic_ns()) ^ fnv1a_64(req.title + preset));

    StudioRaster kb_source;
    const bool ken_burns = preset == "ken_burns" || !req.source_image.empty();
    if (ken_burns) {
        if (req.source_image.empty())
            return Out::failure(Code::InvalidArgument, "ken_burns requires a source_image path.");
        auto loaded = load_studio_image(req.source_image);
        if (!loaded.ok()) return Out::failure(loaded.status);
        kb_source = std::move(*loaded);
    }

    const std::string videos_dir = fs::join(paths.outputs, "videos");
    const std::string frames_root = fs::join(paths.outputs, "frames");
    Status mk = fs::ensure_dirs(videos_dir);
    if (!mk.ok()) return Out::failure(mk);
    mk = fs::ensure_dirs(frames_root);
    if (!mk.ok()) return Out::failure(mk);

    unsigned suffix = 0;
    std::string clip_id;
    std::string gif_path;
    std::string frames_dir;
    std::string meta_path;
    do {
        clip_id = "clip-" + preset + "-" + std::to_string(seed % 1000000ULL) + "-" + std::to_string(suffix++);
        gif_path = fs::join(videos_dir, clip_id + ".gif");
        frames_dir = fs::join(frames_root, clip_id);
        meta_path = fs::join(videos_dir, clip_id + ".json");
    } while (fs::exists(gif_path));

    mk = fs::ensure_dirs(frames_dir);
    if (!mk.ok()) return Out::failure(mk);

    std::vector<StudioRaster> rasters;
    rasters.reserve(static_cast<size_t>(n_frames));
    for (int f = 0; f < n_frames; ++f) {
        Canvas frame_canvas(w, h);
        if (ken_burns) {
            const float t = n_frames > 1 ? static_cast<float>(f) / static_cast<float>(n_frames - 1) : 0.0f;
            render_ken_burns_frame(frame_canvas, kb_source, t);
        } else {
            render_procedural_frame(frame_canvas, preset, req.title, f, n_frames, seed);
        }
        char fname[32];
        std::snprintf(fname, sizeof(fname), "frame_%04d.png", f + 1);
        const std::string png_path = fs::join(frames_dir, fname);
        const std::string tmp = png_path + ".tmp";
        std::string err;
        if (!frame_canvas.write_png(tmp, &err)) {
            fs::remove_file(tmp);
            return Out::failure(Code::IoError, err);
        }
        const Status rn = fs::rename(tmp, png_path);
        if (!rn.ok()) {
            fs::remove_file(tmp);
            return Out::failure(rn);
        }
        rasters.push_back(StudioRaster{w, h, std::move(frame_canvas.pixels())});
    }

    const int delay_cs = std::max(2, (100 + fps / 2) / fps);
    auto gif_bytes = encode_gif_animation(rasters, delay_cs);
    if (!gif_bytes.ok()) return Out::failure(gif_bytes.status);
    const Status gw = fs::write_file_atomic(gif_path, *gif_bytes);
    if (!gw.ok()) return Out::failure(gw);

    Json meta = Json::object();
    meta["schema"] = "tegranova.video/1";
    meta["stage"] = "stage_a_procedural";
    meta["preset"] = preset;
    meta["title"] = req.title;
    meta["width"] = w;
    meta["height"] = h;
    meta["frames"] = n_frames;
    meta["fps"] = fps;
    meta["seed"] = seed;
    meta["gif_path"] = gif_path;
    meta["frames_dir"] = frames_dir;
    meta["created_at"] = Clock::iso8601_now();
    const Status mw = meta.write_file(meta_path, 2);
    if (!mw.ok()) return Out::failure(mw);

    GeneratedVideoResult out;
    out.gif_path = gif_path;
    out.frames_dir = frames_dir;
    out.metadata_path = meta_path;
    out.width = w;
    out.height = h;
    out.frames = n_frames;
    out.fps = fps;
    out.gif_bytes = static_cast<uint64_t>(gif_bytes->size());
    return Out::success(std::move(out));
}

Result<std::vector<StudioRaster>> load_video_clip_frames(const std::string& frames_dir, size_t max_frames) {
    using Out = Result<std::vector<StudioRaster>>;
    auto files = fs::list_dir(frames_dir);
    if (!files.ok()) return Out::failure(files.status);
    std::vector<std::string> pngs;
    for (const auto& f : *files) {
        if (fs::extension(f) == "png") pngs.push_back(f);
    }
    std::sort(pngs.begin(), pngs.end());
    if (pngs.empty()) return Out::failure(Code::NotFound, "No PNG frames found in " + frames_dir);

    std::vector<StudioRaster> frames;
    const size_t limit = std::min(pngs.size(), max_frames);
    frames.reserve(limit);
    for (size_t i = 0; i < limit; ++i) {
        auto img = load_studio_image(fs::join(frames_dir, pngs[i]));
        if (!img.ok()) return Out::failure(img.status);
        frames.push_back(std::move(*img));
    }
    return Out::success(std::move(frames));
}

}  // namespace tn
