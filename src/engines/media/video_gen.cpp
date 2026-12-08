// Unified offline video generator & Higgsfield-style Cinema Studio engine:
// Stage-A procedural clips + GIF89a encoder + 12 virtual camera trajectories +
// 6 LUT looks + 4 procedural 3D scenes + pure-C++17 RIFF AVI1 / MJPG muxer.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/cinema.hpp"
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
#include "tn/json.hpp"
#include "tn/platform.hpp"
#include "tn/studio_image.hpp"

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

uint8_t clamp8(float v) {
    const int iv = static_cast<int>(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    return static_cast<uint8_t>(std::clamp(iv, 0, 255));
}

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

// ------------------------------------------------------------ Cinema Studio

namespace {

uint32_t splitmix32(uint32_t x) {
    x += 0x9E3779B9u;
    x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
    x = (x ^ (x >> 13)) * 0xC2B2AE35u;
    return x ^ (x >> 16);
}

float hash01(uint32_t x) { return static_cast<float>(splitmix32(x) & 0xFFFFu) / 65535.0f; }

float smoothstep(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float ease_in_out_cubic(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    return t < 0.5f ? 4.0f * t * t * t : 1.0f - std::pow(-2.0f * t + 2.0f, 3.0f) * 0.5f;
}

std::string sanitize_slug(const std::string& s, const std::string& fallback) {
    std::string out;
    for (unsigned char ch : s) {
        if (std::isalnum(ch)) out.push_back(static_cast<char>(std::tolower(ch)));
        else if ((ch == ' ' || ch == '-' || ch == '_') && (out.empty() || out.back() != '_')) out.push_back('_');
    }
    while (!out.empty() && out.back() == '_') out.pop_back();
    if (out.empty()) return fallback;
    if (out.size() > 28) out.resize(28);
    return out;
}

struct CameraPose {
    float zoom = 1.0f;
    float pan_x = 0.0f;
    float pan_y = 0.0f;
    float yaw = 0.0f;
    float pitch = 0.0f;
    float roll = 0.0f;
    float blur_x = 0.0f;
    float blur_y = 0.0f;
    float radial_blur = 0.0f;
    float blend_b = 0.0f;
};

CameraPose evaluate_camera_pose(const std::string& cam, float t, int lens_mm, uint64_t seed) {
    CameraPose p;
    const float fov_scale = 35.0f / static_cast<float>(std::clamp(lens_mm, 18, 120));
    const float e = ease_in_out_cubic(t);

    if (cam == "dolly_in") {
        p.zoom = 1.0f + 0.55f * e;
        p.radial_blur = 0.15f;
    } else if (cam == "dolly_out") {
        p.zoom = 1.55f - 0.50f * e;
        p.radial_blur = 0.12f;
    } else if (cam == "crash_zoom") {
        const float surge = std::pow(t, 2.2f);
        p.zoom = 1.0f + 1.15f * surge;
        p.roll = 0.04f * std::sin(t * kPi);
        p.radial_blur = 0.65f * t;
    } else if (cam == "bullet_time") {
        const float arc = (e - 0.5f) * 2.0f;
        p.yaw = arc * 0.42f * fov_scale;
        p.pan_x = -arc * 0.22f;
        p.zoom = 1.12f + 0.08f * std::sin(t * kPi);
        p.roll = arc * 0.05f;
        p.blur_x = 0.014f;
    } else if (cam == "fpv_drone") {
        p.zoom = 1.08f + 0.45f * e;
        p.roll = 0.22f * std::sin(t * 2.0f * kPi);
        p.pitch = -0.14f * std::sin(t * kPi);
        p.pan_x = 0.18f * std::sin(t * 2.0f * kPi);
        p.pan_y = -0.12f * std::cos(t * kPi);
        p.blur_x = 0.015f;
        p.blur_y = 0.010f;
        p.radial_blur = 0.30f;
    } else if (cam == "crane_up") {
        p.pan_y = 0.28f * (0.5f - e);
        p.pitch = -0.22f * e;
        p.zoom = 1.15f - 0.12f * e;
        p.blur_y = 0.012f;
    } else if (cam == "handheld") {
        const uint32_t s0 = static_cast<uint32_t>(seed);
        const float wx = (hash01(s0 + static_cast<uint32_t>(t * 17.0f)) - 0.5f) * 0.06f;
        const float wy = (hash01(s0 + 100u + static_cast<uint32_t>(t * 19.0f)) - 0.5f) * 0.05f;
        p.pan_x = 0.04f * std::sin(t * 3.1f * kPi) + wx;
        p.pan_y = 0.03f * std::cos(t * 4.3f * kPi) + wy;
        p.roll = 0.05f * std::sin(t * 5.0f * kPi);
        p.zoom = 1.08f + 0.06f * std::sin(t * 2.0f * kPi);
    } else if (cam == "dutch_angle") {
        p.roll = -0.28f + 0.56f * e;
        p.zoom = 1.18f;
        p.yaw = 0.14f * std::sin(t * kPi);
    } else if (cam == "whip_pan") {
        const float whip = ease_in_out_cubic(std::clamp((t - 0.25f) / 0.5f, 0.0f, 1.0f));
        p.pan_x = -0.85f * whip;
        p.blend_b = smoothstep(std::clamp((t - 0.42f) / 0.18f, 0.0f, 1.0f));
        p.blur_x = 0.06f * std::sin(whip * kPi);
        p.zoom = 1.10f;
    } else if (cam == "arc_orbit") {
        const float angle = (e - 0.5f) * 0.72f;
        p.yaw = angle * fov_scale;
        p.pan_x = std::sin(angle) * 0.25f;
        p.zoom = 1.10f + 0.12f * (1.0f - std::fabs(angle));
        p.blur_x = 0.012f;
    } else if (cam == "vertigo_dolly") {
        p.zoom = 1.0f + 0.35f * e;
        p.yaw = 0.24f * (e - 0.5f);
        p.pitch = 0.10f * std::sin(t * kPi);
        p.radial_blur = 0.22f;
    } else if (cam == "keyframe_morph") {
        p.zoom = 1.04f + 0.10f * std::sin(t * kPi);
        p.blend_b = e;
        p.yaw = 0.10f * std::sin(t * kPi);
    } else {
        p.zoom = 1.0f + 0.3f * e;
    }
    return p;
}

void render_procedural_setpiece(Canvas& out, const std::string& scene, const CameraPose& pose, float t, uint64_t seed) {
    const int w = out.width();
    const int h = out.height();
    const float aspect = static_cast<float>(w) / std::max(1, h);
    auto* px = out.pixels().data();

    const float yaw_shift = std::sin(pose.yaw) * 0.38f + pose.pan_x * 0.45f;
    const float pitch_shift = std::sin(pose.pitch) * 0.35f + pose.pan_y * 0.45f;

    for (int y = 0; y < h; ++y) {
        const float ny = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) * 2.0f - 1.0f;
        for (int x = 0; x < w; ++x) {
            const float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) * 2.0f - 1.0f;
            const float c = std::cos(-pose.roll);
            const float s = std::sin(-pose.roll);
            const float ux = (nx * c - ny * s) / std::max(0.4f, pose.zoom) + yaw_shift;
            const float uy = (nx * s + ny * c) / std::max(0.4f, pose.zoom) + pitch_shift;

            float r = 10.0f, g = 14.0f, b = 26.0f;
            if (scene == "monolith_desert") {
                if (uy < 0.08f) {
                    const float sky = std::clamp((0.08f - uy) * 0.9f, 0.0f, 1.0f);
                    r = 215.0f * (1.0f - sky) + 22.0f * sky;
                    g = 115.0f * (1.0f - sky) + 34.0f * sky;
                    b = 88.0f * (1.0f - sky) + 74.0f * sky;
                    const float sun_d = std::hypot((ux - 0.18f) * aspect, uy + 0.25f);
                    if (sun_d < 0.22f) {
                        const float k = 1.0f - sun_d / 0.22f;
                        r += 90.0f * k;
                        g += 120.0f * k;
                        b += 65.0f * k;
                    }
                } else {
                    const float z = 0.6f / std::max(0.03f, uy - 0.05f);
                    const float gx = ux * z;
                    const float dune = 0.5f + 0.5f * std::sin(gx * 0.8f + z * 0.5f);
                    r = 95.0f + 55.0f * dune;
                    g = 52.0f + 30.0f * dune;
                    b = 34.0f + 16.0f * dune;
                }
                if (std::fabs(ux) < 0.13f && uy > -0.45f && uy < 0.42f) {
                    const float rim = 1.0f - std::fabs(ux) / 0.13f;
                    r = 16.0f + 42.0f * rim * (0.5f + 0.5f * std::sin(t * 4.0f));
                    g = 20.0f + 48.0f * rim;
                    b = 32.0f + 78.0f * rim;
                }
            } else if (scene == "orbital_stage") {
                const float dx = ux * aspect;
                const float dy = uy;
                const float rad = std::hypot(dx, dy);
                const float ang = std::atan2(dy, dx) + t * kPi;
                const float ring1 = std::exp(-std::fabs(rad - 0.52f) * 32.0f);
                const float ring2 = std::exp(-std::fabs(rad - 0.34f) * 40.0f);
                const float star = hash01(static_cast<uint32_t>(x * 374761393u + y * 668265263u + seed)) > 0.994f ? 1.0f : 0.0f;
                r = 8.0f + ring1 * 45.0f + ring2 * 210.0f + star * 210.0f;
                g = 12.0f + ring1 * 185.0f + ring2 * 95.0f + star * 220.0f;
                b = 28.0f + ring1 * 235.0f + ring2 * 190.0f + star * 245.0f;
                if (rad < 0.21f) {
                    const float spec = std::clamp(1.0f - std::hypot(dx + 0.06f, dy + 0.06f) / 0.22f, 0.0f, 1.0f);
                    r = 30.0f + 140.0f * spec * (0.6f + 0.4f * std::cos(ang));
                    g = 70.0f + 150.0f * spec;
                    b = 140.0f + 115.0f * spec;
                }
            } else if (scene == "neon_tunnel") {
                const float dx = ux * aspect;
                const float dy = uy;
                const float rad = std::max(0.05f, std::hypot(dx, dy));
                const float depth = 0.5f / rad - t * 3.0f;
                const float theta = std::atan2(dy, dx);
                const float grid = (std::fabs(std::sin(depth * 6.0f)) > 0.90f ||
                                    std::fabs(std::sin(theta * 8.0f)) > 0.92f)
                                       ? 1.0f
                                       : 0.0f;
                const float glow = std::clamp(1.0f - rad, 0.0f, 1.0f);
                r = 14.0f + grid * 220.0f + glow * 90.0f;
                g = 10.0f + grid * 70.0f + glow * 130.0f;
                b = 28.0f + grid * 240.0f + glow * 210.0f;
            } else {
                if (uy < 0.05f) {
                    const float horizon = std::clamp(1.0f - std::fabs(uy - 0.05f) * 2.2f, 0.0f, 1.0f);
                    r = 18.0f + 195.0f * horizon * horizon;
                    g = 12.0f + 55.0f * horizon;
                    b = 42.0f + 120.0f * horizon;
                    const float sun_d = std::hypot((ux) * aspect, uy + 0.16f);
                    if (sun_d < 0.30f && (std::sin(uy * 42.0f) > -0.2f || uy < -0.15f)) {
                        const float band = std::clamp((-uy + 0.15f) * 2.2f, 0.0f, 1.0f);
                        r = 250.0f;
                        g = 75.0f + 165.0f * band;
                        b = 120.0f * (1.0f - band) + 45.0f;
                    }
                    const int bcol = static_cast<int>(std::floor((ux + 2.0f) * 18.0f));
                    const float bh = 0.05f + 0.24f * hash01(static_cast<uint32_t>(bcol * 131 + seed));
                    if (uy > 0.05f - bh) {
                        r = 14.0f;
                        g = 16.0f;
                        b = 30.0f;
                    }
                } else {
                    const float z = 1.0f / std::max(0.04f, uy - 0.04f);
                    const float gx = ux * z * 1.4f;
                    const float gz = z + t * 4.0f;
                    const float line_x = std::fabs(std::fmod(std::fabs(gx), 1.0f) - 0.5f);
                    const float line_z = std::fabs(std::fmod(std::fabs(gz), 1.0f) - 0.5f);
                    const bool neon = (line_x > 0.44f || line_z > 0.44f);
                    const float fade = std::clamp(2.4f / z, 0.0f, 1.0f);
                    r = 10.0f + (neon ? 35.0f * fade : 0.0f);
                    g = 14.0f + (neon ? 225.0f * fade : 0.0f);
                    b = 26.0f + (neon ? 255.0f * fade : 0.0f);
                }
            }
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            px[idx + 0] = clamp8(r);
            px[idx + 1] = clamp8(g);
            px[idx + 2] = clamp8(b);
            px[idx + 3] = 255;
        }
    }
}

inline void sample_bilinear(const StudioRaster& img, float u, float v, float& r, float& g, float& b) {
    u = std::clamp(u, 0.0f, 1.0f);
    v = std::clamp(v, 0.0f, 1.0f);
    const float fx = u * static_cast<float>(std::max(1, img.width - 1));
    const float fy = v * static_cast<float>(std::max(1, img.height - 1));
    const int x0 = std::clamp(static_cast<int>(fx), 0, img.width - 1);
    const int y0 = std::clamp(static_cast<int>(fy), 0, img.height - 1);
    const int x1 = std::min(x0 + 1, img.width - 1);
    const int y1 = std::min(y0 + 1, img.height - 1);
    const float wx = fx - static_cast<float>(x0);
    const float wy = fy - static_cast<float>(y0);

    const auto at = [&](int px, int py, int c) -> float {
        return static_cast<float>(img.pixels[(static_cast<size_t>(py) * img.width + px) * 4 + c]);
    };
    r = (at(x0, y0, 0) * (1 - wx) + at(x1, y0, 0) * wx) * (1 - wy) +
        (at(x0, y1, 0) * (1 - wx) + at(x1, y1, 0) * wx) * wy;
    g = (at(x0, y0, 1) * (1 - wx) + at(x1, y0, 1) * wx) * (1 - wy) +
        (at(x0, y1, 1) * (1 - wx) + at(x1, y1, 1) * wx) * wy;
    b = (at(x0, y0, 2) * (1 - wx) + at(x1, y0, 2) * wx) * (1 - wy) +
        (at(x0, y1, 2) * (1 - wx) + at(x1, y1, 2) * wx) * wy;
}

void warp_keyframes(Canvas& out, const StudioRaster& a, const StudioRaster* b, const CameraPose& pose) {
    const int w = out.width();
    const int h = out.height();
    const float cr = std::cos(-pose.roll);
    const float sr = std::sin(-pose.roll);
    auto* px = out.pixels().data();

    const int taps = (std::fabs(pose.blur_x) > 0.002f || std::fabs(pose.blur_y) > 0.002f || pose.radial_blur > 0.05f) ? 3 : 1;

    for (int y = 0; y < h; ++y) {
        const float ny = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) - 0.5f;
        for (int x = 0; x < w; ++x) {
            const float nx = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) - 0.5f;

            float sum_r = 0.0f, sum_g = 0.0f, sum_b = 0.0f;
            for (int tap = 0; tap < taps; ++tap) {
                const float kt = (taps == 1) ? 0.0f : (static_cast<float>(tap) / static_cast<float>(taps - 1) - 0.5f);
                const float rx = (nx * cr - ny * sr) / std::max(0.35f, pose.zoom * (1.0f + kt * pose.radial_blur * 0.06f));
                const float ry = (nx * sr + ny * cr) / std::max(0.35f, pose.zoom * (1.0f + kt * pose.radial_blur * 0.06f));

                const float persp = std::max(0.45f, 1.0f + rx * std::sin(pose.yaw) * 0.65f + ry * std::sin(pose.pitch) * 0.65f);
                const float u = rx / persp + 0.5f + pose.pan_x * 0.45f + kt * pose.blur_x;
                const float v = ry / persp + 0.5f + pose.pan_y * 0.45f + kt * pose.blur_y;

                float r1 = 0.0f, g1 = 0.0f, b1 = 0.0f;
                sample_bilinear(a, u, v, r1, g1, b1);
                if (b && pose.blend_b > 0.001f) {
                    float r2 = 0.0f, g2 = 0.0f, b2 = 0.0f;
                    sample_bilinear(*b, u, v, r2, g2, b2);
                    const float kb = pose.blend_b;
                    r1 = r1 * (1.0f - kb) + r2 * kb;
                    g1 = g1 * (1.0f - kb) + g2 * kb;
                    b1 = b1 * (1.0f - kb) + b2 * kb;
                }
                sum_r += r1;
                sum_g += g1;
                sum_b += b1;
            }
            const float inv = 1.0f / static_cast<float>(taps);
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            px[idx + 0] = clamp8(sum_r * inv);
            px[idx + 1] = clamp8(sum_g * inv);
            px[idx + 2] = clamp8(sum_b * inv);
            px[idx + 3] = 255;
        }
    }
}

void apply_cinema_grade_and_fx(Canvas& c, const CinemaRequest& req, int frame_idx, float t) {
    const int w = c.width();
    const int h = c.height();
    const std::string look = to_lower(req.look);
    auto* px = c.pixels().data();
    const int bar_h = req.letterbox ? std::max(2, static_cast<int>(h * 0.11f)) : 0;
    const float grain_amp = static_cast<float>(std::clamp(req.film_grain, 0.0, 1.0)) * 24.0f;

    for (int y = 0; y < h; ++y) {
        if (y < bar_h || y >= h - bar_h) {
            for (int x = 0; x < w; ++x) {
                const size_t i = (static_cast<size_t>(y) * w + x) * 4;
                px[i + 0] = 6;
                px[i + 1] = 7;
                px[i + 2] = 10;
            }
            continue;
        }
        const float ny = (static_cast<float>(y) / static_cast<float>(h)) * 2.0f - 1.0f;
        const float flare_y = std::exp(-std::fabs(ny + 0.18f) * 28.0f);
        for (int x = 0; x < w; ++x) {
            const size_t i = (static_cast<size_t>(y) * w + x) * 4;
            float r = px[i + 0];
            float g = px[i + 1];
            float b = px[i + 2];
            const float lum = (0.299f * r + 0.587f * g + 0.114f * b) / 255.0f;

            if (look == "teal_orange") {
                const float sh = 1.0f - lum;
                r = r * (0.85f + 0.35f * lum) + 12.0f * lum;
                g = g * 0.96f + 14.0f * sh;
                b = b * (1.15f - 0.30f * lum) + 22.0f * sh;
            } else if (look == "cyberpunk") {
                r = r * 1.15f + (1.0f - lum) * 32.0f;
                g = g * 0.85f + lum * 28.0f;
                b = b * 1.25f + 26.0f;
            } else if (look == "noir") {
                const float cval = std::clamp((lum - 0.5f) * 1.38f + 0.5f, 0.0f, 1.0f) * 255.0f;
                r = g = b = cval;
            } else if (look == "vintage_35mm") {
                r = r * 1.06f + 16.0f;
                g = g * 1.00f + 10.0f;
                b = b * 0.82f + 12.0f * (1.0f - lum);
            } else if (look == "anamorphic") {
                r *= 1.04f;
                g *= 1.02f;
                b = b * 1.12f + 10.0f;
            }

            if (req.lens_flare && flare_y > 0.04f) {
                const float nx = (static_cast<float>(x) / static_cast<float>(w)) * 2.0f - 1.0f;
                const float streak = std::exp(-std::fabs(nx - (0.3f * std::sin(t * 2.0f))) * 3.0f) * flare_y;
                if (look == "noir") {
                    r += 48.0f * streak;
                    g += 48.0f * streak;
                    b += 48.0f * streak;
                } else {
                    r += 30.0f * streak;
                    g += 80.0f * streak;
                    b += 140.0f * streak;
                }
            }

            if (grain_amp > 0.5f) {
                const float n =
                    (hash01(static_cast<uint32_t>(x * 1973u + y * 9277u + frame_idx * 26699u + req.seed)) - 0.5f) *
                    grain_amp;
                r += n;
                g += n;
                b += n;
            }

            const float nx = (static_cast<float>(x) / static_cast<float>(w)) * 2.0f - 1.0f;
            const float vig = std::clamp(1.0f - 0.28f * (nx * nx + ny * ny), 0.55f, 1.0f);
            px[i + 0] = clamp8(r * vig);
            px[i + 1] = clamp8(g * vig);
            px[i + 2] = clamp8(b * vig);
            px[i + 3] = 255;
        }
    }
}

void push_le16_vec(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void push_le32_vec(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void push_fourcc(std::vector<uint8_t>& out, const char* tag) {
    out.insert(out.end(), tag, tag + 4);
}

void patch_le32_vec(std::vector<uint8_t>& out, size_t offset, uint32_t v) {
    out[offset + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[offset + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    out[offset + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    out[offset + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

std::string cycle_preset(const std::vector<CinemaPresetInfo>& list, const std::string& cur) {
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i].id == cur) return list[(i + 1) % list.size()].id;
    }
    return list.front().id;
}

}  // namespace

const std::vector<CinemaPresetInfo>& cinema_camera_presets() {
    static const std::vector<CinemaPresetInfo> kCams = {
        {"bullet_time", "Bullet Time", "180-deg lateral time-slice orbit"},
        {"dolly_in", "Dolly In", "Smooth optical push toward subject"},
        {"dolly_out", "Dolly Out", "Pull back reveal shot"},
        {"crash_zoom", "Crash Zoom", "High-energy rapid optical punch"},
        {"fpv_drone", "FPV Drone", "Banked high-speed aerial dive"},
        {"crane_up", "Crane Up", "Vertical boom sweep looking down"},
        {"handheld", "Handheld", "Organic documentary shoulder shake"},
        {"dutch_angle", "Dutch Angle", "Dramatic rolled horizon swing"},
        {"whip_pan", "Whip Pan", "Directional streak cut to Keyframe B"},
        {"arc_orbit", "Arc Orbit", "Wide semicircular parallax sweep"},
        {"vertigo_dolly", "Vertigo Dolly", "Hitchcock dolly + perspective warp"},
        {"keyframe_morph", "Keyframe Morph", "Smooth 2.5D dissolve Keyframe A -> B"},
    };
    return kCams;
}

const std::vector<CinemaPresetInfo>& cinema_look_presets() {
    static const std::vector<CinemaPresetInfo> kLooks = {
        {"teal_orange", "Teal & Orange", "Blockbuster dual-tone cinema LUT"},
        {"cyberpunk", "Cyberpunk Neon", "Magenta/cyan nightlife push"},
        {"noir", "Film Noir B&W", "High-contrast monochrome silver look"},
        {"vintage_35mm", "Vintage 35mm", "Warm film stock highlight roll-off"},
        {"anamorphic", "Anamorphic Blue", "Cool cinema grade + streak flare"},
        {"none", "Natural Grade", "Unmodified source palette"},
    };
    return kLooks;
}

const std::vector<CinemaPresetInfo>& cinema_scene_presets() {
    static const std::vector<CinemaPresetInfo> kScenes = {
        {"cyber_grid", "Cyber Grid Skyline", "3D neon horizon grid & city silhouettes"},
        {"monolith_desert", "Monolith Desert", "Twin-light dunes & obsidian monolith"},
        {"orbital_stage", "Orbital Studio", "3D rings, starfield & key-light core"},
        {"neon_tunnel", "Neon Hyperspace", "Procedural warp corridor"},
    };
    return kScenes;
}

std::string next_cinema_camera(const std::string& current) {
    return cycle_preset(cinema_camera_presets(), to_lower(current));
}

std::string next_cinema_look(const std::string& current) {
    return cycle_preset(cinema_look_presets(), to_lower(current));
}

std::string next_cinema_scene(const std::string& current) {
    return cycle_preset(cinema_scene_presets(), to_lower(current));
}

Result<std::vector<uint8_t>> encode_mjpeg_avi(const std::vector<Canvas>& frames, int fps, int jpeg_quality) {
    using Out = Result<std::vector<uint8_t>>;
    if (frames.empty()) return Out::failure(Code::InvalidArgument, "No frames provided for AVI muxing.");
    const int w = frames[0].width();
    const int h = frames[0].height();
    const int clamped_fps = std::clamp(fps, 1, 60);
    const uint32_t usec_per_frame = static_cast<uint32_t>(1000000 / clamped_fps);

    std::vector<std::vector<uint8_t>> jpegs;
    jpegs.reserve(frames.size());
    uint32_t max_frame_bytes = 0;
    for (const auto& f : frames) {
        if (f.width() != w || f.height() != h) {
            return Out::failure(Code::InvalidArgument, "All AVI frames must have identical dimensions.");
        }
        auto jpg = f.encode_jpeg(jpeg_quality);
        if (jpg.empty()) return Out::failure(Code::Internal, "JPEG encoding failed for AVI frame.");
        if (jpg.size() > max_frame_bytes) max_frame_bytes = static_cast<uint32_t>(jpg.size());
        jpegs.push_back(std::move(jpg));
    }

    std::vector<uint8_t> avi;
    avi.reserve(frames.size() * max_frame_bytes + 4096);

    push_fourcc(avi, "RIFF");
    const size_t riff_size_off = avi.size();
    push_le32_vec(avi, 0);
    push_fourcc(avi, "AVI ");

    push_fourcc(avi, "LIST");
    const size_t hdrl_size_off = avi.size();
    push_le32_vec(avi, 0);
    push_fourcc(avi, "hdrl");

    push_fourcc(avi, "avih");
    push_le32_vec(avi, 56);
    push_le32_vec(avi, usec_per_frame);
    push_le32_vec(avi, max_frame_bytes * static_cast<uint32_t>(clamped_fps));
    push_le32_vec(avi, 0);
    push_le32_vec(avi, 0x10u);
    push_le32_vec(avi, static_cast<uint32_t>(jpegs.size()));
    push_le32_vec(avi, 0);
    push_le32_vec(avi, 1);
    push_le32_vec(avi, max_frame_bytes);
    push_le32_vec(avi, static_cast<uint32_t>(w));
    push_le32_vec(avi, static_cast<uint32_t>(h));
    for (int i = 0; i < 4; ++i) push_le32_vec(avi, 0);

    push_fourcc(avi, "LIST");
    const size_t strl_size_off = avi.size();
    push_le32_vec(avi, 0);
    push_fourcc(avi, "strl");

    push_fourcc(avi, "strh");
    push_le32_vec(avi, 56);
    push_fourcc(avi, "vids");
    push_fourcc(avi, "MJPG");
    push_le32_vec(avi, 0);
    push_le16_vec(avi, 0);
    push_le16_vec(avi, 0);
    push_le32_vec(avi, 0);
    push_le32_vec(avi, 1);
    push_le32_vec(avi, static_cast<uint32_t>(clamped_fps));
    push_le32_vec(avi, 0);
    push_le32_vec(avi, static_cast<uint32_t>(jpegs.size()));
    push_le32_vec(avi, max_frame_bytes);
    push_le32_vec(avi, 10000);
    push_le32_vec(avi, 0);
    push_le16_vec(avi, 0);
    push_le16_vec(avi, 0);
    push_le16_vec(avi, static_cast<uint16_t>(w));
    push_le16_vec(avi, static_cast<uint16_t>(h));

    push_fourcc(avi, "strf");
    push_le32_vec(avi, 40);
    push_le32_vec(avi, 40);
    push_le32_vec(avi, static_cast<uint32_t>(w));
    push_le32_vec(avi, static_cast<uint32_t>(h));
    push_le16_vec(avi, 1);
    push_le16_vec(avi, 24);
    push_fourcc(avi, "MJPG");
    push_le32_vec(avi, static_cast<uint32_t>(w * h * 3));
    push_le32_vec(avi, 0);
    push_le32_vec(avi, 0);
    push_le32_vec(avi, 0);
    push_le32_vec(avi, 0);

    patch_le32_vec(avi, strl_size_off, static_cast<uint32_t>(avi.size() - (strl_size_off + 4)));
    patch_le32_vec(avi, hdrl_size_off, static_cast<uint32_t>(avi.size() - (hdrl_size_off + 4)));

    push_fourcc(avi, "LIST");
    const size_t movi_size_off = avi.size();
    push_le32_vec(avi, 0);
    const size_t movi_list_start = avi.size();
    push_fourcc(avi, "movi");

    struct IdxEntry {
        uint32_t offset;
        uint32_t size;
    };
    std::vector<IdxEntry> index;
    index.reserve(jpegs.size());

    for (const auto& jpg : jpegs) {
        const uint32_t chunk_off = static_cast<uint32_t>(avi.size() - movi_list_start);
        push_fourcc(avi, "00dc");
        push_le32_vec(avi, static_cast<uint32_t>(jpg.size()));
        avi.insert(avi.end(), jpg.begin(), jpg.end());
        if (jpg.size() & 1u) avi.push_back(0);
        index.push_back({chunk_off, static_cast<uint32_t>(jpg.size())});
    }
    patch_le32_vec(avi, movi_size_off, static_cast<uint32_t>(avi.size() - (movi_size_off + 4)));

    push_fourcc(avi, "idx1");
    push_le32_vec(avi, static_cast<uint32_t>(index.size() * 16));
    for (const auto& e : index) {
        push_fourcc(avi, "00dc");
        push_le32_vec(avi, 0x10u);
        push_le32_vec(avi, e.offset);
        push_le32_vec(avi, e.size);
    }

    patch_le32_vec(avi, riff_size_off, static_cast<uint32_t>(avi.size() - 8));
    return Out::success(std::move(avi));
}

Result<std::vector<Canvas>> render_cinema_frames(const CinemaRequest& req) {
    using Out = Result<std::vector<Canvas>>;
    const int w = std::clamp(req.width, 96, 640);
    const int h = std::clamp(req.height, 64, 360);
    const int count = std::clamp(req.frames, 4, 72);
    const std::string cam = to_lower(req.camera);

    StudioRaster kf_a;
    StudioRaster kf_b;
    bool has_a = false;
    bool has_b = false;

    if (!req.source_image.empty() && fs::exists(req.source_image)) {
        auto loaded = load_studio_image(req.source_image);
        if (!loaded.ok()) return Out::failure(loaded.status);
        kf_a = std::move(*loaded);
        has_a = true;
    }
    if (!req.end_image.empty() && fs::exists(req.end_image)) {
        auto loaded = load_studio_image(req.end_image);
        if (loaded.ok()) {
            kf_b = std::move(*loaded);
            has_b = true;
        }
    }

    Font font;
    if (!req.title.empty()) {
        auto f = Font::from_memory(embedded_font_data(), embedded_font_size());
        if (f.ok()) font = std::move(*f);
    }

    std::vector<Canvas> frames;
    frames.reserve(static_cast<size_t>(count));

    for (int i = 0; i < count; ++i) {
        const float t = count > 1 ? static_cast<float>(i) / static_cast<float>(count - 1) : 0.0f;
        const CameraPose pose = evaluate_camera_pose(cam, t, req.lens_mm, req.seed);
        Canvas frame(w, h);
        if (has_a) {
            warp_keyframes(frame, kf_a, has_b ? &kf_b : nullptr, pose);
        } else {
            render_procedural_setpiece(frame, to_lower(req.scene), pose, t, req.seed);
        }
        apply_cinema_grade_and_fx(frame, req, i, t);

        if (!req.title.empty() && font.valid()) {
            const int bar_h = req.letterbox ? std::max(2, static_cast<int>(h * 0.11f)) : 0;
            const float ty = h - bar_h - 22.0f;
            frame.fill_round_rect(Rect{8.0f, ty - 4.0f, static_cast<float>(w) - 16.0f, 20.0f}, 6.0f,
                                  Color(8, 12, 20, 170));
            frame.text(font, req.title, 14.0f, ty - 1.0f, 12.0f, Color::rgb(0xE9EEF7));
        }
        frames.push_back(std::move(frame));
    }
    return Out::success(std::move(frames));
}

Result<CinemaResult> generate_cinema_video(const CinemaRequest& req, const Paths& paths) {
    using Out = Result<CinemaResult>;
    auto frames_res = render_cinema_frames(req);
    if (!frames_res.ok()) return Out::failure(frames_res.status);
    auto& frames = *frames_res;

    const int w = frames[0].width();
    const int h = frames[0].height();
    const int fps = std::clamp(req.fps, 4, 24);
    const std::string stem =
        sanitize_slug(req.title.empty() ? ("cinema_" + req.camera + "_" + req.look) : req.title, "cinema_clip") +
        "_" + std::to_string(Clock::monotonic_ns() % 100000ULL);

    const std::string videos_dir = fs::join(paths.outputs, "videos");
    const std::string frames_dir = fs::join(fs::join(paths.outputs, "frames"), stem);
    Status st = fs::ensure_dirs(videos_dir);
    if (!st.ok()) return Out::failure(st);
    st = fs::ensure_dirs(frames_dir);
    if (!st.ok()) return Out::failure(st);

    for (size_t i = 0; i < frames.size(); ++i) {
        char fname[32];
        std::snprintf(fname, sizeof(fname), "frame_%03zu.png", i);
        std::string err;
        if (!frames[i].write_png(fs::join(frames_dir, fname), &err)) {
            return Out::failure(Code::IoError, err.empty() ? "PNG frame write failed" : err);
        }
    }

    auto avi_res = encode_mjpeg_avi(frames, fps, 85);
    if (!avi_res.ok()) return Out::failure(avi_res.status);
    const std::string avi_path = fs::join(videos_dir, stem + ".avi");
    std::string avi_bytes(reinterpret_cast<const char*>(avi_res->data()), avi_res->size());
    st = fs::write_file_atomic(avi_path, avi_bytes);
    if (!st.ok()) return Out::failure(st);

    std::vector<StudioRaster> rasters;
    rasters.reserve(frames.size());
    for (const auto& f : frames) {
        StudioRaster sr;
        sr.width = f.width();
        sr.height = f.height();
        sr.pixels = f.pixels();
        rasters.push_back(std::move(sr));
    }
    const int delay_cs = std::max(4, 100 / fps);
    auto gif_res = encode_gif_animation(rasters, delay_cs);
    if (!gif_res.ok()) return Out::failure(gif_res.status);
    const std::string gif_path = fs::join(videos_dir, stem + ".gif");
    st = fs::write_file_atomic(gif_path, *gif_res);
    if (!st.ok()) return Out::failure(st);

    Json meta = Json::object();
    meta["engine"] = "higgsfield_style_offline_cinema";
    meta["neural_diffusion"] = false;
    meta["note"] = "Rendered locally on Switch using 2.5D projective camera kinematics, LUT grading, and procedural 3D set-pieces.";
    meta["camera"] = req.camera;
    meta["look"] = req.look;
    meta["scene"] = req.scene;
    meta["lens_mm"] = req.lens_mm;
    meta["subject"] = req.subject;
    meta["action"] = req.action;
    meta["title"] = req.title;
    meta["width"] = w;
    meta["height"] = h;
    meta["frames"] = static_cast<int>(frames.size());
    meta["fps"] = fps;
    meta["avi_path"] = avi_path;
    meta["gif_path"] = gif_path;
    meta["frames_dir"] = frames_dir;
    const std::string manifest_path = fs::join(videos_dir, stem + ".json");
    st = fs::write_file_atomic(manifest_path, meta.dump(2));
    if (!st.ok()) return Out::failure(st);

    CinemaResult res;
    res.clip_name = stem;
    res.avi_path = avi_path;
    res.gif_path = gif_path;
    res.frames_dir = frames_dir;
    res.manifest_path = manifest_path;
    res.width = w;
    res.height = h;
    res.frame_count = static_cast<int>(frames.size());
    res.fps = fps;
    res.avi_bytes = avi_res->size();
    res.gif_bytes = gif_res->size();
    res.summary = "Cinema clip '" + stem + "' (" + req.camera + " / " + req.look + ", " +
                  std::to_string(frames.size()) + " frames @ " + std::to_string(fps) + " fps, AVI " +
                  std::to_string(res.avi_bytes / 1024) + " KiB)";
    return Out::success(std::move(res));
}

}  // namespace tn
