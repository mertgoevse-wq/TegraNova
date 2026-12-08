// Offline procedural and vector-scene image generator (Pure C++17).
// Deterministic by seed; saves PNG + JSON metadata tagged "procedural_offline".
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/media.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

uint64_t splitmix64(uint64_t& state) {
    uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

float rand01(uint64_t& state) {
    return static_cast<float>((splitmix64(state) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

float hash2d(int ix, int iy, uint64_t seed) {
    uint64_t h = seed ^ (static_cast<uint64_t>(static_cast<uint32_t>(ix)) * 0x9E3779B185EBCA87ULL);
    h ^= static_cast<uint64_t>(static_cast<uint32_t>(iy)) * 0xC2B2AE3D27D4EB4FULL;
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return static_cast<float>((h >> 40) & 0xFFFFFFu) / 16777216.0f;
}

float value_noise(float x, float y, uint64_t seed) {
    const int ix = static_cast<int>(std::floor(x));
    const int iy = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(ix);
    const float fy = y - static_cast<float>(iy);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float a = hash2d(ix, iy, seed);
    const float b = hash2d(ix + 1, iy, seed);
    const float c = hash2d(ix, iy + 1, seed);
    const float d = hash2d(ix + 1, iy + 1, seed);
    return (a + (b - a) * ux) + ((c + (d - c) * ux) - (a + (b - a) * ux)) * uy;
}

float fbm(float x, float y, uint64_t seed, int octaves = 4) {
    float sum = 0.0f;
    float amp = 0.5f;
    float freq = 1.0f;
    float norm = 0.0f;
    for (int i = 0; i < octaves; ++i) {
        sum += amp * value_noise(x * freq, y * freq, seed + static_cast<uint64_t>(i) * 131ULL);
        norm += amp;
        amp *= 0.5f;
        freq *= 2.03f;
    }
    return norm > 0.0f ? sum / norm : 0.0f;
}

uint8_t clamp8(float v) {
    return static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
}

void set_rgb(Canvas& c, int x, int y, float r, float g, float b) {
    if (x < 0 || y < 0 || x >= c.width() || y >= c.height()) return;
    auto& px = c.pixels();
    const size_t i = (static_cast<size_t>(y) * static_cast<size_t>(c.width()) + static_cast<size_t>(x)) * 4;
    px[i + 0] = clamp8(r);
    px[i + 1] = clamp8(g);
    px[i + 2] = clamp8(b);
    px[i + 3] = 255;
}

std::string resolve_preset(const std::string& prompt, const std::string& requested) {
    const std::string p = to_lower(requested);
    const char* known[] = {"aurora", "sunset", "nebula", "terrain", "fractal",
                           "circuit", "poster", "chart", "pixel_art"};
    for (const char* k : known) {
        if (p == k) return k;
    }
    const std::string lp = to_lower(prompt);
    if (lp.find("chart") != std::string::npos || lp.find("graph") != std::string::npos ||
        lp.find("plot") != std::string::npos || lp.find("diagram") != std::string::npos)
        return "chart";
    if (lp.find("poster") != std::string::npos || lp.find("card") != std::string::npos ||
        lp.find("banner") != std::string::npos || lp.find("title") != std::string::npos)
        return "poster";
    if (lp.find("pixel") != std::string::npos || lp.find("retro") != std::string::npos ||
        lp.find("sprite") != std::string::npos || lp.find("8bit") != std::string::npos)
        return "pixel_art";
    if (lp.find("circuit") != std::string::npos || lp.find("chip") != std::string::npos ||
        lp.find("tegra") != std::string::npos || lp.find("cyber") != std::string::npos)
        return "circuit";
    if (lp.find("fractal") != std::string::npos || lp.find("mandelbrot") != std::string::npos ||
        lp.find("julia") != std::string::npos)
        return "fractal";
    if (lp.find("terrain") != std::string::npos || lp.find("mountain") != std::string::npos ||
        lp.find("landscape") != std::string::npos || lp.find("berg") != std::string::npos)
        return "terrain";
    if (lp.find("nebula") != std::string::npos || lp.find("galaxy") != std::string::npos ||
        lp.find("space") != std::string::npos || lp.find("cosmos") != std::string::npos)
        return "nebula";
    if (lp.find("sunset") != std::string::npos || lp.find("sonnenuntergang") != std::string::npos ||
        lp.find("horizon") != std::string::npos)
        return "sunset";
    return "aurora";
}

bool parse_hex_color(const std::string& hex, Color* out) {
    if (hex.empty()) return false;
    std::string h = hex[0] == '#' ? hex.substr(1) : hex;
    if (h.size() != 6 && h.size() != 8) return false;
    char* end = nullptr;
    const uint32_t v = static_cast<uint32_t>(std::strtoul(h.c_str(), &end, 16));
    if (!end || *end != '\0') return false;
    if (h.size() == 6) {
        *out = Color(static_cast<uint8_t>((v >> 16) & 0xFFu), static_cast<uint8_t>((v >> 8) & 0xFFu),
                     static_cast<uint8_t>(v & 0xFFu), 255);
    } else {
        *out = Color(static_cast<uint8_t>((v >> 24) & 0xFFu), static_cast<uint8_t>((v >> 16) & 0xFFu),
                     static_cast<uint8_t>((v >> 8) & 0xFFu), static_cast<uint8_t>(v & 0xFFu));
    }
    return true;
}

Color json_color(const Json& j, const std::string& key, Color fallback) {
    const Json& c = j[key];
    if (!c.is_string()) return fallback;
    Color parsed = fallback;
    parse_hex_color(c.as_string(), &parsed);
    return parsed;
}

float coord_x(const Json& item, const std::string& key, float fallback, int w) {
    if (!item[key].is_number()) return fallback;
    const float v = static_cast<float>(item[key].as_double(0.0));
    return std::fabs(v) <= 1.5f ? v * static_cast<float>(w) : v;
}

float coord_y(const Json& item, const std::string& key, float fallback, int h) {
    if (!item[key].is_number()) return fallback;
    const float v = static_cast<float>(item[key].as_double(0.0));
    return std::fabs(v) <= 1.5f ? v * static_cast<float>(h) : v;
}

float coord_r(const Json& item, const std::string& key, float fallback, int w, int h) {
    if (!item[key].is_number()) return fallback;
    const float v = static_cast<float>(item[key].as_double(0.0));
    return std::fabs(v) <= 1.5f ? v * static_cast<float>(std::min(w, h)) : v;
}

void render_aurora(Canvas& c, uint64_t seed) {
    const int w = c.width();
    const int h = c.height();
    for (int y = 0; y < h; ++y) {
        const float ny = static_cast<float>(y) / static_cast<float>(h);
        for (int x = 0; x < w; ++x) {
            const float nx = static_cast<float>(x) / static_cast<float>(w);
            float r = 7.0f + 10.0f * (1.0f - ny);
            float g = 13.0f + 22.0f * (1.0f - ny);
            float b = 28.0f + 34.0f * (1.0f - ny);

            const float curtain = fbm(nx * 4.2f, ny * 1.4f + 0.3f, seed, 4);
            const float ribbon1 = std::exp(-std::pow((ny - 0.34f - 0.14f * std::sin(nx * 5.0f + curtain * 3.0f)) * 7.5f, 2.0f));
            const float ribbon2 = std::exp(-std::pow((ny - 0.48f - 0.12f * std::cos(nx * 3.7f - curtain * 2.5f)) * 8.0f, 2.0f));
            const float glow = (0.35f + 0.65f * curtain) * (ribbon1 * 1.15f + ribbon2 * 0.75f);

            r += glow * (38.0f + 95.0f * ribbon2);
            g += glow * (215.0f * ribbon1 + 115.0f * ribbon2);
            b += glow * (155.0f * ribbon1 + 210.0f * ribbon2);

            const float ridge = 0.76f + 0.11f * fbm(nx * 5.5f, 1.0f, seed + 91ULL, 4);
            if (ny > ridge) {
                const float snow = std::clamp(1.0f - (ny - ridge) * 14.0f, 0.0f, 1.0f) * 0.18f;
                r = 8.0f + snow * 40.0f;
                g = 11.0f + snow * 65.0f;
                b = 18.0f + snow * 85.0f;
            }
            set_rgb(c, x, y, r, g, b);
        }
    }
    uint64_t rng = seed ^ 0x55AAULL;
    const int stars = std::max(24, (w * h) / 2400);
    for (int i = 0; i < stars; ++i) {
        const int sx = static_cast<int>(rand01(rng) * static_cast<float>(w));
        const int sy = static_cast<int>(rand01(rng) * static_cast<float>(h) * 0.68f);
        const float bright = 0.4f + 0.6f * rand01(rng);
        c.fill_circle(static_cast<float>(sx), static_cast<float>(sy), bright > 0.85f ? 1.5f : 0.9f,
                      Color(235, 245, 255, static_cast<uint8_t>(180.0f * bright)));
    }
}

void render_sunset(Canvas& c, uint64_t seed) {
    const int w = c.width();
    const int h = c.height();
    const float sun_x = 0.48f + 0.14f * (hash2d(1, 2, seed) - 0.5f);
    const float sun_y = 0.46f;
    for (int y = 0; y < h; ++y) {
        const float ny = static_cast<float>(y) / static_cast<float>(h);
        for (int x = 0; x < w; ++x) {
            const float nx = static_cast<float>(x) / static_cast<float>(w);
            float r = 24.0f + 220.0f * std::pow(std::clamp(ny * 1.45f, 0.0f, 1.0f), 1.4f);
            float g = 18.0f + 125.0f * std::pow(std::clamp(ny * 1.35f, 0.0f, 1.0f), 2.1f);
            float b = 68.0f + 70.0f * (1.0f - ny);

            const float dx = (nx - sun_x) * (static_cast<float>(w) / static_cast<float>(std::max(1, h)));
            const float dy = ny - sun_y;
            const float d = std::sqrt(dx * dx + dy * dy);
            const float halo = std::exp(-d * 6.0f);
            r += halo * 120.0f;
            g += halo * 95.0f;
            b += halo * 45.0f;
            if (d < 0.13f && ny < 0.62f) {
                r = 255.0f;
                g = 232.0f - ny * 70.0f;
                b = 148.0f;
            }

            if (ny > 0.62f) {
                const float refl_ny = 1.24f - ny;
                const float wave = 0.025f * std::sin(ny * 95.0f + fbm(nx * 8.0f, ny * 20.0f, seed, 3) * 4.0f);
                const float rdx = (nx + wave - sun_x);
                const float shimmer = std::exp(-std::fabs(rdx) * 18.0f) * (0.4f + 0.6f * std::sin(ny * 140.0f));
                r = 26.0f + (1.0f - refl_ny) * 65.0f + std::max(0.0f, shimmer) * 210.0f;
                g = 24.0f + (1.0f - refl_ny) * 35.0f + std::max(0.0f, shimmer) * 140.0f;
                b = 58.0f + (1.0f - refl_ny) * 45.0f + std::max(0.0f, shimmer) * 55.0f;
            } else {
                const float m1 = 0.56f + 0.08f * fbm(nx * 4.0f, 0.5f, seed + 3ULL, 4);
                const float m2 = 0.59f + 0.05f * fbm(nx * 7.0f, 1.5f, seed + 19ULL, 3);
                if (ny > m2) {
                    r = 28.0f; g = 18.0f; b = 36.0f;
                } else if (ny > m1) {
                    r = 56.0f; g = 34.0f; b = 58.0f;
                }
            }
            set_rgb(c, x, y, r, g, b);
        }
    }
}

void render_nebula(Canvas& c, uint64_t seed) {
    const int w = c.width();
    const int h = c.height();
    for (int y = 0; y < h; ++y) {
        const float ny = static_cast<float>(y) / static_cast<float>(h);
        for (int x = 0; x < w; ++x) {
            const float nx = static_cast<float>(x) / static_cast<float>(w);
            const float n1 = fbm(nx * 3.5f, ny * 3.5f, seed, 5);
            const float n2 = fbm(nx * 5.2f + n1 * 1.4f, ny * 5.2f - n1 * 1.2f, seed + 41ULL, 4);
            const float dust = std::pow(n2, 1.6f);
            const float core = std::exp(-((nx - 0.5f) * (nx - 0.5f) + (ny - 0.5f) * (ny - 0.5f)) * 4.5f);
            const float r = 8.0f + dust * 195.0f + core * 65.0f;
            const float g = 10.0f + n1 * 110.0f + core * 85.0f;
            const float b = 22.0f + (0.6f * n1 + 0.4f * n2) * 230.0f;
            set_rgb(c, x, y, r, g, b);
        }
    }
    uint64_t rng = seed ^ 0xBEEF1234ULL;
    const int stars = std::max(32, (w * h) / 1400);
    for (int i = 0; i < stars; ++i) {
        const float sx = rand01(rng) * static_cast<float>(w);
        const float sy = rand01(rng) * static_cast<float>(h);
        const float mag = rand01(rng);
        c.fill_circle(sx, sy, mag > 0.9f ? 2.0f : 1.0f, Color(255, 250, 245, static_cast<uint8_t>(140 + mag * 115)));
    }
}

void render_terrain(Canvas& c, uint64_t seed) {
    const int w = c.width();
    const int h = c.height();
    for (int y = 0; y < h; ++y) {
        const float ny = static_cast<float>(y) / static_cast<float>(h);
        for (int x = 0; x < w; ++x) {
            const float nx = static_cast<float>(x) / static_cast<float>(w);
            float r = 18.0f + 72.0f * ny;
            float g = 34.0f + 98.0f * ny;
            float b = 78.0f + 125.0f * ny;
            const float cloud = fbm(nx * 4.0f, ny * 6.0f, seed + 5ULL, 3);
            if (ny < 0.55f && cloud > 0.56f) {
                const float alpha = (cloud - 0.56f) * 1.4f;
                r += alpha * 110.0f;
                g += alpha * 110.0f;
                b += alpha * 120.0f;
            }
            for (int layer = 0; layer < 4; ++layer) {
                const float base_y = 0.44f + static_cast<float>(layer) * 0.13f;
                const float ridge = base_y + 0.12f * (fbm(nx * (3.2f + layer * 1.6f), layer * 3.1f, seed + layer * 17ULL, 4) - 0.5f);
                if (ny >= ridge) {
                    const float depth = static_cast<float>(layer) / 3.0f;
                    const float shade = 0.85f - 0.35f * depth;
                    const float snow = (ny - ridge < 0.025f && layer <= 1) ? 1.0f : 0.0f;
                    r = (26.0f + 40.0f * (1.0f - depth)) * shade + snow * 165.0f;
                    g = (44.0f + 58.0f * (1.0f - depth)) * shade + snow * 175.0f;
                    b = (68.0f + 78.0f * (1.0f - depth)) * shade + snow * 185.0f;
                }
            }
            set_rgb(c, x, y, r, g, b);
        }
    }
}

void render_fractal(Canvas& c, uint64_t seed) {
    const int w = c.width();
    const int h = c.height();
    const bool julia = (seed & 1ULL) != 0;
    const float jr = -0.74f + 0.12f * (hash2d(2, 5, seed) - 0.5f);
    const float ji = 0.18f + 0.14f * (hash2d(7, 3, seed) - 0.5f);
    const float aspect = static_cast<float>(w) / static_cast<float>(std::max(1, h));
    constexpr int kMaxIter = 64;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float ux = (static_cast<float>(x) / static_cast<float>(w) - 0.5f) * 2.8f * aspect;
            const float uy = (static_cast<float>(y) / static_cast<float>(h) - 0.5f) * 2.8f;
            float zr = julia ? ux : 0.0f;
            float zi = julia ? uy : 0.0f;
            const float cr = julia ? jr : (ux - 0.55f);
            const float ci = julia ? ji : uy;
            int iter = 0;
            while (zr * zr + zi * zi <= 16.0f && iter < kMaxIter) {
                const float nr = zr * zr - zi * zi + cr;
                zi = 2.0f * zr * zi + ci;
                zr = nr;
                ++iter;
            }
            if (iter == kMaxIter) {
                set_rgb(c, x, y, 8.0f, 10.0f, 18.0f);
            } else {
                const float mag = std::max(1.0f, zr * zr + zi * zi);
                const float smooth = static_cast<float>(iter) + 1.0f - std::log2(std::log2(mag));
                const float t = smooth * 0.16f;
                const float r = 127.5f + 127.5f * std::cos(t + 0.0f);
                const float g = 127.5f + 127.5f * std::cos(t + 2.1f);
                const float b = 127.5f + 127.5f * std::cos(t + 4.2f);
                set_rgb(c, x, y, r, g, b);
            }
        }
    }
}

void render_circuit(Canvas& c, uint64_t seed) {
    const float w = static_cast<float>(c.width());
    const float h = static_cast<float>(c.height());
    c.gradient_rect(Rect{0, 0, w, h}, Color::rgb(0x09111A), Color::rgb(0x0D1A26));
    const float step = std::max(12.0f, std::min(w, h) / 16.0f);
    for (float y = step * 0.5f; y < h; y += step) {
        for (float x = step * 0.5f; x < w; x += step) {
            c.fill_circle(x, y, 1.2f, Color::rgb(0x1E3A4C, 140));
        }
    }
    uint64_t rng = seed ^ 0x7E62A0ULL;
    for (int i = 0; i < 24; ++i) {
        const float x0 = std::floor(rand01(rng) * (w / step)) * step;
        const float y0 = std::floor(rand01(rng) * (h / step)) * step;
        const float dx = (rand01(rng) > 0.5f ? 1.0f : -1.0f) * step * (2.0f + std::floor(rand01(rng) * 4.0f));
        const float dy = (rand01(rng) > 0.5f ? 1.0f : -1.0f) * step * (1.0f + std::floor(rand01(rng) * 3.0f));
        const Color trace = (i % 3 == 0) ? Color::rgb(0x2BD9A6, 175) : Color::rgb(0x5B8CFF, 165);
        c.line(x0, y0, x0 + dx, y0, 2.0f, trace);
        c.line(x0 + dx, y0, x0 + dx, y0 + dy, 2.0f, trace);
        c.fill_circle(x0, y0, 3.0f, trace);
        c.fill_circle(x0 + dx, y0 + dy, 3.0f, Color::rgb(0xF2B24C, 220));
    }
    const float box = std::min(w, h) * 0.34f;
    const Rect die{w * 0.5f - box * 0.5f, h * 0.5f - box * 0.5f, box, box};
    c.fill_round_rect(die, 10.0f, Color::rgb(0x131D2B));
    c.stroke_round_rect(die, 10.0f, 2.0f, Color::rgb(0x5B8CFF));
    c.fill_round_rect(die.inset(box * 0.18f), 6.0f, Color::rgb(0x1D2E42));
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    if (font.ok()) {
        c.text_center(*font, "T210", die, std::max(10.0f, box * 0.22f), Color::rgb(0x7CA4FF));
    }
}

void render_poster(Canvas& c, const std::string& prompt, uint64_t seed) {
    const float w = static_cast<float>(c.width());
    const float h = static_cast<float>(c.height());
    c.gradient_rect(Rect{0, 0, w, h}, Color::rgb(0x0D1220), Color::rgb(0x19233C));
    uint64_t rng = seed ^ 0xA11CEULL;
    c.fill_circle(w * (0.2f + 0.6f * rand01(rng)), h * 0.28f, std::min(w, h) * 0.36f, Color::rgb(0x5B8CFF, 48));
    c.fill_circle(w * (0.2f + 0.6f * rand01(rng)), h * 0.72f, std::min(w, h) * 0.32f, Color::rgb(0x2BD9A6, 40));

    const Rect frame{w * 0.08f, h * 0.10f, w * 0.84f, h * 0.80f};
    c.fill_round_rect(frame, 14.0f, Color::rgb(0x111726, 215));
    c.stroke_round_rect(frame, 14.0f, 1.5f, Color::rgb(0x5B8CFF, 160));
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    if (font.ok()) {
        const float pad = std::max(10.0f, w * 0.05f);
        const float badge_sz = std::max(9.0f, std::min(w, h) * 0.045f);
        c.text(*font, "TEGRANOVA STUDIO", frame.x + pad, frame.y + pad, badge_sz, Color::rgb(0x2BD9A6));
        const float title_sz = std::max(12.0f, std::min(w, h) * 0.085f);
        const std::string title = prompt.empty() ? std::string("TegraNova Poster") : prompt;
        const auto lines = font->wrap(title, title_sz, frame.w - pad * 2.0f);
        float y = frame.y + pad + badge_sz * 2.4f;
        for (size_t i = 0; i < lines.size() && y + title_sz < frame.bottom() - pad * 2.0f; ++i) {
            c.text(*font, lines[i], frame.x + pad, y, title_sz, Color::rgb(0xE9EEF7));
            y += title_sz * 1.25f;
        }
        c.text(*font, "Offline Procedural Render · Seed " + std::to_string(seed % 100000),
               frame.x + pad, frame.bottom() - pad - badge_sz, badge_sz, Color::rgb(0x98A3B8));
    }
}

void render_chart(Canvas& c, const std::string& prompt, uint64_t seed) {
    const float w = static_cast<float>(c.width());
    const float h = static_cast<float>(c.height());
    c.gradient_rect(Rect{0, 0, w, h}, Color::rgb(0x0B0F18), Color::rgb(0x121928));
    std::vector<double> vals;
    const char* p = prompt.c_str();
    while (*p) {
        if (std::isdigit(static_cast<unsigned char>(*p)) ||
            ((*p == '-' || *p == '+') && std::isdigit(static_cast<unsigned char>(p[1])))) {
            char* end = nullptr;
            const double v = std::strtod(p, &end);
            if (end > p) {
                vals.push_back(std::max(0.1, std::fabs(v)));
                p = end;
                continue;
            }
        }
        ++p;
    }
    if (vals.size() < 2) {
        vals.clear();
        uint64_t rng = seed ^ 0xC4A47ULL;
        for (int i = 0; i < 6; ++i) vals.push_back(15.0 + 75.0 * rand01(rng));
    }
    if (vals.size() > 10) vals.resize(10);
    double max_val = 1.0;
    for (double v : vals) max_val = std::max(max_val, v);

    const Rect plot{w * 0.12f, h * 0.22f, w * 0.78f, h * 0.62f};
    c.fill_round_rect(plot, 8.0f, Color::rgb(0x161E2E));
    for (int g = 1; g <= 4; ++g) {
        const float gy = plot.y + plot.h * (static_cast<float>(g) / 5.0f);
        c.line(plot.x + 8.0f, gy, plot.right() - 8.0f, gy, 1.0f, Color::rgb(0x26324A));
    }
    const float slot = (plot.w - 24.0f) / static_cast<float>(vals.size());
    const float bar_w = std::max(6.0f, slot * 0.66f);
    for (size_t i = 0; i < vals.size(); ++i) {
        const float frac = static_cast<float>(vals[i] / max_val);
        const float bh = std::max(4.0f, (plot.h - 24.0f) * frac);
        const float bx = plot.x + 12.0f + static_cast<float>(i) * slot + (slot - bar_w) * 0.5f;
        const float by = plot.bottom() - 12.0f - bh;
        const Color col = (i % 2 == 0) ? Color::rgb(0x5B8CFF) : Color::rgb(0x2BD9A6);
        c.fill_round_rect(Rect{bx, by, bar_w, bh}, 4.0f, col);
    }
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    if (font.ok()) {
        const float sz = std::max(10.0f, std::min(w, h) * 0.06f);
        c.text(*font, font->ellipsize(prompt.empty() ? std::string("Data Chart") : prompt, sz, w * 0.80f),
               w * 0.12f, h * 0.08f, sz, Color::rgb(0xE9EEF7));
    }
}

void render_pixel_art(Canvas& c, uint64_t seed) {
    const int w = c.width();
    const int h = c.height();
    c.gradient_rect(Rect{0, 0, static_cast<float>(w), static_cast<float>(h)},
                    Color::rgb(0x110B22), Color::rgb(0x1D143B));
    uint64_t rng = seed ^ 0x8B17ULL;
    const Color p1 = Color::rgb(0x2BD9A6);
    const Color p2 = Color::rgb(0x5B8CFF);
    const Color p3 = Color::rgb(0xF2B24C);
    constexpr int kGrid = 16;
    const float cell = std::min(static_cast<float>(w), static_cast<float>(h)) * 0.72f / static_cast<float>(kGrid);
    const float ox = (static_cast<float>(w) - cell * kGrid) * 0.5f;
    const float oy = (static_cast<float>(h) - cell * kGrid) * 0.5f;

    for (int y = 2; y < kGrid - 2; ++y) {
        for (int x = 2; x < kGrid / 2; ++x) {
            const float r = rand01(rng);
            if (r < 0.42f) continue;
            const Color col = r > 0.86f ? p3 : (r > 0.65f ? p2 : p1);
            const int mx = kGrid - 1 - x;
            c.fill_rect(Rect{ox + static_cast<float>(x) * cell, oy + static_cast<float>(y) * cell, cell, cell}, col);
            c.fill_rect(Rect{ox + static_cast<float>(mx) * cell, oy + static_cast<float>(y) * cell, cell, cell}, col);
        }
    }
}

void render_scene(Canvas& c, const Json& scene) {
    const int w = c.width();
    const int h = c.height();
    c.clear(Color::rgb(0x0D111A));
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    for (size_t i = 0; i < scene.size(); ++i) {
        const Json& item = scene[i];
        if (!item.is_object()) continue;
        const std::string type = to_lower(item["type"].as_string(""));
        if (type == "gradient") {
            const Color top = json_color(item, "top", Color::rgb(0x102040));
            const Color bottom = json_color(item, "bottom", Color::rgb(0x203860));
            const Rect r{coord_x(item, "x", 0.0f, w), coord_y(item, "y", 0.0f, h),
                         coord_x(item, "w", static_cast<float>(w), w),
                         coord_y(item, "h", static_cast<float>(h), h)};
            if (item["horizontal"].as_bool(false)) c.gradient_rect_h(r, top, bottom);
            else c.gradient_rect(r, top, bottom);
        } else if (type == "rect" || type == "round_rect") {
            const Color col = json_color(item, "color", Color::rgb(0x5B8CFF));
            const Rect r{coord_x(item, "x", 0.1f * w, w), coord_y(item, "y", 0.1f * h, h),
                         coord_x(item, "w", 0.5f * w, w), coord_y(item, "h", 0.5f * h, h)};
            const float rad = static_cast<float>(item["radius"].as_double(type == "round_rect" ? 12.0 : 0.0));
            if (rad > 0.0f) c.fill_round_rect(r, rad, col);
            else c.fill_rect(r, col);
        } else if (type == "circle") {
            const Color col = json_color(item, "color", Color::rgb(0xFF6B7D));
            const float cx = coord_x(item, "cx", 0.5f * w, w);
            const float cy = coord_y(item, "cy", 0.5f * h, h);
            const float r = coord_r(item, "r", 0.2f * std::min(w, h), w, h);
            c.fill_circle(cx, cy, r, col);
        } else if (type == "line") {
            const Color col = json_color(item, "color", Color::rgb(0xE9EEF7));
            const float x0 = coord_x(item, "x0", 0.0f, w);
            const float y0 = coord_y(item, "y0", 0.0f, h);
            const float x1 = coord_x(item, "x1", static_cast<float>(w), w);
            const float y1 = coord_y(item, "y1", static_cast<float>(h), h);
            const float thick = std::clamp(static_cast<float>(item["thickness"].as_double(2.0)), 1.0f, 32.0f);
            c.line(x0, y0, x1, y1, thick, col);
        } else if (type == "triangle") {
            const Color col = json_color(item, "color", Color::rgb(0x2BD9A6));
            c.fill_triangle(coord_x(item, "x0", 0.5f * w, w), coord_y(item, "y0", 0.2f * h, h),
                            coord_x(item, "x1", 0.2f * w, w), coord_y(item, "y1", 0.8f * h, h),
                            coord_x(item, "x2", 0.8f * w, w), coord_y(item, "y2", 0.8f * h, h), col);
        } else if (type == "text" && font.ok()) {
            const Color col = json_color(item, "color", Color::rgb(0xFFFFFF));
            const float x = coord_x(item, "x", 0.1f * w, w);
            const float y = coord_y(item, "y", 0.1f * h, h);
            const float sz = std::clamp(static_cast<float>(item["size"].as_double(16.0)), 6.0f, 128.0f);
            c.text(*font, item["text"].as_string(""), x, y, sz, col);
        }
    }
}

}  // namespace

Result<Canvas> render_procedural_image(const ImageGenRequest& req, std::string* resolved_preset) {
    if (req.prompt.size() > 4096)
        return Result<Canvas>::failure(Code::InvalidArgument, "Image prompt exceeds 4096 bytes.");
    const int w = std::clamp(req.width, 32, 1280);
    const int h = std::clamp(req.height, 32, 1280);
    const uint64_t seed = req.seed != 0 ? req.seed : (fnv1a_64(req.prompt) ^ 0x54454752ULL);
    Canvas canvas(w, h);

    if (req.scene.is_array() && req.scene.size() > 0) {
        if (resolved_preset) *resolved_preset = "scene";
        render_scene(canvas, req.scene);
        return Result<Canvas>::success(std::move(canvas));
    }

    const std::string preset = resolve_preset(req.prompt, req.preset);
    if (resolved_preset) *resolved_preset = preset;
    if (preset == "sunset") render_sunset(canvas, seed);
    else if (preset == "nebula") render_nebula(canvas, seed);
    else if (preset == "terrain") render_terrain(canvas, seed);
    else if (preset == "fractal") render_fractal(canvas, seed);
    else if (preset == "circuit") render_circuit(canvas, seed);
    else if (preset == "poster") render_poster(canvas, req.prompt, seed);
    else if (preset == "chart") render_chart(canvas, req.prompt, seed);
    else if (preset == "pixel_art") render_pixel_art(canvas, seed);
    else render_aurora(canvas, seed);

    return Result<Canvas>::success(std::move(canvas));
}

Result<GeneratedImageResult> generate_local_image(const Paths& paths, const ImageGenRequest& req) {
    using Out = Result<GeneratedImageResult>;
    const std::string dir = fs::join(paths.outputs, "images");
    const Status mk = fs::ensure_dirs(dir);
    if (!mk.ok()) return Out::failure(mk);

    ImageGenRequest actual = req;
    if (actual.seed == 0) {
        actual.seed = static_cast<uint64_t>(Clock::monotonic_ns()) ^ fnv1a_64(req.prompt) ^ 0x13579BDFULL;
    }
    std::string preset;
    auto canvas = render_procedural_image(actual, &preset);
    if (!canvas.ok()) return Out::failure(canvas.status);

    const std::string stem_prefix = "local-" + preset + "-" + std::to_string(actual.seed % 1000000ULL);
    unsigned idx = 0;
    std::string png_path;
    std::string meta_path;
    do {
        const std::string base = stem_prefix + "-" + std::to_string(idx++);
        png_path = fs::join(dir, base + ".png");
        meta_path = fs::join(dir, base + ".json");
    } while (fs::exists(png_path));

    const std::string tmp_path = png_path + ".tmp";
    std::string err;
    if (!canvas->write_png(tmp_path, &err)) {
        fs::remove_file(tmp_path);
        return Out::failure(Code::IoError, err.empty() ? "Failed writing PNG image." : err);
    }
    const Status renamed = fs::rename(tmp_path, png_path);
    if (!renamed.ok()) {
        fs::remove_file(tmp_path);
        return Out::failure(renamed);
    }

    Json meta = Json::object();
    meta["schema"] = "tegranova.image/1";
    meta["engine"] = "procedural_offline";
    meta["preset"] = preset;
    meta["prompt"] = actual.prompt;
    meta["seed"] = actual.seed;
    meta["width"] = canvas->width();
    meta["height"] = canvas->height();
    meta["created_at"] = Clock::iso8601_now();
    const Status ms = meta.write_file(meta_path, 2);
    if (!ms.ok()) return Out::failure(ms);

    GeneratedImageResult res;
    res.path = png_path;
    res.metadata_path = meta_path;
    res.width = canvas->width();
    res.height = canvas->height();
    res.seed = actual.seed;
    res.preset = preset;
    res.bytes = fs::file_size(png_path);
    return Out::success(std::move(res));
}

}  // namespace tn
