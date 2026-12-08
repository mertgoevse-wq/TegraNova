// Higgsfield-style Offline Cinema Studio engine:
// 12 virtual camera presets (bullet_time, fpv_drone, dolly_in, crash_zoom, vertigo_dolly,
// arc_orbit, whip_pan, crane_up, handheld, dutch_angle, dolly_out, keyframe_morph),
// 6 cinema color LUT looks, 4 procedural 3D set-pieces, 2.5D projective warp for input
// keyframes, shutter motion blur, anamorphic lens flare, 2.39:1 letterbox, and pure-C++17
// RIFF AVI1 / MJPG muxer + GIF89a + numbered PNG frames + honest JSON manifest.
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/cinema.hpp"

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
#include "tn/media.hpp"
#include "tn/platform.hpp"
#include "tn/studio_image.hpp"

namespace tn {
namespace {

constexpr float kPi = 3.14159265358979323846f;

std::string to_lower(std::string s) {
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    return s;
}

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

uint8_t clamp8(float v) { return static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f)); }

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
    float pan_x = 0.0f;       // normalized (-1..1)
    float pan_y = 0.0f;
    float yaw = 0.0f;         // projective X tilt radians
    float pitch = 0.0f;       // projective Y tilt radians
    float roll = 0.0f;        // Z rotation radians
    float blur_x = 0.0f;      // horizontal motion blur vector
    float blur_y = 0.0f;
    float radial_blur = 0.0f; // zoom blur strength
    float blend_b = 0.0f;     // Keyframe B morph factor [0..1]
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
        // Classic Hitchcock dolly-out while punching focal length in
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
                // Obsidian monolith centered with perspective bevel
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
            } else {  // cyber_grid (default)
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
                    // City silhouettes along horizon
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

                // Subtle 2.5D perspective keystone from virtual camera yaw/pitch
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

            // Subtle cinema vignette
            const float nx = (static_cast<float>(x) / static_cast<float>(w)) * 2.0f - 1.0f;
            const float vig = std::clamp(1.0f - 0.28f * (nx * nx + ny * ny), 0.55f, 1.0f);
            px[i + 0] = clamp8(r * vig);
            px[i + 1] = clamp8(g * vig);
            px[i + 2] = clamp8(b * vig);
            px[i + 3] = 255;
        }
    }
}

void push_le16(std::vector<uint8_t>& out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void push_le32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void push_fourcc(std::vector<uint8_t>& out, const char* tag) {
    out.insert(out.end(), tag, tag + 4);
}

void patch_le32(std::vector<uint8_t>& out, size_t offset, uint32_t v) {
    out[offset + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[offset + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    out[offset + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    out[offset + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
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

static std::string cycle_preset(const std::vector<CinemaPresetInfo>& list, const std::string& cur) {
    for (size_t i = 0; i < list.size(); ++i) {
        if (list[i].id == cur) return list[(i + 1) % list.size()].id;
    }
    return list.front().id;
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
    push_le32(avi, 0);
    push_fourcc(avi, "AVI ");

    // LIST hdrl
    push_fourcc(avi, "LIST");
    const size_t hdrl_size_off = avi.size();
    push_le32(avi, 0);
    push_fourcc(avi, "hdrl");

    // avih (56 bytes)
    push_fourcc(avi, "avih");
    push_le32(avi, 56);
    push_le32(avi, usec_per_frame);
    push_le32(avi, max_frame_bytes * static_cast<uint32_t>(clamped_fps));
    push_le32(avi, 0);
    push_le32(avi, 0x10u);  // AVIF_HASINDEX
    push_le32(avi, static_cast<uint32_t>(jpegs.size()));
    push_le32(avi, 0);
    push_le32(avi, 1);  // 1 video stream
    push_le32(avi, max_frame_bytes);
    push_le32(avi, static_cast<uint32_t>(w));
    push_le32(avi, static_cast<uint32_t>(h));
    for (int i = 0; i < 4; ++i) push_le32(avi, 0);

    // LIST strl
    push_fourcc(avi, "LIST");
    const size_t strl_size_off = avi.size();
    push_le32(avi, 0);
    push_fourcc(avi, "strl");

    // strh (56 bytes)
    push_fourcc(avi, "strh");
    push_le32(avi, 56);
    push_fourcc(avi, "vids");
    push_fourcc(avi, "MJPG");
    push_le32(avi, 0);        // flags
    push_le16(avi, 0);        // priority
    push_le16(avi, 0);        // language
    push_le32(avi, 0);        // initial frames
    push_le32(avi, 1);        // scale
    push_le32(avi, static_cast<uint32_t>(clamped_fps));  // rate
    push_le32(avi, 0);        // start
    push_le32(avi, static_cast<uint32_t>(jpegs.size()));  // length
    push_le32(avi, max_frame_bytes);
    push_le32(avi, 10000);    // quality
    push_le32(avi, 0);        // sample size
    push_le16(avi, 0);        // rcFrame left
    push_le16(avi, 0);        // top
    push_le16(avi, static_cast<uint16_t>(w));
    push_le16(avi, static_cast<uint16_t>(h));

    // strf (BITMAPINFOHEADER 40 bytes)
    push_fourcc(avi, "strf");
    push_le32(avi, 40);
    push_le32(avi, 40);
    push_le32(avi, static_cast<uint32_t>(w));
    push_le32(avi, static_cast<uint32_t>(h));
    push_le16(avi, 1);
    push_le16(avi, 24);
    push_fourcc(avi, "MJPG");
    push_le32(avi, static_cast<uint32_t>(w * h * 3));
    push_le32(avi, 0);
    push_le32(avi, 0);
    push_le32(avi, 0);
    push_le32(avi, 0);

    patch_le32(avi, strl_size_off, static_cast<uint32_t>(avi.size() - (strl_size_off + 4)));
    patch_le32(avi, hdrl_size_off, static_cast<uint32_t>(avi.size() - (hdrl_size_off + 4)));

    // LIST movi
    push_fourcc(avi, "LIST");
    const size_t movi_size_off = avi.size();
    push_le32(avi, 0);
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
        push_le32(avi, static_cast<uint32_t>(jpg.size()));
        avi.insert(avi.end(), jpg.begin(), jpg.end());
        if (jpg.size() & 1u) avi.push_back(0);
        index.push_back({chunk_off, static_cast<uint32_t>(jpg.size())});
    }
    patch_le32(avi, movi_size_off, static_cast<uint32_t>(avi.size() - (movi_size_off + 4)));

    // idx1 chunk
    push_fourcc(avi, "idx1");
    push_le32(avi, static_cast<uint32_t>(index.size() * 16));
    for (const auto& e : index) {
        push_fourcc(avi, "00dc");
        push_le32(avi, 0x10u);  // AVIIF_KEYFRAME
        push_le32(avi, e.offset);
        push_le32(avi, e.size);
    }

    patch_le32(avi, riff_size_off, static_cast<uint32_t>(avi.size() - 8));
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

    // 1. Write numbered PNG frames
    for (size_t i = 0; i < frames.size(); ++i) {
        char fname[32];
        std::snprintf(fname, sizeof(fname), "frame_%03zu.png", i);
        std::string err;
        if (!frames[i].write_png(fs::join(frames_dir, fname), &err)) {
            return Out::failure(Code::IoError, err.empty() ? "PNG frame write failed" : err);
        }
    }

    // 2. Encode & write AVI1/MJPG clip
    auto avi_res = encode_mjpeg_avi(frames, fps, 85);
    if (!avi_res.ok()) return Out::failure(avi_res.status);
    const std::string avi_path = fs::join(videos_dir, stem + ".avi");
    std::string avi_bytes(reinterpret_cast<const char*>(avi_res->data()), avi_res->size());
    st = fs::write_file_atomic(avi_path, avi_bytes);
    if (!st.ok()) return Out::failure(st);

    // 3. Encode & write looping GIF89a companion for instant in-app preview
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

    // 4. Write honest JSON manifest (MCSLA camera/look metadata + offline capability note)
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
