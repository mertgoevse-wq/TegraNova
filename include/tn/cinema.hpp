// Higgsfield-style Offline Cinema Studio engine (MCSLA camera kinematics,
// procedural 3D cinema set-pieces, LUT grading, film FX, and pure-C++17 MJPEG AVI muxer).
// NOTE: This is a genuine deterministic 2.5D/procedural camera & VFX renderer that runs
// locally inside Horizon OS 4 GB RAM; it does NOT run cloud neural diffusion locally.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/canvas.hpp"
#include "tn/config.hpp"
#include "tn/status.hpp"

namespace tn {

struct CinemaPresetInfo {
    std::string id;
    std::string label;
    std::string description;
};

const std::vector<CinemaPresetInfo>& cinema_camera_presets();
const std::vector<CinemaPresetInfo>& cinema_look_presets();
const std::vector<CinemaPresetInfo>& cinema_scene_presets();

std::string next_cinema_camera(const std::string& current);
std::string next_cinema_look(const std::string& current);
std::string next_cinema_scene(const std::string& current);

struct CinemaRequest {
    // MCSLA Spec (Model/Engine=Offline Cinema, Camera, Subject, Look, Action)
    std::string camera = "bullet_time";    // dolly_in | dolly_out | crash_zoom | bullet_time | fpv_drone | crane_up | handheld | dutch_angle | whip_pan | arc_orbit | vertigo_dolly | keyframe_morph
    std::string look = "teal_orange";      // none | teal_orange | cyberpunk | noir | vintage_35mm | anamorphic
    std::string scene = "cyber_grid";      // cyber_grid | monolith_desert | orbital_stage | neon_tunnel (used when source_image is empty)
    std::string subject;
    std::string action;
    std::string title;
    std::string source_image;              // Keyframe A PNG/JPEG path (optional)
    std::string end_image;                 // Keyframe B PNG/JPEG path (optional, used by keyframe_morph / whip_pan)
    int width = 320;
    int height = 180;
    int frames = 24;
    int fps = 12;
    int lens_mm = 35;                      // 24 | 35 | 50 | 85
    bool letterbox = true;                 // 2.39:1 cinemascope bars
    double film_grain = 0.15;              // 0.0 .. 1.0
    bool motion_blur = true;               // multi-sample directional shutter blur
    bool lens_flare = true;                // horizontal anamorphic streak
    uint64_t seed = 42;
};

struct CinemaResult {
    std::string clip_name;
    std::string avi_path;
    std::string gif_path;
    std::string frames_dir;
    std::string manifest_path;
    int width = 0;
    int height = 0;
    int frame_count = 0;
    int fps = 0;
    uint64_t avi_bytes = 0;
    uint64_t gif_bytes = 0;
    std::string summary;
};

// Encodes RGB/RGBA Canvas frames into a standard RIFF AVI1 / MJPG container (zero external deps).
Result<std::vector<uint8_t>> encode_mjpeg_avi(const std::vector<Canvas>& frames, int fps, int jpeg_quality = 85);

// Renders all frames of a Higgsfield-style CinemaRequest in memory (deterministic by seed).
Result<std::vector<Canvas>> render_cinema_frames(const CinemaRequest& req);

// Generates and persists AVI, GIF89a, numbered PNG frames, and honest JSON manifest under outputs/.
Result<CinemaResult> generate_cinema_video(const CinemaRequest& req, const Paths& paths);

}  // namespace tn
