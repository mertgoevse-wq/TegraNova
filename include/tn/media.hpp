// Offline procedural multimodal generators (Image, Stage-A Video/GIF89a, Audio WAV).
// Pure C++17, zero external codecs, exception-free, deterministic by seed.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "tn/canvas.hpp"
#include "tn/config.hpp"
#include "tn/json.hpp"
#include "tn/status.hpp"
#include "tn/studio_image.hpp"

namespace tn {

// --- Offline Procedural & Vector Image Generation ----------------------------

struct ImageGenRequest {
    std::string prompt;
    std::string preset = "auto";  // auto | aurora | sunset | nebula | terrain | fractal | circuit | poster | chart | pixel_art
    int width = 512;
    int height = 512;
    uint64_t seed = 0;
    Json scene = Json::null();    // optional JSON array of vector primitives
};

struct GeneratedImageResult {
    std::string path;
    std::string metadata_path;
    int width = 0;
    int height = 0;
    uint64_t seed = 0;
    std::string preset;
    uint64_t bytes = 0;
};

Result<Canvas> render_procedural_image(const ImageGenRequest& req, std::string* resolved_preset = nullptr);
Result<GeneratedImageResult> generate_local_image(const Paths& paths, const ImageGenRequest& req);

// --- Offline Stage-A Video & Animated GIF89a Generation ----------------------

struct VideoGenRequest {
    std::string preset = "aurora";  // aurora | plasma | starfield | waves | orbit | matrix | title_card | ken_burns
    std::string title;
    std::string source_image;       // optional path to PNG/JPEG for ken_burns
    int width = 320;
    int height = 180;
    int frames = 24;
    int fps = 12;
    uint64_t seed = 0;
};

struct GeneratedVideoResult {
    std::string gif_path;
    std::string frames_dir;
    std::string metadata_path;
    int width = 0;
    int height = 0;
    int frames = 0;
    int fps = 0;
    uint64_t gif_bytes = 0;
};

Result<std::string> encode_gif_animation(const std::vector<StudioRaster>& frames, int delay_cs);
Result<GeneratedVideoResult> generate_local_video(const Paths& paths, const VideoGenRequest& req);
Result<std::vector<StudioRaster>> load_video_clip_frames(const std::string& frames_dir, size_t max_frames = 48);

// --- Offline Audio Synthesis & WAV Codec -------------------------------------

struct AudioGenRequest {
    std::string mode = "melody";    // melody | sfx | ambient | speech
    std::string content = "C4 E4 G4 C5 G4 E4 C4";
    std::string waveform = "chiptune";  // sine | square | saw | triangle | chiptune | lofi_pad
    int bpm = 120;
    double duration_s = 3.0;
    uint32_t sample_rate = 44100;
    uint64_t seed = 0;
};

struct GeneratedAudioResult {
    std::string path;
    std::string metadata_path;
    uint32_t sample_rate = 44100;
    uint16_t channels = 2;
    double duration_s = 0.0;
    uint64_t bytes = 0;
    std::string mode;
};

struct WavPcm {
    uint32_t sample_rate = 44100;
    uint16_t channels = 2;
    std::vector<int16_t> samples;
};

Result<std::string> encode_wav_pcm16(const WavPcm& pcm);
Result<WavPcm> decode_wav_pcm16(const std::string& bytes);
Result<GeneratedAudioResult> generate_local_audio(const Paths& paths, const AudioGenRequest& req);

}  // namespace tn
