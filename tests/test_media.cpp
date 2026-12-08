// Unit tests for offline procedural image, Stage-A video/GIF89a, and WAV audio generators.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tn/fs.hpp"
#include "tn/media.hpp"
#include "tn/studio_image.hpp"

using namespace tn;

namespace {

bool has_non_uniform_pixels(const std::vector<uint8_t>& rgba) {
    if (rgba.size() < 8) return false;
    const uint8_t r0 = rgba[0], g0 = rgba[1], b0 = rgba[2];
    for (size_t i = 4; i + 3 < rgba.size(); i += 4) {
        if (rgba[i] != r0 || rgba[i + 1] != g0 || rgba[i + 2] != b0) return true;
    }
    return false;
}

void cleanup_dir(const std::string& dir) {
    auto list = fs::list_dir(dir);
    if (!list.ok()) return;
    for (const auto& name : *list) {
        const std::string p = fs::join(dir, name);
        if (fs::is_dir(p)) cleanup_dir(p);
        else fs::remove_file(p);
    }
}

}  // namespace

TEST_CASE(media_image_presets_are_deterministic_and_non_blank) {
    const char* presets[] = {"aurora", "sunset", "nebula", "terrain", "fractal",
                             "circuit", "poster", "chart", "pixel_art"};
    for (const char* p : presets) {
        ImageGenRequest req;
        req.prompt = std::string("TegraNova ") + p + " test 10 25 40 30";
        req.preset = p;
        req.width = 96;
        req.height = 64;
        req.seed = 12345;
        std::string resolved;
        auto c1 = render_procedural_image(req, &resolved);
        REQUIRE_OK(c1);
        CHECK_EQ(resolved, std::string(p));
        CHECK_EQ(c1->width(), 96);
        CHECK_EQ(c1->height(), 64);
        CHECK(has_non_uniform_pixels(c1->pixels()));

        auto c2 = render_procedural_image(req);
        REQUIRE_OK(c2);
        CHECK(c1->pixels() == c2->pixels());
    }
}

TEST_CASE(media_image_custom_scene_and_png_roundtrip) {
    const Paths paths = Paths::from_root("build/testdata_media_img");
    REQUIRE_OK(paths.ensure_all());

    Json scene = Json::array();
    {
        Json bg = Json::object();
        bg["type"] = "gradient";
        bg["top"] = "#102040";
        bg["bottom"] = "#305080";
        scene.push_back(std::move(bg));
    }
    {
        Json circle = Json::object();
        circle["type"] = "circle";
        circle["cx"] = 0.5;
        circle["cy"] = 0.5;
        circle["r"] = 0.25;
        circle["color"] = "#FF6B7D";
        scene.push_back(std::move(circle));
    }
    {
        Json label = Json::object();
        label["type"] = "text";
        label["x"] = 0.1;
        label["y"] = 0.1;
        label["size"] = 16;
        label["text"] = "Switch";
        label["color"] = "#FFFFFF";
        scene.push_back(std::move(label));
    }

    ImageGenRequest req;
    req.prompt = "Vector diagram";
    req.width = 128;
    req.height = 128;
    req.seed = 42;
    req.scene = scene;

    auto res = generate_local_image(paths, req);
    REQUIRE_OK(res);
    CHECK(res->bytes > 100);
    CHECK(fs::exists(res->path));
    CHECK(fs::exists(res->metadata_path));

    auto decoded = load_studio_image(res->path);
    REQUIRE_OK(decoded);
    CHECK_EQ(decoded->width, 128);
    CHECK_EQ(decoded->height, 128);
    // Center pixel should be strongly reddish from the #FF6B7D circle.
    const size_t center = (static_cast<size_t>(64) * 128 + 64) * 4;
    CHECK(decoded->pixels[center] > 200);
    CHECK(decoded->pixels[center + 1] < 140);

    cleanup_dir(paths.root);
}

TEST_CASE(media_gif89a_encodes_valid_animation) {
    std::vector<StudioRaster> frames;
    for (int f = 0; f < 4; ++f) {
        StudioRaster r;
        r.width = 32;
        r.height = 24;
        r.pixels.resize(static_cast<size_t>(r.width) * r.height * 4);
        for (int y = 0; y < r.height; ++y) {
            for (int x = 0; x < r.width; ++x) {
                const size_t idx = (static_cast<size_t>(y) * r.width + x) * 4;
                r.pixels[idx + 0] = static_cast<uint8_t>((x * 8 + f * 40) & 255);
                r.pixels[idx + 1] = static_cast<uint8_t>((y * 10) & 255);
                r.pixels[idx + 2] = static_cast<uint8_t>(60 + f * 30);
                r.pixels[idx + 3] = 255;
            }
        }
        frames.push_back(std::move(r));
    }
    auto gif = encode_gif_animation(frames, 8);
    REQUIRE_OK(gif);
    CHECK(gif->size() > 100);
    CHECK_EQ(gif->compare(0, 6, "GIF89a"), 0);
    CHECK(gif->find("NETSCAPE2.0") != std::string::npos);
    CHECK_EQ(static_cast<unsigned char>(gif->back()), 0x3Bu);
}

TEST_CASE(media_video_procedural_and_ken_burns_roundtrip) {
    const Paths paths = Paths::from_root("build/testdata_media_vid");
    REQUIRE_OK(paths.ensure_all());

    VideoGenRequest req;
    req.preset = "starfield";
    req.title = "TegraNova Stage A";
    req.width = 96;
    req.height = 64;
    req.frames = 6;
    req.fps = 12;
    req.seed = 77;
    auto vid = generate_local_video(paths, req);
    REQUIRE_OK(vid);
    CHECK(fs::exists(vid->gif_path));
    CHECK(fs::exists(vid->metadata_path));
    CHECK_EQ(vid->frames, 6);

    auto loaded = load_video_clip_frames(vid->frames_dir, 16);
    REQUIRE_OK(loaded);
    CHECK_EQ(loaded->size(), static_cast<size_t>(6));
    CHECK_EQ((*loaded)[0].width, 96);
    CHECK_EQ((*loaded)[0].height, 64);

    // Also test Ken Burns on a freshly generated local image.
    ImageGenRequest ireq;
    ireq.prompt = "aurora test";
    ireq.preset = "aurora";
    ireq.width = 160;
    ireq.height = 120;
    ireq.seed = 9;
    auto img = generate_local_image(paths, ireq);
    REQUIRE_OK(img);

    VideoGenRequest kb;
    kb.preset = "ken_burns";
    kb.source_image = img->path;
    kb.width = 96;
    kb.height = 64;
    kb.frames = 4;
    kb.fps = 8;
    auto kb_res = generate_local_video(paths, kb);
    REQUIRE_OK(kb_res);
    CHECK(fs::exists(kb_res->gif_path));

    cleanup_dir(paths.root);
}

TEST_CASE(media_wav_roundtrip_and_audio_modes) {
    WavPcm pcm;
    pcm.sample_rate = 22050;
    pcm.channels = 2;
    pcm.samples = {0, 1000, -1000, 32000, -32000, 1234, -5678, 42};
    auto wav = encode_wav_pcm16(pcm);
    REQUIRE_OK(wav);
    CHECK_EQ(wav->compare(0, 4, "RIFF"), 0);
    CHECK_EQ(wav->compare(8, 4, "WAVE"), 0);
    auto decoded = decode_wav_pcm16(*wav);
    REQUIRE_OK(decoded);
    CHECK_EQ(decoded->sample_rate, pcm.sample_rate);
    CHECK_EQ(decoded->channels, pcm.channels);
    CHECK(decoded->samples == pcm.samples);

    const Paths paths = Paths::from_root("build/testdata_media_aud");
    REQUIRE_OK(paths.ensure_all());

    const struct {
        const char* mode;
        const char* content;
    } cases[] = {
        {"melody", "C4:4 E4:4 G4:4 C5:2 R:4 G4:4"},
        {"sfx", "coin"},
        {"ambient", "rain"},
        {"speech", "hello tegranova switch"},
    };
    for (const auto& c : cases) {
        AudioGenRequest req;
        req.mode = c.mode;
        req.content = c.content;
        req.duration_s = 0.6;
        req.sample_rate = 22050;
        req.seed = 11;
        auto out = generate_local_audio(paths, req);
        REQUIRE_OK(out);
        CHECK(fs::exists(out->path));
        CHECK(fs::exists(out->metadata_path));
        auto raw = fs::read_file(out->path);
        REQUIRE_OK(raw);
        auto parsed = decode_wav_pcm16(*raw);
        REQUIRE_OK(parsed);
        CHECK(!parsed->samples.empty());
        int peak = 0;
        for (int16_t s : parsed->samples) peak = std::max(peak, std::abs(static_cast<int>(s)));
        CHECK(peak > 100);
    }

    cleanup_dir(paths.root);
}
