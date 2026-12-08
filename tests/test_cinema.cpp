// Unit tests for Higgsfield-style Offline Cinema Studio engine, camera kinematics,
// look grading, Canvas::encode_jpeg, pure-C++17 MJPEG AVI muxer, and tools/slash wiring.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tn/agent.hpp"
#include "tn/canvas.hpp"
#include "tn/cinema.hpp"
#include "tn/fs.hpp"
#include "tn/memory_store.hpp"
#include "tn/tools.hpp"

using namespace tn;

namespace {

void cleanup_cinema_dir(const std::string& dir) {
    auto list = fs::list_dir(dir);
    if (!list.ok()) return;
    for (const auto& name : *list) {
        const std::string p = fs::join(dir, name);
        if (fs::is_dir(p)) cleanup_cinema_dir(p);
        else fs::remove_file(p);
    }
}

uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) | (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

bool contains_fourcc(const std::vector<uint8_t>& buf, const char* tag) {
    for (size_t i = 0; i + 4 <= buf.size(); ++i) {
        if (std::memcmp(buf.data() + i, tag, 4) == 0) return true;
    }
    return false;
}

}  // namespace

TEST_CASE(cinema_jpeg_and_mjpeg_avi_muxer_spec) {
    std::vector<Canvas> frames;
    for (int i = 0; i < 4; ++i) {
        Canvas c(128, 72);
        c.clear(Color::rgb(0x101828));
        c.fill_circle(24.0f + i * 24.0f, 36.0f, 16.0f, Color::rgb(0xFF8844));
        frames.push_back(std::move(c));
    }

    const auto jpg = frames[0].encode_jpeg(85);
    CHECK(jpg.size() > 200);
    CHECK_EQ(jpg[0], static_cast<uint8_t>(0xFF));
    CHECK_EQ(jpg[1], static_cast<uint8_t>(0xD8));
    CHECK_EQ(jpg[jpg.size() - 2], static_cast<uint8_t>(0xFF));
    CHECK_EQ(jpg[jpg.size() - 1], static_cast<uint8_t>(0xD9));

    auto avi = encode_mjpeg_avi(frames, 12, 85);
    REQUIRE_OK(avi);
    CHECK(avi->size() > 1000);
    CHECK_EQ(std::memcmp(avi->data(), "RIFF", 4), 0);
    CHECK_EQ(read_le32(avi->data() + 4), static_cast<uint32_t>(avi->size() - 8));
    CHECK_EQ(std::memcmp(avi->data() + 8, "AVI ", 4), 0);
    CHECK(contains_fourcc(*avi, "hdrl"));
    CHECK(contains_fourcc(*avi, "avih"));
    CHECK(contains_fourcc(*avi, "strh"));
    CHECK(contains_fourcc(*avi, "MJPG"));
    CHECK(contains_fourcc(*avi, "movi"));
    CHECK(contains_fourcc(*avi, "00dc"));
    CHECK(contains_fourcc(*avi, "idx1"));
}

TEST_CASE(cinema_cameras_looks_and_keyframe_morph) {
    const auto& cams = cinema_camera_presets();
    const auto& looks = cinema_look_presets();
    const auto& scenes = cinema_scene_presets();
    CHECK(cams.size() >= 12);
    CHECK(looks.size() >= 6);
    CHECK(scenes.size() >= 4);

    // Every camera preset renders cleanly and produces inter-frame motion
    for (const auto& cam : cams) {
        CinemaRequest req;
        req.camera = cam.id;
        req.look = "teal_orange";
        req.scene = "cyber_grid";
        req.width = 128;
        req.height = 72;
        req.frames = 6;
        req.fps = 12;
        req.motion_blur = (cam.id == "whip_pan" || cam.id == "fpv_drone");
        auto frames = render_cinema_frames(req);
        REQUIRE_OK(frames);
        CHECK_EQ(frames->size(), static_cast<size_t>(6));
        CHECK((*frames)[0].pixels() != (*frames)[5].pixels());
    }

    // Look LUT presets produce distinct graded pixels
    CinemaRequest base_req;
    base_req.camera = "dolly_in";
    base_req.look = "none";
    base_req.width = 128;
    base_req.height = 72;
    base_req.frames = 6;
    base_req.film_grain = 0.0;
    base_req.letterbox = false;
    auto plain = render_cinema_frames(base_req);
    REQUIRE_OK(plain);

    base_req.look = "noir";
    auto noir = render_cinema_frames(base_req);
    REQUIRE_OK(noir);
    CHECK((*plain)[2].pixels() != (*noir)[2].pixels());
    // Noir preserves grayscale R == G == B (with tiny flare tint disabled)
    base_req.lens_flare = false;
    auto noir_pure = render_cinema_frames(base_req);
    REQUIRE_OK(noir_pure);
    const auto& px = (*noir_pure)[2].pixels();
    const size_t mid = (36 * 128 + 64) * 4;
    CHECK(std::abs(static_cast<int>(px[mid]) - static_cast<int>(px[mid + 1])) <= 2);

    // Keyframe A -> Keyframe B transition (whip_pan & keyframe_morph)
    const std::string dir = "build/testdata_cinema_kf";
    REQUIRE_OK(fs::ensure_dirs(dir));
    cleanup_cinema_dir(dir);
    Canvas kf_a(128, 72), kf_b(128, 72);
    kf_a.clear(Color::rgb(0xFF2020));
    kf_b.clear(Color::rgb(0x20FF40));
    const std::string path_a = fs::join(dir, "a.png");
    const std::string path_b = fs::join(dir, "b.png");
    CHECK(kf_a.write_png(path_a));
    CHECK(kf_b.write_png(path_b));

    CinemaRequest morph_req;
    morph_req.camera = "keyframe_morph";
    morph_req.look = "none";
    morph_req.source_image = path_a;
    morph_req.end_image = path_b;
    morph_req.width = 128;
    morph_req.height = 72;
    morph_req.frames = 6;
    morph_req.letterbox = false;
    morph_req.film_grain = 0.0;
    morph_req.lens_flare = false;
    auto morphed = render_cinema_frames(morph_req);
    REQUIRE_OK(morphed);
    CHECK((*morphed)[0].pixels()[mid] > (*morphed)[0].pixels()[mid + 1]);      // red early
    CHECK((*morphed)[5].pixels()[mid + 1] > (*morphed)[5].pixels()[mid]);      // green late

    cleanup_cinema_dir(dir);
}

TEST_CASE(cinema_end_to_end_files_tool_and_slash) {
    const Paths paths = Paths::from_root("build/testdata_cinema_e2e");
    REQUIRE_OK(paths.ensure_all());
    cleanup_cinema_dir(paths.root);

    CinemaRequest req;
    req.camera = "arc_orbit";
    req.look = "cyberpunk";
    req.scene = "orbital_stage";
    req.subject = "Switch V1";
    req.action = "orbit";
    req.title = "TEGRANOVA";
    req.width = 160;
    req.height = 90;
    req.frames = 8;
    req.fps = 12;
    auto res = generate_cinema_video(req, paths);
    REQUIRE_OK(res);
    CHECK(fs::exists(res->avi_path));
    CHECK(fs::exists(res->gif_path));
    CHECK(fs::exists(res->manifest_path));
    CHECK(res->avi_bytes > 1000);
    CHECK(res->gif_bytes > 400);

    auto manifest_txt = fs::read_file(res->manifest_path);
    REQUIRE_OK(manifest_txt);
    CHECK(manifest_txt->find("higgsfield_style_offline_cinema") != std::string::npos);

    MemoryStore mem;
    REQUIRE_OK(mem.load(fs::join(paths.config, "memory.json")));
    ToolRegistry reg(paths, &mem);
    CHECK(reg.has_tool("generate_cinema_video"));

    Json args = Json::object();
    args["camera"] = "fpv_drone";
    args["look"] = "vintage_35mm";
    args["scene"] = "monolith_desert";
    args["title"] = "DRONE";
    args["frames"] = 6;
    args["width"] = 128;
    args["height"] = 72;
    const auto exec = reg.execute("generate_cinema_video", args);
    CHECK(exec.ok);
    CHECK(fs::exists(exec.created_file));

    const auto slash = dispatch_slash_command("/cinema bullet_time noir TEGRA", paths, reg, mem, {});
    CHECK(slash.handled);
    CHECK(!slash.created_file.empty());
    CHECK(fs::exists(slash.created_file));

    cleanup_cinema_dir(paths.root);
}
