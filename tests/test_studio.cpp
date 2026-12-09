// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"
#include "tn/cloud_chat.hpp"
#include "tn/studio_image.hpp"
#include "tn/ui.hpp"

using namespace tn;

TEST_CASE(setup_is_offline_by_default_and_guides_to_models_and_chat) {
    CHECK(!Settings::from_json(Json::object()).setup_seen);
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font.ok());
    if (!font.ok()) return;
    UiState state;
    UiRenderer renderer(state, *font);
    InputState input;
    input.x = true;
    CHECK(renderer.handle_input(input, 1280, 720));
    CHECK(state.screen == Screen::Setup);
    CHECK_EQ(state.setup_page, 0);
    input = {};
    input.right = true;
    for (int i = 0; i < 10; ++i) renderer.handle_input(input, 1280, 720);
    CHECK_EQ(state.setup_page, 3);
    input = {};
    input.a = true;
    CHECK(renderer.handle_input(input, 1280, 720));
    CHECK(state.screen == Screen::Image);
    state.screen = Screen::Setup;
    state.setup_page = 0;
    CHECK(renderer.handle_input(input, 1280, 720));
    CHECK(state.screen == Screen::Models);
    state.screen = Screen::Setup;
    state.setup_page = 1;
    CHECK(renderer.handle_input(input, 1280, 720));
    CHECK(state.screen == Screen::Models);
    state.screen = Screen::Setup;
    state.model_loaded = true;
    CHECK(renderer.handle_input(input, 1280, 720));
    CHECK(state.screen == Screen::Chat);
    Settings saved;
    saved.setup_seen = true;
    CHECK(Settings::from_json(saved.to_json()).setup_seen);
}

TEST_CASE(studio_hosted_routes_only_include_supported_cloud_providers) {
    CHECK_EQ(std::string(studio_cloud_provider(0).id), std::string("kilo"));
    CHECK_EQ(std::string(studio_cloud_provider(1).id), std::string("nim"));
    CHECK_EQ(std::string(studio_cloud_provider(4).id), std::string("openrouter"));
    CHECK_EQ(std::string(studio_cloud_provider(5).id), std::string("openai"));
    CHECK_EQ(std::string(studio_cloud_provider(6).id), std::string("kilo"));
}

TEST_CASE(nano_banana_rejects_bad_base64_and_keeps_key_out_of_url) {
    MockTransport transport;
    transport.add_route({"POST", "https://generativelanguage.googleapis.com/v1beta/interactions",
        {200, {}, R"({"steps":[{"type":"model_output","content":[{"type":"image","mime_type":"image/png","data":"bad!"}]}]})"}});
    const auto image = generate_studio_image(transport, "test-key", "an illustration");
    CHECK(!image.ok());
    CHECK_EQ(transport.requests().size(), size_t{1});
    if (transport.requests().empty()) return;
    const auto& request = transport.requests().front();
    CHECK(request.url.find("test-key") == std::string::npos);
    CHECK(request.body.find("an illustration") != std::string::npos);
    CHECK(request.body.find("gemini-nano-banana-2.1") != std::string::npos);
    CHECK(!generate_studio_image(transport, "bad\r\nheader", "test").ok());
    CHECK_EQ(transport.requests().size(), size_t{1});
}

TEST_CASE(studio_notice_is_painted_on_the_active_screen) {
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font.ok());
    if (!font.ok()) return;
    UiState state;
    state.screen = Screen::Cloud;
    Canvas canvas(1280, 720);
    UiRenderer renderer(state, *font);
    renderer.render(canvas);
    const auto before = canvas.pixels();
    state.notice = "Kilo returned HTTP 429.";
    state.notice_tone = "danger";
    renderer.render(canvas);
    CHECK(canvas.pixels() != before);
}

TEST_CASE(local_chat_omits_empty_think_markup_in_the_display) {
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font.ok());
    if (!font.ok()) return;
    UiState state;
    state.screen = Screen::Chat;
    state.chat = {{"assistant", "Rome.", ""}};
    Canvas canvas(1280, 720);
    UiRenderer renderer(state, *font);
    renderer.render(canvas);
    const auto answer = canvas.pixels();
    state.chat[0].text = "<think>\n\n</think>\n\nRome.";
    renderer.render(canvas);
    CHECK(canvas.pixels() == answer);
    state.chat[0].text = "<think>Italy.</think>\nRome.";
    renderer.render(canvas);
    CHECK(canvas.pixels() != answer);
}

TEST_CASE(studio_image_decodes_and_draws_an_actual_png_pixel) {
    // One opaque red pixel encoded with Canvas::write_png.
    const std::string base64 =
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==";
    MockTransport transport;
    transport.add_route({"POST", "https://generativelanguage.googleapis.com/v1beta/interactions",
        {200, {}, "{\"steps\":[{\"type\":\"model_output\",\"content\":[{\"type\":\"image\","
                  "\"mime_type\":\"image/png\",\"data\":\"" + base64 + "\"}]}]}" }});
    const auto image = generate_studio_image(transport, "test-key", "red pixel");
    CHECK(image.ok());
    if (!image.ok()) return;
    const auto raster = decode_studio_image(image->bytes);
    CHECK(raster.ok());
    if (!raster.ok()) return;
    Canvas canvas(6, 4);
    canvas.clear(Color::rgb(0x000000));
    draw_studio_image(canvas, *raster, Rect{0, 0, 6, 4});
    CHECK_EQ(canvas.pixels()[0], uint8_t{0});
    CHECK_EQ(canvas.pixels()[4], uint8_t{255});
    CHECK_EQ(canvas.pixels()[5], uint8_t{0});
    CHECK_EQ(canvas.pixels()[6], uint8_t{0});
}
