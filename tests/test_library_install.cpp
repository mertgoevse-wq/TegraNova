// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"
#include "tn/library.hpp"
#include "tn/ui.hpp"

using namespace tn;

TEST_CASE(library_only_offers_verified_single_file_text_models) {
    MockTransport transport;
    transport.add_route({"GET", "https://huggingface.co/api/models/example/model",
        {200, {}, R"({"id":"example/model","sha":"abc123","siblings":[
          {"rfilename":"small.Q4_K_M.gguf","lfs":{"size":1000,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
          {"rfilename":"bad-00001-of-00002.gguf","lfs":{"size":1000,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
          {"rfilename":"mmproj-model.gguf","lfs":{"size":1000,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}},
          {"rfilename":"missing-digest.gguf","size":1000},
          {"rfilename":"../escape.gguf","lfs":{"size":1000,"sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}]})"}});
    const auto files = library_files(transport, LibrarySource::HuggingFace, "", "example/model");
    REQUIRE_OK(files);
    CHECK_EQ(files->size(), size_t{1});
    if (files->empty()) return;
    const auto task = make_library_task(files->front(), Paths::from_root("test-root"));
    CHECK(task.ok());
    if (task.ok()) {
        CHECK(task->dest_path.find("models/llm/") != std::string::npos);
        CHECK(task->url.find("/resolve/abc123/") != std::string::npos);
    }
}

TEST_CASE(library_civitai_adapters_are_stored_as_media_assets) {
    MockTransport transport;
    transport.add_route({"GET", "https://civitai.com/api/v1/models/101",
        {200, {}, R"({"id":101,"name":"Illustration","type":"LORA","nsfw":false,"modelVersions":[
          {"id":222,"files":[{"name":"illustration.safetensors","sizeKB":1024,"type":"Model",
           "hashes":{"SHA256":"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA"},
           "downloadUrl":"https://civitai.com/api/download/models/222?fileId=456"}]}]})"}});
    const auto files = library_files(transport, LibrarySource::Civitai, "", "101");
    REQUIRE_OK(files);
    CHECK_EQ(files->size(), size_t{1});
    if (files->empty()) return;
    const auto task = make_library_task(files->front(), Paths::from_root("test-root"));
    CHECK(task.ok());
    if (task.ok()) {
        CHECK(task->dest_path.find("loras/image/") != std::string::npos);
        CHECK_EQ(task->expected_sha256, std::string(64, 'a'));
    }
}

TEST_CASE(library_starters_respect_memory_and_remain_estimates) {
    HardwareProfile hw;
    hw.memory.app_heap_bytes = 440ull * 1024 * 1024;
    const auto applet = library_starters(hw, 1024);
    CHECK_EQ(applet.size(), size_t{1});
    hw.memory.app_heap_bytes = 3ull * 1024 * 1024 * 1024;
    const auto application = library_starters(hw, 1024);
    CHECK_EQ(application.size(), size_t{4});
    if (application.empty()) return;
    CHECK(application[0].badge != "Verified");
    const auto cache = save_library_rows(application);
    const auto restored = load_library_rows(cache);
    CHECK_EQ(restored.size(), application.size());
    CHECK_EQ(restored[0].catalog_id, application[0].catalog_id);
}

TEST_CASE(default_language_is_english_and_language_selection_wraps) {
    CHECK_EQ(Settings{}.language, std::string("en"));
    CHECK_EQ(Settings::from_json(Json::object()).language, std::string("en"));
    CHECK_EQ(std::string(next_language("en")), std::string("de"));
    CHECK_EQ(std::string(next_language("de")), std::string("tr"));
    CHECK_EQ(std::string(next_language("tr")), std::string("en"));
    CHECK_EQ(std::string(language_name(Lang::Tr)), std::string("Türkçe"));
}

TEST_CASE(library_touch_selects_a_file_then_activates_the_download_button) {
    auto font = Font::from_memory(embedded_font_data(), embedded_font_size());
    CHECK(font.ok());
    if (!font.ok()) return;
    UiState state;
    state.screen = Screen::HuggingFace;
    state.hub_files_open = true;
    state.hub_files = {{"One", "", "", 0, "", ""}, {"Two", "", "", 0, "", ""}};
    UiRenderer renderer(state, *font);
    InputState tap;
    tap.touch_down = true;
    tap.touch_x = 370;
    tap.touch_y = 222;
    CHECK(renderer.handle_input(tap, 1280, 720));
    CHECK_EQ(state.library_selection, size_t{1});
    CHECK(!state.activate_requested);
    tap.touch_x = 280;
    tap.touch_y = 681;
    CHECK(renderer.handle_input(tap, 1280, 720));
    CHECK(state.activate_requested);
}
