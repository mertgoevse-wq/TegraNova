// Hugging Face / Civitai clients against the deterministic MockTransport.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>

#include "test_framework.hpp"
#include "tn/hub.hpp"

using namespace tn;

namespace {

MockTransport::Route route(const std::string& method, const std::string& prefix, int status,
                           const std::string& body,
                           const std::vector<std::pair<std::string, std::string>>& headers = {}) {
    MockTransport::Route r;
    r.method = method;
    r.url_prefix = prefix;
    r.response.status = status;
    r.response.body = body;
    r.response.headers = headers;
    return r;
}

bool has_header(const HttpRequest& req, const std::string& name, const std::string& value) {
    for (const auto& kv : req.headers) {
        if (kv.first == name && kv.second == value) return true;
    }
    return false;
}

}  // namespace

TEST_CASE(hub_hf_search_url_and_parse) {
    MockTransport transport;
    transport.add_route(route("GET", "https://hf.test/api/models", 200,
                              R"([
        {"id":"HuggingFaceTB/SmolLM2-135M-Instruct","author":"HuggingFaceTB",
         "pipeline_tag":"text-generation","lastModified":"2024-11-06T00:00:00Z",
         "gated":"false","downloads":1234,"likes":56,
         "tags":["license:apache-2.0","text-generation"]},
        {"id":"Qwen/Qwen2.5-0.5B-Instruct","author":"Qwen","pipeline_tag":"text-generation",
         "downloads":99,"likes":7,"tags":["license:apache-2.0"]},
        {"downloads":1}
      ])",
                              {{"Link", "<https://hf.test/api/models?cursor=abc%3D>; rel=\"next\""}}));
    HuggingFaceClient client(transport, "https://hf.test", "hf_token_123");

    HubFilters f;
    f.search = "smollm";
    f.task = "text-generation";
    f.limit = 7;
    f.sort = "downloads";
    auto r = client.search(f);
    REQUIRE_OK(r);
    // Only entries with an id are kept; the empty id is skipped.
    CHECK_EQ(r->models.size(), static_cast<size_t>(2));
    CHECK_EQ(r->models[0].id, std::string("HuggingFaceTB/SmolLM2-135M-Instruct"));
    CHECK_EQ(r->models[0].author, std::string("HuggingFaceTB"));
    CHECK_EQ(r->models[0].pipeline_tag, std::string("text-generation"));
    CHECK_EQ(r->models[0].license, std::string("apache-2.0"));
    CHECK_EQ(r->models[0].downloads, static_cast<uint64_t>(1234));
    CHECK_EQ(r->models[0].likes, static_cast<uint64_t>(56));
    CHECK_EQ(r->models[0].gated, std::string("false"));
    CHECK_EQ(r->models[0].tags.size(), static_cast<size_t>(2));
    CHECK(r->models[0].url.find("HuggingFaceTB/SmolLM2-135M-Instruct") != std::string::npos);
    CHECK_EQ(r->next_cursor, std::string("abc="));

    REQUIRE_OK(transport.requests().size() == 1 ? Status::success()
                                                : Status(Code::Internal, "expected one request"));
    const HttpRequest& req = transport.requests()[0];
    CHECK_EQ(req.method, std::string("GET"));
    CHECK(req.url.find("search=smollm") != std::string::npos);
    CHECK(req.url.find("filter=text-generation") != std::string::npos);
    CHECK(req.url.find("sort=downloads") != std::string::npos);
    CHECK(req.url.find("limit=7") != std::string::npos);
    CHECK(req.url.find("direction=-1") != std::string::npos);
    CHECK(has_header(req, "Authorization", "Bearer hf_token_123"));
    CHECK(has_header(req, "Accept", "application/json"));
    CHECK(client.has_token());
}

TEST_CASE(hub_hf_search_encodes_and_omits_empty_filters) {
    MockTransport transport;
    transport.add_route(route("GET", "https://hf.test/api/models", 200, "[]"));
    HuggingFaceClient client(transport, "https://hf.test", "");
    HubFilters f;
    f.search = "smol lm";
    f.author.clear();
    f.task.clear();
    f.cursor.clear();
    auto r = client.search(f);
    REQUIRE_OK(r);
    CHECK_EQ(r->models.size(), static_cast<size_t>(0));
    REQUIRE_OK(transport.requests().size() == 1 ? Status::success()
                                                : Status(Code::Internal, "expected one request"));
    const HttpRequest& req = transport.requests()[0];
    CHECK(req.url.find("search=smol%20lm") != std::string::npos);
    CHECK(req.url.find("author=") == std::string::npos);
    CHECK(req.url.find("filter=") == std::string::npos);
    CHECK(req.url.find("cursor=") == std::string::npos);
    CHECK(!has_header(req, "Authorization", ""));
    CHECK(!client.has_token());
}

TEST_CASE(hub_hf_errors_and_malformed_json) {
    {
        MockTransport t;
        t.add_route(route("GET", "https://hf.test/api/models", 200, "{not json"));
        HuggingFaceClient c(t, "https://hf.test", "");
        HubFilters f;
        auto r = c.search(f);
        CHECK(!r.ok());
        CHECK_EQ(static_cast<int>(r.status.code), static_cast<int>(Code::ParseError));
    }
    {
        MockTransport t;
        t.add_route(route("GET", "https://hf.test/api/models", 500, "{}"));
        HuggingFaceClient c(t, "https://hf.test", "");
        auto r = c.search(HubFilters{});
        CHECK(!r.ok());
        CHECK_EQ(static_cast<int>(r.status.code), static_cast<int>(Code::Network));
    }
    {
        MockTransport t;
        t.add_route(route("GET", "https://hf.test/api/models", 401, "{}"));
        HuggingFaceClient c(t, "https://hf.test", "bad");
        auto r = c.search(HubFilters{});
        CHECK(!r.ok());
        CHECK_EQ(static_cast<int>(r.status.code), static_cast<int>(Code::Auth));
    }
    {
        MockTransport t;
        t.add_route(route("GET", "https://hf.test/api/models", 403, "{}"));
        HuggingFaceClient c(t, "https://hf.test", "");
        auto r = c.search(HubFilters{});
        CHECK(!r.ok());
        CHECK_EQ(static_cast<int>(r.status.code), static_cast<int>(Code::Permission));
    }
    {
        // Transport-level failure (network down) is surfaced, not swallowed.
        MockTransport t;
        t.set_fail_next_times(1, Code::Network, "offline");
        HuggingFaceClient c(t, "https://hf.test", "");
        auto r = c.search(HubFilters{});
        CHECK(!r.ok());
        CHECK_EQ(static_cast<int>(r.status.code), static_cast<int>(Code::Network));
    }
}

TEST_CASE(hub_hf_model_info_siblings_and_gating) {
    const std::string repo = "HuggingFaceTB/SmolLM2-135M-Instruct";
    const std::string base = "https://hf.test/api/models/" + repo;
    MockTransport t;
    t.add_route(route("GET", base, 200,
                      R"({"id":"HuggingFaceTB/SmolLM2-135M-Instruct","author":"HuggingFaceTB",
                          "pipeline_tag":"text-generation","downloads":1234,"likes":56,
                          "tags":["license:apache-2.0"],
                          "siblings":[
                            {"rfilename":"config.json","size":712},
                            {"rfilename":"model-Q8_0.gguf","lfs":{"size":145000000,"sha256":"deadbeef"}}
                          ]})"));
    HuggingFaceClient c(t, "https://hf.test", "");
    auto info = c.model_info(repo);
    REQUIRE_OK(info);
    CHECK_EQ(info->files.size(), static_cast<size_t>(2));
    CHECK_EQ(info->files[0].name, std::string("config.json"));
    CHECK_EQ(info->files[0].size_bytes, static_cast<uint64_t>(712));
    CHECK(!info->files[0].lfs);
    CHECK_EQ(info->files[1].name, std::string("model-Q8_0.gguf"));
    CHECK(info->files[1].lfs);
    CHECK_EQ(info->files[1].size_bytes, static_cast<uint64_t>(145000000));
    CHECK_EQ(info->files[1].sha256, std::string("deadbeef"));
    CHECK(info->files[1].download_url.find("/resolve/main/model-Q8_0.gguf") != std::string::npos);
    // Resolve paths are percent-encoded per segment, keeping '/' intact.
    CHECK(c.download_url(repo, "v1.0", "a b.gguf").find("/resolve/v1.0/a%20b.gguf") != std::string::npos);
    CHECK(c.download_url(repo, "main", "sub/dir/file.gguf").find("/resolve/main/sub/dir/file.gguf") !=
          std::string::npos);

    const std::string gated_base = "https://hf.test/api/models/x/y";
    MockTransport gated;
    gated.add_route(route("GET", gated_base, 200, R"({"id":"x/y","gated":"manual","siblings":[]})"));
    HuggingFaceClient no_token(gated, "https://hf.test", "");
    auto denied = no_token.model_info("x/y");
    CHECK(!denied.ok());
    CHECK_EQ(static_cast<int>(denied.status.code), static_cast<int>(Code::Permission));

    MockTransport gated_with_token;
    gated_with_token.add_route(route("GET", gated_base, 200, R"({"id":"x/y","gated":"manual","siblings":[]})"));
    HuggingFaceClient with_token(gated_with_token, "https://hf.test", "tok");
    auto allowed = with_token.model_info("x/y");
    CHECK_OK(allowed);
}

TEST_CASE(hub_civitai_search_and_model_info) {
    MockTransport t;
    t.add_route(route("GET", "https://civit.test/api/v1/models", 200,
                      R"({"items":[
        {"id":11,"name":"Detail Slider","type":"LORA","nsfw":false,
         "creator":{"username":"mert"},"stats":{"downloadCount":900,"thumbsUpCount":40}},
        {"id":12,"name":"Restricted","type":"LORA","nsfw":true,
         "creator":{"username":"x"},"stats":{}}
      ],"metadata":{"nextCursor":"page2"}})"));
    CivitaiClient client(t, "https://civit.test", "");
    CivitaiFilters f;
    f.query = "detail";
    f.types = "LORA";
    f.limit = 3;
    std::string cursor;
    auto r = client.search(f, &cursor);
    REQUIRE_OK(r);
    CHECK_EQ(r->size(), static_cast<size_t>(1));
    CHECK_EQ((*r)[0].id, static_cast<int64_t>(11));
    CHECK_EQ((*r)[0].name, std::string("Detail Slider"));
    CHECK_EQ((*r)[0].creator, std::string("mert"));
    CHECK_EQ((*r)[0].downloads, static_cast<uint64_t>(900));
    CHECK_EQ(cursor, std::string("page2"));
    REQUIRE_OK(t.requests().size() == 1 ? Status::success() : Status(Code::Internal, "one request"));
    CHECK(t.requests()[0].url.find("query=detail") != std::string::npos);
    CHECK(t.requests()[0].url.find("types=LORA") != std::string::npos);
    CHECK(t.requests()[0].url.find("limit=3") != std::string::npos);
    CHECK(t.requests()[0].url.find("nsfw=false") != std::string::npos);

    MockTransport info_t;
    info_t.add_route(route("GET", "https://civit.test/api/v1/models/11", 200,
                           R"({"id":11,"name":"Detail Slider","type":"LORA","nsfw":false,
                               "creator":{"username":"mert"},
                               "stats":{"downloadCount":900,"thumbsUpCount":40},
                               "modelVersions":[{"id":77,"name":"v1","baseModel":"SD 1.5",
                                 "trainedWords":["detail","sharp"],
                                 "files":[{"name":"detail.safetensors","sizeKB":2048,
                                           "hashes":{"SHA256":"cafe"},"downloadUrl":"https://cdn.test/d",
                                           "type":"Model"}],
                                 "images":[{"url":"https://img.test/1.jpg"}]}]})"));
    CivitaiClient info_client(info_t, "https://civit.test", "tok");
    auto model = info_client.model_info(11);
    REQUIRE_OK(model);
    CHECK_EQ(model->name, std::string("Detail Slider"));
    CHECK_EQ(model->versions.size(), static_cast<size_t>(1));
    CHECK_EQ(model->versions[0].base_model, std::string("SD 1.5"));
    CHECK_EQ(model->versions[0].trained_words, std::string("detail, sharp"));
    CHECK_EQ(model->versions[0].files.size(), static_cast<size_t>(1));
    CHECK_EQ(model->versions[0].files[0].size_bytes, static_cast<uint64_t>(2048 * 1024));
    CHECK_EQ(model->versions[0].files[0].sha256, std::string("cafe"));
    CHECK_EQ(model->versions[0].files[0].download_url, std::string("https://cdn.test/d"));
    CHECK_EQ(model->versions[0].preview_urls.size(), static_cast<size_t>(1));

    MockTransport broken;
    broken.add_route(route("GET", "https://civit.test/api/v1/models", 200, "[]not-an-object"));
    CivitaiClient broken_client(broken, "https://civit.test", "");
    CHECK(!broken_client.search(CivitaiFilters{}).ok());
}
