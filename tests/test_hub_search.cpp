// Hub search rows for the CLI and Switch UI, against the deterministic MockTransport.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>

#include "test_framework.hpp"
#include "tn/hub_search.hpp"

using namespace tn;

namespace {

MockTransport::Route json_route(const std::string& prefix, int status, const std::string& body) {
    MockTransport::Route r;
    r.method = "GET";
    r.url_prefix = prefix;
    r.response.status = status;
    r.response.body = body;
    return r;
}

}  // namespace

TEST_CASE(hub_search_param_hint) {
    CHECK_EQ(hub_param_hint("HuggingFaceTB/SmolLM2-135M-Instruct"), std::string("~135M"));
    CHECK_EQ(hub_param_hint("Qwen/Qwen2.5-1.5B-Instruct"), std::string("~1.5B"));
    CHECK_EQ(hub_param_hint("meta-llama/Llama-3.2-3B"), std::string("~3B"));
    // Digits followed by letters are not a parameter count.
    CHECK_EQ(hub_param_hint("org/model-v2-GGUF"), std::string("—"));
    CHECK_EQ(hub_param_hint(""), std::string("—"));
}

TEST_CASE(hub_search_hf_rows) {
    MockTransport t;
    t.add_route(json_route("https://hf.test/api/models", 200,
                           R"([
        {"id":"HuggingFaceTB/SmolLM2-135M-Instruct","pipeline_tag":"text-generation",
         "lastModified":"2024-11-06T10:00:00Z","gated":"false","downloads":1234,"likes":56,
         "tags":["license:apache-2.0"]},
        {"id":"org/gated-7B","pipeline_tag":"text-generation","lastModified":"2024-01-01",
         "gated":"manual","downloads":3,"likes":0,"tags":[]}
      ])"));

    auto rows = hub_search_hf(t, "https://hf.test", "hf_secret_token", "smollm", 8);
    REQUIRE_OK(rows);
    REQUIRE_OK(t.requests().size() == 1 ? Status::success() : Status(Code::Internal, "expected one request"));
    CHECK(t.requests()[0].url.find("search=smollm") != std::string::npos);
    CHECK(t.requests()[0].url.find("limit=8") != std::string::npos);
    CHECK(t.requests()[0].url.find("filter=text-generation") != std::string::npos);

    REQUIRE_OK(rows.ok() && rows->size() == 2 ? Status::success() : Status(Code::Internal, "expected two rows"));
    CHECK_EQ((*rows)[0].id, std::string("HuggingFaceTB/SmolLM2-135M-Instruct"));
    CHECK_EQ((*rows)[0].meta, std::string("1234 downloads · 56 likes · 2024-11-06"));
    CHECK_EQ((*rows)[0].badge, std::string("open"));
    CHECK_EQ((*rows)[0].badge_level, 2);
    CHECK_EQ((*rows)[0].size_text, std::string("~135M"));
    CHECK_EQ((*rows)[0].license, std::string("apache-2.0"));
    CHECK_EQ((*rows)[1].badge, std::string("gated"));
    CHECK_EQ((*rows)[1].badge_level, 3);
    CHECK_EQ((*rows)[1].license, std::string("unknown"));
}

TEST_CASE(hub_search_hf_error_is_returned_not_thrown) {
    MockTransport t;
    t.add_route(json_route("https://hf.test/api/models", 503, "{}"));
    auto rows = hub_search_hf(t, "https://hf.test", "", "x");
    CHECK(!rows.ok());
}

TEST_CASE(hub_search_civitai_rows) {
    MockTransport t;
    t.add_route(json_route("https://civit.test/api/v1/models", 200,
                           R"({"items":[
        {"id":11,"name":"Detail Slider","type":"LORA","nsfw":false,
         "creator":{"username":"mert"},"stats":{"downloadCount":900},
         "modelVersions":[{"id":77,"name":"v1","baseModel":"SD 1.5",
           "files":[{"name":"detail.safetensors","sizeKB":2097152,"type":"Model"}]}]},
        {"id":12,"name":"Restricted","type":"Checkpoint","nsfw":true,
         "creator":{"username":"x"},"stats":{},"modelVersions":[]},
        {"id":13,"name":"Plain","type":"Checkpoint","nsfw":false,
         "creator":{"username":"y"},"stats":{},"modelVersions":[]}
      ],"metadata":{}})"));

    auto rows = hub_search_civitai(t, "https://civit.test", "", "detail", 8);
    REQUIRE_OK(rows);
    REQUIRE_OK(rows.ok() && rows->size() == 2 ? Status::success() : Status(Code::Internal, "expected two rows"));
    CHECK_EQ((*rows)[0].id, std::string("Detail Slider"));
    CHECK_EQ((*rows)[0].meta, std::string("LORA · mert · 900 downloads"));
    CHECK_EQ((*rows)[0].badge, std::string("SD 1.5"));
    CHECK_EQ((*rows)[0].badge_level, 5);
    CHECK_EQ((*rows)[0].size_text, std::string("2048 MB"));
    CHECK_EQ((*rows)[0].license, std::string("public"));
    // The client drops NSFW entries unless the filter asks for them, so only
    // the two safe models remain.
    CHECK_EQ((*rows)[1].id, std::string("Plain"));
    CHECK_EQ((*rows)[1].badge, std::string("no versions"));
    CHECK_EQ((*rows)[1].size_text, std::string("—"));
    CHECK_EQ((*rows)[1].license, std::string("public"));
}
