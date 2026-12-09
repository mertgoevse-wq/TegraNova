// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"

#include "tn/cloud_chat.hpp"
#include "tn/json.hpp"

TEST_CASE(cloud_chat_serializes_history_and_parses_reply) {
    using namespace tn;
    MockTransport transport;
    const auto& provider = *find_cloud_provider("kilo");
    transport.add_route({"POST", provider.endpoint, {200, {}, R"({"choices":[{"message":{"content":"hi"}}]})"}});
    auto reply = cloud_chat(transport, provider, provider.default_model, "", {{"user", "say hi"}}, 32);
    REQUIRE_OK(reply);
    CHECK_EQ(*reply, "hi");
    CHECK(transport.requests()[0].headers.empty());
    const auto payload = Json::parse(transport.requests()[0].body);
    REQUIRE_OK(payload);
    CHECK_EQ((*payload)["model"].as_string(), "kilo-auto/free");
    CHECK_EQ((*payload)["messages"][size_t{0}]["content"].as_string(), "say hi");
    CHECK_EQ((*payload)["max_tokens"].as_int(), 32);
}

TEST_CASE(cloud_chat_streams_sse_deltas_across_arbitrary_transport_chunks) {
    using namespace tn;
    const auto& provider = *find_cloud_provider("kilo");
    MockTransport transport;
    const std::string sse =
        "\xEF\xBB\xBF: keepalive\r\n"
        "data: {\"choices\":[\r\n"
        "data: {\"delta\":{\"content\":\"Hello\"}}]}\r\n\r\n"
        "data: {\"choices\":[{\"delta\":{\"content\":\" world\"}}]}\r\n\r\n"
        "data: [DONE]\r\n\r\n";
    transport.add_route({"POST", provider.endpoint,
                         {200, {{"Content-Type", "text/event-stream"}}, sse}, {1, 4, 2, 7, 3}});
    std::vector<std::string> deltas;
    const auto reply = cloud_chat(transport, provider, provider.default_model, "fixture", {{"user", "say hi"}}, 32,
                                  false, [&](const std::string& delta) {
                                      deltas.push_back(delta);
                                      return true;
                                  });
    REQUIRE_OK(reply);
    CHECK_EQ(*reply, "Hello world");
    CHECK_EQ(deltas.size(), size_t{2});
    CHECK_EQ(deltas[0], "Hello");
    CHECK_EQ(deltas[1], " world");
    CHECK_EQ(transport.requests().size(), size_t{1});
    const auto payload = Json::parse(transport.requests()[0].body);
    REQUIRE_OK(payload);
    CHECK((*payload)["stream"].as_bool());
    CHECK_EQ(transport.requests()[0].headers[0].second, "Bearer fixture");
}

TEST_CASE(cloud_chat_stream_callback_can_cancel_without_exposing_partial_success) {
    using namespace tn;
    const auto& provider = *find_cloud_provider("ollama");
    MockTransport transport;
    const std::string sse =
        "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"
        "data: [DONE]\n\n";
    transport.add_route({"POST", provider.endpoint,
                         {200, {{"Content-Type", "text/event-stream"}}, sse}});
    size_t callbacks = 0;
    const auto reply = cloud_chat(transport, provider, provider.default_model, "", {{"user", "hi"}}, 32, false,
                                  [&](const std::string&) {
                                      ++callbacks;
                                      return false;
                                  });
    CHECK(!reply.ok());
    CHECK(reply.status.code == Code::Cancelled);
    CHECK_EQ(callbacks, size_t{1});
}

TEST_CASE(cloud_chat_stream_errors_do_not_leak_provider_payloads) {
    using namespace tn;
    const auto& provider = *find_cloud_provider("nim");
    MockTransport transport;
    transport.add_route({"POST", provider.endpoint,
                         {200, {{"Content-Type", "text/event-stream"}},
                          "data: {\"error\":{\"message\":\"private provider detail\"}}\n\n"}});
    const auto reply = cloud_chat(transport, provider, provider.default_model, "fixture", {{"user", "hi"}}, 32,
                                  false, [](const std::string&) { return true; });
    CHECK(!reply.ok());
    CHECK(reply.status.message.find("private provider detail") == std::string::npos);
}

TEST_CASE(local_api_sends_the_token_only_to_loopback) {
    using namespace tn;
    auto& provider = *find_cloud_provider("local-api");
    MockTransport transport;
    transport.add_route({"POST", "http://127.0.0.1:11434/v1/chat/completions",
                         {200, {}, R"({"choices":[{"message":{"content":"hi"}}]})"}});
    const auto reply = cloud_chat(transport, provider, provider.default_model, "fixture", {{"user", "hi"}}, 32);
    REQUIRE_OK(reply);
    CHECK_EQ(transport.requests()[0].headers[0].second, "Bearer fixture");
}

TEST_CASE(ollama_uses_loopback_without_sending_credentials) {
    using namespace tn;
    auto& provider = *find_cloud_provider("ollama");
    MockTransport transport;
    transport.add_route({"POST", "http://127.0.0.1:11434/v1/chat/completions",
                         {200, {}, R"({"choices":[{"message":{"content":"hi"}}]})"}});
    const auto reply = cloud_chat(transport, provider, provider.default_model, "unused", {{"user", "hi"}}, 32);
    REQUIRE_OK(reply);
    CHECK(transport.requests()[0].headers.empty());
}

TEST_CASE(cloud_chat_requires_keys_and_hides_provider_error_bodies) {
    using namespace tn;
    for (const auto* id : {"nim", "groq", "openrouter", "tryflama"}) {
        const auto& provider = *find_cloud_provider(id);
        MockTransport transport;
        transport.add_route({"POST", provider.endpoint, {429, {}, "sensitive provider error"}});
        const std::vector<ChatMessage> chat{{"user", "hello"}};
        CHECK(cloud_chat(transport, provider, provider.default_model, "", chat, 32).status.code == Code::Auth);
        CHECK(cloud_chat(transport, provider, provider.default_model, "key\r\nheader", chat, 32).status.code ==
              Code::InvalidArgument);
        CHECK(transport.requests().empty());
        auto reply = cloud_chat(transport, provider, provider.default_model, "key", chat, 32);
        CHECK(reply.status.code == Code::Exhausted);
        CHECK(reply.status.message.find("sensitive") == std::string::npos);
        CHECK_EQ(transport.requests()[0].headers[0].second, "Bearer key");
    }
}

namespace {

class ToolChatTransport final : public tn::HttpTransport {
public:
    tn::Result<tn::HttpResponse> request(const tn::HttpRequest& req, const tn::HttpOptions& options,
                                         const tn::ChunkSink&, const tn::CancelFn&) override {
        requests.push_back(req);
        CHECK(!options.follow_redirects);
        return tn::Result<tn::HttpResponse>::success({200, {}, requests.size() == 1 ? first :
            R"({"choices":[{"message":{"content":"The session has 1 message."}}]})"});
    }

    bool supports_tls() const override { return true; }
    std::string name() const override { return "scripted tool chat"; }

    std::vector<tn::HttpRequest> requests;
    std::string first;
};

}  // namespace

TEST_CASE(cloud_chat_runs_a_bounded_read_only_tool_round_trip) {
    using namespace tn;
    ToolChatTransport transport;
    transport.first = R"({"choices":[{"message":{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"chat_message_count","arguments":"{}"}}]}}]})";
    const auto& provider = *find_cloud_provider("ollama");
    const auto result = cloud_chat(transport, provider, provider.default_model, "", {{"user", "Count messages"}}, 32, true);
    REQUIRE_OK(result);
    CHECK_EQ(*result, "The session has 1 message.");
    CHECK_EQ(transport.requests.size(), size_t{2});
    const auto body = Json::parse(transport.requests.back().body);
    REQUIRE_OK(body);
    const auto& output = (*body)["messages"][size_t{2}];
    CHECK_EQ(output["role"].as_string(), "tool");
    CHECK_EQ(output["tool_call_id"].as_string(), "call_1");
    CHECK_EQ(output["content"].as_string(), "1");
    CHECK_EQ((*body)["tool_choice"].as_string(), "none");
}

TEST_CASE(cloud_chat_rejects_unknown_or_unrequested_tools) {
    using namespace tn;
    const auto& provider = *find_cloud_provider("ollama");
    ToolChatTransport transport;
    transport.first = R"({"choices":[{"message":{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"unknown","arguments":"{}"}}]}}]})";
    const std::vector<ChatMessage> input{{"user", "hello"}};
    CHECK(!cloud_chat(transport, provider, provider.default_model, "", input, 32, true).ok());
    CHECK_EQ(transport.requests.size(), size_t{1});
    transport.requests.clear();
    CHECK(!cloud_chat(transport, provider, provider.default_model, "", input, 32).ok());
    CHECK_EQ(transport.requests.size(), size_t{1});
}

TEST_CASE(llamacpp_uses_loopback_and_an_optional_bearer) {
    using namespace tn;
    const auto* provider = find_cloud_provider("llamacpp");
    CHECK(provider != nullptr);
    if (!provider) return;
    MockTransport transport;
    const std::string url = "http://127.0.0.1:8080/v1/chat/completions";
    transport.add_route({"POST", url, {200, {}, R"({"choices":[{"message":{"content":"hi"}}]})"}});
    REQUIRE_OK(cloud_chat(transport, *provider, "test-model", "", {{"user", "hi"}}, 32));
    CHECK(transport.requests()[0].headers.empty());
    REQUIRE_OK(cloud_chat(transport, *provider, "test-model", "test-token", {{"user", "hi"}}, 32));
    CHECK_EQ(transport.requests()[1].url, url);
    CHECK_EQ(transport.requests()[1].headers[0].second, "Bearer test-token");
}
