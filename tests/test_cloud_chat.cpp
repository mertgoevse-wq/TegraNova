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
