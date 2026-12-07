// History trimming shared by the console chat and (later) the host harness.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <string>
#include <vector>

#include "test_framework.hpp"
#include "tn/chat_history.hpp"

using namespace tn;

namespace {

// Deterministic stand-in for the real tokenizer: template overhead + message
// wrappers + half the character count, which is close enough to tokens to
// exercise the budget logic without loading a model.
int pseudo_tokens(const std::vector<ChatMessage>& tail) {
    int n = 8;  // system block + template wrapper
    for (const auto& m : tail) n += 4 + static_cast<int>(m.content.size() / 2);
    return n;
}

ChatMessage msg(const char* role, const std::string& content) { return ChatMessage{role, content}; }

}  // namespace

TEST_CASE(chat_trim_keeps_everything_when_it_fits) {
    const std::vector<ChatMessage> history = {msg("user", "hello"), msg("assistant", "hi"), msg("user", "again")};
    bool dropped = true;
    const auto tail = trim_chat_history(history, pseudo_tokens, 1000, &dropped);
    CHECK_EQ(tail.size(), static_cast<size_t>(3));
    CHECK_EQ(tail.front().content, std::string("hello"));
    CHECK_EQ(tail.back().content, std::string("again"));
    CHECK(!dropped);
}

TEST_CASE(chat_trim_drops_oldest_but_keeps_newest) {
    // Budget only fits the overhead plus the newest message.
    const std::vector<ChatMessage> history = {msg("user", "old question that is long enough"),
                                              msg("assistant", "old answer"),
                                              msg("user", "newest question")};
    const int newest_cost = pseudo_tokens({history.back()});
    bool dropped = false;
    const auto tail = trim_chat_history(history, pseudo_tokens, newest_cost, &dropped);
    CHECK_EQ(tail.size(), static_cast<size_t>(1));
    CHECK_EQ(tail.front().content, std::string("newest question"));
    CHECK(dropped);
}

TEST_CASE(chat_trim_truncates_an_oversized_newest_message) {
    std::string huge(4000, 'x');
    const std::vector<ChatMessage> history = {msg("user", huge)};
    bool dropped = false;
    const auto tail = trim_chat_history(history, pseudo_tokens, 40, &dropped);
    CHECK_EQ(tail.size(), static_cast<size_t>(1));
    CHECK(!tail.empty() && !tail.front().content.empty());
    CHECK(tail.front().content.size() < huge.size());
    CHECK(dropped);
}

TEST_CASE(chat_trim_budget_below_overhead_refuses) {
    // Even a one-character turn cannot fit beside the template overhead.
    const std::vector<ChatMessage> history = {msg("user", "x")};
    bool dropped = false;
    const auto tail = trim_chat_history(history, pseudo_tokens, 10, &dropped);
    CHECK(tail.empty());
    CHECK(dropped);
}

TEST_CASE(chat_trim_nonpositive_budget_refuses) {
    const std::vector<ChatMessage> history = {msg("user", "hello")};
    bool dropped = false;
    const auto tail = trim_chat_history(history, pseudo_tokens, 0, &dropped);
    CHECK(tail.empty());
    CHECK(dropped);
    bool dropped_negative = false;
    const auto negative = trim_chat_history(history, pseudo_tokens, -5, &dropped_negative);
    CHECK(negative.empty());
    CHECK(dropped_negative);
}

TEST_CASE(chat_trim_empty_history_is_empty) {
    bool dropped = true;
    const auto tail = trim_chat_history(std::vector<ChatMessage>{}, pseudo_tokens, 100, &dropped);
    CHECK(tail.empty());
    CHECK(!dropped);
}

TEST_CASE(chat_trim_preserves_chronological_order) {
    const std::vector<ChatMessage> history = {msg("user", "one"), msg("assistant", "two"),
                                              msg("user", "three")};
    bool dropped = false;
    const int budget = pseudo_tokens({history[1], history[2]});
    const auto tail = trim_chat_history(history, pseudo_tokens, budget, &dropped);
    CHECK_EQ(tail.size(), static_cast<size_t>(2));
    CHECK_EQ(tail[0].content, std::string("two"));
    CHECK_EQ(tail[1].content, std::string("three"));
}
