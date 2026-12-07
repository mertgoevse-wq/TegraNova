// History trimming for chat requests.
//
// The newest turn is always kept (truncated if it alone exceeds the budget);
// older turns are added only while the *formatted* prompt still fits. This is
// header-only so the host tests can exercise the exact code the console uses.
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstddef>
#include <vector>

#include "tn/tokenizer.hpp"  // ChatMessage

namespace tn {

// history: user/assistant turns, oldest first.
// count_tokens: returns the token count of the fully formatted prompt for a
//   candidate tail (including system block and template wrappers).
// budget: maximum prompt tokens (context minus generation reserve).
// dropped: set when anything was removed or truncated.
template <typename CountFn>
std::vector<ChatMessage> trim_chat_history(const std::vector<ChatMessage>& history, CountFn count_tokens,
                                           int budget, bool* dropped) {
    if (dropped) *dropped = false;
    std::vector<ChatMessage> tail;
    if (history.empty()) return tail;

    auto fits = [&](const std::vector<ChatMessage>& candidate) { return count_tokens(candidate) <= budget; };

    // The newest turn must survive: truncate it until it fits, never erase it.
    tail.push_back(history.back());
    while (!fits(tail)) {
        if (tail.back().content.size() <= 32) {
            // Even 32 characters do not fit; keep the turn but let the caller
            // report a context that is too small for this model.
            if (dropped) *dropped = true;
            break;
        }
        tail.back().content.resize(tail.back().content.size() * 3 / 4);
        if (dropped) *dropped = true;
    }

    // Add older turns newest-first, keeping chronological order in the result.
    for (size_t i = history.size() - 1; i-- > 0;) {
        tail.insert(tail.begin(), history[i]);
        if (!fits(tail)) {
            tail.erase(tail.begin());
            if (dropped) *dropped = true;
        }
    }
    return tail;
}

}  // namespace tn
