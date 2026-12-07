// SPDX-License-Identifier: GPL-3.0-or-later
#include "test_framework.hpp"

#include <array>

#include "tn/rope.hpp"

TEST_CASE(rope_preserves_tail_and_distinguishes_qwen_and_llama_pairing) {
    std::array<float, 6> qwen{1, 2, 3, 4, 5, 6};
    auto llama = qwen;
    tn::rotate_rope_frequency(qwen.data(), 1, 6, 2, 0, true, 0.0f, 1.0f);
    tn::rotate_rope_frequency(qwen.data(), 1, 6, 2, 1, true, 0.0f, 1.0f);
    tn::rotate_rope_frequency(llama.data(), 1, 6, 2, 0, false, 0.0f, 1.0f);
    tn::rotate_rope_frequency(llama.data(), 1, 6, 2, 1, false, 0.0f, 1.0f);
    CHECK((qwen == std::array<float, 6>{-3, -4, 1, 2, 5, 6}));
    CHECK((llama == std::array<float, 6>{-2, 1, -4, 3, 5, 6}));
}
