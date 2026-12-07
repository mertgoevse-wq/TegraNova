// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>

namespace tn {

// Apply one RoPE frequency to corresponding dimensions across all heads.
inline void rotate_rope_frequency(float* heads, uint32_t count, uint32_t head_dim, uint32_t half,
                                  uint32_t index, bool split_halves, float cosine, float sine) {
    const uint32_t first = split_halves ? index : 2 * index;
    const uint32_t distance = split_halves ? half : 1;
    for (uint32_t head = 0; head < count; ++head) {
        float* v = heads + static_cast<uint64_t>(head) * head_dim + first;
        const float x = v[0], y = v[distance];
        v[0] = x * cosine - y * sine;
        v[distance] = x * sine + y * cosine;
    }
}

}  // namespace tn
