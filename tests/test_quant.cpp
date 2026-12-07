// CPU quantisation kernels: numeric checks with independent references.
//
// These tests exist so the operator matrix can say HOST_VERIFIED only where a
// committed test really validates the kernel.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <cstdint>
#include <limits>
#include <cstring>
#include <vector>

#include "test_framework.hpp"
#include "tn/quant.hpp"

using namespace tn;

namespace {

// Independent IEEE-754 half decoder: sign, exponent and mantissa are combined
// with ldexp, sharing no code with fp16_to_fp32.
float reference_fp16(uint16_t bits) {
    const float sign = (bits & 0x8000) ? -1.0f : 1.0f;
    const int exp = (bits >> 10) & 0x1F;
    const int mant = bits & 0x3FF;
    if (exp == 0) return sign * std::ldexp(static_cast<float>(mant), -24);
    if (exp == 0x1F) return mant ? std::numeric_limits<float>::quiet_NaN()
                                 : sign * std::numeric_limits<float>::infinity();
    return sign * std::ldexp(static_cast<float>(1024 + mant), exp - 25);
}

struct Q4Block {
    uint16_t d;
    uint8_t qs[16];
};
struct Q8Block {
    uint16_t d;
    int8_t qs[32];
};
struct Q4_1Block {
    uint16_t d;
    uint16_t m;
    uint8_t qs[16];
};
struct Q5_1Block {
    uint16_t d;
    uint16_t m;
    uint8_t qh[4];
    uint8_t qs[16];
};

}  // namespace

TEST_CASE(quant_fp16_all_finite_values_roundtrip_exactly) {
    // Every fp16 value is exactly representable in fp32, so converting through
    // float and back must reproduce the bit pattern for all non-NaN inputs.
    int mismatches = 0;
    int checked = 0;
    for (uint32_t h = 0; h <= 0xFFFF; ++h) {
        const uint16_t bits = static_cast<uint16_t>(h);
        const uint16_t exp = static_cast<uint16_t>((bits >> 10) & 0x1F);
        if (exp == 0x1F) continue;  // Inf/NaN handled below
        const float f = fp16_to_fp32(bits);
        const uint16_t back = fp32_to_fp16(f);
        ++checked;
        if (back != bits) ++mismatches;
    }
    CHECK_EQ(checked, 63488);
    CHECK_EQ(mismatches, 0);
    // Independent reference for every value, bit-exact (NaNs by classification).
    int value_mismatches = 0;
    for (uint32_t h = 0; h <= 0xFFFF; ++h) {
        const uint16_t bits = static_cast<uint16_t>(h);
        const float got = fp16_to_fp32(bits);
        const float want = reference_fp16(bits);
        if (std::isnan(want)) {
            if (!std::isnan(got)) ++value_mismatches;
        } else if (std::memcmp(&got, &want, sizeof(float)) != 0) {
            ++value_mismatches;
        }
    }
    CHECK_EQ(value_mismatches, 0);
    CHECK(std::isinf(fp16_to_fp32(0x7C00)) && fp16_to_fp32(0x7C00) > 0.0f);
    CHECK(std::isinf(fp16_to_fp32(0xFC00)) && fp16_to_fp32(0xFC00) < 0.0f);
    CHECK(std::isnan(fp16_to_fp32(0x7E00)));
    CHECK_EQ(fp16_to_fp32(0x3C00), 1.0f);
    CHECK_EQ(fp16_to_fp32(0x0001), 5.960464477539063e-08f);  // smallest subnormal
}

TEST_CASE(quant_bf16_known_values) {
    CHECK_EQ(bf16_to_fp32(0x3F80), 1.0f);
    CHECK_EQ(bf16_to_fp32(0xC000), -2.0f);
    CHECK_EQ(bf16_to_fp32(0x0000), 0.0f);
    CHECK_EQ(bf16_to_fp32(0x7F80), std::numeric_limits<float>::infinity());
}

TEST_CASE(quant_q4_0_dequant_matches_layout) {
    // Two blocks with a known scale; low nibbles hold elements 0..15 and high
    // nibbles 16..31, offset by -8 (ggml layout).
    Q4Block blocks[2]{};
    blocks[0].d = fp32_to_fp16(0.5f);
    blocks[1].d = fp32_to_fp16(1.0f);
    for (int j = 0; j < 16; ++j) {
        blocks[0].qs[j] = static_cast<uint8_t>((j & 0x0F) | (((j + 1) & 0x0F) << 4));
        blocks[1].qs[j] = static_cast<uint8_t>((15 - j) | ((15 - j) << 4));
    }
    std::vector<float> out(64);
    quant::dequantize_row(gguf::TensorType::Q4_0, blocks, out.data(), out.size());
    for (int j = 0; j < 16; ++j) {
        CHECK_EQ(out[static_cast<size_t>(j)], 0.5f * static_cast<float>(j - 8));
        // The high nibble wraps at 16 because a nibble cannot hold 16, so the
        // value for j=15 is 0, not 16.
        CHECK_EQ(out[static_cast<size_t>(j + 16)],
                 0.5f * static_cast<float>(((j + 1) & 0x0F) - 8));
        CHECK_EQ(out[static_cast<size_t>(32 + j)], 1.0f * static_cast<float>(15 - j - 8));
        CHECK_EQ(out[static_cast<size_t>(48 + j)], 1.0f * static_cast<float>(15 - j - 8));
    }
}

TEST_CASE(quant_q8_0_dequant_matches_values) {
    Q8Block blocks[2]{};
    blocks[0].d = fp32_to_fp16(0.25f);
    blocks[1].d = fp32_to_fp16(2.0f);
    for (int j = 0; j < 32; ++j) {
        blocks[0].qs[j] = static_cast<int8_t>(j - 16);
        blocks[1].qs[j] = static_cast<int8_t>(16 - j);
    }
    std::vector<float> out(64);
    quant::dequantize_row(gguf::TensorType::Q8_0, blocks, out.data(), out.size());
    for (int j = 0; j < 32; ++j) {
        CHECK_EQ(out[static_cast<size_t>(j)], 0.25f * static_cast<float>(j - 16));
        CHECK_EQ(out[static_cast<size_t>(32 + j)], 2.0f * static_cast<float>(16 - j));
    }
}

TEST_CASE(quant_q4_1_dequant_matches_min_plus_scale) {
    Q4_1Block block{};
    block.d = fp32_to_fp16(0.25f);
    block.m = fp32_to_fp16(-1.5f);
    for (int j = 0; j < 16; ++j) block.qs[j] = static_cast<uint8_t>((j & 0x0F) | (((15 - j) & 0x0F) << 4));
    std::vector<float> out(32);
    quant::dequantize_row(gguf::TensorType::Q4_1, &block, out.data(), out.size());
    for (int j = 0; j < 16; ++j) {
        CHECK_EQ(out[static_cast<size_t>(j)], 0.25f * static_cast<float>(j) - 1.5f);
        CHECK_EQ(out[static_cast<size_t>(j + 16)], 0.25f * static_cast<float>(15 - j) - 1.5f);
    }
}

TEST_CASE(quant_q5_1_dequant_extracts_high_bits) {
    Q5_1Block block{};
    block.d = fp32_to_fp16(0.5f);
    block.m = fp32_to_fp16(1.0f);
    // qh bits 0..3 set for low elements 0..3, bits 16..19 for high elements 0..3.
    block.qh[0] = 0x0F;
    block.qh[2] = 0x0F;
    for (int j = 0; j < 16; ++j) block.qs[j] = static_cast<uint8_t>((j & 0x0F) | (((j + 1) & 0x0F) << 4));
    std::vector<float> out(32);
    quant::dequantize_row(gguf::TensorType::Q5_1, &block, out.data(), out.size());
    for (int j = 0; j < 16; ++j) {
        const int low_q = (j & 0x0F) | ((j < 4 ? 1 : 0) << 4);
        const int high_q = ((j + 1) & 0x0F) | ((j < 4 ? 1 : 0) << 4);
        CHECK_EQ(out[static_cast<size_t>(j)], 0.5f * static_cast<float>(low_q) + 1.0f);
        CHECK_EQ(out[static_cast<size_t>(j + 16)], 0.5f * static_cast<float>(high_q) + 1.0f);
    }
}

TEST_CASE(quant_q4_1_q5_1_fused_dot_matches_raw_reference) {
    Q4_1Block q4{};
    Q5_1Block q5{};
    q4.d = fp32_to_fp16(0.125f);
    q4.m = fp32_to_fp16(-0.5f);
    q5.d = fp32_to_fp16(0.25f);
    q5.m = fp32_to_fp16(0.75f);
    for (int j = 0; j < 16; ++j) {
        q4.qs[j] = static_cast<uint8_t>((j % 16) | (((15 - j) % 16) << 4));
        q5.qs[j] = static_cast<uint8_t>(((j * 3) % 16) | (((j * 5) % 16) << 4));
    }
    q5.qh[0] = 0xA5;
    q5.qh[1] = 0x3C;
    q5.qh[2] = 0x5A;
    q5.qh[3] = 0xC3;
    std::vector<float> x(32);
    for (int i = 0; i < 32; ++i) x[static_cast<size_t>(i)] = std::cos(0.21f * static_cast<float>(i));

    double ref_q4 = 0.0;
    for (int j = 0; j < 16; ++j) {
        ref_q4 += static_cast<double>(0.125f * static_cast<float>(j) - 0.5f) * x[static_cast<size_t>(j)];
        ref_q4 += static_cast<double>(0.125f * static_cast<float>(15 - j) - 0.5f) * x[static_cast<size_t>(j + 16)];
    }
    double ref_q5 = 0.0;
    uint32_t qh = 0;
    std::memcpy(&qh, q5.qh, 4);
    for (int j = 0; j < 16; ++j) {
        const int lo = (q5.qs[j] & 0x0F) | (((qh >> j) & 1) << 4);
        const int hi = (q5.qs[j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
        ref_q5 += static_cast<double>(0.25f * static_cast<float>(lo) + 0.75f) * x[static_cast<size_t>(j)];
        ref_q5 += static_cast<double>(0.25f * static_cast<float>(hi) + 0.75f) * x[static_cast<size_t>(j + 16)];
    }
    const float got4 = quant::row_dot_scalar(gguf::TensorType::Q4_1, &q4, x.data(), 32);
    const float got5 = quant::row_dot_scalar(gguf::TensorType::Q5_1, &q5, x.data(), 32);
    CHECK(std::fabs(static_cast<double>(got4) - ref_q4) <= 1e-4 * (1.0 + std::fabs(ref_q4)));
    CHECK(std::fabs(static_cast<double>(got5) - ref_q5) <= 1e-4 * (1.0 + std::fabs(ref_q5)));
}

TEST_CASE(quant_fused_dot_matches_dequantised_fp64_dot) {
    Q4Block q4[1]{};
    Q8Block q8[1]{};
    q4[0].d = fp32_to_fp16(0.125f);
    q8[0].d = fp32_to_fp16(0.5f);
    for (int j = 0; j < 16; ++j) q4[0].qs[j] = static_cast<uint8_t>((j % 16) | (((15 - j) % 16) << 4));
    for (int j = 0; j < 32; ++j) q8[0].qs[j] = static_cast<int8_t>((j * 7) % 61 - 30);

    std::vector<float> x(32);
    for (int i = 0; i < 32; ++i) x[static_cast<size_t>(i)] = std::sin(0.3f * static_cast<float>(i)) * 2.0f;

    // Reference is decoded from the raw blocks, not from dequantize_row, so a
    // wrong dequantiser cannot cancel itself out.
    double ref_q4 = 0.0;
    for (int j = 0; j < 16; ++j) {
        const int lo = (q4[0].qs[j] & 0x0F) - 8;
        const int hi = (q4[0].qs[j] >> 4) - 8;
        ref_q4 += 0.125 * (static_cast<double>(lo) * x[static_cast<size_t>(j)] +
                           static_cast<double>(hi) * x[static_cast<size_t>(j + 16)]);
    }
    double ref_q8 = 0.0;
    for (int i = 0; i < 32; ++i) ref_q8 += 0.5 * static_cast<double>(q8[0].qs[i]) * x[static_cast<size_t>(i)];

    const float fused_q4 = quant::row_dot_scalar(gguf::TensorType::Q4_0, q4, x.data(), 32);
    const float fused_q8 = quant::row_dot_scalar(gguf::TensorType::Q8_0, q8, x.data(), 32);
    CHECK(std::fabs(static_cast<double>(fused_q4) - ref_q4) <= 1e-4 * (1.0 + std::fabs(ref_q4)));
    CHECK(std::fabs(static_cast<double>(fused_q8) - ref_q8) <= 1e-4 * (1.0 + std::fabs(ref_q8)));
}
