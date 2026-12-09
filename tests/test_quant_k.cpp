// TDD tests for Q2_K, Q3_K, and Q5_K dequantisation and fused CPU dot products.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "test_framework.hpp"
#include "tn/gguf.hpp"
#include "tn/quant.hpp"

using namespace tn;

namespace {

#pragma pack(push, 1)
struct TestQ2_K {
    uint8_t scales[16];
    uint8_t qs[64];
    uint16_t d;
    uint16_t dmin;
};
struct TestQ3_K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    uint16_t d;
};
struct TestQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
#pragma pack(pop)

static_assert(sizeof(TestQ2_K) == 84, "Q2_K block size mismatch");
static_assert(sizeof(TestQ3_K) == 110, "Q3_K block size mismatch");
static_assert(sizeof(TestQ5_K) == 176, "Q5_K block size mismatch");

void ref_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void ref_unpack_q3_scales(const uint8_t* raw, uint8_t out[16]) {
    uint32_t aux[4];
    std::memcpy(aux, raw, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
    aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
    aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    std::memcpy(out, aux, 16);
}

}  // namespace

TEST_CASE(quant_k_types_are_supported) {
    CHECK(gguf::tensor_type_supported(gguf::TensorType::Q2_K));
    CHECK(gguf::tensor_type_supported(gguf::TensorType::Q3_K));
    CHECK(gguf::tensor_type_supported(gguf::TensorType::Q5_K));
    CHECK(quant::type_supported(gguf::TensorType::Q2_K));
    CHECK(quant::type_supported(gguf::TensorType::Q3_K));
    CHECK(quant::type_supported(gguf::TensorType::Q5_K));
    CHECK_EQ(quant::row_bytes(gguf::TensorType::Q2_K, 256), 84u);
    CHECK_EQ(quant::row_bytes(gguf::TensorType::Q3_K, 256), 110u);
    CHECK_EQ(quant::row_bytes(gguf::TensorType::Q5_K, 256), 176u);
}

TEST_CASE(quant_q2_K_dequant_and_matvec_match_reference) {
    TestQ2_K blk[2]{};
    for (int b = 0; b < 2; ++b) {
        blk[b].d = fp32_to_fp16(b == 0 ? 0.5f : 0.25f);
        blk[b].dmin = fp32_to_fp16(b == 0 ? 0.125f : 0.0625f);
        for (int i = 0; i < 16; ++i) {
            blk[b].scales[i] = static_cast<uint8_t>(((i + b + 1) & 0x0Fu) | ((((15 - i) + b) & 0x0Fu) << 4));
        }
        for (int i = 0; i < 64; ++i) {
            blk[b].qs[i] = static_cast<uint8_t>((i * 29 + b * 17) & 0xFFu);
        }
    }

    std::vector<float> ref(512);
    for (int b = 0; b < 2; ++b) {
        const float dall = fp16_to_fp32(blk[b].d);
        const float dmin = fp16_to_fp32(blk[b].dmin);
        const uint8_t* q = blk[b].qs;
        int is = 0;
        float* y = ref.data() + b * 256;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = blk[b].scales[is++];
                float dl = dall * static_cast<float>(sc & 0x0Fu);
                float ml = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                sc = blk[b].scales[is++];
                dl = dall * static_cast<float>(sc & 0x0Fu);
                ml = dmin * static_cast<float>(sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                shift += 2;
            }
            q += 32;
        }
    }

    std::vector<float> got(512);
    quant::dequantize_row(gguf::TensorType::Q2_K, blk, got.data(), 512);
    for (size_t i = 0; i < 512; ++i) CHECK(std::fabs(got[i] - ref[i]) < 1e-5f);

    std::vector<float> x(512);
    for (size_t i = 0; i < 512; ++i) x[i] = std::sin(0.19f * static_cast<float>(i));
    double dot_ref = 0.0;
    for (size_t i = 0; i < 512; ++i) dot_ref += static_cast<double>(ref[i]) * x[i];
    float y_out = 0.0f;
    CHECK(quant::matvec(gguf::TensorType::Q2_K, blk, x.data(), &y_out, 1, 512));
    CHECK(std::fabs(static_cast<double>(y_out) - dot_ref) <= 1e-3 * (1.0 + std::fabs(dot_ref)));
}

TEST_CASE(quant_q3_K_dequant_and_matvec_match_reference) {
    TestQ3_K blk[2]{};
    for (int b = 0; b < 2; ++b) {
        blk[b].d = fp32_to_fp16(b == 0 ? 0.25f : -0.125f);
        for (int i = 0; i < 12; ++i) blk[b].scales[i] = static_cast<uint8_t>((i * 37 + b * 11 + 5) & 0xFFu);
        for (int i = 0; i < 32; ++i) blk[b].hmask[i] = static_cast<uint8_t>((i * 53 + b * 23) & 0xFFu);
        for (int i = 0; i < 64; ++i) blk[b].qs[i] = static_cast<uint8_t>((i * 41 + b * 19) & 0xFFu);
    }

    std::vector<float> ref(512);
    for (int b = 0; b < 2; ++b) {
        uint8_t scales[16];
        ref_unpack_q3_scales(blk[b].scales, scales);
        const float dall = fp16_to_fp32(blk[b].d);
        const uint8_t* q = blk[b].qs;
        const uint8_t* hm = blk[b].hmask;
        int is = 0;
        uint8_t m = 1;
        float* y = ref.data() + b * 256;
        for (int n = 0; n < 256; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                float dl = dall * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                for (int l = 0; l < 16; ++l) {
                    const int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                    *y++ = dl * static_cast<float>(qv);
                }
                dl = dall * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                for (int l = 0; l < 16; ++l) {
                    const int qv = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                    *y++ = dl * static_cast<float>(qv);
                }
                shift += 2;
                m = static_cast<uint8_t>(m << 1);
            }
            q += 32;
        }
    }

    std::vector<float> got(512);
    quant::dequantize_row(gguf::TensorType::Q3_K, blk, got.data(), 512);
    for (size_t i = 0; i < 512; ++i) CHECK(std::fabs(got[i] - ref[i]) < 1e-5f);

    std::vector<float> x(512);
    for (size_t i = 0; i < 512; ++i) x[i] = std::cos(0.17f * static_cast<float>(i));
    double dot_ref = 0.0;
    for (size_t i = 0; i < 512; ++i) dot_ref += static_cast<double>(ref[i]) * x[i];
    float y_out = 0.0f;
    CHECK(quant::matvec(gguf::TensorType::Q3_K, blk, x.data(), &y_out, 1, 512));
    CHECK(std::fabs(static_cast<double>(y_out) - dot_ref) <= 1e-3 * (1.0 + std::fabs(dot_ref)));
}

TEST_CASE(quant_q5_K_dequant_and_matvec_match_reference) {
    TestQ5_K blk[2]{};
    for (int b = 0; b < 2; ++b) {
        blk[b].d = fp32_to_fp16(b == 0 ? 0.125f : 0.375f);
        blk[b].dmin = fp32_to_fp16(b == 0 ? 0.5f : 0.25f);
        for (int i = 0; i < 12; ++i) blk[b].scales[i] = static_cast<uint8_t>((i * 31 + b * 7 + 3) & 0xFFu);
        for (int i = 0; i < 32; ++i) blk[b].qh[i] = static_cast<uint8_t>((i * 47 + b * 13) & 0xFFu);
        for (int i = 0; i < 128; ++i) blk[b].qs[i] = static_cast<uint8_t>((i * 19 + b * 29) & 0xFFu);
    }

    std::vector<float> ref(512);
    for (int b = 0; b < 2; ++b) {
        const float d = fp16_to_fp32(blk[b].d);
        const float min = fp16_to_fp32(blk[b].dmin);
        const uint8_t* ql = blk[b].qs;
        const uint8_t* qh = blk[b].qh;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        float* y = ref.data() + b * 256;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            ref_scale_min_k4(is + 0, blk[b].scales, sc, m);
            const float d1 = d * sc;
            const float m1 = min * m;
            ref_scale_min_k4(is + 1, blk[b].scales, sc, m);
            const float d2 = d * sc;
            const float m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }

    std::vector<float> got(512);
    quant::dequantize_row(gguf::TensorType::Q5_K, blk, got.data(), 512);
    for (size_t i = 0; i < 512; ++i) CHECK(std::fabs(got[i] - ref[i]) < 1e-5f);

    std::vector<float> x(512);
    for (size_t i = 0; i < 512; ++i) x[i] = std::sin(0.23f * static_cast<float>(i)) * 1.5f;
    double dot_ref = 0.0;
    for (size_t i = 0; i < 512; ++i) dot_ref += static_cast<double>(ref[i]) * x[i];
    float y_out = 0.0f;
    CHECK(quant::matvec(gguf::TensorType::Q5_K, blk, x.data(), &y_out, 1, 512));
    CHECK(std::fabs(static_cast<double>(y_out) - dot_ref) <= 1e-3 * (1.0 + std::fabs(dot_ref)));
}
