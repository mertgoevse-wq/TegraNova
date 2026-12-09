// SPDX-License-Identifier: GPL-3.0-or-later
#include "tn/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#if defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define TN_HAVE_NEON 1
#else
#define TN_HAVE_NEON 0
#endif

#if defined(TN_HAVE_F16C) || (defined(__x86_64__) && defined(__F16C__))
#define TN_HAVE_F16C 1
#endif

namespace tn {

float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t e = 113;  // 127 - 15 + 1
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

uint16_t fp32_to_fp16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant |= 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_mant = mant >> shift;
        // round to nearest even
        if ((mant >> (shift - 1)) & 1u) ++half_mant;
        return static_cast<uint16_t>(sign | half_mant);
    }
    if (exp >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
    uint32_t half_mant = mant >> 13;
    if (mant & 0x1000u) {
        ++half_mant;
        if (half_mant == 0x400u) {
            half_mant = 0;
            ++exp;
            if (exp >= 0x1F) return static_cast<uint16_t>(sign | 0x7C00u);
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_mant);
}

float bf16_to_fp32(uint16_t h) {
    uint32_t bits = static_cast<uint32_t>(h) << 16;
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

#if defined(__GNUC__) || defined(__clang__)
#define TN_PREFETCH(ptr) __builtin_prefetch((ptr), 0, 1)
#else
#define TN_PREFETCH(ptr) ((void)0)
#endif

namespace quant {
namespace {

#pragma pack(push, 1)
struct BlockQ4_0 { uint16_t d; uint8_t qs[16]; };
struct BlockQ4_1 { uint16_t d; uint16_t m; uint8_t qs[16]; };
struct BlockQ5_0 { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct BlockQ5_1 { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; };
struct BlockQ8_0 { uint16_t d; int8_t qs[32]; };
struct BlockQ2_K { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };
struct BlockQ3_K { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct BlockQ4_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct BlockQ5_K { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct BlockQ6_K { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
#pragma pack(pop)

static_assert(sizeof(BlockQ2_K) == 84, "BlockQ2_K size mismatch");
static_assert(sizeof(BlockQ3_K) == 110, "BlockQ3_K size mismatch");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K size mismatch");
static_assert(sizeof(BlockQ5_K) == 176, "BlockQ5_K size mismatch");
static_assert(sizeof(BlockQ6_K) == 210, "BlockQ6_K size mismatch");

inline void unpack_q3_scales(const uint8_t* raw, uint8_t out[16]) {
    uint32_t aux[4];
    std::memcpy(aux, raw, 12);
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0f0f0f0fu) | (((tmp >> 4) & 0x03030303u) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0f0f0f0fu) | (((tmp >> 6) & 0x03030303u) << 4);
    aux[0] = (aux[0] & 0x0f0f0f0fu) | (((tmp >> 0) & 0x03030303u) << 4);
    aux[1] = (aux[1] & 0x0f0f0f0fu) | (((tmp >> 2) & 0x03030303u) << 4);
    std::memcpy(out, aux, 16);
}

inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// ---------------------------------------------------------------- dot kernels

float dot_f32(const void* row, const float* x, uint64_t n) {
    const float* w = static_cast<const float*>(row);
    float acc = 0.0f;
    uint64_t i = 0;
#if TN_HAVE_NEON
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        a0 = vmlaq_f32(a0, vld1q_f32(w + i), vld1q_f32(x + i));
        a1 = vmlaq_f32(a1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
#if defined(__aarch64__)
    acc = vaddvq_f32(vaddq_f32(a0, a1));
#endif
#endif
    for (; i < n; ++i) acc += w[i] * x[i];
    return acc;
}

float dot_f16(const void* row, const float* x, uint64_t n) {
    const uint16_t* w = static_cast<const uint16_t*>(row);
    float acc = 0.0f;
    uint64_t i = 0;
#if TN_HAVE_NEON && defined(__aarch64__)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        a0 = vmlaq_f32(a0, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w + i))), vld1q_f32(x + i));
        a1 = vmlaq_f32(a1, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(w + i + 4))), vld1q_f32(x + i + 4));
    }
    acc = vaddvq_f32(vaddq_f32(a0, a1));
#endif
    for (; i < n; ++i) acc += fp16_to_fp32(w[i]) * x[i];
    return acc;
}

float dot_bf16(const void* row, const float* x, uint64_t n) {
    const uint16_t* w = static_cast<const uint16_t*>(row);
    float acc = 0.0f;
    for (uint64_t i = 0; i < n; ++i) acc += bf16_to_fp32(w[i]) * x[i];
    return acc;
}

float dot_q8_0(const void* row, const float* x, uint64_t n) {
    const BlockQ8_0* blocks = static_cast<const BlockQ8_0*>(row);
    const uint64_t nb = n / 32;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            TN_PREFETCH(&blocks[b + 2]);
            TN_PREFETCH(x + (b + 2) * 32);
        }
        const float d = fp16_to_fp32(blocks[b].d);
        const int8_t* q = blocks[b].qs;
        const float* xb = x + b * 32;
        float s = 0.0f;
#if TN_HAVE_NEON
        int32x4_t i0 = vdupq_n_s32(0), i1 = vdupq_n_s32(0), i2 = vdupq_n_s32(0), i3 = vdupq_n_s32(0);
        for (int j = 0; j < 32; j += 16) {
            int8x16_t qv = vld1q_s8(q + j);
            int16x8_t lo = vmovl_s8(vget_low_s8(qv));
            int16x8_t hi = vmovl_s8(vget_high_s8(qv));
            float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
            float32x4_t f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)));
            float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
            float32x4_t f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)));
            float32x4_t p0 = vmulq_f32(f0, vld1q_f32(xb + j));
            float32x4_t p1 = vmulq_f32(f1, vld1q_f32(xb + j + 4));
            float32x4_t p2 = vmulq_f32(f2, vld1q_f32(xb + j + 8));
            float32x4_t p3 = vmulq_f32(f3, vld1q_f32(xb + j + 12));
            // keep everything in float lanes; accumulate via integer is not needed
            s += vaddvq_f32(p0) + vaddvq_f32(p1) + vaddvq_f32(p2) + vaddvq_f32(p3);
        }
        (void)i0; (void)i1; (void)i2; (void)i3;
#else
        for (int j = 0; j < 32; ++j) s += static_cast<float>(q[j]) * xb[j];
#endif
        acc += d * s;
    }
    return acc;
}

float dot_q4_0(const void* row, const float* x, uint64_t n) {
    const BlockQ4_0* blocks = static_cast<const BlockQ4_0*>(row);
    const uint64_t nb = n / 32;
    float acc = 0.0f;
#if TN_HAVE_NEON && defined(__aarch64__)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
    const int16x8_t bias8 = vdupq_n_s16(8);
#endif
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            TN_PREFETCH(&blocks[b + 2]);
            TN_PREFETCH(x + (b + 2) * 32);
        }
        const float d = fp16_to_fp32(blocks[b].d);
        const uint8_t* q = blocks[b].qs;
        const float* xb = x + b * 32;
        float s = 0.0f;
#if TN_HAVE_NEON && defined(__aarch64__)
        const uint8x16_t qv = vld1q_u8(q);
        const uint8x16_t vlo = vandq_u8(qv, mask_lo);
        const uint8x16_t vhi = vshrq_n_u8(qv, 4);
        const int16x8_t lo0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vlo))), bias8);
        const int16x8_t lo1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vlo))), bias8);
        const int16x8_t hi0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vhi))), bias8);
        const int16x8_t hi1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vhi))), bias8);
        float32x4_t p0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vld1q_f32(xb + 0));
        p0 = vmlaq_f32(p0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xb + 4));
        p0 = vmlaq_f32(p0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vld1q_f32(xb + 8));
        p0 = vmlaq_f32(p0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xb + 12));
        float32x4_t p1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vld1q_f32(xb + 16));
        p1 = vmlaq_f32(p1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xb + 20));
        p1 = vmlaq_f32(p1, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vld1q_f32(xb + 24));
        p1 = vmlaq_f32(p1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xb + 28));
        s = vaddvq_f32(vaddq_f32(p0, p1));
#else
        // ggml layout: elements 0..15 are the low nibbles, 16..31 the high ones.
        for (int j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(q[j] & 0x0Fu) - 8;
            const int hi = static_cast<int>(q[j] >> 4) - 8;
            s += static_cast<float>(lo) * xb[j] + static_cast<float>(hi) * xb[j + 16];
        }
#endif
        acc += d * s;
    }
    return acc;
}

float dot_q4_1(const void* row, const float* x, uint64_t n) {
    const BlockQ4_1* blocks = static_cast<const BlockQ4_1*>(row);
    const uint64_t nb = n / 32;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            TN_PREFETCH(&blocks[b + 2]);
            TN_PREFETCH(x + (b + 2) * 32);
        }
        const float d = fp16_to_fp32(blocks[b].d);
        const float m = fp16_to_fp32(blocks[b].m);
        const uint8_t* q = blocks[b].qs;
        const float* xb = x + b * 32;
        float sq = 0.0f, sx = 0.0f;
        for (int j = 0; j < 16; ++j) {
            sq += static_cast<float>(q[j] & 0x0F) * xb[j] + static_cast<float>(q[j] >> 4) * xb[j + 16];
            sx += xb[j] + xb[j + 16];
        }
        acc += d * sq + m * sx;
    }
    return acc;
}

float dot_q5_0(const void* row, const float* x, uint64_t n) {
    const BlockQ5_0* blocks = static_cast<const BlockQ5_0*>(row);
    const uint64_t nb = n / 32;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            TN_PREFETCH(&blocks[b + 2]);
            TN_PREFETCH(x + (b + 2) * 32);
        }
        const float d = fp16_to_fp32(blocks[b].d);
        uint32_t qh;
        std::memcpy(&qh, blocks[b].qh, 4);
        const uint8_t* q = blocks[b].qs;
        const float* xb = x + b * 32;
        float s = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int h0 = (qh >> j) & 1;
            const int h1 = (qh >> (j + 16)) & 1;
            const int lo = static_cast<int>((q[j] & 0x0Fu) | (h0 << 4)) - 16;
            const int hi = static_cast<int>((q[j] >> 4) | (h1 << 4)) - 16;
            s += static_cast<float>(lo) * xb[j] + static_cast<float>(hi) * xb[j + 16];
        }
        acc += d * s;
    }
    return acc;
}

float dot_q5_1(const void* row, const float* x, uint64_t n) {
    const BlockQ5_1* blocks = static_cast<const BlockQ5_1*>(row);
    const uint64_t nb = n / 32;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            TN_PREFETCH(&blocks[b + 2]);
            TN_PREFETCH(x + (b + 2) * 32);
        }
        const float d = fp16_to_fp32(blocks[b].d);
        const float m = fp16_to_fp32(blocks[b].m);
        uint32_t qh;
        std::memcpy(&qh, blocks[b].qh, 4);
        const uint8_t* q = blocks[b].qs;
        const float* xb = x + b * 32;
        float sq = 0.0f, sx = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const int h0 = (qh >> j) & 1;
            const int h1 = (qh >> (j + 16)) & 1;
            sq += static_cast<float>((q[j] & 0x0F) | (h0 << 4)) * xb[j] +
                  static_cast<float>((q[j] >> 4) | (h1 << 4)) * xb[j + 16];
            sx += xb[j] + xb[j + 16];
        }
        acc += d * sq + m * sx;
    }
    return acc;
}

float dot_q4_K(const void* row, const float* x, uint64_t n) {
    const BlockQ4_K* blocks = static_cast<const BlockQ4_K*>(row);
    const uint64_t nb = n / 256;
    float acc = 0.0f;
#if TN_HAVE_NEON && defined(__aarch64__)
    const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
#endif
    for (uint64_t b = 0; b < nb; ++b) {
        const BlockQ4_K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);
        const uint8_t* q = blk.qs;
        const float* xb = x + b * 256;
        int is = 0;
        for (int off = 0; off < 256; off += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, blk.scales, sc0, m0);
            get_scale_min_k4(is + 1, blk.scales, sc1, m1);
            const float d1 = d * sc0, mn1 = dmin * m0;
            const float d2 = d * sc1, mn2 = dmin * m1;
            float s0 = 0.0f, s1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
#if TN_HAVE_NEON && defined(__aarch64__)
            for (int l = 0; l < 32; l += 16) {
                const uint8x16_t qv = vld1q_u8(q + l);
                const uint8x16_t q0 = vandq_u8(qv, mask_lo);
                const uint8x16_t q1 = vshrq_n_u8(qv, 4);
                const uint16x8_t q0_lo = vmovl_u8(vget_low_u8(q0));
                const uint16x8_t q0_hi = vmovl_u8(vget_high_u8(q0));
                const uint16x8_t q1_lo = vmovl_u8(vget_low_u8(q1));
                const uint16x8_t q1_hi = vmovl_u8(vget_high_u8(q1));
                const float32x4_t x00 = vld1q_f32(xb + off + l + 0);
                const float32x4_t x01 = vld1q_f32(xb + off + l + 4);
                const float32x4_t x02 = vld1q_f32(xb + off + l + 8);
                const float32x4_t x03 = vld1q_f32(xb + off + l + 12);
                const float32x4_t x10 = vld1q_f32(xb + off + 32 + l + 0);
                const float32x4_t x11 = vld1q_f32(xb + off + 32 + l + 4);
                const float32x4_t x12 = vld1q_f32(xb + off + 32 + l + 8);
                const float32x4_t x13 = vld1q_f32(xb + off + 32 + l + 12);
                float32x4_t p0 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(q0_lo))), x00);
                p0 = vmlaq_f32(p0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q0_lo))), x01);
                p0 = vmlaq_f32(p0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q0_hi))), x02);
                p0 = vmlaq_f32(p0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q0_hi))), x03);
                float32x4_t p1 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(q1_lo))), x10);
                p1 = vmlaq_f32(p1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q1_lo))), x11);
                p1 = vmlaq_f32(p1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q1_hi))), x12);
                p1 = vmlaq_f32(p1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q1_hi))), x13);
                s0 += vaddvq_f32(p0);
                s1 += vaddvq_f32(p1);
                sx0 += vaddvq_f32(vaddq_f32(vaddq_f32(x00, x01), vaddq_f32(x02, x03)));
                sx1 += vaddvq_f32(vaddq_f32(vaddq_f32(x10, x11), vaddq_f32(x12, x13)));
            }
#else
            for (int l = 0; l < 32; ++l) {
                const float x0 = xb[off + l];
                const float x1 = xb[off + 32 + l];
                s0 += static_cast<float>(q[l] & 0x0F) * x0;
                s1 += static_cast<float>(q[l] >> 4) * x1;
                sx0 += x0;
                sx1 += x1;
            }
#endif
            acc += d1 * s0 - mn1 * sx0 + d2 * s1 - mn2 * sx1;
            q += 32;
            is += 2;
        }
    }
    return acc;
}

float dot_q2_K(const void* row, const float* x, uint64_t n) {
    const BlockQ2_K* blocks = static_cast<const BlockQ2_K*>(row);
    const uint64_t nb = n / 256;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        const BlockQ2_K& blk = blocks[b];
        const float dall = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);
        const uint8_t* q = blk.qs;
        const float* xb = x + b * 256;
        int is = 0;
        int offset = 0;
        for (int nchunk = 0; nchunk < 256; nchunk += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = blk.scales[is++];
                float dl = dall * static_cast<float>(sc & 0x0Fu);
                float ml = dmin * static_cast<float>(sc >> 4);
                float sq = 0.0f, sx = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    const float xv = xb[offset + l];
                    sq += static_cast<float>((q[l] >> shift) & 3u) * xv;
                    sx += xv;
                }
                acc += dl * sq - ml * sx;
                offset += 16;

                sc = blk.scales[is++];
                dl = dall * static_cast<float>(sc & 0x0Fu);
                ml = dmin * static_cast<float>(sc >> 4);
                sq = 0.0f;
                sx = 0.0f;
                for (int l = 0; l < 16; ++l) {
                    const float xv = xb[offset + l];
                    sq += static_cast<float>((q[l + 16] >> shift) & 3u) * xv;
                    sx += xv;
                }
                acc += dl * sq - ml * sx;
                offset += 16;
                shift += 2;
            }
            q += 32;
        }
    }
    return acc;
}

float dot_q3_K(const void* row, const float* x, uint64_t n) {
    const BlockQ3_K* blocks = static_cast<const BlockQ3_K*>(row);
    const uint64_t nb = n / 256;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            TN_PREFETCH(&blocks[b + 1]);
            TN_PREFETCH(x + (b + 1) * 256);
        }
        const BlockQ3_K& blk = blocks[b];
        uint8_t scales[16];
        unpack_q3_scales(blk.scales, scales);
        const float dall = fp16_to_fp32(blk.d);
        const uint8_t* q = blk.qs;
        const uint8_t* hm = blk.hmask;
        const float* xb = x + b * 256;
        int is = 0;
        uint8_t m = 1;
        int offset = 0;
        // One 16-value group: 2-bit field minus the high-bit mask (0 -> -4).
        auto dot16 = [&](const uint8_t* qb, const uint8_t* hb, int shift, uint8_t mask,
                         const float* xp) -> float {
#if TN_HAVE_NEON && defined(__aarch64__)
            const uint8x16_t qv = vld1q_u8(qb);
            const uint8x16_t shifted = vshlq_u8(qv, vdupq_n_s8(static_cast<int8_t>(-shift)));
            const uint8x16_t bits = vandq_u8(shifted, vdupq_n_u8(3));
            const uint8x16_t has = vtstq_u8(vld1q_u8(hb), vdupq_n_u8(mask));
            // 0 - 4 wraps to 252 in uint8. Reinterpret as int8 before widening so
            // the value becomes -4 instead of +252; vmovl_s8 sign-extends it.
            const int8x16_t q8 =
                vreinterpretq_s8_u8(vsubq_u8(bits, vandq_u8(vmvnq_u8(has), vdupq_n_u8(4))));
            const int16x8_t lo = vmovl_s8(vget_low_s8(q8));
            const int16x8_t hi = vmovl_s8(vget_high_s8(q8));
            float32x4_t p = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(xp));
            p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(xp + 4));
            p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(xp + 8));
            p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(xp + 12));
            return vaddvq_f32(p);
#else
            float s = 0.0f;
            for (int l = 0; l < 16; ++l) {
                const int qv = static_cast<int>((qb[l] >> shift) & 3u) - ((hb[l] & mask) ? 0 : 4);
                s += static_cast<float>(qv) * xp[l];
            }
            return s;
#endif
        };
        for (int nchunk = 0; nchunk < 256; nchunk += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl = dall * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                acc += dl * dot16(q, hm, shift, m, xb + offset);
                offset += 16;

                const float dl2 = dall * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                acc += dl2 * dot16(q + 16, hm + 16, shift, m, xb + offset);
                offset += 16;
                shift += 2;
                m = static_cast<uint8_t>(m << 1);
            }
            q += 32;
        }
    }
    return acc;
}

float dot_q5_K(const void* row, const float* x, uint64_t n) {
    const BlockQ5_K* blocks = static_cast<const BlockQ5_K*>(row);
    const uint64_t nb = n / 256;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            TN_PREFETCH(&blocks[b + 1]);
            TN_PREFETCH(x + (b + 1) * 256);
        }
        const BlockQ5_K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);
        const uint8_t* ql = blk.qs;
        const uint8_t* qh = blk.qh;
        const float* xb = x + b * 256;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int off = 0; off < 256; off += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, blk.scales, sc0, m0);
            get_scale_min_k4(is + 1, blk.scales, sc1, m1);
            const float d1 = d * sc0, mn1 = dmin * m0;
            const float d2 = d * sc1, mn2 = dmin * m1;
            float s0 = 0.0f, s1 = 0.0f, sx0 = 0.0f, sx1 = 0.0f;
#if TN_HAVE_NEON && defined(__aarch64__)
            const uint8x16_t mask_lo = vdupq_n_u8(0x0Fu);
            const uint8x16_t vu1 = vdupq_n_u8(u1);
            const uint8x16_t vu2 = vdupq_n_u8(u2);
            const uint8x16_t bit4 = vdupq_n_u8(16);
            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t vsx0 = vdupq_n_f32(0.0f), vsx1 = vdupq_n_f32(0.0f);
            for (int l = 0; l < 32; l += 16) {
                const uint8x16_t qlv = vld1q_u8(ql + l);
                const uint8x16_t qhv = vld1q_u8(qh + l);
                const uint8x16_t h0 = vandq_u8(vtstq_u8(qhv, vu1), bit4);
                const uint8x16_t h1 = vandq_u8(vtstq_u8(qhv, vu2), bit4);
                const uint8x16_t q0u = vaddq_u8(vandq_u8(qlv, mask_lo), h0);
                const uint8x16_t q1u = vaddq_u8(vshrq_n_u8(qlv, 4), h1);
                const uint16x8_t q0_lo = vmovl_u8(vget_low_u8(q0u));
                const uint16x8_t q0_hi = vmovl_u8(vget_high_u8(q0u));
                const uint16x8_t q1_lo = vmovl_u8(vget_low_u8(q1u));
                const uint16x8_t q1_hi = vmovl_u8(vget_high_u8(q1u));
                const float* pxb0 = xb + off + l;
                const float* pxb1 = xb + off + 32 + l;
                const float32x4_t x00 = vld1q_f32(pxb0 + 0), x01 = vld1q_f32(pxb0 + 4);
                const float32x4_t x02 = vld1q_f32(pxb0 + 8), x03 = vld1q_f32(pxb0 + 12);
                const float32x4_t x10 = vld1q_f32(pxb1 + 0), x11 = vld1q_f32(pxb1 + 4);
                const float32x4_t x12 = vld1q_f32(pxb1 + 8), x13 = vld1q_f32(pxb1 + 12);
                acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q0_lo))), x00);
                acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q0_lo))), x01);
                acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q0_hi))), x02);
                acc0 = vfmaq_f32(acc0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q0_hi))), x03);
                acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q1_lo))), x10);
                acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q1_lo))), x11);
                acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(q1_hi))), x12);
                acc1 = vfmaq_f32(acc1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(q1_hi))), x13);
                vsx0 = vaddq_f32(vsx0, vaddq_f32(vaddq_f32(x00, x01), vaddq_f32(x02, x03)));
                vsx1 = vaddq_f32(vsx1, vaddq_f32(vaddq_f32(x10, x11), vaddq_f32(x12, x13)));
            }
            s0 = vaddvq_f32(acc0);
            s1 = vaddvq_f32(acc1);
            sx0 = vaddvq_f32(vsx0);
            sx1 = vaddvq_f32(vsx1);
#else
            for (int l = 0; l < 32; ++l) {
                const float x0 = xb[off + l];
                const float x1 = xb[off + 32 + l];
                s0 += static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) * x0;
                s1 += static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) * x1;
                sx0 += x0;
                sx1 += x1;
            }
#endif
            acc += d1 * s0 - mn1 * sx0 + d2 * s1 - mn2 * sx1;
            ql += 32;
            is += 2;
            u1 = static_cast<uint8_t>(u1 << 2);
            u2 = static_cast<uint8_t>(u2 << 2);
        }
    }
    return acc;
}

float dot_q6_K(const void* row, const float* x, uint64_t n) {
    const BlockQ6_K* blocks = static_cast<const BlockQ6_K*>(row);
    const uint64_t nb = n / 256;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            TN_PREFETCH(&blocks[b + 1]);
            TN_PREFETCH(x + (b + 1) * 256);
        }
        const BlockQ6_K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        const float* xb = x + b * 256;
#if TN_HAVE_NEON && defined(__aarch64__)
        const uint8x16_t mask15 = vdupq_n_u8(0x0F);
        const uint8x16_t mask3 = vdupq_n_u8(3);
        // 16 six-bit values -> (value - 32) as int8, then a 16-wide float dot.
        auto dot16 = [](uint8x16_t packed6, const float* xp) -> float {
            const int8x16_t vals = vreinterpretq_s8_u8(packed6);
            const int16x8_t lo = vmovl_s8(vget_low_s8(vals));
            const int16x8_t hi = vmovl_s8(vget_high_s8(vals));
            float32x4_t p = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), vld1q_f32(xp));
            p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), vld1q_f32(xp + 4));
            p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), vld1q_f32(xp + 8));
            p = vfmaq_f32(p, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), vld1q_f32(xp + 12));
            return vaddvq_f32(p);
        };
        auto pack6 = [&](uint8x16_t low, uint8x16_t high_bits) -> uint8x16_t {
            return vsubq_u8(vorrq_u8(vandq_u8(low, mask15), vshlq_n_u8(high_bits, 4)), vdupq_n_u8(32));
        };
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int base = chunk * 128;
            for (int lg = 0; lg < 2; ++lg) {
                const int l0 = lg * 16;
                const uint8x16_t ql_lo = vld1q_u8(ql + l0);
                const uint8x16_t ql_hi = vld1q_u8(ql + l0 + 32);
                const uint8x16_t qh_v = vld1q_u8(qh + l0);
                const float s1 = dot16(pack6(ql_lo, vandq_u8(qh_v, mask3)), xb + base + l0);
                const float s2 = dot16(pack6(ql_hi, vandq_u8(vshrq_n_u8(qh_v, 2), mask3)), xb + base + l0 + 32);
                const float s3 =
                    dot16(pack6(vshrq_n_u8(ql_lo, 4), vandq_u8(vshrq_n_u8(qh_v, 4), mask3)), xb + base + l0 + 64);
                const float s4 =
                    dot16(pack6(vshrq_n_u8(ql_hi, 4), vandq_u8(vshrq_n_u8(qh_v, 6), mask3)), xb + base + l0 + 96);
                acc += d * (static_cast<float>(sc[l0 / 16 + 0]) * s1 + static_cast<float>(sc[l0 / 16 + 2]) * s2 +
                            static_cast<float>(sc[l0 / 16 + 4]) * s3 + static_cast<float>(sc[l0 / 16 + 6]) * s4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
#else
        for (int chunk = 0; chunk < 2; ++chunk) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const int base = chunk * 128;
                acc += d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1) * xb[base + l];
                acc += d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2) * xb[base + l + 32];
                acc += d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3) * xb[base + l + 64];
                acc += d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4) * xb[base + l + 96];
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
#endif
    }
    return acc;
}

using DotFn = float (*)(const void*, const float*, uint64_t);

DotFn dot_for(gguf::TensorType type) {
    switch (type) {
        case gguf::TensorType::F32: return dot_f32;
        case gguf::TensorType::F16: return dot_f16;
        case gguf::TensorType::BF16: return dot_bf16;
        case gguf::TensorType::Q8_0: return dot_q8_0;
        case gguf::TensorType::Q4_0: return dot_q4_0;
        case gguf::TensorType::Q4_1: return dot_q4_1;
        case gguf::TensorType::Q5_0: return dot_q5_0;
        case gguf::TensorType::Q5_1: return dot_q5_1;
        case gguf::TensorType::Q2_K: return dot_q2_K;
        case gguf::TensorType::Q3_K: return dot_q3_K;
        case gguf::TensorType::Q4_K: return dot_q4_K;
        case gguf::TensorType::Q5_K: return dot_q5_K;
        case gguf::TensorType::Q6_K: return dot_q6_K;
        default: return nullptr;
    }
}

}  // namespace

// -------------------------------------------------- int8 activation kernels
// Activations arrive as one fp32 scale per 32 values plus int8 mantissas. The
// products stay exact in int16 (127 * 127 < 32767) and accumulate in int32, so
// the only rounding left is the per-block scale multiply.

float dot_q8_0_q8(const void* row, const int8_t* qx, const float* dx, uint64_t n) {
    const BlockQ8_0* blocks = static_cast<const BlockQ8_0*>(row);
    const uint64_t nb = n / 32;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            TN_PREFETCH(&blocks[b + 2]);
            TN_PREFETCH(qx + (b + 2) * 32);
        }
        const int8_t* qb = qx + b * 32;
        int32_t isum = 0;
#if TN_HAVE_NEON && defined(__aarch64__)
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        for (int j = 0; j < 32; j += 16) {
            const int8x16_t w = vld1q_s8(blocks[b].qs + j);
            const int8x16_t xa = vld1q_s8(qb + j);
            a0 = vpadalq_s16(a0, vmulq_s16(vmovl_s8(vget_low_s8(w)), vmovl_s8(vget_low_s8(xa))));
            a1 = vpadalq_s16(a1, vmulq_s16(vmovl_s8(vget_high_s8(w)), vmovl_s8(vget_high_s8(xa))));
        }
        isum = vaddvq_s32(vaddq_s32(a0, a1));
#else
        for (int j = 0; j < 32; ++j) isum += static_cast<int32_t>(blocks[b].qs[j]) * static_cast<int32_t>(qb[j]);
#endif
        acc += fp16_to_fp32(blocks[b].d) * dx[b] * static_cast<float>(isum);
    }
    return acc;
}

float dot_q4_0_q8(const void* row, const int8_t* qx, const float* dx, uint64_t n) {
    const BlockQ4_0* blocks = static_cast<const BlockQ4_0*>(row);
    const uint64_t nb = n / 32;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 2 < nb) {
            TN_PREFETCH(&blocks[b + 2]);
            TN_PREFETCH(qx + (b + 2) * 32);
        }
        const int8_t* qb = qx + b * 32;
        int32_t isum = 0;
#if TN_HAVE_NEON && defined(__aarch64__)
        const uint8x16_t qv = vld1q_u8(blocks[b].qs);
        const uint8x16_t lo = vandq_u8(qv, vdupq_n_u8(0x0F));
        const uint8x16_t hi = vshrq_n_u8(qv, 4);
        const int16x8_t bias = vdupq_n_s16(8);
        const int16x8_t lo0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo))), bias);
        const int16x8_t lo1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo))), bias);
        const int16x8_t hi0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi))), bias);
        const int16x8_t hi1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(hi))), bias);
        const int8x16_t xlo = vld1q_s8(qb);
        const int8x16_t xhi = vld1q_s8(qb + 16);
        int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
        a0 = vpadalq_s16(a0, vmulq_s16(lo0, vmovl_s8(vget_low_s8(xlo))));
        a0 = vpadalq_s16(a0, vmulq_s16(lo1, vmovl_s8(vget_high_s8(xlo))));
        a1 = vpadalq_s16(a1, vmulq_s16(hi0, vmovl_s8(vget_low_s8(xhi))));
        a1 = vpadalq_s16(a1, vmulq_s16(hi1, vmovl_s8(vget_high_s8(xhi))));
        isum = vaddvq_s32(vaddq_s32(a0, a1));
#else
        for (int j = 0; j < 16; ++j) {
            const int lo = static_cast<int>(blocks[b].qs[j] & 0x0Fu) - 8;
            const int hi = static_cast<int>(blocks[b].qs[j] >> 4) - 8;
            isum += lo * static_cast<int32_t>(qb[j]) + hi * static_cast<int32_t>(qb[j + 16]);
        }
#endif
        acc += fp16_to_fp32(blocks[b].d) * dx[b] * static_cast<float>(isum);
    }
    return acc;
}

float dot_q4_K_q8(const void* row, const int8_t* qx, const float* dx, uint64_t n) {
    const BlockQ4_K* blocks = static_cast<const BlockQ4_K*>(row);
    const uint64_t nb = n / 256;
    float acc = 0.0f;
    for (uint64_t b = 0; b < nb; ++b) {
        if (b + 1 < nb) {
            TN_PREFETCH(&blocks[b + 1]);
            TN_PREFETCH(qx + (b + 1) * 256);
        }
        const BlockQ4_K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);
        const uint8_t* q = blk.qs;
        const int8_t* xb = qx + b * 256;
        const float* db = dx + b * 8;  // one activation scale per 32 values
        int is = 0;
        for (int off = 0; off < 256; off += 64) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(is + 0, blk.scales, sc0, m0);
            get_scale_min_k4(is + 1, blk.scales, sc1, m1);
            const int8_t* x0 = xb + off;
            const int8_t* x1 = x0 + 32;
            int32_t s0 = 0, s1 = 0, sx0 = 0, sx1 = 0;
#if TN_HAVE_NEON && defined(__aarch64__)
            const uint8x16_t qa = vld1q_u8(q);
            const uint8x16_t qb2 = vld1q_u8(q + 16);
            const uint8x16_t mask15 = vdupq_n_u8(0x0F);
            const int16x8_t a0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vandq_u8(qa, mask15))));
            const int16x8_t a1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vandq_u8(qa, mask15))));
            const int16x8_t a2 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vandq_u8(qb2, mask15))));
            const int16x8_t a3 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vandq_u8(qb2, mask15))));
            const int16x8_t c0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vshrq_n_u8(qa, 4))));
            const int16x8_t c1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vshrq_n_u8(qa, 4))));
            const int16x8_t c2 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(vshrq_n_u8(qb2, 4))));
            const int16x8_t c3 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(vshrq_n_u8(qb2, 4))));
            const int8x16_t x00 = vld1q_s8(x0);
            const int8x16_t x01 = vld1q_s8(x0 + 16);
            const int8x16_t x10 = vld1q_s8(x1);
            const int8x16_t x11 = vld1q_s8(x1 + 16);
            int32x4_t is0 = vdupq_n_s32(0), is1 = vdupq_n_s32(0);
            is0 = vpadalq_s16(is0, vmulq_s16(a0, vmovl_s8(vget_low_s8(x00))));
            is0 = vpadalq_s16(is0, vmulq_s16(a1, vmovl_s8(vget_high_s8(x00))));
            is0 = vpadalq_s16(is0, vmulq_s16(a2, vmovl_s8(vget_low_s8(x01))));
            is0 = vpadalq_s16(is0, vmulq_s16(a3, vmovl_s8(vget_high_s8(x01))));
            is1 = vpadalq_s16(is1, vmulq_s16(c0, vmovl_s8(vget_low_s8(x10))));
            is1 = vpadalq_s16(is1, vmulq_s16(c1, vmovl_s8(vget_high_s8(x10))));
            is1 = vpadalq_s16(is1, vmulq_s16(c2, vmovl_s8(vget_low_s8(x11))));
            is1 = vpadalq_s16(is1, vmulq_s16(c3, vmovl_s8(vget_high_s8(x11))));
            s0 = vaddvq_s32(is0);
            s1 = vaddvq_s32(is1);
            sx0 = static_cast<int32_t>(vaddlvq_s8(x00)) + static_cast<int32_t>(vaddlvq_s8(x01));
            sx1 = static_cast<int32_t>(vaddlvq_s8(x10)) + static_cast<int32_t>(vaddlvq_s8(x11));
#else
            for (int l = 0; l < 32; ++l) {
                s0 += static_cast<int32_t>(q[l] & 0x0F) * static_cast<int32_t>(x0[l]);
                s1 += static_cast<int32_t>(q[l] >> 4) * static_cast<int32_t>(x1[l]);
                sx0 += static_cast<int32_t>(x0[l]);
                sx1 += static_cast<int32_t>(x1[l]);
            }
#endif
            const float da0 = db[off / 32];
            const float da1 = db[off / 32 + 1];
            acc += (d * static_cast<float>(sc0) * static_cast<float>(s0) -
                    dmin * static_cast<float>(m0) * static_cast<float>(sx0)) * da0;
            acc += (d * static_cast<float>(sc1) * static_cast<float>(s1) -
                    dmin * static_cast<float>(m1) * static_cast<float>(sx1)) * da1;
            q += 32;
            is += 2;
        }
    }
    return acc;
}

bool supports_int8_activation(gguf::TensorType type) {
    return type == gguf::TensorType::Q8_0 || type == gguf::TensorType::Q4_0 ||
           type == gguf::TensorType::Q4_K;
}

uint64_t activation_scale_count(uint64_t n_in) {
    return (n_in > 0 && n_in % kActivationBlock == 0) ? n_in / kActivationBlock : 0;
}

void quantize_activation_q8_0(const float* x, uint64_t n, int8_t* qx, float* dx) {
    const uint64_t nb = n / kActivationBlock;
    for (uint64_t b = 0; b < nb; ++b) {
        const float* xb = x + b * kActivationBlock;
        int8_t* qb = qx + b * kActivationBlock;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(xb[j]));
        const float d = amax > 0.0f ? amax / 127.0f : 1.0f;
        const float inv = 1.0f / d;
        dx[b] = d;
#if TN_HAVE_NEON && defined(__aarch64__)
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (int j = 0; j < 32; j += 8) {
            const int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j), vinv));
            const int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(xb + j + 4), vinv));
            vst1_s8(qb + j, vqmovn_s16(vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1))));
        }
#else
        for (int j = 0; j < 32; ++j) {
            const long q = std::lround(xb[j] * inv);
            qb[j] = static_cast<int8_t>(std::clamp<long>(q, -127, 127));
        }
#endif
    }
}

bool matmul_parallel(ThreadPool& pool, gguf::TensorType type, const void* weights, const float* x, float* y,
                     uint64_t n_out, uint64_t n_in, uint64_t n_batch, uint64_t x_stride, uint64_t y_stride) {
    DotFn fn = dot_for(type);
    if (!fn || !weights || !x || !y || n_out == 0 || n_in == 0 || n_batch == 0) return false;
    if (x_stride < n_in || y_stride < n_out) return false;
    const uint64_t rb = row_bytes(type, n_in);
    if (rb == 0) return false;
    const uint8_t* base = static_cast<const uint8_t*>(weights);
    if (n_out < 4) {
        for (uint64_t row = 0; row < n_out; ++row) {
            const void* wr = base + row * rb;
            for (uint64_t t = 0; t < n_batch; ++t) y[t * y_stride + row] = fn(wr, x + t * x_stride, n_in);
        }
        return true;
    }
    pool.parallel_for(static_cast<int64_t>(n_out), [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            const void* wr = base + static_cast<uint64_t>(row) * rb;
            for (uint64_t t = 0; t < n_batch; ++t) {
                y[t * y_stride + static_cast<uint64_t>(row)] = fn(wr, x + t * x_stride, n_in);
            }
        }
    });
    return true;
}

bool matvec_int8_activation(ThreadPool& pool, gguf::TensorType type, const void* weights, const float* x,
                            int8_t* qx, float* dx, float* y, uint64_t n_out, uint64_t n_in) {
    using Int8DotFn = float (*)(const void*, const int8_t*, const float*, uint64_t);
    Int8DotFn fn = nullptr;
    switch (type) {
        case gguf::TensorType::Q8_0: fn = dot_q8_0_q8; break;
        case gguf::TensorType::Q4_0: fn = dot_q4_0_q8; break;
        case gguf::TensorType::Q4_K: fn = dot_q4_K_q8; break;
        default: return false;
    }
    if (!weights || !x || !qx || !dx || !y) return false;
    if (n_in == 0 || n_in % kActivationBlock != 0) return false;
    const uint64_t rb = row_bytes(type, n_in);
    if (rb == 0) return false;
    quantize_activation_q8_0(x, n_in, qx, dx);
    const uint8_t* base = static_cast<const uint8_t*>(weights);
    if (n_out < 4) {
        for (uint64_t row = 0; row < n_out; ++row) y[row] = fn(base + row * rb, qx, dx, n_in);
        return true;
    }
    pool.parallel_for(static_cast<int64_t>(n_out), [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            y[row] = fn(base + static_cast<uint64_t>(row) * rb, qx, dx, n_in);
        }
    });
    return true;
}

// -------------------------------------------------- fused elementwise kernels

void rmsnorm_f32(const float* x, const float* w, float* out, uint32_t n, float eps, bool add_one) {
    if (n == 0) return;
    double sum = 0.0;
    for (uint32_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
    const float scale = static_cast<float>(1.0 / std::sqrt(sum / static_cast<double>(n) + eps));
    if (add_one) {
        for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * scale * (1.0f + w[i]);
    } else {
        for (uint32_t i = 0; i < n; ++i) out[i] = x[i] * scale * w[i];
    }
}

void swiglu_f32(const float* gate, const float* up, float* dst, uint32_t n) {
    // Exact libm exp: newlib has no vector expf, so this keeps the reference
    // numerics identical to the previous separate silu + multiply loop.
    for (uint32_t i = 0; i < n; ++i) dst[i] = gate[i] / (1.0f + std::exp(-gate[i])) * up[i];
}

float online_softmax_push(OnlineSoftmaxState& state, float score, float& weight) {
    if (score > state.max) {
        const float correction = std::exp(state.max - score);
        state.max = score;
        state.sum = state.sum * static_cast<double>(correction) + 1.0;
        weight = 1.0f;
        return correction;
    }
    weight = std::exp(score - state.max);
    state.sum += static_cast<double>(weight);
    return 1.0f;
}

bool type_supported(gguf::TensorType type) { return dot_for(type) != nullptr; }

uint64_t row_bytes(gguf::TensorType type, uint64_t n_in) { return gguf::tensor_bytes(type, n_in); }

void dequantize_row(gguf::TensorType type, const void* src, float* dst, uint64_t n) {
    switch (type) {
        case gguf::TensorType::F32: std::memcpy(dst, src, static_cast<size_t>(n) * 4); return;
        case gguf::TensorType::F16: {
            const uint16_t* w = static_cast<const uint16_t*>(src);
            for (uint64_t i = 0; i < n; ++i) dst[i] = fp16_to_fp32(w[i]);
            return;
        }
        case gguf::TensorType::BF16: {
            const uint16_t* w = static_cast<const uint16_t*>(src);
            for (uint64_t i = 0; i < n; ++i) dst[i] = bf16_to_fp32(w[i]);
            return;
        }
        case gguf::TensorType::Q8_0: {
            const BlockQ8_0* blocks = static_cast<const BlockQ8_0*>(src);
            for (uint64_t b = 0; b < n / 32; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                for (int j = 0; j < 32; ++j) dst[b * 32 + j] = d * static_cast<float>(blocks[b].qs[j]);
            }
            return;
        }
        case gguf::TensorType::Q4_0: {
            const BlockQ4_0* blocks = static_cast<const BlockQ4_0*>(src);
            for (uint64_t b = 0; b < n / 32; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j] = d * static_cast<float>(static_cast<int>(blocks[b].qs[j] & 0x0F) - 8);
                    dst[b * 32 + j + 16] = d * static_cast<float>(static_cast<int>(blocks[b].qs[j] >> 4) - 8);
                }
            }
            return;
        }
        case gguf::TensorType::Q4_1: {
            const BlockQ4_1* blocks = static_cast<const BlockQ4_1*>(src);
            for (uint64_t b = 0; b < n / 32; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                const float m = fp16_to_fp32(blocks[b].m);
                for (int j = 0; j < 16; ++j) {
                    dst[b * 32 + j] = d * static_cast<float>(blocks[b].qs[j] & 0x0F) + m;
                    dst[b * 32 + j + 16] = d * static_cast<float>(blocks[b].qs[j] >> 4) + m;
                }
            }
            return;
        }
        case gguf::TensorType::Q5_0: {
            const BlockQ5_0* blocks = static_cast<const BlockQ5_0*>(src);
            for (uint64_t b = 0; b < n / 32; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                uint32_t qh;
                std::memcpy(&qh, blocks[b].qh, 4);
                for (int j = 0; j < 16; ++j) {
                    const int h0 = (qh >> j) & 1;
                    const int h1 = (qh >> (j + 16)) & 1;
                    dst[b * 32 + j] =
                        d * static_cast<float>(static_cast<int>((blocks[b].qs[j] & 0x0F) | (h0 << 4)) - 16);
                    dst[b * 32 + j + 16] =
                        d * static_cast<float>(static_cast<int>((blocks[b].qs[j] >> 4) | (h1 << 4)) - 16);
                }
            }
            return;
        }
        case gguf::TensorType::Q5_1: {
            const BlockQ5_1* blocks = static_cast<const BlockQ5_1*>(src);
            for (uint64_t b = 0; b < n / 32; ++b) {
                const float d = fp16_to_fp32(blocks[b].d);
                const float m = fp16_to_fp32(blocks[b].m);
                uint32_t qh;
                std::memcpy(&qh, blocks[b].qh, 4);
                for (int j = 0; j < 16; ++j) {
                    const int h0 = (qh >> j) & 1;
                    const int h1 = (qh >> (j + 16)) & 1;
                    dst[b * 32 + j] = d * static_cast<float>((blocks[b].qs[j] & 0x0F) | (h0 << 4)) + m;
                    dst[b * 32 + j + 16] = d * static_cast<float>((blocks[b].qs[j] >> 4) | (h1 << 4)) + m;
                }
            }
            return;
        }
        case gguf::TensorType::Q2_K: {
            const BlockQ2_K* blocks = static_cast<const BlockQ2_K*>(src);
            for (uint64_t b = 0; b < n / 256; ++b) {
                const BlockQ2_K& blk = blocks[b];
                const float dall = fp16_to_fp32(blk.d);
                const float dmin = fp16_to_fp32(blk.dmin);
                const uint8_t* q = blk.qs;
                int is = 0;
                float* out = dst + b * 256;
                for (int nchunk = 0; nchunk < 256; nchunk += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = blk.scales[is++];
                        float dl = dall * static_cast<float>(sc & 0x0Fu);
                        float ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *out++ = dl * static_cast<float>((q[l] >> shift) & 3u) - ml;
                        sc = blk.scales[is++];
                        dl = dall * static_cast<float>(sc & 0x0Fu);
                        ml = dmin * static_cast<float>(sc >> 4);
                        for (int l = 0; l < 16; ++l) *out++ = dl * static_cast<float>((q[l + 16] >> shift) & 3u) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case gguf::TensorType::Q3_K: {
            const BlockQ3_K* blocks = static_cast<const BlockQ3_K*>(src);
            for (uint64_t b = 0; b < n / 256; ++b) {
                const BlockQ3_K& blk = blocks[b];
                uint8_t scales[16];
                unpack_q3_scales(blk.scales, scales);
                const float dall = fp16_to_fp32(blk.d);
                const uint8_t* q = blk.qs;
                const uint8_t* hm = blk.hmask;
                int is = 0;
                uint8_t m = 1;
                float* out = dst + b * 256;
                for (int nchunk = 0; nchunk < 256; nchunk += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        float dl = dall * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & m) ? 0 : 4);
                            *out++ = dl * static_cast<float>(qv);
                        }
                        dl = dall * static_cast<float>(static_cast<int>(scales[is++]) - 32);
                        for (int l = 0; l < 16; ++l) {
                            const int qv = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & m) ? 0 : 4);
                            *out++ = dl * static_cast<float>(qv);
                        }
                        shift += 2;
                        m = static_cast<uint8_t>(m << 1);
                    }
                    q += 32;
                }
            }
            return;
        }
        case gguf::TensorType::Q4_K: {
            const BlockQ4_K* blocks = static_cast<const BlockQ4_K*>(src);
            for (uint64_t b = 0; b < n / 256; ++b) {
                const BlockQ4_K& blk = blocks[b];
                const float d = fp16_to_fp32(blk.d);
                const float dmin = fp16_to_fp32(blk.dmin);
                const uint8_t* q = blk.qs;
                float* out = dst + b * 256;
                int is = 0;
                for (int off = 0; off < 256; off += 64) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(is + 0, blk.scales, sc0, m0);
                    get_scale_min_k4(is + 1, blk.scales, sc1, m1);
                    const float d1 = d * sc0, mn1 = dmin * m0;
                    const float d2 = d * sc1, mn2 = dmin * m1;
                    for (int l = 0; l < 32; ++l) {
                        out[off + l] = d1 * static_cast<float>(q[l] & 0x0F) - mn1;
                        out[off + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - mn2;
                    }
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case gguf::TensorType::Q5_K: {
            const BlockQ5_K* blocks = static_cast<const BlockQ5_K*>(src);
            for (uint64_t b = 0; b < n / 256; ++b) {
                const BlockQ5_K& blk = blocks[b];
                const float d = fp16_to_fp32(blk.d);
                const float dmin = fp16_to_fp32(blk.dmin);
                const uint8_t* ql = blk.qs;
                const uint8_t* qh = blk.qh;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                float* out = dst + b * 256;
                for (int off = 0; off < 256; off += 64) {
                    uint8_t sc0, m0, sc1, m1;
                    get_scale_min_k4(is + 0, blk.scales, sc0, m0);
                    get_scale_min_k4(is + 1, blk.scales, sc1, m1);
                    const float d1 = d * sc0, mn1 = dmin * m0;
                    const float d2 = d * sc1, mn2 = dmin * m1;
                    for (int l = 0; l < 32; ++l) {
                        out[off + l] = d1 * static_cast<float>((ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0)) - mn1;
                        out[off + 32 + l] = d2 * static_cast<float>((ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0)) - mn2;
                    }
                    ql += 32;
                    is += 2;
                    u1 = static_cast<uint8_t>(u1 << 2);
                    u2 = static_cast<uint8_t>(u2 << 2);
                }
            }
            return;
        }
        case gguf::TensorType::Q6_K: {
            const BlockQ6_K* blocks = static_cast<const BlockQ6_K*>(src);
            for (uint64_t b = 0; b < n / 256; ++b) {
                const BlockQ6_K& blk = blocks[b];
                const float d = fp16_to_fp32(blk.d);
                const uint8_t* ql = blk.ql;
                const uint8_t* qh = blk.qh;
                const int8_t* sc = blk.scales;
                float* out = dst + b * 256;
                for (int chunk = 0; chunk < 2; ++chunk) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        const int base = chunk * 128;
                        out[base + l] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                        out[base + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                        out[base + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                        out[base + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                    }
                    ql += 64;
                    qh += 32;
                    sc += 8;
                }
            }
            return;
        }
        default:
            for (uint64_t i = 0; i < n; ++i) dst[i] = 0.0f;
            return;
    }
}

bool matvec(gguf::TensorType type, const void* weights, const float* x, float* y, uint64_t n_out, uint64_t n_in) {
    const DotFn fn = dot_for(type);
    if (!fn) return false;
    const uint64_t rb = row_bytes(type, n_in);
    if (rb == 0) return false;
    const uint8_t* base = static_cast<const uint8_t*>(weights);
    for (uint64_t row = 0; row < n_out; ++row) {
        y[row] = fn(base + row * rb, x, n_in);
    }
    return true;
}

bool matvec_parallel(ThreadPool& pool, gguf::TensorType type, const void* weights, const float* x, float* y,
                     uint64_t n_out, uint64_t n_in) {
    const DotFn fn = dot_for(type);
    if (!fn) return false;
    const uint64_t rb = row_bytes(type, n_in);
    if (rb == 0) return false;
    const uint8_t* base = static_cast<const uint8_t*>(weights);
    if (n_out < 4) return matvec(type, weights, x, y, n_out, n_in);
    // Each participant takes a contiguous slice of rows so the weight stream is
    // sequential (prefetcher friendly) on every core.
    pool.parallel_for(static_cast<int64_t>(n_out), [&](int64_t begin, int64_t end) {
        for (int64_t row = begin; row < end; ++row) {
            y[row] = fn(base + static_cast<uint64_t>(row) * rb, x, n_in);
        }
    });
    return true;
}

float row_dot_scalar(gguf::TensorType type, const void* row, const float* x, uint64_t n_in) {
    const DotFn fn = dot_for(type);
    return fn ? fn(row, x, n_in) : 0.0f;
}

const char* active_kernel_isa() {
#if TN_HAVE_NEON
    return "arm64-neon";
#elif defined(__AVX2__)
    return "x86-64-avx2-scalar-quant";
#else
    return "portable-scalar";
#endif
}

float fast_expf(float x) {
    if (x < -80.0f) return 0.0f;
    if (x > 80.0f) x = 80.0f;
    constexpr float kInvLn2 = 1.44269504f;
    constexpr float kLn2 = 0.69314718f;
    const float kf = std::floor(x * kInvLn2 + 0.5f);
    const int k = static_cast<int>(kf);
    const float r = x - kf * kLn2;
    const float er = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + 0.04166667f * r)));
    const int32_t scale_bits = (k + 127) << 23;
    float pow2k = 1.0f;
    std::memcpy(&pow2k, &scale_bits, sizeof(pow2k));
    return er * pow2k;
}

float fast_siluf(float x) {
    return x / (1.0f + fast_expf(-x));
}

}  // namespace quant
}  // namespace tn
