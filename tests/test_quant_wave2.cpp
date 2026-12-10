// Wave 2 CPU kernel tests: online int8 activation quantisation, fused
// RMSNorm/SwiGLU, Q6_K parity and the Horizon thread-pool policy constants.
//
// Every reference below decodes the raw block bytes independently of the
// implementation, so a wrong layout cannot cancel itself out.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#ifdef _WIN32
#include <direct.h>
#else
#include <unistd.h>
#endif

#include "test_framework.hpp"
#include "tiny_model.hpp"
#include "tn/engine.hpp"
#include "tn/fs.hpp"
#include "tn/quant.hpp"
#include "tn/thread_pool.hpp"

using namespace tn;

namespace {

#pragma pack(push, 1)
struct W2Q4_0 {
    uint16_t d;
    uint8_t qs[16];
};
struct W2Q8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct W2Q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct W2Q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(W2Q4_K) == 144, "Q4_K block size mismatch");
static_assert(sizeof(W2Q6_K) == 210, "Q6_K block size mismatch");

void w2_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

std::vector<float> decode_q4_K(const W2Q4_K* blocks, uint64_t n) {
    std::vector<float> out(n);
    for (uint64_t b = 0; b < n / 256; ++b) {
        const W2Q4_K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const float dmin = fp16_to_fp32(blk.dmin);
        float* y = out.data() + b * 256;
        int is = 0;
        const uint8_t* q = blk.qs;
        for (int off = 0; off < 256; off += 64) {
            uint8_t sc0, m0, sc1, m1;
            w2_scale_min_k4(is + 0, blk.scales, sc0, m0);
            w2_scale_min_k4(is + 1, blk.scales, sc1, m1);
            for (int l = 0; l < 32; ++l) {
                y[off + l] = d * static_cast<float>(sc0) * static_cast<float>(q[l] & 0x0F) -
                             dmin * static_cast<float>(m0);
                y[off + 32 + l] = d * static_cast<float>(sc1) * static_cast<float>(q[l] >> 4) -
                                  dmin * static_cast<float>(m1);
            }
            q += 32;
            is += 2;
        }
    }
    return out;
}

std::vector<float> decode_q6_K(const W2Q6_K* blocks, uint64_t n) {
    std::vector<float> out(n);
    for (uint64_t b = 0; b < n / 256; ++b) {
        const W2Q6_K& blk = blocks[b];
        const float d = fp16_to_fp32(blk.d);
        const uint8_t* ql = blk.ql;
        const uint8_t* qh = blk.qh;
        const int8_t* sc = blk.scales;
        float* y = out.data() + b * 256;
        for (int chunk = 0; chunk < 2; ++chunk) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const int base = chunk * 128;
                y[base + l] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[base + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[base + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[base + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
    return out;
}

void fill_q4_K(W2Q4_K* blocks, int count, float d0, float min0) {
    for (int b = 0; b < count; ++b) {
        blocks[b].d = fp32_to_fp16(b == 0 ? d0 : d0 * 0.5f);
        blocks[b].dmin = fp32_to_fp16(b == 0 ? min0 : min0 * 0.25f);
        for (int i = 0; i < 12; ++i) blocks[b].scales[i] = static_cast<uint8_t>((i * 29 + b * 7 + 11) & 0xFFu);
        for (int i = 0; i < 128; ++i) blocks[b].qs[i] = static_cast<uint8_t>((i * 43 + b * 17) & 0xFFu);
    }
}

// Independent int8 reference: dot of raw weights with the reconstructed x.
double ref_dot_q4_K(const W2Q4_K* blocks, const std::vector<float>& x, const int8_t* qx, const float* dx,
                    uint64_t n) {
    const std::vector<float> w = decode_q4_K(blocks, n);
    double acc = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
        acc += static_cast<double>(w[i]) * (dx[i / 32] * static_cast<double>(qx[i]));
    }
    return acc;
}

struct W2Sandbox {
    std::string dir;
    explicit W2Sandbox(const char* tag) {
        dir = std::string("tn_q8_") + tag;
        fs::ensure_dirs(dir);
    }
    ~W2Sandbox() {
        fs::remove_file(fs::join(dir, "model.gguf"));
#ifdef _WIN32
        _rmdir(dir.c_str());
#else
        rmdir(dir.c_str());
#endif
    }
    std::string model() const { return fs::join(dir, "model.gguf"); }
};

}  // namespace

TEST_CASE(quant_int8_activation_error_is_bounded_per_block) {
    constexpr uint64_t kN = 128;
    std::vector<float> x(kN);
    for (uint64_t i = 0; i < kN; ++i) x[i] = 1.7f * std::sin(0.31f * static_cast<float>(i));
    std::vector<int8_t> qx(kN, 0);
    std::vector<float> dx(kN / quant::kActivationBlock, 0.0f);
    CHECK_EQ(quant::activation_scale_count(kN), 4u);
    CHECK_EQ(quant::activation_scale_count(100), 0u);  // not a multiple of 32
    quant::quantize_activation_q8_0(x.data(), kN, qx.data(), dx.data());
    for (uint64_t b = 0; b < kN / quant::kActivationBlock; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[b * 32 + j]));
        CHECK(dx[b] > 0.0f);
        for (int j = 0; j < 32; ++j) {
            const float back = dx[b] * static_cast<float>(qx[b * 32 + j]);
            // Rounding cannot exceed half a quantisation step, plus float slack.
            CHECK(std::fabs(back - x[b * 32 + j]) <= (amax / 127.0f) * 0.51f + 1e-6f);
        }
    }
}

TEST_CASE(quant_int8_q8_dot_matches_reconstructed_reference) {
    W2Q8_0 blocks[4]{};
    for (int b = 0; b < 4; ++b) {
        blocks[b].d = fp32_to_fp16(0.03125f * static_cast<float>(b + 1));
        for (int j = 0; j < 32; ++j) blocks[b].qs[j] = static_cast<int8_t>((j * 13 + b * 41) % 255 - 127);
    }
    std::vector<float> x(128);
    for (int i = 0; i < 128; ++i) x[static_cast<size_t>(i)] = 1.2f * std::cos(0.23f * static_cast<float>(i));
    std::vector<int8_t> qx(128, 0);
    std::vector<float> dx(4, 0.0f);
    quant::quantize_activation_q8_0(x.data(), 128, qx.data(), dx.data());

    double ref = 0.0;
    for (int b = 0; b < 4; ++b) {
        for (int j = 0; j < 32; ++j) {
            const double wv = fp16_to_fp32(blocks[b].d) * static_cast<double>(blocks[b].qs[j]);
            ref += wv * (dx[static_cast<size_t>(b)] * static_cast<double>(qx[static_cast<size_t>(b * 32 + j)]));
        }
    }
    const float got = quant::dot_q8_0_q8(blocks, qx.data(), dx.data(), 128);
    CHECK(std::fabs(static_cast<double>(got) - ref) <= 1e-4 * (1.0 + std::fabs(ref)));

    // Sanity: the int8 path still tracks the exact float dot closely.
    double exact = 0.0;
    for (int b = 0; b < 4; ++b) {
        for (int j = 0; j < 32; ++j) {
            exact += fp16_to_fp32(blocks[b].d) * static_cast<double>(blocks[b].qs[j]) *
                     x[static_cast<size_t>(b * 32 + j)];
        }
    }
    CHECK(std::fabs(static_cast<double>(got) - exact) <= 0.05 * (1.0 + std::fabs(exact)));
}

TEST_CASE(quant_int8_q4_0_dot_matches_reconstructed_reference) {
    W2Q4_0 blocks[2]{};
    for (int b = 0; b < 2; ++b) {
        blocks[b].d = fp32_to_fp16(b == 0 ? 0.0625f : 0.125f);
        for (int j = 0; j < 16; ++j) blocks[b].qs[j] = static_cast<uint8_t>((j * 5 + b * 3) & 0x0F | (((15 - j) & 0x0F) << 4));
    }
    std::vector<float> x(64);
    for (int i = 0; i < 64; ++i) x[static_cast<size_t>(i)] = std::sin(0.41f * static_cast<float>(i)) * 1.5f;
    std::vector<int8_t> qx(64, 0);
    std::vector<float> dx(2, 0.0f);
    quant::quantize_activation_q8_0(x.data(), 64, qx.data(), dx.data());

    double ref = 0.0;
    for (int b = 0; b < 2; ++b) {
        for (int j = 0; j < 16; ++j) {
            const double d = fp16_to_fp32(blocks[b].d);
            const int lo = static_cast<int>(blocks[b].qs[j] & 0x0F) - 8;
            const int hi = static_cast<int>(blocks[b].qs[j] >> 4) - 8;
            ref += d * static_cast<double>(lo) * (dx[static_cast<size_t>(b)] * qx[static_cast<size_t>(b * 32 + j)]);
            ref += d * static_cast<double>(hi) *
                   (dx[static_cast<size_t>(b)] * qx[static_cast<size_t>(b * 32 + 16 + j)]);
        }
    }
    const float got = quant::dot_q4_0_q8(blocks, qx.data(), dx.data(), 64);
    CHECK(std::fabs(static_cast<double>(got) - ref) <= 1e-4 * (1.0 + std::fabs(ref)));
}

TEST_CASE(quant_int8_q4_K_dot_matches_reconstructed_reference) {
    W2Q4_K blocks[2]{};
    fill_q4_K(blocks, 2, 0.5f, 0.25f);
    std::vector<float> x(512);
    for (int i = 0; i < 512; ++i) x[static_cast<size_t>(i)] = std::sin(0.19f * static_cast<float>(i)) * 1.1f;
    std::vector<int8_t> qx(512, 0);
    std::vector<float> dx(16, 0.0f);
    quant::quantize_activation_q8_0(x.data(), 512, qx.data(), dx.data());

    const double ref = ref_dot_q4_K(blocks, x, qx.data(), dx.data(), 512);
    const float got = quant::dot_q4_K_q8(blocks, qx.data(), dx.data(), 512);
    CHECK(std::fabs(static_cast<double>(got) - ref) <= 1e-4 * (1.0 + std::fabs(ref)));
}

TEST_CASE(quant_int8_matvec_dispatches_and_rejects_unaligned_rows) {
    W2Q4_K blocks[2]{};
    fill_q4_K(blocks, 2, 0.5f, 0.25f);
    CHECK(quant::supports_int8_activation(gguf::TensorType::Q4_K));
    CHECK(quant::supports_int8_activation(gguf::TensorType::Q4_0));
    CHECK(quant::supports_int8_activation(gguf::TensorType::Q8_0));
    CHECK(!quant::supports_int8_activation(gguf::TensorType::Q5_K));
    CHECK(!quant::supports_int8_activation(gguf::TensorType::F32));

    std::vector<float> x(512);
    for (int i = 0; i < 512; ++i) x[static_cast<size_t>(i)] = std::cos(0.13f * static_cast<float>(i));

    ThreadPool pool(1);
    std::vector<int8_t> qx(512, 0);
    std::vector<float> dx(16, 0.0f);
    float y = 0.0f;
    CHECK(quant::matvec_int8_activation(pool, gguf::TensorType::Q4_K, blocks, x.data(), qx.data(), dx.data(), &y,
                                        1, 512));
    // Sanity only: int8 activations stay within a few percent of the fp32 dot.
    const double exact = quant::row_dot_scalar(gguf::TensorType::Q4_K, blocks, x.data(), 512);
    CHECK(std::fabs(static_cast<double>(y) - exact) <= 0.03 * (1.0 + std::fabs(exact)));

    // 256-element rows are a multiple of the 32-value activation block.
    CHECK(quant::matvec_int8_activation(pool, gguf::TensorType::Q4_K, blocks, x.data(), qx.data(), dx.data(), &y,
                                        1, 256));
    // 16-element rows are not, and unknown types must be refused.
    CHECK(!quant::matvec_int8_activation(pool, gguf::TensorType::Q4_K, blocks, x.data(), qx.data(), dx.data(), &y,
                                         1, 16));
    CHECK(!quant::matvec_int8_activation(pool, gguf::TensorType::F32, blocks, x.data(), qx.data(), dx.data(), &y, 1,
                                         512));
}

TEST_CASE(quant_int8_matvec_parallel_matches_single_thread) {
    // 8 independent rows of Q4_K weights: 8 * 144 bytes.
    std::vector<W2Q4_K> rows(8);
    fill_q4_K(rows.data(), 8, 0.375f, 0.125f);
    std::vector<float> x(256);
    for (int i = 0; i < 256; ++i) x[static_cast<size_t>(i)] = std::sin(0.27f * static_cast<float>(i));
    std::vector<int8_t> qx(256, 0);
    std::vector<float> dx(8, 0.0f);

    ThreadPool serial(1);
    ThreadPool parallel(4);
    std::vector<float> a(8, 0.0f), b(8, 0.0f);
    CHECK(quant::matvec_int8_activation(serial, gguf::TensorType::Q4_K, rows.data(), x.data(), qx.data(), dx.data(),
                                        a.data(), 8, 256));
    CHECK(quant::matvec_int8_activation(parallel, gguf::TensorType::Q4_K, rows.data(), x.data(), qx.data(),
                                        dx.data(), b.data(), 8, 256));
    for (size_t i = 0; i < 8; ++i) CHECK_EQ(a[i], b[i]);
}

TEST_CASE(quant_rmsnorm_fused_matches_reference) {
    constexpr uint32_t kN = 48;
    std::vector<float> x(kN), w(kN), out(kN, 0.0f);
    for (uint32_t i = 0; i < kN; ++i) {
        x[i] = 0.8f * std::sin(0.37f * static_cast<float>(i) + 0.2f);
        w[i] = 0.9f + 0.1f * std::cos(0.11f * static_cast<float>(i));
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < kN; ++i) sum += static_cast<double>(x[i]) * x[i];
    const float scale = static_cast<float>(1.0 / std::sqrt(sum / kN + 1e-5));
    quant::rmsnorm_f32(x.data(), w.data(), out.data(), kN, 1e-5f, false);
    for (uint32_t i = 0; i < kN; ++i) {
        CHECK(std::fabs(out[i] - x[i] * scale * w[i]) <= 1e-6f * (1.0f + std::fabs(x[i])));
    }
    quant::rmsnorm_f32(x.data(), w.data(), out.data(), kN, 1e-5f, true);
    for (uint32_t i = 0; i < kN; ++i) {
        CHECK(std::fabs(out[i] - x[i] * scale * (1.0f + w[i])) <= 1e-6f * (1.0f + std::fabs(x[i])));
    }
    // In-place (out == x) must be safe; the engine normalises in place for qk_norm.
    std::vector<float> xinplace = x;
    quant::rmsnorm_f32(xinplace.data(), w.data(), xinplace.data(), kN, 1e-5f, false);
    for (uint32_t i = 0; i < kN; ++i) {
        CHECK(std::fabs(xinplace[i] - x[i] * scale * w[i]) <= 1e-6f * (1.0f + std::fabs(x[i])));
    }
}

TEST_CASE(quant_swiglu_fused_matches_reference) {
    constexpr uint32_t kN = 40;
    std::vector<float> gate(kN), up(kN), dst(kN, 0.0f);
    for (uint32_t i = 0; i < kN; ++i) {
        gate[i] = 2.4f * std::sin(0.29f * static_cast<float>(i)) - 0.3f;
        up[i] = 1.3f * std::cos(0.17f * static_cast<float>(i));
    }
    quant::swiglu_f32(gate.data(), up.data(), dst.data(), kN);
    for (uint32_t i = 0; i < kN; ++i) {
        const double silu = static_cast<double>(gate[i]) / (1.0 + std::exp(-static_cast<double>(gate[i])));
        const double want = silu * up[i];
        CHECK(std::fabs(static_cast<double>(dst[i]) - want) <= 1e-5 * (1.0 + std::fabs(want)));
    }
}

TEST_CASE(quant_online_softmax_matches_two_pass_reference) {
    constexpr uint32_t kN = 64;
    std::vector<float> x(kN);
    for (uint32_t i = 0; i < kN; ++i) x[i] = 7.5f * std::sin(0.43f * static_cast<float>(i) + 0.2f);
    float maxv = x[0];
    for (uint32_t i = 1; i < kN; ++i) maxv = std::max(maxv, x[i]);
    double sum = 0.0;
    std::vector<double> want(kN);
    for (uint32_t i = 0; i < kN; ++i) {
        want[i] = std::exp(static_cast<double>(x[i] - maxv));
        sum += want[i];
    }

    quant::OnlineSoftmaxState state;
    double got_sum = 0.0;
    double weighted = 0.0;
    for (uint32_t i = 0; i < kN; ++i) {
        float w = 0.0f;
        const float corr = quant::online_softmax_push(state, x[i], w);
        weighted = weighted * corr + static_cast<double>(w) * x[i];
        got_sum = state.sum;
    }
    CHECK(got_sum > 0.0);
    const double ref_weighted = [&] {
        double acc = 0.0;
        for (uint32_t i = 0; i < kN; ++i) acc += want[i] * x[i];
        return acc / sum;
    }();
    CHECK(std::fabs(weighted / got_sum - ref_weighted) <= 1e-5 * (1.0 + std::fabs(ref_weighted)));

    // Large logits must not overflow: the running max rescales the accumulator.
    quant::OnlineSoftmaxState stable;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    quant::online_softmax_push(stable, 1000.0f, w0);
    quant::online_softmax_push(stable, 1001.0f, w1);
    quant::online_softmax_push(stable, 999.0f, w2);
    CHECK(std::isfinite(stable.sum));
    CHECK(stable.sum > 1.0);
}

TEST_CASE(quant_matmul_batch_matches_individual_matvec) {
    constexpr uint64_t kRows = 8;
    constexpr uint64_t kCols = 256;
    constexpr uint64_t kBatch = 5;
    std::vector<W2Q4_K> rows(kRows);
    fill_q4_K(rows.data(), static_cast<int>(kRows), 0.375f, 0.125f);
    std::vector<float> x(kBatch * kCols);
    for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.21f * static_cast<float>(i)) * 1.3f;
    std::vector<float> y(kBatch * kRows, 0.0f);
    ThreadPool pool(2);
    CHECK(quant::matmul_parallel(pool, gguf::TensorType::Q4_K, rows.data(), x.data(), y.data(), kRows, kCols,
                                 kBatch, kCols, kRows));
    const uint64_t rb = quant::row_bytes(gguf::TensorType::Q4_K, kCols);
    CHECK_EQ(rb, 144u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(rows.data());
    for (uint64_t t = 0; t < kBatch; ++t) {
        for (uint64_t row = 0; row < kRows; ++row) {
            const float want = quant::row_dot_scalar(gguf::TensorType::Q4_K, base + row * rb, x.data() + t * kCols,
                                                     kCols);
            CHECK_EQ(y[t * kRows + row], want);
        }
    }
    // A stride shorter than a row must be refused instead of reading out of bounds.
    CHECK(!quant::matmul_parallel(pool, gguf::TensorType::Q4_K, rows.data(), x.data(), y.data(), kRows, kCols,
                                  kBatch, kCols - 1, kRows));
}

TEST_CASE(quant_q6_K_dequant_and_matvec_match_reference) {
    W2Q6_K blocks[2]{};
    for (int b = 0; b < 2; ++b) {
        blocks[b].d = fp32_to_fp16(b == 0 ? 0.0625f : -0.03125f);
        for (int i = 0; i < 16; ++i) blocks[b].scales[i] = static_cast<int8_t>((i * 7 + b * 3) % 41 - 20);
        for (int i = 0; i < 64; ++i) blocks[b].qh[i] = static_cast<uint8_t>((i * 37 + b * 13) & 0xFFu);
        for (int i = 0; i < 128; ++i) blocks[b].ql[i] = static_cast<uint8_t>((i * 53 + b * 29) & 0xFFu);
    }
    const std::vector<float> ref = decode_q6_K(blocks, 512);
    std::vector<float> got(512, 0.0f);
    quant::dequantize_row(gguf::TensorType::Q6_K, blocks, got.data(), 512);
    for (size_t i = 0; i < 512; ++i) CHECK(std::fabs(got[i] - ref[i]) < 1e-6f);

    std::vector<float> x(512);
    for (size_t i = 0; i < 512; ++i) x[i] = std::sin(0.15f * static_cast<float>(i)) * 0.9f;
    double dot_ref = 0.0;
    for (size_t i = 0; i < 512; ++i) dot_ref += static_cast<double>(ref[i]) * x[i];
    const float y = quant::row_dot_scalar(gguf::TensorType::Q6_K, blocks, x.data(), 512);
    CHECK(std::fabs(static_cast<double>(y) - dot_ref) <= 1e-3 * (1.0 + std::fabs(dot_ref)));
}

TEST_CASE(thread_pool_horizon_stack_and_core_policy) {
    // The audit requirement is a 256 KiB stack for recursive parsers and HTTP
    // workers. The core placement moved to tn/cpu_plan.hpp: compute workers
    // take the fast cores the OS allows, helper workers take the slow ones.
    CHECK_EQ(ThreadPool::kWorkerStackBytes, 256u * 1024u);
    ThreadPool pool(3);
    CHECK(pool.concurrency() <= 3u);
    std::vector<int> hits(64, 0);
    pool.parallel_for(64, [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) hits[static_cast<size_t>(i)] = 1;
    });
    int total = 0;
    for (int h : hits) total += h;
    CHECK_EQ(total, 64);
}

TEST_CASE(engine_batched_prefill_matches_token_serial) {
    W2Sandbox sandbox("prefill");
    CHECK(tn_test::write_tiny_model(sandbox.model(), "llama", false, 8, 32, 32, 4, true));
    const std::vector<int32_t> prompt = {11, 7, 3, 19, 2, 5, 13};

    Engine::Options serial;
    serial.n_threads = 2;
    serial.prefill_batch = 1;
    auto a = Engine::load(sandbox.model(), serial, nullptr);
    CHECK(a.ok());
    if (!a.ok()) return;
    auto logits_a = (*a)->logits_for(prompt);
    CHECK(logits_a.ok());
    if (!logits_a.ok()) return;

    Engine::Options tiled;
    tiled.n_threads = 2;
    tiled.prefill_batch = 4;
    auto b = Engine::load(sandbox.model(), tiled, nullptr);
    CHECK(b.ok());
    if (!b.ok()) return;
    auto logits_b = (*b)->logits_for(prompt);
    CHECK(logits_b.ok());
    if (!logits_b.ok()) return;
    CHECK_EQ(logits_a->size(), logits_b->size());
    for (size_t i = 0; i < logits_a->size(); ++i) {
        CHECK(std::fabs((*logits_a)[i] - (*logits_b)[i]) <= 1e-6f * (1.0f + std::fabs((*logits_a)[i])));
    }
}

TEST_CASE(engine_token_loop_allocates_no_scratch) {
    W2Sandbox sandbox("noalloc");
    CHECK(tn_test::write_tiny_model(sandbox.model(), "llama", false, 8, 32, 32, 4, true));
    Engine::Options opts;
    opts.n_threads = 2;
    opts.prefill_batch = 1;
    auto e = Engine::load(sandbox.model(), opts, nullptr);
    CHECK(e.ok());
    if (!e.ok()) return;
    GenerationParams params;
    params.max_tokens = 2;
    params.temperature = 0.0f;  // greedy: keeps sampling deterministic and allocation-free
    auto stats = (*e)->generate_ids({1, 2, 3, 4}, params, nullptr);
    CHECK(stats.ok());
    CHECK_EQ((*e)->hot_path_allocations(), 0u);
}

TEST_CASE(engine_int8_activations_q8_model_matches_float_path) {
    W2Sandbox sandbox("engine");
    // 32-wide embeddings/FFN so every Q8_0 row is a multiple of the 32-value block.
    CHECK(tn_test::write_tiny_model(sandbox.model(), "llama", false, 8, 32, 32, 4, true));

    Engine::Options fp32_acts;
    fp32_acts.n_threads = 2;
    auto a = Engine::load(sandbox.model(), fp32_acts, nullptr);
    CHECK(a.ok());
    if (!a.ok()) return;
    auto logits_a_result = (*a)->logits_for({1, 2, 3, 4, 5});
    CHECK(logits_a_result.ok());
    if (!logits_a_result.ok()) return;
    const std::vector<float> logits_a = *logits_a_result;
    CHECK_EQ(logits_a.size(), 256u);
    CHECK_EQ((*a)->int8_matvec_calls(), 0u);

    Engine::Options int8_acts;
    int8_acts.n_threads = 2;
    int8_acts.int8_activations = true;
    auto b = Engine::load(sandbox.model(), int8_acts, nullptr);
    CHECK(b.ok());
    if (!b.ok()) return;
    auto logits_b_result = (*b)->logits_for({1, 2, 3, 4, 5});
    CHECK(logits_b_result.ok());
    if (!logits_b_result.ok()) return;
    const std::vector<float> logits_b = *logits_b_result;
    CHECK_EQ(logits_b.size(), 256u);
    CHECK((*b)->int8_matvec_calls() > 0u);

    if (logits_a.size() != logits_b.size() || logits_a.empty()) return;
    size_t argmax_a = 0, argmax_b = 0;
    double scale = 1.0;
    for (size_t i = 0; i < logits_a.size(); ++i) {
        scale = std::max(scale, static_cast<double>(std::fabs(logits_a[i])));
        if (logits_a[i] > logits_a[argmax_a]) argmax_a = i;
        if (logits_b[i] > logits_b[argmax_b]) argmax_b = i;
    }
    CHECK_EQ(argmax_a, argmax_b);
    for (size_t i = 0; i < logits_a.size(); ++i) {
        CHECK(std::fabs(static_cast<double>(logits_a[i]) - logits_b[i]) <= 0.02 * scale);
    }
}
