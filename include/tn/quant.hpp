// CPU kernels: fp16 conversion, ggml dequantisation and quantised matvec.
//
// Weights stay quantised in memory; activations are fp32. The matvec kernels
// fuse dequantisation with the dot product so quantised weights are streamed
// exactly once (the Cortex-A57 is memory-bandwidth bound long before it is
// FLOP bound).
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>

#include "tn/gguf.hpp"
#include "tn/thread_pool.hpp"

namespace tn {

// IEEE 754 half <-> float. fp16 arithmetic is NOT available on Cortex-A57
// (ARMv8.2-FP16); only these conversions are.
float fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float bf16_to_fp32(uint16_t h);

namespace quant {

uint64_t row_bytes(gguf::TensorType type, uint64_t n_in);
bool type_supported(gguf::TensorType type);

// Full dequantisation of `n` elements (n must be a multiple of the block size).
void dequantize_row(gguf::TensorType type, const void* src, float* dst, uint64_t n);

// y[row] = dot(weight_row, x) for row in [0, n_out).
// Returns false when the type or shape is unsupported.
bool matvec(gguf::TensorType type, const void* weights, const float* x, float* y, uint64_t n_out, uint64_t n_in);

// Same, split across the pool by output rows.
bool matvec_parallel(ThreadPool& pool, gguf::TensorType type, const void* weights, const float* x, float* y,
                     uint64_t n_out, uint64_t n_in);

// Batched projection for prompt prefill: y[t * y_stride + row] = dot(weight_row, x + t * x_stride).
// One weight row is read once and reused across all `n_batch` tokens, then output
// rows are split across the pool. Not a blocked BLAS3 GEMM; it removes repeated
// weight streaming for the common prefill case.
bool matmul_parallel(ThreadPool& pool, gguf::TensorType type, const void* weights, const float* x, float* y,
                     uint64_t n_out, uint64_t n_in, uint64_t n_batch, uint64_t x_stride, uint64_t y_stride);

// Scalar reference implementation used to validate the NEON path in tests.
float row_dot_scalar(gguf::TensorType type, const void* row, const float* x, uint64_t n_in);

// --- Online int8 activation quantisation ----------------------------------
// Activations are quantised once per matvec call into 32-value blocks with one
// fp32 scale each (the llama.cpp Q8_0 x Q8_0 scheme). The weight rows then run
// as integer MACs: `vpadalq_s16`/`vmlal_s16` on ARMv8.0 NEON, plain int32 on
// portable builds. This is the standard quantised-activation path, not a lossy
// shortcut invented here: the error is bounded by one half step per block.
constexpr uint64_t kActivationBlock = 32;
bool supports_int8_activation(gguf::TensorType type);
// Returns n_in / 32, or 0 when n_in is not a multiple of the block size.
uint64_t activation_scale_count(uint64_t n_in);
void quantize_activation_q8_0(const float* x, uint64_t n, int8_t* qx, float* dx);

// Fused int8 x int8 dot against one quantised weight row. `dx` holds n/32 scales.
float dot_q8_0_q8(const void* row, const int8_t* qx, const float* dx, uint64_t n);
float dot_q4_0_q8(const void* row, const int8_t* qx, const float* dx, uint64_t n);
float dot_q4_K_q8(const void* row, const int8_t* qx, const float* dx, uint64_t n);

// Quantises x into (qx, dx) and runs the fused integer matvec across the pool.
// `qx` needs n_in values, `dx` needs activation_scale_count(n_in). Returns false
// for unsupported types or row widths that are not a multiple of 32.
bool matvec_int8_activation(ThreadPool& pool, gguf::TensorType type, const void* weights, const float* x,
                            int8_t* qx, float* dx, float* y, uint64_t n_out, uint64_t n_in);

// --- Fused elementwise kernels --------------------------------------------
// RMSNorm over one activation vector; safe when out == x (qk_norm normalises in place).
void rmsnorm_f32(const float* x, const float* w, float* out, uint32_t n, float eps, bool add_one);
// SwiGLU activation fused with the gate multiply: dst = silu(gate) * up.
void swiglu_f32(const float* gate, const float* up, float* dst, uint32_t n);

// --- Streaming attention softmax ------------------------------------------
// FlashAttention-style running softmax: one pass over the key/value rows, no
// O(context) score array. push() returns the factor that the accumulated
// output vector must be multiplied by before adding the new weighted value.
struct OnlineSoftmaxState {
    float max = -3.4e38f;
    double sum = 0.0;
};
float online_softmax_push(OnlineSoftmaxState& state, float score, float& weight);

// Kernel self-identification for diagnostics/benchmarks.
const char* active_kernel_isa();

// Range-reduced polynomial exp(x) and SiLU(x) for ARMv8 hot loops.
float fast_expf(float x);
float fast_siluf(float x);

}  // namespace quant
}  // namespace tn
