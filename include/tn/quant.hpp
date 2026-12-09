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

// Scalar reference implementation used to validate the NEON path in tests.
float row_dot_scalar(gguf::TensorType type, const void* row, const float* x, uint64_t n_in);

// Kernel self-identification for diagnostics/benchmarks.
const char* active_kernel_isa();

// Range-reduced polynomial exp(x) and SiLU(x) for ARMv8 hot loops.
float fast_expf(float x);
float fast_siluf(float x);

}  // namespace quant
}  // namespace tn
