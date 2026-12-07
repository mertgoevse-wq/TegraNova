# GPU Operator Matrix — TegraNova AI Studio

Status of every inference operator TegraNova needs, per backend.
Hardware target: Nintendo Switch V1 (Erista, HAC-001), Tegra X1 T210, GM20B Maxwell,
4 × Cortex-A57, 4 GB shared LPDDR4.

**This document is deliberately conservative.** No GPU kernel in this repository has ever been
executed on a Switch. No GPU benchmark number exists. Where a status says `NOT_IMPLEMENTED` or
`BLOCKED`, that is the literal truth of the current tree, not a roadmap promise.

## Status vocabulary

| Status | Meaning |
|---|---|
| `IMPLEMENTED` | Code exists and compiles into the backend; exercised on the host. |
| `HOST_VERIFIED` | Implemented **and** validated by a committed test in `tests/` or by the end-to-end llama.cpp parity run. Currently F16/BF16/Q4_0/Q4_1/Q5_1/Q8_0 meet this bar (`tests/test_quant.cpp`); everything else is `IMPLEMENTED` at most. |
| `EXPERIMENTAL` | Code exists but is incomplete, unvalidated, or known to be numerically imprecise. Must not be advertised as working. |
| `NOT_IMPLEMENTED` | No code. Planned or simply absent. |
| `BLOCKED` | Blocked by an external constraint (missing driver, missing toolchain, platform restriction) that TegraNova cannot fix by writing code. |
| `UNSUPPORTED` | Deliberately out of scope for this backend, with a stated reason. |

Evidence levels used across the project: `RESEARCHED` < `IMPLEMENTED` < `HOST_TESTED` <
`CROSS_COMPILED` < `HARDWARE_TESTED` < `VERIFIED`. A status of `HOST_VERIFIED` above implies
`HOST_TESTED`. Nothing in this file is above `HOST_TESTED`.

**Read the "Numerical validation method" column as the method that would prove the row, not as
proof that such a test exists.** Rows marked `IMPLEMENTED` are exercised indirectly by real model
inference (coherent output, end-to-end token parity for Q8_0) but have no dedicated unit test yet.
Only `tests/test_quant.cpp`, `tests/test_core.cpp` and the llama.cpp parity run are evidence today.

## Matrix

`CPU` = `src/backends/cpu` + `src/engines/llm` (portable C++17, NEON paths for the hot fp32/f16/Q8_0
kernels, scalar paths for the K-quants).
`Vulkan/NVK` = the proposed path through Mesa's NVK driver on Horizon (research only).
`deko3d` = native Maxwell compute through devkitPro's deko3d.

Per-operator unit tests are being added under `tests/` as the engine matures. Where a row has no
dedicated unit test yet, its evidence is the end-to-end parity run: SmolLM2-135M-Instruct-Q8_0 at
`temperature=0` produces the same token sequence as llama.cpp, which exercises embedding lookup,
RMSNorm, RoPE, GQA attention, KV append, the quantised matvecs, SiLU, output projection and greedy
sampling in one chain. That is strong integration evidence, not a substitute for the reference
tests described in the verification protocol.

| Operator | CPU backend | Vulkan/NVK | deko3d | Numerical validation method | Notes |
|---|---|---|---|---|---|
| Buffer copy / fill | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Byte-exact comparison of a canvas with a `memcpy`/`memset` reference over 1 B…16 MiB, sentinel patterns, unaligned offsets | CPU uses `std::memcpy`/`std::fill` in the forward pass and in the KV-cache append. GPU copy/fill is the first kernel any backend needs, and it is the cheapest way to validate queue submission, fence timing and buffer binding before touching numerics. |
| Elementwise add (residual) | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | `y = a + b` compared with a double-precision loop; lengths 1…1 Mi, including non-multiple-of-4 tails | Used twice per layer (attention output and FFN output residuals). A GPU version must handle tails without reading past the buffer. |
| Elementwise multiply (SwiGLU gate) | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | `silu(g) * u` vs. double reference; NaN/Inf propagation checks | Fused in CPU code as `ff_[i] = silu(gate_[i]) * up_[i]`. |
| Dequantise F32 | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Identity copy vs. `memcpy`, size sweep | Trivial; exists as the reference path for quantised types. |
| Dequantise F16 | `HOST_VERIFIED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Exhaustive: all 63 488 non-NaN half values convert to fp32 and back to the identical bit pattern; Inf/NaN/subnormal/±0 spot checks (`test_quant.cpp`) | CPU conversion is exact by construction; Cortex-A57 has **conversion only** (ARMv8-A), no FP16 arithmetic. |
| Dequantise BF16 | `HOST_VERIFIED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Known-value checks (1.0, -2.0, 0.0, +Inf) in `test_quant.cpp`; the implementation is a bit shift, so the domain is covered by construction | |
| Dequantise Q4_0 | `HOST_VERIFIED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Two synthetic blocks with known scales: every element checked against the ggml nibble order (0–15 low, 16–31 high, -8 offset) and fused dot vs. fp64 (`test_quant.cpp`) | Layout bug found and fixed during development; the half-ordering is now a unit test. |
| Dequantise Q4_1 | `HOST_VERIFIED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Two synthetic blocks: every element checked against `d*q + m`, low/high nibble order and fused dot vs an independent raw-block reference (`test_quant.cpp`) | |
| Dequantise Q5_0 | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | High-bit extraction from `qh` bit *j* / *j+16*; real-model validation: SmolLM2-135M Q4_K_M uses Q5_0 for 166 tensors and generated coherent text | No dedicated unit test yet. |
| Dequantise Q5_1 | `HOST_VERIFIED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Synthetic block with known `qh` bits: dequant and fused dot checked against a raw-bit reference (`test_quant.cpp`) | |
| Dequantise Q8_0 | `HOST_VERIFIED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Synthetic-block dequant and fused-dot checks vs. fp64 (`test_quant.cpp`), **plus** end-to-end parity: identical greedy tokens to llama.cpp on SmolLM2-135M-Instruct-Q8_0 | Token IDs for the probe prompt are also identical to `llama-tokenize`. |
| Dequantise Q4_K | `IMPLEMENTED` (host-tested), parity pending | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Fused dot vs. fp64 dequantise-then-dot on synthetic blocks; real model generates coherent text | Exact token-level parity against llama.cpp on the *same* Q4_K_M file has not been run yet; until it is, this row is not `HOST_VERIFIED`. |
| Dequantise Q6_K | `IMPLEMENTED` (host-tested), parity pending | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Same as Q4_K | Used by SmolLM2 Q4_K_M for `ffn_down`. |
| Dequantise Q2_K / Q3_K / Q5_K / Q8_K | `UNSUPPORTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | — | Rejected at load with a clear message; re-quantise to Q8_0/Q4_K_M/Q6_K. |
| Dequantise IQ* (i-quants) | `UNSUPPORTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | — | Grid/lookup-table codecs are a large, separate porting effort; not attempted. |
| Matvec (GEMV, batch 1) | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Every row vs. fp64 reference dot; shape sweep 32…49 152 outputs; determinism across thread counts | The dominant cost of generation. CPU fuses dequant with the dot so each weight byte is streamed once. Multi-threaded by contiguous row ranges; output is bit-identical for 1, 2, 4, 12 threads on the host. |
| Matmul (GEMM, batch > 1) | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Would be validated as `k` rank-1 updates against the GEMV result | Prefill currently runs token-by-token GEMV, so prefill throughput ≈ generation throughput. A batched GEMM is the single biggest CPU optimisation left. |
| RMSNorm | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | vs. fp64 reference including epsilon and weight multiply; all-equal, all-zero, huge-value inputs | `LayerNorm` (mean-subtracted) is **not** implemented; Gemma-style variants are therefore out of scope. |
| LayerNorm | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | — | Required by none of the supported architectures today. |
| Softmax (in place, streaming) | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Sum-to-1 within 1e-6, monotonicity, large-magnitude stability (max-subtraction) | Reused for attention and sampling. |
| SiLU | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | vs. `x/(1+exp(-x))` in double over −40…40 | |
| GELU | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | — | Not needed by llama/Qwen families; required for Gemma/Phi. |
| RoPE (standard) | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Rotation orthogonality, position-0 identity, parity with llama.cpp output tokens | Implemented with a precomputed inverse-frequency table. |
| RoPE (llama3 frequency correction) | `IMPLEMENTED` (host-tested), parity pending | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Same method, plus a metadata-driven test with `rope.scaling.type=llama3` | Needed for Llama-3.2-1B. |
| RoPE (yarn/other) | `UNSUPPORTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | — | Loader warns and falls back to unscaled frequencies rather than silently producing wrong output. |
| Embedding lookup | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Row dequantise vs. fp64, first/last row, out-of-range rejection | Quantised embeddings are dequantised per row. |
| Attention, decode (1 token, KV cache) | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | vs. fp64 reference over 1…2 048 cached positions including GQA head mapping | fp32 KV cache, layout `[layer][position][kv_head][head_dim]`. |
| Attention, prefill (many tokens) | `IMPLEMENTED` (token-serial) | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Same reference, applied per token | No causal-masked batched kernel yet; correctness is fine, prefill speed is not. |
| KV-cache append | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Byte-exact vs. reference layout; wrap/overflow rejected | |
| Sampling: greedy / argmax | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Tie-breaking, repeat-penalty interaction, parity with llama.cpp at `temperature=0` | Token-identical to llama-server for the probe prompt. |
| Sampling: top-k / top-p / min-p / temperature | `IMPLEMENTED` (statistical tests) | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Fixed-seed distribution checks, determinism per seed, probability-mass bounds | Distribution tests are statistical, so this row is `IMPLEMENTED`, not `HOST_VERIFIED`. |
| Repetition penalty | `IMPLEMENTED` | `NOT_IMPLEMENTED` | `NOT_IMPLEMENTED` | Direction semantics (divide positives, multiply negatives) | |

## Why the GPU columns are empty

### Vulkan through Mesa / NVK — `BLOCKED` on a usable driver

The research targets are `danfromtico/mesa-switch`, `jhuz0/nvk-switch` and
`HayatoG/switch-nvk` (see `THIRD_PARTY_NOTICES.md` and `HARDWARE_RESEARCH.md`). What would have to be true before a single
ggml Vulkan kernel could run on hardware:

1. A Vulkan **loader and ICD** that Horizon's homebrew environment can open (`libvulkan.so` plus a
   device driver implementing `vkCreateInstance`/`vkCreateDevice` in-process).
2. A **compute-capable queue** with storage buffers (`VK_DESCRIPTOR_TYPE_STORAGE_BUFFER`),
   `VK_KHR_storage_buffer_storage_class`, and working `vkCmdDispatch` — not just the graphics path
   needed to present a swapchain.
3. Correct **memory allocation/coherency** for buffers shared with the CPU (`HOST_VISIBLE` +
   `HOST_COHERENT` or explicit flush/invalidate), because Tegra X1 has one unified DRAM pool and no
   discrete VRAM.
4. **Shader compilation to Maxwell SASS**. NVK emits code through NAK; on Horizon there is no
   `nouveau` kernel module, no GPU MMU driver bound to the homebrew process, and no
   `VK_KHR_pipeline_executable`-style shader cache prepared offline. Getting from SPIR-V to a
   submitted compute shader therefore needs a working kernel-mode interface, not just a userspace
   ICD.
5. **Subgroup and feature guarantees**: 32-wide subgroups, `shaderInt64`, `shaderFloat16`, storage
   buffer alignment (ggml assumes 16-byte alignment), and timestamp queries for profiling. All of
   these must be queried and honoured; ggml's Vulkan backend currently assumes a desktop-class
   device and has many hard-coded limits.

None of these five conditions is satisfied in this tree: there is **no Vulkan backend
implementation at all** in `src/backends/` today. The runtime's backend probe must report the path
unavailable for exactly these reasons, and every Vulkan row above stays `NOT_IMPLEMENTED` until a
real device object can be created on hardware.

### Native deko3d compute — `NOT_IMPLEMENTED`, but technically the most plausible route

deko3d **does** expose compute. From the deko3d headers and Primer:

- a compute program is a `DkShader` created with stage `DkStage_Compute` and bound alone with
  `dkCmdBufBindShaders(cmd, DkStageFlag_Compute, ...)`; graphics and compute shaders cannot be
  bound in the same call;
- work is launched with `dkCmdBufDispatchCompute(numGroupsX, numGroupsY, numGroupsZ)` or
  `dkCmdBufDispatchComputeIndirect`;
- the queue must be created with `DkQueueFlags_Compute` (enabled by default in
  `dkQueueMakerDefaults`), and `DkQueueMaker::maxConcurrentComputeJobs` caps concurrency;
- resources are bound as uniform buffers, **storage buffers** (`DkStageFlag`-scoped SSBO bindings),
  images and samplers, with explicit GLSL `layout(binding = N)`;
- within a workgroup, `barrier()`/shared memory work as in GLSL compute; across dispatches,
  deko3d's barriers (`dkCmdBufBarrier`) order memory.

The hard constraint is the shader path: **deko3d accepts only native Maxwell SASS wrapped in
DKSH, and there is no runtime compiler on the console.** The tool is `uam` (devkitPro, based on
Mesa's GLSL frontend and nouveau's `nv50_ir`), a *PC-side* compiler invoked at build time:

```
uam -s comp -o kernels/matvec_q4k.dksh kernels/matvec_q4k.comp.glsl
```

Consequences for TegraNova:

1. Every compute kernel must be written as GLSL 4.60 with explicit bindings and precompiled for
   GM20B. There is no SPIR-V input and no JIT, so kernel variants (block size, quant type, tile
   shape) are chosen at build time, not at runtime.
2. uam exposes 16 UBOs, 16 SSBOs, 32 combined image+sampler bindings and 8 images per stage; on the
   **compute** stage only UBO bindings 0–5 are native and 6–15 are emulated as SSBOs. A ggml-style
   backend that wants many small buffers must pack them into a few large SSBOs.
3. Maxwell limits on GM20B (SM 5.2, 2 SMs, 256 CUDA cores): up to 1 024 threads per workgroup,
   64 KB of shared memory per SM (architecturally 48 KB per block by default), 32 registers per
   thread in the common configuration — meaning a 1 024-thread block with 32 registers already
   fills one SM. Tiling and register pressure, not FLOPs, decide whether a matvec kernel beats the
   CPU on a 4 GB shared-memory console.
4. deko3d has no concept of a "pipeline" or descriptor set; every dispatch re-binds shader and
   buffers. Kernel launch overhead is therefore a real cost at ggml's granularity (hundreds of
   small ops per token), and batching several ops into one dispatch is mandatory for a win.
5. Synchronisation is explicit: buffers written by compute must be made visible to the CPU with a
   fence + cache invalidate (deko3d's `dkFenceWait`/`dkQueueSubmit` semantics), because CPU and GPU
   share DRAM.

### Why CUDA is not available despite 256 CUDA cores

The CUDA cores are the *execution units* of the Maxwell SM; "CUDA" as an API requires the NVIDIA
CUDA driver stack (`libcuda`, `nvrm`, the `nvhost`/`nvmap` kernel interfaces, PTX JIT or `nvcc`
cubin loading). Horizon OS ships none of that to homebrew processes, Atmosphère does not provide a
CUDA driver, and shipping one would require leaked or proprietary components that this project
will not use. The presence of the hardware units says nothing about the availability of the API.
deko3d reaches the same units through a documented homebrew path; CUDA does not.

## Performance ceiling (for planning only, no measurements)

These are *paper* ceilings used to bound expectations. They are not benchmarks and must never be
reported as achieved throughput.

| Quantity | Value | Arithmetic | Source |
|---|---|---|---|
| DRAM peak bandwidth | 25.6 GB/s | 64-bit bus × 1 600 MT/s × 2 (DDR) = 25.6 GB/s | Tegra X1 data sheet, LPDDR4 4×16-bit |
| Realistic achievable DRAM | 10–16 GB/s (ESTIMATE) | 40–65 % of peak, shared with display/GPU | typical mobile SoC efficiency; must be measured |
| GPU FP32 peak, docked | ~393 GFLOPS (ESTIMATE) | 256 cores × 2 FLOP × 768 MHz | 768 MHz is the common docked GPU clock |
| GPU FP32 peak, handheld | ~157 GFLOPS (ESTIMATE) | 256 × 2 × 307.2 MHz | stock handheld clock |
| GPU FP16 peak, docked | ~786 GFLOPS (ESTIMATE) | GM20B executes packed FP16 at 2× rate | Tegra X1 whitepaper footnotes |
| CPU FP32 peak, 4 × A57 @ 1.02 GHz | ~32.6 GFLOPS (ESTIMATE) | 4 cores × 8 FLOP/cycle (2× 128-bit FMA) × 1.02 GHz | stock Switch CPU clock |
| CPU FP16 arithmetic | **none** | Cortex-A57 is ARMv8-A: no ARMv8.2-FP16 arithmetic, conversion only | ARM architecture reference |

A single 135 M-parameter model in Q4_K_M reads ≈ 105 MB of weights per generated token
(`LOCAL_MEASURED`: `SmolLM2-135M-Instruct-Q4_K_M.gguf` = 105 454 432 B). At 12 GB/s that is a
memory-bound ceiling of ~114 tok/s; at 5 GFLOP/s of *achievable* CPU compute the same token costs
2 × 135 M = 270 MFLOP → ~18 tok/s compute-bound ceiling. The CPU is therefore the limiter for small
models, which is exactly where an offload to the GPU could pay off — if and when a kernel path
exists.

## Verification protocol (applies to every GPU operator)

A GPU operator is only accepted when it passes all of the following, in order.

1. **Reference implementation.** The operator is first written as a straightforward fp64 CPU
   reference in `tests/`, independent of the optimised CPU kernel. Reference inputs are generated
   from a fixed seed so failures are reproducible.
2. **Test vectors.** Two sets: (a) synthetic shapes and edge cases (lengths 1, 7, 31, 32, 33, 255,
   256, 257, 1 023, non-multiples of the workgroup size, zero and near-overflow magnitudes);
   (b) real shapes taken from SmolLM2-135M (`n_embd=576`, `n_head=9`, `n_head_kv=3`, `head_dim=64`,
   `n_ff=1536`, `vocab=49152`) and Qwen2.5-0.5B.
3. **Tolerance policy.** fp32 operators: max absolute error ≤ 1e-4 and max relative error ≤ 1e-4
   against fp64. fp16 operators: ≤ 1e-3 absolute, ≤ 5e-3 relative, with the fraction of elements
   exceeding tolerance reported (must be 0). Quantised matvec: compared against
   dequantise-then-fp64-dot, same tolerances as fp32, plus a bit-exactness test for pure
   copy/fill/append kernels. Reduced-precision attention must additionally be checked for
   monotonic softmax and for finite outputs on saturated inputs.
4. **Determinism.** Each kernel is run twice with identical inputs and must produce identical
   bytes (bitwise) unless it uses atomics, in which case the tolerance test is repeated 20 times
   and the distribution of errors reported.
5. **Per-operator evidence ceilings.** A kernel cannot be reported above `HOST_TESTED` until it has
   run on a physical Switch, with the diagnostic JSON from `TegraNovaDiag.nro` attached to the
   record. `HARDWARE_TESTED` requires: exact device and Atmosphère version, backend, model file
   hash, quantisation, context size, thread count, clock configuration, peak memory, wall time,
   and the numerical comparison result. `VERIFIED` additionally requires a full end-to-end
   generation whose output matches the CPU reference token-for-token.
6. **No fake acceleration.** The runtime advertises a backend only if `backend::is_available()`
   returns true after a real device/capability probe. Benchmark screens must show the backend that
   actually executed the work; a stub that returns `UNSUPPORTED` may never be selectable.
7. **Failure reporting.** A kernel that fails validation is recorded in `TEST_REPORT.md` with the
   failing shape, the observed error, the tolerance violated, and the operator left disabled in the
   runtime backend table.

## Current backend availability table (the runtime must expose exactly these values)

| Backend | `is_available()` | Reported reason |
|---|---|---|
| CPU | true | always available; NEON on aarch64, scalar elsewhere |
| Vulkan/NVK | false | no Vulkan ICD/loader on Horizon in this build; backend not integrated |
| deko3d | false | compute kernels not implemented; only the 2D UI blit path is planned |

Today only the CPU backend exists in `src/backends/`; the GPU directories are placeholders for
M3. Until the backend registry lands, any UI that shows a GPU percentage or a "GPU" toggle is a
defect and must be removed before release. See `ROADMAP.md` (M3) for the ordered plan.
