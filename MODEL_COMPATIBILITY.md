# Model Compatibility — TegraNova AI Studio

Hardware-aware compatibility catalogue for Nintendo Switch V1 (Erista, HAC-001, Tegra T210,
4 GB LPDDR4 shared by CPU and GPU).

> **Nothing in this project is `VERIFIED_ON_SWITCH` yet.**
> As of this document, zero inference runs have happened on physical Switch hardware. The states
> below are derived from implemented code, host tests and memory arithmetic. Every "tok/s" number
> is an `ESTIMATE` unless it is explicitly marked `HOST_TESTED`; no on-device benchmark exists.

## Compatibility states

| State | Meaning in the UI | Can the user activate it? |
|---|---|---|
| `VERIFIED_ON_SWITCH` | "Verified on this console" — requires a hardware-test record matching the file hash, device model, CFW and backend | yes |
| `EXPECTED_UNTESTED` | "Should work, not yet tested on Switch" — architecture/quant/tokenizer implemented, memory preflight passes | yes, with a warning banner |
| `REQUIRES_CONVERSION` | "Needs conversion before use" — e.g. safetensors/pickle weights, or an unsupported quantisation that can be re-quantised to Q8_0/Q4_K_M | no; shows the conversion hint |
| `EXPERIMENTAL` | "Experimental: numerics not yet proven" — implemented but parity tests missing (e.g. llama3 RoPE path) | yes, with an explicit warning |
| `INSUFFICIENT_MEMORY` | "Not enough memory on this console" — preflight peak exceeds the usable budget | **no** (blocked) |
| `UNSUPPORTED_ARCH` | "Architecture not supported" — gemma/gemma2/gemma3, phi, MoE, mamba, RWKV, T5, … | **no** |
| `UNSUPPORTED_OPERATOR` | "Requires an operation this build does not have" — GELU, LayerNorm, sliding-window attention, soft-capping, IQ* dequant | **no** |
| `MISSING_DEPENDENCY` | "Missing dependency" — LoRA base model absent, VAE/text-encoder absent, extension runtime mismatch | **no** until resolved |
| `REMOTE_EXECUTION_ONLY` | "Only usable through a remote server" | no local run |

Blocked states are hard blocks in the runtime: the loader refuses and explains why. Browsing and
downloading remain allowed. This is the "prevent accidental activation" rule from the mission.

## Hardware budgets used by the preflight

| Mode | Budget used by the game/app | `usable_model_memory()` | Status of the figure |
|---|---|---|---|
| Applet mode (hbmenu via Album) | ~442 MB published; 472 MB has been reported as *available* in one Atmosphère issue thread | heap − 96 MB reserve, then × 0.9 | published/approximate, **must be measured** with the M0 diagnostic |
| Application mode (title override, hold R while launching a title) | ~3.2 GB published | same formula | published/approximate, **must be measured** |
| Total DRAM | 4 GB LPDDR4, 64-bit, 25.6 GB/s peak | — | Tegra X1 data sheet |

The numbers above are the ones the compatibility engine *starts* from. The real decision is always
made from the heap the console actually granted (`svcGetInfo` + a heap probe in the M0 diagnostic),
not from this table.

## Memory arithmetic

**Weights** (decimal MB, then MiB):

```
weight_MB ≈ params × bits_per_weight / 8
Q4_K_M ≈ 4.85 bit/weight, Q8_0 ≈ 8.5 bit/weight, F16 = 16 bit/weight
GGUF files are 3–10 % larger than this because embeddings/output and norms are kept at higher
precision (e.g. SmolLM2-135M Q4_K_M mixes Q8_0 embeddings, Q5_0 matvecs, Q6_K/Q4_K ffn_down).
```

**KV cache** (TegraNova uses fp32 KV, no quantised cache):

```
bytes_per_token = 2 × n_layer × n_head_kv × head_dim × 4
total = bytes_per_token × context_length
```

**Peak estimate used for the state decision:**

```
peak = file_size + kv_bytes(context) + scratch(16 MiB in evaluate) + UI reserve(48 MiB)
budget = usable_model_memory(hardware) + 96 MiB
```

`file_size` is read from disk at scan time. The catalogue below is a hint; the file on disk is the
truth.

## LLM catalogue

`LOCAL_MEASURED` means the exact byte count of a file downloaded into `testdata/models/` during
development. Everything else in the MiB columns is an `ESTIMATE` from the formula above; real
GGUF files will be somewhat larger.

| Model | Params | Native license | Supported GGUF quants | Est. weights (MiB) | KV @512 / @2048 | State | Explanation (simple language) |
|---|---|---|---|---|---|---|---|
| **SmolLM2-135M-Instruct** | 135 M | Apache-2.0 | Q8_0, Q4_K_M (`LOCAL_MEASURED`: 138.1 / 100.6 MiB) | Q8 137 / Q4 78 (ESTIMATE); measured files 138.1 / 100.6 | 22.5 / 90.0 MiB | `EXPECTED_UNTESTED` | Smallest useful chat model. Host-verified token-for-token against llama.cpp in Q8_0. Fits applet mode with room to spare. |
| **SmolLM2-360M-Instruct** | 362 M | Apache-2.0 | Q8_0, Q4_K_M | Q4 ≈ 209, file ≈ 220–235 (ESTIMATE) | 40.0 / 160.0 MiB | `EXPECTED_UNTESTED` | Same architecture family, better answers, 3× the compute. Fits applet mode at 512 ctx; tight at 2048. |
| **Qwen2.5-0.5B-Instruct** | 494 M | Apache-2.0 | Q8_0, Q4_K_M | Q4 ≈ 286, file ≈ 300–315 (ESTIMATE) | 12.0 / 48.0 MiB | `EXPECTED_UNTESTED` | Implemented Qwen2 path (attention biases), cheap KV because it has only 2 KV heads. Applet-OK at 512 ctx. |
| **Qwen3-0.6B** | 596 M | Apache-2.0 | Q8_0, Q4_K_M | Q4 ≈ 345, file ≈ 360–380 (ESTIMATE) | 112.0 / 448.0 MiB | `EXPECTED_UNTESTED` (app mode) / `INSUFFICIENT_MEMORY` (applet) | qk-norm path implemented. 8 KV heads × 128 dim makes the KV cache expensive: at 2048 ctx it alone is ~448 MiB, so use 512–1024 ctx. |
| **TinyLlama-1.1B-Chat** | 1.1 B | Apache-2.0 | Q8_0, Q4_K_M | Q4 ≈ 636, file ≈ 670–700 (ESTIMATE) | 22.0 / 88.0 MiB | `EXPECTED_UNTESTED` | SentencePiece tokenizer path; llama arch. Application mode strongly recommended. |
| **Llama-3.2-1B-Instruct** | 1.24 B | Llama 3.2 Community License | Q8_0, Q4_K_M | Q4 ≈ 715, file ≈ 750–790 (ESTIMATE) | 32.0 / 128.0 MiB | `EXPERIMENTAL` | Uses llama3 frequency-corrected RoPE and the Llama-3 header template. Implemented, but exact parity against llama.cpp has not been recorded yet → `EXPERIMENTAL`. Also: the Llama licence has usage restrictions; show them before download. |
| **Qwen2.5-1.5B-Instruct** | 1.54 B | Apache-2.0 | Q8_0, Q4_K_M | Q4 ≈ 891, file ≈ 930–980 (ESTIMATE) | 28.0 / 112.0 MiB | `EXPECTED_UNTESTED` | Largest model that plausibly fits application mode at Q4 with 2048 ctx (≈1.1 GiB peak: 930 MB weights + 112 MiB KV + scratch + 10 % fragmentation). Expect well under 1 tok/s. |
| **Gemma-2-2B-it** | 2.61 B | Gemma Terms of Use | — (format is not the blocker) | Q4 ≈ 1 512 (ESTIMATE) | 104.0 / 416.0 MiB | `UNSUPPORTED_ARCH` | Gemma 2 needs GeGLU (GELU), LayerNorm-with-+1, logit soft-capping and alternating sliding-window attention. None of that exists in this build. Browsable, not loadable. |

Published `HOST_TESTED` reference (development laptop, **not** a Switch prediction):
SmolLM2-135M-Instruct-Q8_0 at 11.9 tok/s single-thread and Q4_K_M at 21.2 tok/s with 4 threads on
an Intel i5-1245U. It shows the kernels work; it says nothing about A57 throughput.

### Throughput model used for the ESTIMATEs

```
bandwidth_bound  = effective_bandwidth / bytes_per_token
compute_bound    = effective_flops / (2 × params)
token_time       ≈ 1 / min(bandwidth_bound, compute_bound) × overhead_factor
```

with `effective_bandwidth ≈ 12 GB/s` (ESTIMATE: 47 % of the 25.6 GB/s peak, shared with the GPU and
display), `effective_flops ≈ 5 GFLOP/s` (ESTIMATE: ~15 % of the 32.6 GFLOP/s A57 NEON peak, because
this build uses scalar K-quant dots), and `overhead_factor ≈ 2` (attention, sampling, f32 scratch
traffic). The bandwidth column uses the *file size* (weights plus embeddings), the compute column
uses `2 × params`. Applying it:

| Model (Q4_K_M unless noted) | bytes/token | BW ceiling | Compute ceiling | ESTIMATE (after overhead) | Reported range |
|---|---|---|---|---|---|
| SmolLM2-135M | 105 MB (`LOCAL_MEASURED`) | 114 tok/s | 18.5 tok/s | ~9 tok/s | 4–12 tok/s |
| SmolLM2-360M | ~230 MB | 52 tok/s | 6.9 tok/s | ~3.5 tok/s | 1.5–5 tok/s |
| Qwen2.5-0.5B | ~315 MB | 38 tok/s | 5.1 tok/s | ~2.5 tok/s | 1–4 tok/s |
| Qwen3-0.6B | ~375 MB | 32 tok/s | 4.2 tok/s | ~2 tok/s | 0.8–3 tok/s |
| TinyLlama-1.1B | ~690 MB | 17 tok/s | 2.3 tok/s | ~1.1 tok/s | 0.5–2 tok/s |
| Llama-3.2-1B | ~770 MB | 16 tok/s | 2.0 tok/s | ~1.0 tok/s | 0.4–1.8 tok/s |
| Qwen2.5-1.5B | ~950 MB | 13 tok/s | 1.6 tok/s | ~0.8 tok/s | 0.35–1.5 tok/s |
| Gemma-2-2B | ~1.6 GB | 7.5 tok/s | 0.96 tok/s | ~0.5 tok/s | n/a (unsupported arch) |

These are planning numbers with the arithmetic shown. They are **not** measurements and must be
replaced by `BENCHMARKS.md` entries as soon as hardware runs exist.

## Image models (research targets — no diffusion engine exists in this tree)

There is **no diffusion engine in this tree** (`src/engines/` contains only `llm`). Loading a
checkpoint is not generation; these rows exist to size the work, not to promise a feature.

| Model | Params (UNet + text encoder + VAE) | Weights fp16 | Weights Q8 | Peak with activations @256² | State | Notes |
|---|---|---|---|---|---|---|
| **Tiny SD** (`segmind/tiny-sd`) | ~0.5 B total (ESTIMATE) | ~1.0 GB (ESTIMATE) | ~0.5 GB (ESTIMATE) | ~1.2 GB | `UNSUPPORTED_OPERATOR` | Needs GELU/LayerNorm/conv kernels that the CPU backend does not have. Start here if diffusion is attempted. |
| **SD 1.5** | 860 M UNet + 123 M CLIP + 84 M VAE ≈ 1.07 B | ~2.14 GB | ~1.14 GB | >3 GB | `UNSUPPORTED_OPERATOR` | fp32 UNet activations at 512² are ~0.5–1 GB before tiling; needs sequential component loading + VAE tiling. Application mode only, even quantised. |
| **SD-Turbo** (distilled SD 1.5) | same as SD 1.5 | ~2.14 GB | ~1.14 GB | >3 GB | `UNSUPPORTED_OPERATOR` | 1–4 sampling steps makes it attractive on a slow CPU, but the memory problem is unchanged. |
| **LCM / LCM-LoRA** | SD 1.5 + LoRA | ~2.2 GB | ~1.2 GB | >3 GB | `UNSUPPORTED_OPERATOR` | Same runtime; consistency sampling is a scheduler/solver, not a memory fix. |

Sizes: `params × 2 B` for fp16, `params × 1 B` for Q8. A 4 GB shared pool minus OS/game reservation
makes 512² SD1.5 a *sequential-component* problem: text encoder → release → UNet with tiled VAE →
release → decode. That design is documented in `ARCHITECTURE.md`; it is not implemented.

## Video models (research only)

| Model | Params | Minimum plausible weights | Verdict |
|---|---|---|---|
| **AnimateDiff motion module** | ~0.42 B | ~0.42 GB Q8 / 0.83 GB fp16, **plus** an SD 1.5 base | `INSUFFICIENT_MEMORY` on top of SD1.5's already >3 GB peak; Stage A of M9 (procedural frames) is the only honest starting point. |
| **Wan 2.1 T2V-1.3B** | 1.3 B transformer + umT5-XXL text encoder (~5.6 B) | transformer ~1.3 GB Q8, encoder ~2.8 GB Q4 | `UNSUPPORTED_ARCH`: the T5 encoder alone exceeds the console's application budget, and the architecture (DiT, 3D VAE) is not implemented. |
| **LTX-Video** | 2 B (and 13 B variants) | 2 GB Q8 minimum, 4 GB fp16, plus text encoder | `UNSUPPORTED_ARCH` / `INSUFFICIENT_MEMORY` for both sizes. |

Do not describe frame interpolation, pan/zoom or independently generated stills as "AI video
generation"; see `ROADMAP.md` M9 for the four honest categories.

## How the app derives a state from the *detected* hardware

The catalogue is a hint table; the verdict is computed at load time from the file on disk and the
hardware profile measured by `TegraNovaDiag` / `Platform::detect()`.

> Implementation status: `modelhub::evaluate()` is implemented in `src/modelhub/compat.cpp` and
> called from the UI (`src/ui/state.cpp`). It enforces format, architecture, unsupported-tensor,
> missing-tensor and memory blocks as described below. The rope-scaling and per-operator capability
> steps are **specified but not implemented**; treat them as future work. The tables above are
> estimates, not measurements.
>
> `evaluate()` is covered by `tests/test_compat.cpp`: a diffusion GGUF is never activatable, an
> unsupported tensor type blocks activation, and a model over the memory budget yields
> `INSUFFICIENT_MEMORY`.

```
compat = evaluate(file, hardware, settings)

1. FORMAT
   magic != "GGUF"                        -> REQUIRES_CONVERSION  (safetensors/pickle -> GGUF)
   version not in {2,3}                   -> UNSUPPORTED_ARCH
   tensor type not in CPU support set     -> REQUIRES_CONVERSION  (re-quantise to Q8_0/Q4_K_M)
   IQ*/Q2_K/Q3_K/Q5_K/Q8_K tensors        -> UNSUPPORTED_OPERATOR

2. ARCHITECTURE  (general.architecture)
   not in {llama, qwen2, qwen3}           -> UNSUPPORTED_ARCH
   rope scaling not in {none, linear, llama3}
                                          -> EXPERIMENTAL (warn) or UNSUPPORTED_OPERATOR

3. OPERATORS REQUIRED BY THE ARCH
   compare {rmsnorm, rope, gqa, swiglu, bias, qk_norm, softmax}
   against the active backend's capability table
                                          -> UNSUPPORTED_OPERATOR if anything is missing

4. MEMORY PREFLIGHT  (always uses the real file size, not the catalogue)
   weights   = sum(align64(tensor.bytes))
   kv        = 2 * n_layer * n_head_kv * head_dim + 4 * ctx
   scratch   = 16 MiB (fixed in evaluate; preflight uses the model's estimate or 8 MiB)
   peak      = weights + kv + scratch + 48 MiB UI reserve
   budget    = usable_model_memory(hardware) + 96 MiB
   peak > budget                          -> INSUFFICIENT_MEMORY
   diffusion arch                         -> EXPERIMENTAL, can_activate = false

5. EVIDENCE
   hardware test record with matching sha256 + device + cfw + backend
                                          -> VERIFIED_ON_SWITCH
   host parity record only                -> EXPECTED_UNTESTED
   neither                                -> EXPECTED_UNTESTED with "untested" banner

6. DEPENDENCIES
   LoRA base hash mismatch                -> MISSING_DEPENDENCY
   extension manifest requires newer runtime -> MISSING_DEPENDENCY
```

Every verdict carries a machine-readable reason plus a localised (German/English) sentence, e.g.
*"Not enough memory: this model needs about 1.1 GB with 2048 tokens of context, but this console
can give TegraNova about 420 MB in applet mode. Try 512 tokens of context or a Q4_K_M file, or
start the homebrew from a game title (hold R) for full memory."*

The recommendation list on the dashboard is generated by running `evaluate()` over the installed
models sorted by predicted peak, filtered by the detected budget — never by a hard-coded "works"
list.

## Hardware test procedure (how a row becomes `VERIFIED_ON_SWITCH`)

1. Copy `TegraNova.nro` and the model to `sdmc:/switch/TegraNova/models/llm/`.
2. Launch in application mode (hold **R** while starting any installed title) for models > 400 MB.
3. Run the desktop companion (`tegranova bench -m <file>`) against the model and, once the UI
   exists, `Benchmark Center → model → run` on the console itself.
4. Export `diagnostics/hardware.json` and `benchmarks/<model>-<hash8>.json`.
5. Record: device revision, Atmosphère version, backend, model repo + revision, file SHA-256,
   quantisation, ctx, threads, peak memory, prompt/generation tokens per second, temperature if
   measurable, and the numerical validation result.
6. Only then change the state in `TASK_LEDGER.json` and `BENCHMARKS.md` to `HARDWARE_TESTED`, and
   `VERIFIED_ON_SWITCH` after the end-to-end output matches the CPU reference.

Until step 6 happens for a model, its state stays `EXPECTED_UNTESTED`, regardless of how good the
host results look.
