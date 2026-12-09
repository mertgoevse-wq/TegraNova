# ARCHITECTURE.md — TegraNova AI Studio

Status of this document: describes the code that exists in this repository at version 0.1.0.
Anything planned but absent is marked **PLANNED**. There is no GPU compute, diffusion or video
engine in this tree; those modules are interfaces and research.

## 1. Design constraints

1. **Offline-first.** After installation the application must load and run a model with no
   network. Networking is an optional provider layer.
2. **Native only on the console.** C++17, libnx, no interpreter, no browser, no Python runtime.
   Host-side tooling may use Python (font subsetting, packaging fallbacks).
3. **Exception-free and RTTI-free on device.** Errors travel as `tn::Result<T>` / `tn::Status`
   (`include/tn/status.hpp`); the Switch build uses `-fno-exceptions -fno-rtti`.
4. **No `std::filesystem`.** Horizon's newlib does not provide it; `tn::fs` wraps POSIX/libnx
   calls and implements atomic replace via `rename`.
5. **Portable core, thin platforms.** Everything except `src/platform/*` and `src/ui/*` device
   glue compiles unchanged on Windows, Linux and AArch64.
6. **No fabricated capability.** Backends expose `is_available()`, `name()`, `features()`; the
   registry forces CPU unless a backend proves otherwise.

## 2. Layers

```
             tools/cli (tegranova)            switch/app (NRO)
                      │                            │
                 ┌────▼────────────────────────────▼────┐
   UI layer      │  src/ui: state, screens, canvas,     │
                 │  font (stb_truetype), theme, input   │
                 └────┬────────────────────────────┬────┘
                      │                            │
   Service layer     │  src/api (HTTP), src/diag    │
                      │  src/modelhub (compat)      │
                      │  src/providers (hub, DL)    │
                      └────┬────────────────────────┘
                           │
   Runtime layer     src/runtime (thread pool, benchmark writer)
                     src/memory (arena, preflight, kv estimate)
                           │
   Engine layer      src/engines/llm (gguf, tokenizer, template, engine)
                           │
   Backend layer     src/backends/cpu (quant kernels, CPU registry); no GPU backend
                           │
   Core layer        status, log, json, sha256, fs, clock, threadpool
                           │
   Platform layer    src/platform/{desktop,horizon}
```

Dependency direction is strictly downward. The UI never links engine internals; it talks to an
`Engine` interface (`include/tn/engine.hpp`) and to `UiState` snapshots.

## 3. Core (`src/core`)

| Module | Responsibility |
|---|---|
| `status.cpp` | `Code` enum, `Status`, `Result<T>` with `TN_TRY`-style propagation, monotonic/ISO-8601 `Clock`; no exceptions |
| `log.cpp` | Ring buffer (default 2000 lines), levels, redaction of `hf_…`/`Bearer` tokens, optional file sink, thread-safe |
| `json.cpp` | Parser + serializer; depth limit (64) against stack exhaustion, UTF-8 escapes, integer/float distinction |
| `sha256.cpp` | Streaming SHA-256 (FIPS 180-4), used for downloads and artifact checks |
| `fs.cpp` | `join/basename/extension/list_dir/read_file/write_file_atomic/ensure_dir/space`, POSIX + Windows branches |
| `src/runtime/thread_pool.cpp` | Fixed pool for benchmark/prompt work and `benchmarks/latest.json` writer |

## 4. GGUF and the inference engine

### 4.1 Reader (`src/core/gguf.cpp`)

- Validates magic `GGUF`, version 2/3, counts against the file length, string lengths against a
  64 MiB cap, tensor dims against rank 4 and overflow, alignment from metadata.
- Produces `GgufFile { metadata: Json-like map, tensors: [{name, type, dims, offset}] }`.
- Metadata drives architecture selection (`general.architecture`), context defaults, RoPE theta,
  head counts, tokenizer model and chat template.
- Unsupported architectures are rejected **before** weights are mapped, with the reason surfaced
  to the compatibility engine.

### 4.2 Tokenizer (`src/engines/llm/tokenizer.cpp`)

- GPT-2 byte-level BPE with the standard merge table; SentencePiece-style `▁` normalization for
  llama/qwen models; special-token table from GGUF.
- `encode()`/`decode()` plus a `tokenize` CLI command that prints IDs and pieces.

### 4.3 Chat templates (`src/engines/llm/chat.cpp`)

- Built-in templates per family (llama2, llama3, qwen2, qwen3, chatml, gemma) chosen from
  metadata, with a user override in settings. Unknown template → plain role-prefixed format and a
  visible warning.

### 4.4 Engine (`src/engines/llm/engine.cpp`)

- Loads tensors into a single contiguous weight arena (alignment 64 B) and keeps per-layer
  metadata (attention/FFN dims, GQA ratio, norm eps).
- Forward pass: RMSNorm → Q/K/V projections (GQA repeat) → RoPE (NeoX or normal, from metadata) →
  causal attention with KV cache → output projection → SwiGLU FFN. Softmax in FP32; residual in
  FP32 accumulation.
- Sampling: greedy, temperature, top-k, top-p, repetition penalty, seed (`std::mt19937_64`).
- Streaming callback per token; cancellation flag checked each layer and each generated token.
- KV cache supports `Fp32`, `Fp16` (half memory), and per-head `Q8_0` (int8 + fp32 scale),
  configured via `Engine::Options::kv_quant` (`Settings` `U/D` or `--kv-quant`); `context_full`
  ends generation with `done_reason: length`.
- **3-tier layer streaming (`allow_layer_streaming` / `ComputeMode::HybridStreaming`)**: splits
  layers across GPU, resident RAM, and one bounded SD/disk streaming buffer (`stream_layer_buf_`)
  so models exceeding physical RAM remain executable.
- **Cooperative split-matvec (`hybrid_gpu_split`) & lossless Prompt-Lookup**: splits matrix rows
  between GPU compute and the CPU thread pool; optional SwiGLU activation gating and greedy
  n-gram lookahead.
- Unload frees the arena and resets stats; the model file is only read, never written.
- LoRA: CPU adapter support exists in `tn::lora` (`lora.hpp`, `lora.cpp`): GGUF `lora_a`/
  `lora_b` parsing, architecture/alpha checks, both tensor orientations, and F32 overrides of the
  adapted base tensors. It is reachable through the CLI (`--lora`) only; the UI has no activation
  path, and there is no GPU or console LoRA run.

### 4.5 Quantisation (`src/backends/cpu/quant.cpp`)

Implemented dequantisation + dot products: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K,
Q6_K (`src/backends/cpu/quant.cpp`). Block layouts follow ggml's `block_q*` structures; `get_scale_min_k4` unpacks Q4_K scales
exactly as ggml does. Baseline ARMv8.0-A NEON (`vmull/vmlaq/vcvtq/vaddvq`) fast paths accelerate
`F32`, `F16`, `Q8_0`, `Q4_0`, and `Q4_K` on AArch64; portable loops remain unit-tested on x86.

### 4.6 Ahead-of-Time Model Compiler (`src/engines/llm/model_compiler.cpp`)

Reads GGUF headers and tensor descriptors without loading weight tensors into RAM, runs
`plan_hybrid_execution()`, and emits specialized **GLSL 430** (`uam`/Vulkan), **C++17**, or
portable **WebGPU WGSL** + HTML runner artifacts alongside `_compiled_plan.json` for both Switch
and laptops without a discrete CUDA GPU.

`tests/test_quant.cpp` checks the fp16 conversion against an independent `ldexp` decoder for all
65 536 bit patterns, and Q4_0/Q4_1/Q5_1/Q8_0 dequantisation and fused dots against values decoded directly
from the raw blocks. Q8_0 additionally matches llama.cpp token-for-token end to end. Q5_0 is
implemented but not yet numerically verified; the other quant types are exercised by real model
inference but have no dedicated numeric test yet.

## 5. Runtime and memory

- `src/memory/memory.cpp`: `usable_model_memory(hw)` reserves 96 MiB for UI/scratch and scales by
  0.9; `preflight()` estimates weights + KV + scratch + UI and returns `fits` / `fits_applet`
  plus a human-readable German explanation. `Arena` is a bump allocator with alignment and an
  explicit `reset()`, used for per-token scratch.
- `src/runtime/thread_pool.cpp`: fixed thread pool used for benchmark/prompt work.
  `src/memory/memory.cpp` defines the profiles (`Battery saver`, `Balanced`, `Performance`,
  `Custom`) that set thread count and context limits. There is **no scheduler state machine** and
  no background generation thread: the app generates on its main loop. No overclocking, no
  voltage changes, no thermal-limit bypass.
- Preflight is advisory for the UI and **hard** for activation: `compat.cpp` returns
  `INSUFFICIENT_MEMORY` and the load path refuses.

## 6. Model hub and providers

- `src/providers/http.cpp`: `HttpTransport` interface with `WinHttpTransport` (host, TLS),
  `PosixTransport` (plain sockets; HTTPS returns a TLS-not-enabled error unless
  `TEGRANOVA_WITH_MBEDTLS`), and `MockTransport` for tests.
- `hub.cpp`: Hugging Face (`/api/models`, search, model info, siblings, gated flags, resolve URLs
  with percent-encoded path segments) and Civitai (`/api/v1/models`, versions, files, images).
  Tokens are sent as `Authorization: Bearer`, never logged.
- `download.cpp`: queue persisted as JSON, resume with `Range`, `.part` file, SHA-256 and size
  verification, atomic `rename` on completion, preflight against free space, cancel/retry with
  backoff. FAT32's 4 GiB limit is detected and sharded files are downloaded individually — never
  concatenated.
- Offline behaviour: metadata cache in `cache/`, stale cache served with a visible "cached" tag.

## 7. API server

`src/api/server.cpp` is transport-agnostic: `ApiServer::handle(method, path, query, headers,
body, loopback)` returns `{status, headers, body, stream}`. Both the desktop CLI (`serve`) and Switch
`api_start()` inject `Engine`, `Paths`, and `MemoryStore`.

- Auth: Bearer token required for non-loopback peers (or whenever enabled) across all `/api/*` and
  `/v1/*` routes (`Authorization: Bearer` or `X-API-Key`). `GET /ui` serves the offline Graphite Web
  Companion HTML shell without auth (still gated by LAN access control) so browsers can enter the
  token.
- Streaming: `/api/generate` and `/api/chat` emit NDJSON lines; `/v1/chat/completions` emits SSE
  `data:` chunks and `[DONE]`. Cancellation closes the stream.
- Companion & Studio endpoints: `/api/tools`, `/api/tools/run`, `/api/rag/reindex`, `/api/rag/query`,
  `/api/workflows`, `/api/workflows/run`.
- Errors use Ollama's `{"error": "..."}` shape and OpenAI's `{"error": {"message": ...}}`.
- `/v1/images/generations` → 501 with an explicit "diffusion engine not implemented".
- `/api/pull` → 501 unless a hub client and download manager are injected.

## 8. UI

- `canvas.cpp`: RGBA8888 software rasterizer — filled/stroked rounded rects, lines, circles,
  alpha blending, clipping, bitmap blitting. No GPU required, works on the libnx framebuffer.
- `font.cpp`: stb_truetype rasterizer over an embedded Inter subset (48 KB, Latin + German
  umlauts), glyph atlas cache, kerning off (subset has no GPOS), sizes 11–40 px.
- `screens.cpp`: 15 screens; every card is a widget with focus state. Unimplemented features show
  a dimmed card with the reason string from the feature table — never a fake progress bar.
- `state.cpp`: `UiState` holds hardware profile, models, hub results, downloads, benchmarks,
  settings, chat transcript; `handle_input()` is a pure function used by both the host renderer
  and the NRO, which is why UI behaviour is unit-tested.
- Themes: Dark, Midnight, Nord, Light; languages EN/DE; Simple mode hides expert screens.
- On device: `switch/app/source/main.cpp` binds libnx framebuffer (`framebufferMakeLinear`,
  RGBA8888, 2 buffers), `padUpdate`/`padGetButtonsDown`, `hidGetTouchScreenStates`, and swkbd for
  chat input. Rendering is synchronous per frame; generation runs on the main thread and the
  token callback redraws the frame and polls B every couple of tokens, which keeps the screen
  alive at console speeds and lets B cancel. Moving generation to a platform thread is planned.

## 9. Platform abstraction

`include/tn/platform.hpp` defines `Platform` (init/exit, data dir, should_exit, input, text input,
heap info, clocks/temperature where available, network availability). Two implementations:

- `platform_desktop.cpp`: Windows/POSIX paths, simulated hardware profile for the harness.
- `platform_horizon.cpp`: libnx services (`applet`, `nifm`, `socket`, `hosversion`, `svcGetInfo`
  for `InfoType_CoreMask` and heap), `appletGetOperationMode` for handheld/docked,
  `clkrst`-based clock query where permitted, framebuffer and pad handling.

M0 diagnostics (`src/diag/diag.cpp`) never invents a field: each entry carries
`measured | documented | derived | unavailable`, and `HardwareProfile::*_measured` flags record
whether a value came from the console or from the hardware database.

## 10. Build and packaging

- Host: CMake + MSVC, `build/host/Release/{tegranova,tn_tests}.exe`.
- Switch: devkitPro Makefiles in `switch/app` and `switch/diag`, sources shared from `src/`,
  `-march=armv8-a+crc+crypto -mtune=cortex-a57 -mtp=soft -fPIE`, linked with `-lnx`.
  ROMFS is unused; the font is compiled in, so the NRO is self-contained.
- `scripts/package_switch.sh` stages the SD tree, zips it and writes `dist/SHA256SUMS`.

## 11. Deliberate non-goals in 0.1.0

- No llama.cpp/ggml vendoring: the engine is our own, smaller and auditable, at the cost of
  architecture coverage (no gemma/phi/MoE yet).
- No GPU compute: Maxwell via deko3d/Vulkan remains research; the backend interface exists so a
  future implementation does not disturb the engine.
- No diffusion/video engine: UI and file layout only.
- No background service on Horizon: the API lives as long as the process.
