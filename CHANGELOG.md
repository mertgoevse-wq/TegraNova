# CHANGELOG.md

All notable changes to TegraNova AI Studio. Format loosely follows Keep a Changelog; versions are
semantic. Evidence levels are stated per entry because this project distinguishes compiled code
from tested behaviour.

## [Unreleased] — 2026-12-09

### CPU Wave 3: Batched Prefill, Online Softmax & Zero-Allocation Decode

- Added **batched prompt projection** (`quant::matmul_parallel` in
  `include/tn/quant.hpp`/`src/backends/cpu/quant.cpp`; `Engine::eval_tile` in
  `src/engines/llm/engine.cpp`): one weight row is read once and applied to a tile of
  prompt tokens, with batched Q/K/V, attention-output, gate/up and down projections.
  Dense Llama/Qwen/Mistral/Gemma layers use a default tile of 4; MoE, fused-QKV Phi-3,
  layer streaming and accelerator runs keep the token-serial loop. Host-tested for exact
  logits parity; no tok/s measurement.
- Added **FlashAttention-style online softmax** (`quant::online_softmax_push`): attention
  keeps one output vector per head and no O(context) score array for F32/FP16/Q8_0/Q4_0
  KV caches. Host-tested against two-pass softmax and the independent float64 reference.
- **Zero-allocation decode step**: the MoE top-k mask and sampling score/index scratch are
  preallocated at load; `Engine::hot_path_allocations()` stays 0 in the token-loop test.
  Tokenizer decode still allocates the returned text string.
- Fixed the **Q3_K NEON sign-extension bug**: `0 - 4` was zero-extended to +252 instead
  of sign-extended to -4 before the 16-bit widen. Removed the unused
  `swiglu_f32_fast` kernel and its test.
- Corrected earlier claims: #17 is scalar fused RMSNorm/SwiGLU (not NEON), #13 keeps
  argmax parity with <=2% logit drift (not exact logit parity), and the previous test
  count was 171 tests / 3660 checks.
- Evidence: `HOST_TESTED` **214 tests, 8204 checks, 0 failures**; `CROSS_COMPILED`
  `TegraNova.nro` **3,458,190 bytes**, SHA-256
  `38300041d8f8d0be6d27cadfbd0f4a04f70bfd20dff764cfb78b2fa7a1e24c35`, **0 warnings**. NEON
  execution, emulator launch and int8/batched speed are not measured; the console run remains
  pending.

### CPU Wave 2: int8 Activation Matvec, Fused RMSNorm/SwiGLU & Pinned Workers

- Added **online int8 activation quantisation** (`include/tn/quant.hpp`,
  `src/backends/cpu/quant.cpp`, `src/engines/llm/engine.cpp`, `tools/cli/main.cpp`):
  `quantize_activation_q8_0` with 32-value blocks and one fp32 scale, fused
  `dot_q8_0_q8`/`dot_q4_0_q8`/`dot_q4_K_q8` with portable int32 and ARMv8 NEON paths, and engine
  dispatch behind `--int8-activations` (default off). Other tensor types and rows that are not a
  multiple of 32 keep the fp32 activation path.
- Added fused scalar **RMSNorm and SwiGLU** kernels (`quant::rmsnorm_f32`,
  `quant::swiglu_f32`); the engine uses both. Added NEON `dot_q3_K`/`dot_q6_K`.
- Horizon `ThreadPool` workers now use 256 KiB stacks and are pinned to cores 0-2 through
  `svcSetThreadCoreMask(worker->thread.handle, core, 1ull << core)`.
- Evidence: `HOST_TESTED` **211 tests, 7955 checks, 0 failures**; `CROSS_COMPILED`
  `TegraNova.nro` **3,449,998 bytes**, **0 warnings**. NEON execution and int8 speed are not
  measured; the console run remains pending. The first NEON `dot_q3_K` version had a
  sign-extension bug that Wave 3 fixed.

### 3-Tier Hybrid CPU/GPU/RAM Execution, Quantized KV Cache & AOT Model Compiler

- Added **Low-Hardware 3-Tier Hybrid CPU/GPU/RAM Engine** (`include/tn/engine.hpp`,
  `include/tn/hybrid.hpp`, `src/engines/llm/engine.cpp`, `src/backends/cpu/backend_registry.cpp`,
  `src/memory/memory.cpp`), adopting strategies from `lyogavin/airllm`, `FMInference/FlexGen`,
  `kvcache-ai/ktransformers`, `Tiiny-AI/PowerInfer`, `ggml-org/llama.cpp`, `microsoft/BitNet`,
  and `mlc-ai/mlc-llm` (`docs/upstream-research.md`):
  - **AirLLM/FlexGen Layer Streaming**: `Engine::Options::allow_layer_streaming` + `ComputeMode::HybridStreaming`
    (`Hybrid+Stream`) pins embeddings + resident layers fitting RAM/GPU budgets and streams
    remaining `blk.<l>.*` layers on demand through a single bounded `stream_layer_buf_`.
  - **Quantized KV Cache (`KvQuant`)**: selectable `Fp32`, `Fp16` (2x smaller), and `Q8_0`
    (per-head int8 + fp32 scale, ~3.8x smaller) KV cache (`U/D` toggle in `Settings`, `--kv-quant` CLI).
  - **Cooperative CPU+GPU Split-Matvec**: `Engine::Options::hybrid_gpu_split` divides matrix rows
    between GPU compute (`matvec_accelerator_`) and CPU thread pool concurrently inside each layer.
  - **Parallel Multi-Head Attention, ARM64 NEON Q4_0/Q4_K & PowerInfer Sparsity**: added ARMv8.0
    NEON intrinsics for `dot_q4_0` / `dot_q4_K` (`src/backends/cpu/quant.cpp`), optional SwiGLU
    sparsity thresholding (`ffn_sparsity_threshold`), and lossless greedy Prompt-Lookup speculative
    prediction (`GenerationParams::speculative_lookup`).
  - **Multi-Quant Maxwell deko3d Compute Shader (`switch/app/source/gpu_q8_matvec.comp`,
    `switch/app/source/gpu_probe.cpp`)**: extended shader & `SwitchGpuAccelerator` with `Q4_0`,
    `Q4_K`, `Q8_0`, and `F32` modes, runtime parity checks across all 3 quantized formats, and
    automatic row-chunk tiling across 16 MiB (fallback 8 MiB) staging buffers.
- Added **Ahead-of-Time Model Compiler (`include/tn/model_compiler.hpp`, `src/engines/llm/model_compiler.cpp`)**:
  - Parses GGUF metadata & tensor descriptors without allocating weight tensors, lowering model
    architecture + `HybridPlan` into specialized **GLSL 430** (`_matvec.comp`), **C++17** (`_runtime.cpp`),
    or portable **WebGPU WGSL** (`_webgpu.wgsl` + `_webgpu.html`) + `_compiled_plan.json`.
  - Wired into `compile_model` (`ToolRegistry` tool #22), `/compile` slash command, and
    `tegranova compile` / `hybrid-plan` CLI subcommands.
- Evidence: `HOST_TESTED` (**171 tests, 3660 checks, 0 failures** across MSVC Release
  `tn_tests.exe`), `CROSS_COMPILED` (`TegraNova.nro` **3,110,030 bytes**, devkitA64 GCC 16.1.0
  + `uam` 4-mode shader compile, **0 warnings**).

## [Unreleased] — 2026-12-08

### Offline BM25 RAG, Multi-Step Workflows, Graphite Web Companion UI & Context Compactor

- Added **Offline Local BM25 RAG Knowledge Base** (`include/tn/rag.hpp`, `src/tools/rag_index.cpp`):
  - Bounded indexer (`kMaxFiles = 64`, `kMaxFileBytes = 128 KiB`, `kMaxChunks = 600`) scanning
    `workspace/`, `outputs/documents/` (including PDF 1.4 via `load_file_for_render`),
    `outputs/artifacts/`, and `chats/`, persisting atomically to `cache/rag_index.json` with
    BM25 (`k1 = 1.5`, `b = 0.75`) scoring and `format_context()` prompt grounding.
  - Registered `rag_index_rebuild` and `rag_query` in `ToolRegistry` (`src/tools/tool_registry.cpp`),
    added `/reindex`, `/rag <query>`, and `/ask <question>` in `src/tools/agent_chat.cpp`, plus
    `tegranova rag [index|query]` CLI subcommands.
- Added **Declarative Multi-Step Workflow & Skill Runner** (`include/tn/workflows.hpp`,
  `src/tools/workflows.cpp`):
  - Auto-seeds 5 offline presets (`cinema_trailer`, `research_report`, `code_lab`, `audio_pack`,
    `daily_snapshot`) and loads custom `workflows/*.json` specs, executing chained `ToolRegistry`
    steps with recursive `{{input}}`, `{{prev_output}}`, and `{{prev_file}}` substitution and
    writing `workflows/last_run.json`.
  - Registered `list_workflows` and `run_workflow` tools (`21` total built-in tools), added
    `/workflow [list|run <id> [input]]`, `tegranova workflow [list|run]`, and redesigned
    `Screen::Extensions` (`src/ui/screens.cpp`, `src/ui/state.cpp`, `switch/app/source/main.cpp`)
    as a 2-column Graphite Instrument card view (`ZL/ZR` select + `Y` run workflow on left,
    Prompt templates on right).
- Added **Zero-Config Graphite Web Companion UI & Remote Tools/RAG/Workflow HTTP API**
  (`include/tn/api.hpp`, `src/api/server.cpp`):
  - Serves offline single-file HTML/JS companion on `GET /ui` (matching Graphite dark palette,
    localStorage Bearer token) plus token-guarded `GET /api/tools`, `POST /api/tools/run`,
    `POST /api/rag/reindex`, `POST /api/rag/query`, `GET /api/workflows`, and
    `POST /api/workflows/run`, wired into both `tegranova serve` and Switch `api_start()`.
- Added **Offline Chat Context Compactor** (`compact_chat_history` in `include/tn/agent.hpp` and
  `src/tools/agent_chat.cpp`, `/compact` slash command) to condense older chat turns into a
  concise recap while preserving the newest turns verbatim.
- Evidence: `HOST_TESTED` (**165 tests, 2293 checks, 0 failures** across MSVC Release
  `tn_tests.exe`), `CROSS_COMPILED` (`TegraNova.nro` **3,007,630 bytes**, devkitA64 GCC 16.1.0,
  **0 warnings**).

### `unslop-anything` UI redesign, module consolidation & dead-code removal

- Redesigned the **21-screen Switch & host UI** (`include/tn/theme.hpp`, `include/tn/ui.hpp`,
  `src/ui/ui.cpp`, `src/ui/screens.cpp`, `src/ui/virtual_keyboard.cpp`) following the
  `erkamyaman/unslop-anything` (`monochrome` + brand accent) audit documented in
  `docs/upstream-research.md`:
  - Removed fullscreen gradients, ambient glow circles, tinted icon tiles, decorative dots on
    non-status chips, tracked ALL-CAPS micro-eyebrows, empty `n/a` stat boxes, and nested card
    drop shadows in favor of flat Graphite Instrument monochrome surfaces (`6px` radius), `1px`
    hairline structural dividers, and Switch hardware keycap hints (`A`/`B`/`X`/`Y`/`L`/`R`/`ZL`/`ZR`/`-`).
  - Guaranteed WCAG AA >= 4.5:1 relative-luminance contrast across all 4 themes (`midnight`,
    `aurora`, `paper`, `contrast`) with a new automated test in `tests/test_ui.cpp`.
- Consolidated 8 fragmented `.cpp` files into their domain owners (`status.cpp`,
  `thread_pool.cpp`, `state.cpp`, `hub.cpp`, `tool_registry.cpp`, `backend_registry.cpp`,
  `http.cpp`, `video_gen.cpp`) while preserving all public headers, and removed stale artifacts,
  unused scripts (`dkp_install`, `update_counts`), and dead C++ symbols (`last_error`,
  `format_bytes`, unused icon glyphs). Evidence: `HOST_TESTED` (**161 tests, 2179 checks, 0 failures**),
  `CROSS_COMPILED` (`TegraNova.nro` **2,864,270 bytes**, devkitA64 GCC 16.1.0, **0 warnings**).

### MCP connectors, Higgsfield-style offline Cinema AVI, 10-format viewer & Pop-Up Virtual Keyboard

- Added **MCP Connector client & manager** (`include/tn/mcp.hpp`, `src/tools/mcp_client.cpp`)
  supporting Streamable-HTTP JSON-RPC 2.0 + `text/event-stream` SSE responses, `Mcp-Session-Id`
  session tracking, LAN HTTP / HTTPS validation, 8 presets (`chatgpt`, `youtube`, `github`,
  `notion`, `slack`, `brave`, `higgsfield_lan`, `custom`), `Credentials::mcp_tokens` persistence,
  `ToolRegistry` dynamic `mcp_*` bridging, `/mcp` slash commands, and `Screen::Connectors`.
  Evidence: `HOST_TESTED` (`tests/test_mcp.cpp`), `CROSS_COMPILED`.
- Added **Higgsfield-style Offline Cinema Studio engine & RIFF MJPEG AVI muxer**
  (`include/tn/cinema.hpp`, `src/engines/media/video_gen.cpp`, `Canvas::encode_jpeg` in
  `src/ui/canvas.cpp`): 12 virtual camera presets, 6 LUT color looks, 4 procedural 3D set-pieces,
  2.5D keyframe morph/warping, shutter motion blur, anamorphic flare, 2.39:1 letterbox, and
  `.avi` + `.gif` + PNG + JSON manifest export; documented Higgsfield repo feasibility honestly in
  `docs/upstream-research.md`. Evidence: `HOST_TESTED` (`tests/test_cinema.cpp`), `CROSS_COMPILED`.
- Added **10-format Native File Renderer Suite** (`include/tn/renderers.hpp`,
  `src/ui/file_renderers.cpp`): renders Markdown, syntax-highlighted Code, JSON, CSV/TSV, SVG
  vector primitives, PNG/JPG/BMP/PPM images, decoded WAV PCM16 waveform envelopes, PDF 1.4 text
  preview, Hex dumps, and PlainText (`Tools -> R` overlay, real `Audio` waveform bars, CLI
  `render-file`). Evidence: `HOST_TESTED` (`tests/test_renderers.cpp`), `CROSS_COMPILED`.
- Overhauled **21-screen UI** (`include/tn/theme.hpp`, `include/tn/ui.hpp`, `src/ui/ui.cpp`,
  `src/ui/screens.cpp`) and added **Built-in Pop-Up Virtual Keyboard** (`include/tn/vkb.hpp`,
  `src/ui/virtual_keyboard.cpp`): supports controller (D-Pad/Stick + A/X/Y/L/R/ZL/ZR/+/B) AND
  direct touchscreen input with DE QWERTZ umlauts, EN QWERTY, Symbols, and slash suggestion chips,
  plus Settings `< / >` toggle to system `swkbd`. Evidence: `HOST_TESTED` (`tests/test_vkb.cpp`,
  `tests/test_ui.cpp`; **160 tests, 2156 checks, 0 failures**), `CROSS_COMPILED` (`TegraNova.nro`
  `2,892,942` bytes, 0 errors, 0 warnings).

### Earlier multimodal studios, PDF 1.4, sandboxed tools & experimental hybrid compute

- Added a pure-C++17 **PDF 1.4 generator** (`include/tn/pdf.hpp`, `src/tools/pdf_writer.cpp`) with
  Markdown layout, shaded fenced code blocks, WinAnsi German umlaut encoding, page numbers, and
  chat-to-PDF / chat-to-Markdown exporters. Evidence: `HOST_TESTED` (`tests/test_pdf.cpp`),
  `CROSS_COMPILED`.
- Added native offline **Image, Stage-A Video/GIF89a, and WAV Audio generators** (`include/tn/media.hpp`,
  `src/engines/media/image_gen.cpp`, `src/engines/media/video_gen.cpp`, `src/engines/media/audio_gen.cpp`),
  plus libnx `audout` WAV playback (`switch/app/source/audio_out.cpp`). Evidence: `HOST_TESTED`
  (`tests/test_media.cpp`), `CROSS_COMPILED`.
- Added **MemoryStore, unified 15-tool sandboxed `ToolRegistry`, personas, thinking/tool parsers,
  slash commands (`/pdf`, `/img`, `/vid`, `/audio`, `/lua`, `/calc`, `/remember`, `/plan`, ...),
  and multi-step `cloud_chat_agent`** (`include/tn/memory_store.hpp`, `include/tn/tools.hpp`,
  `include/tn/agent.hpp`). Evidence: `HOST_TESTED` (`tests/test_tools.cpp`), `CROSS_COMPILED`.
- Added **CPU/GPU/Hybrid execution planner** (`include/tn/hybrid.hpp`,
  `src/backends/cpu/backend_registry.cpp`), `Engine::Options::matvec_accelerator` / `gpu_layers`
  hook, and a **deko3d Q8_0/F32 compute shader** (`switch/app/source/gpu_q8_matvec.comp`,
  `switch/app/source/gpu_probe.cpp`) gated by an automatic runtime self-parity check (CPU remains
  default; opt-in via Settings). Evidence: `HOST_TESTED` (`tests/test_hybrid.cpp`), `CROSS_COMPILED`.
- Expanded the native UI to **20 screens** (`Audio Studio` and `Tools & Docs` added, interactive
  `Video Studio`, offline procedural `Image Studio`, interactive `Settings` bindings) and added
  host CLI commands `pdf`, `image-local`, `video-local`, `audio-local`, `tool`. Evidence:
  `HOST_TESTED` (`tests/test_ui.cpp`; **150 tests, 1954 checks, 0 failures**), `CROSS_COMPILED`
  (`TegraNova.nro` `2,679,950` bytes, 0 warnings).

### Switch library and workspace

- Packed hardware diagnostics and the GPU probe into the main NRO.
- Added hardware-aware starter models, online file selection, SHA-256 downloads, resume from the
  persisted queue and automatic chat activation after validation.
- Reworked the dashboard and library. English is the default and Settings also offers German
  and Turkish. Turkish uses English fallback for some strings.
- Added a persistent offline Lua workspace with explicit run and edit controls and code import
  from local chat.
- Fixed the Switch HTTPS transport to send request bodies and stream redirects and model files
  without accumulating the file in RAM.

### Added

- Guided first launch and a reopenable setup walkthrough for models, local chat, providers and the gallery.
- Separate Switch Cloud Chat with Kilo Auto Free, NVIDIA NIM, Groq, TryFlama and OpenRouter.
- Offline PNG/JPEG gallery and optional Google Nano Banana 2.1 image generation with SD export.
- Feedback notices now render for requests, validation failures and saved output.

### Fixed

- Use the explicit GGUF attention head width for Qwen3 inference and model memory estimates.
  Verified with a real Qwen3 0.6B checkpoint on the Windows CPU. See TEST_REPORT.md for evidence.

### Earlier additions

- Switch session logs capture startup, the first presented frame, navigation, model loading,
  generation and graceful shutdown. The Logs screen shows the SD log status and recent events.
- Added a touch Exit button, a Switch-themed README hero, a launcher mark and an embedded chat
  background. Artwork was produced with ImageGen.
- Added a loopback llama.cpp preset and optional read-only tool calling to the Windows text chat.
  The desktop workflow can export H.264 zoom clips from locally generated images.

- Switch build links mbedTLS 2.28.10 (`TEGRANOVA_WITH_MBEDTLS=1`) and embeds the Mozilla CA bundle (`third_party/cacert.pem`, generated into `src/providers/cacert_data.cpp` by `scripts/embed_cacert.py`). Certificate and hostname verification are required; an unparsable bundle refuses the connection. Evidence: `CROSS_COMPILED` (`switch/app` NRO builds in WSL with devkitA64; the NRO grew from about 1.0 MB to 1.6 MB because the hub search now keeps the mbedTLS code). Not exercised over the network on Switch hardware.

- Post-download smoke test (`tegranova smoke -m FILE [--register]`): greedy completion of a fixed prompt, compared token-for-token against a reference stored per GGUF SHA-256 under `<data>/smoke/`. Evidence: `HOST_TESTED` (unit tests against the generated tiny model). Smoke runs reuse the engine that is already loaded (`run_smoke_test_loaded`), so a model is never held twice. An auto-registered reference only proves self-consistency and is flagged as `reference_recorded`. A user cancel ends the run as `cancelled`; a deadline ends it as `timeout`. Evidence: `HOST_TESTED` (`tests/test_smoke.cpp`; host suite at the time: 941 checks in 87 tests, 0 failures; current count 1016 checks in 95 tests). Not run on Switch hardware.
- Hub search on the Switch: X on the Hugging Face or Civitai screen opens the software keyboard and runs one blocking search through the shared `hub_search_hf` / `hub_search_civitai` (`src/providers/hub.cpp`), which the host CLI uses too. Rows show repo or model name, downloads, a size hint and the base model or gated state. Only the list is filled; nothing is downloaded from the screen. Tokens are read from `credentials.json` and are not shown. Civitai search drops NSFW entries. The Civitai search parser now reads model versions and files, so base model and file size are filled in. Evidence: `HOST_TESTED` (`tests/test_hub_search.cpp` with `MockTransport`; host suite 969 checks in 91 tests, 0 failures) and `CROSS_COMPILED` (`switch/app` NRO builds in WSL). Not run against live Hugging Face or Civitai from the console; the HTTPS path on Horizon is untested on hardware.

- Local API on the Switch: X on the Settings screen starts and stops the server, L switches LAN access (only while the server is stopped; LAN always requires the token). The server is poll-driven, so it is served from the UI loop and no thread is created on Horizon. Requests are handled on the UI thread, which means the UI pauses while one is served; a client that stalls is cut off after 3 s per read. The token is 256 random bits from `randomGet`, stored as `api_token` in `credentials.json` before the listener opens. The server restarts on launch when it was running at the last exit. Settings and footer show the live state (port, LAN, token required). Evidence: `HOST_TESTED` (`tests/test_api_socket.cpp`, `tests/test_api.cpp`, `tests/test_config.cpp`, `tests/test_ui.cpp`; host suite 1042 checks in 101 tests, 0 failures) and `CROSS_COMPILED` (`switch/app` NRO builds in WSL with devkitA64, 0 warnings, 1757217 bytes). Not run on Switch hardware; no LAN client has connected to the console build.
- Switch Models screen runs the smoke test on each freshly loaded model before chat can use it. A failed run does not activate the model and the notice says why. The first run on a file stores its output as the reference and says so. Evidence: `CROSS_COMPILED` (`switch/app` NRO links with the smoke test object, WSL devkitA64). Not run on Switch hardware; no timing on A57 has been measured.

- Forward-pass parity for the dense families: the engine's last-position logits for llama, qwen2 and qwen3 (tiny generated checkpoints) match an independent float64 reference within 1e-5 (observed maximum about 1.2e-7). The reference is `scripts/reference_tiny_llama.py`, which writes the generated `tests/reference_tiny_logits.hpp`. Limits: the weights are synthetic and the tiny head size makes RoPE pairing only weakly visible, so this guards tensor layout, norm placement, GQA and the output projection more than RoPE itself. Evidence: `HOST_TESTED` (`tests/test_architectures.cpp`; host suite 1016 checks in 95 tests, 0 failures). Not real Qwen or Llama weights; not run on Switch hardware.

- Loader tests for the dense families llama, qwen2 and qwen3 (with Q/K-norm tensors) on generated tiny checkpoints: load, architecture and QK-norm flags, finite and repeatable logits; an unknown architecture returns an error instead of throwing. Evidence: `HOST_TESTED` (`tests/test_architectures.cpp`; host suite 1001 checks in 94 tests, 0 failures). These are not real Qwen or Llama weights and were not run on Switch hardware.

- Local chat archives with migration, interrupted-write recovery and Switch controls for creating, reopening and scrolling conversations.
- Device-side GGUF LoRA selection, local text prompt templates, and a paged installed model list with compatibility checks.
- Hugging Face search and verified downloads in the Windows companion, offline image generation through stable-diffusion.cpp, and Ollama, an authenticated local API and TryFlama chat presets.
- Cross-compiled a deko3d FP32 matrix-vector diagnostic with CPU parity, observed CPU core mask and wall-clock timings. Run it explicitly with Y.
- Added hosted text chat through Kilo Gateway, NVIDIA NIM, Groq and OpenRouter in the Windows companion, plus an SD installer that verifies copied files.

### Fixed

- Use the unused part of the libnx application heap for Horizon model preflight. Previously, the
  kernel's free memory figure excluded the heap reservation itself.
- Apply log redaction before delivery to every sink and keep each event on one line. Report SD
  write failures and synchronise each successful event through the libnx file driver.
- The Settings footer said the credentials were obfuscated. They are stored in plain text in `credentials.json`; the footer now says so. Encryption at rest is not implemented.
- Qwen2 and Qwen3 now rotate the two head halves for RoPE. Llama retains adjacent pairs.
- CPU worker startup and dispatch completion are synchronized. Horizon workers are assigned to cores reported by the process mask, and the CLI benchmark reports actual participants.
- **Evidence honesty**: TASK_LEDGER no longer claims LoRA, extension or video runtime code that
  does not exist, and cites only files in the tree (`scripts/check_claims.py` enforces this).
  GPU_OPERATOR_MATRIX downgrades every kernel without a committed test to `IMPLEMENTED`.
  ROADMAP/PROJECT_STATE/README corrected (no background generation thread; the earlier no-LoRA
  statement was replaced by the CPU LoRA entry below).
- **Chat**: one shared system prompt for console and host UI; a context too small to fit the
  request now shows a clear notice instead of sending an impossible request; trimming returns an
  empty prompt for a non-positive budget or a budget below the template overhead.
- **UI**: notices expire after 7 s and the console redraws when they do; a changed notice
  restarts its TTL (`tick_notice`, host-tested).
- **Benchmarks**: the host CLI and the NRO write `benchmarks/latest.json` through one shared
  writer (`src/runtime/thread_pool.cpp`), newest first, eight runs kept.
- **Compatibility**: a diffusion GGUF is `EXPERIMENTAL` but never activatable (previously the
  image-less build offered it for loading). `tests/test_compat.cpp` covers diffusion, memory
  refusal, unsupported tensors and the normal llama path; `test_core` rejects malformed GGUF.
  MODEL_COMPATIBILITY/ARCHITECTURE/ROADMAP now describe the code that exists.
- **Architecture docs**: reader/quant/tokenizer/chat paths corrected, the nonexistent scheduler
  and LoRA implementation removed; `scripts/check_claims.py` now also validates Markdown paths.

### Added
- **CPU LoRA (llama/qwen GGUF):** `tn::lora` parses `adapter.type=lora`, `adapter.lora.alpha`
  and `*.lora_a`/`*.lora_b` pairs, normalises both GGML orientations and applies
  `scale * B*A` as an F32 tensor override. CLI `--lora FILE [--lora-strength F]`; the NRO does
  not expose it yet. Host test loads a generated tiny llama GGUF with a synthetic adapter and checks
  that logits change; no GPU or console claim.
- `tests/test_quant.cpp`: exhaustive fp16 round-trip (63,488 finite values), bf16 known values,
  Q4_0/Q4_1/Q5_1/Q8_0 layout and fused-dot checks against independent references.

### Removed
- Empty `src/backends/deko3d/` and `src/backends/vulkan/` directories and stale `dist/pkg/`.

## [0.1.0] — 2026-12-07

First CPU-first, offline-capable foundation. **Cross-compiled for Switch, never run on hardware;
host-tested on Windows x86-64.** No GPU, diffusion or video engine.

### Added
- **Core**: `Result`/`Status` error model, ring-buffer logger with secret redaction, JSON
  parser/serializer with depth limit, streaming SHA-256, POSIX/Windows filesystem helpers with
  atomic writes, monotonic clock, fixed thread pool.
- **GGUF engine**: GGUF v2/v3 reader with validation; quant kernels for F32, F16, BF16, Q4_0,
  Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q6_K (portable + NEON); GPT-2 BPE / SentencePiece tokenizer;
  llama2/llama3/qwen2/qwen3/chatml/gemma chat templates; llama/qwen transformer forward pass with
  RoPE, GQA, SwiGLU, KV cache, sampling (greedy/temperature/top-k/top-p/repetition penalty/seed),
  streaming callbacks, cancellation and unload.
- **Runtime/memory**: model-memory budget with 96 MiB reserve, preflight estimate (weights + KV +
  scratch + UI), arena allocator, performance profiles (Battery saver/Balanced/Performance/Custom),
  hard refusal on insufficient memory.
- **Providers**: WinHTTP (host TLS), plain-socket POSIX and mock HTTP transports; Hugging Face and
  Civitai clients (search, filters, model info, files, versions, gated flags); download manager
  with resume, pause, cancel, retry/backoff, SHA-256 and size verification, atomic completion,
  free-space preflight, offline metadata cache and token auth.
- **API**: transport-agnostic `ApiServer` with `/api/version`, `/api/tags`, `/api/ps`, `/api/show`,
  `/api/generate`, `/api/chat` (NDJSON), `/api/pull`, `/api/delete`, `/v1/models`,
  `/v1/chat/completions` (SSE) and an honest 501 `/v1/images/generations`; bearer auth off-loopback,
  LAN opt-in, token generation.
- **UI**: software RGBA rasterizer, embedded Inter subset with stb_truetype, 15 screens, 4 themes,
  EN/DE, Controller-first input with visible focus, touch, Simple/Expert mode, honest disabled
  cards for unimplemented features; identical widget tree rendered to PNG on the host.
- **Switch**: `TegraNova.nro` (libnx framebuffer UI, pad/touch/swkbd, threaded generation,
  cancellation, log/chat persistence, Y benchmark), `TegraNovaDiag.nro` (M0 console report +
  `diagnostics/report.json`), NACP + icon, devkitPro Makefiles.
- **Docs**: README, AGENTS, ROADMAP, ARCHITECTURE, HARDWARE_RESEARCH, MODEL_COMPATIBILITY,
  GPU_OPERATOR_MATRIX, TASK_LEDGER, PROJECT_STATE, NEXT_ACTION, HANDOFF, TEST_REPORT, BENCHMARKS,
  SECURITY, THIRD_PARTY_NOTICES, CHANGELOG, upstream research, German install/troubleshooting/model
  guides.
- **Tests**: 69 host tests / 708 checks covering JSON, SHA-256, fs, quant kernels, hub URL/parse/errors, chat
  history trimming, download
  resume/hash/atomic/cancel, API routing/auth/shapes through the in-process handler **and a real
  socket**, UI state/input/settings.
- **Packaging**: `scripts/package_switch.sh` produces `TegraNova-Switch-v0.1.0.zip` with the SD tree
  and `dist/SHA256SUMS`.

### Fixed during the release cycle
- Prompt processing is cancellable: the engine checks the cancel callback per prompt token, and the
  device passes a pad-polling cancel function, so B works before the first generated token. A
  prefill cancellation returns a cancelled result instead of an error bubble.
- The console benchmark now writes `benchmarks/latest.json` in the host schema (model, quant,
  threads, ctx, pp/tg tok/s, peak memory, timestamp, note `device benchmark`), so the Benchmark
  Center shows real console runs. Model selection starts at `settings.last_model`, not index 0.
- Context trimming measures the formatted chat prompt (template overhead included), halves an
  oversized newest message until it fits, and shows "older turns dropped" instead of silently
  overflowing the context window.
- Release ZIP stages the GPL text, THIRD_PARTY_NOTICES and the OFL/stb licence files.
- ROADMAP no longer claims an SD throughput probe or CPU/GPU microbenchmarks that do not exist;
  README marks cancellation/unload as IMPLEMENTED (not automated-tested); M0 and install docs
  state the real evidence.
- Prompt processing is cancellable: `eval()` accepts the cancel predicate and checks it per
  prompt token, so B also stops a long prefill instead of freezing until the first token. The
  console benchmark now writes the same `benchmarks/latest.json` schema as the host, and the
  release ZIP ships GPL/OFL/stb licence files.
- Device chat no longer re-scans the SD card per token: the transcript is redrawn from the cached
  `UiState` at most every 200 ms, `notice` survives `refresh_state()`, history is trimmed to the
  context window (with a visible warning), and the benchmark reuses a resident engine.
- Model selection is one action: L/R picks a GGUF and A loads it directly (or unloads it when the
  same file is already active). `tegranova serve --lan --no-token` is rejected instead of silently
  generating a token.
- Clean AArch64 build reports zero warnings (dead helpers removed, quant parentheses fixed, stb
  unused-function noise suppressed locally in `font.cpp`).
- Use-after-free in `/api/pull` and `/api/delete` when only one of `name`/`model` was present: the
  fallback `operator[]` could reallocate the JSON member vector while a reference into it was held.
  Values are now read into locals first, with a regression test using a single-key body.
- Dangling `json.to_json().members()` iterations in the API response builders; the `Json` is bound
  to a local before iterating.
- Hugging Face resolve URLs now percent-encode repository/revision/file path segments (space,
  `#`, `?` no longer produce invalid URLs); test added.
- devkitPro Makefiles used the host linker (missing `LD := $(CXX)` export) and did not include
  `switch_rules` before computing includes; both NROs now link correctly.
- Switch sources adapted to current libnx: `padGetButtonsDown`/`HidNpadButton_*` instead of the
  removed `hidScanInput`/`KEY_*`, `InfoType_CoreMask` instead of the removed thread-core-mask info
  type, `hosversionGet()` + `HOSVER_*` instead of nonexistent accessors.
- `usable_model_memory()` moved from the desktop platform into `src/memory` so the Horizon build
  and diagnostics link without desktop code.
- `tegranova serve` never accepted a connection: a scoped Winsock guard called `WSACleanup()`
  before `accept()` ran, invalidating the listening socket. Winsock is now initialised once per
  process, and a real socket test covers `/api/version`, `/api/tags`, 404 and bearer auth.
- Loopback serving no longer demands a token by default; LAN (`--lan`) still forces one.
- Device chat lost its transcript because every `refresh_state()` rebuilt `UiState` from scratch.
  The session now lives in a device-side vector, is restored from `chats/session.json` on start,
  saved after each turn and re-applied after refreshes; the token callback redraws so the screen
  is not frozen during generation.
- Model selection on the Models screen: L/R cycles the scanned GGUF list, A loads or unloads the
  selected file; the benchmark key reuses a resident engine instead of loading a second copy.
- `/api/delete` now refuses to delete a model whose name was not requested and compares the path
  with a trailing separator, closing both a wrong-file and a prefix-escape bug.
- Download filenames derived from URLs are sanitised (query strings, separators, `..`, control
  characters) so a hostile provider name cannot escape the download directory.
- README/BENCHMARKS/ROADMAP/TEST_REPORT/HANDOFF quoted a stale greedy completion; the verified
  output is `The capital of France is Paris.` (14 prompt tokens, 7 generated, EOS).

### Known limitations
- No hardware test; all on-console claims are `BLOCKED`.
- GPU backends are stubs; diffusion, video, LoRA application and extension workflows are absent.
- Switch build has no TLS; the in-app hub reports this instead of browsing.
- API server is not started by the NRO; the host CLI provides it.
- gemma/phi/MoE architectures are rejected, not approximated.
