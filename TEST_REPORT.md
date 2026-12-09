# TEST_REPORT.md — 2026-12-08, v0.1.0

Everything below was actually executed on the development machine unless marked otherwise.
Nothing was executed on Nintendo Switch hardware.

## 2026-12-09 CPU wave 3 — batched prefill, online softmax, zero-allocation decode & Q3_K NEON fix

- MSVC Release passed **214 tests, 8204 checks, 0 failures** (`tn_tests.exe`); the previous
  committed run was **171 tests, 3660 checks**. The Wave 2 section below had recorded
  199/6766 as its baseline; that was wrong.
  - `tests/test_quant_wave2.cpp` (15 tests): the 12 Wave 2 tests, minus the removed
    `swiglu_f32_fast` test, plus four new tests:
    - `quant_online_softmax_matches_two_pass_reference`: running max/sum accumulation
      matches the two-pass softmax within 1e-5, and logits of 1000/1001/999 stay finite.
    - `quant_matmul_batch_matches_individual_matvec`: `quant::matmul_parallel` equals
      per-column `row_dot_scalar` for 5 tokens x 8 Q4_K rows, and refuses a short stride.
    - `engine_batched_prefill_matches_token_serial`: a 7-token Q8_0 llama prompt gives the
      same logits with `prefill_batch = 1` and `prefill_batch = 4` (within 1e-6). The tile
      path covers dense layers only; MoE and fused-QKV models keep the token-serial loop.
    - `engine_token_loop_allocates_no_scratch`: greedy generation leaves
      `Engine::hot_path_allocations()` at 0.
- Fixed the Q3_K NEON sign-extension bug in `src/backends/cpu/quant.cpp`: the low two bits
  were subtracted from 4 in `uint8`, so 0 became 252; `vmovl_u8` then widened it to +252.
  The code now reinterprets as `int8` and uses `vmovl_s8`, so the value is -4. Audited the
  other NEON dot paths (`dot_q4_0_q8`, `dot_q4_K_q8`, `dot_q6_K`): they subtract in signed
  16-bit lanes or already reinterpret to `int8`, so they did not have the same defect.
- Removed the unused `quant::swiglu_f32_fast` and its test; the engine uses
  `quant::swiglu_f32`. The fused RMSNorm/SwiGLU kernels are scalar; the roadmap now says so.
- Clean WSL2 devkitA64 GCC 16.1.0 cross-compile from a new space-free copy in `/tmp/tn_w3`
  (`src`, `include`, `third_party`, `switch/app`):
  - `TegraNova.nro` **3,458,190 bytes**, SHA-256
    `38300041d8f8d0be6d27cadfbd0f4a04f70bfd20dff764cfb78b2fa7a1e24c35`, **0 errors,
    0 warnings**; copied to `dist/switch/TegraNova.nro`.
- Evidence: batched prefill, online softmax and the allocation audit are `HOST_TESTED`; the
  ARM64 NEON `dot_q3_K`/`dot_q6_K` paths, core pinning and the NRO are `CROSS_COMPILED` only.
  No console run, no emulator run in this cycle, and no tok/s measurement for batched prefill
  or int8 activations.

## 2026-12-09 3-Tier Hybrid CPU/GPU/RAM Engine, Quantized KV & AOT Model Compiler

- MSVC Release passed **171 tests, 3660 checks, 0 failures** (`tn_tests.exe`):
  - `tests/test_hybrid_compiler.cpp` (7 tests): 3-tier 7B Switch/laptop streaming planner
    (`ComputeMode::HybridStreaming`), AirLLM 1-layer RAM streaming logit parity (`<1e-5`),
    `Fp16`/`Q8_0` KV cache compression & greedy argmax parity, cooperative CPU+GPU row-split
    matvec + PowerInfer FFN threshold, lossless greedy Prompt-Lookup speculative decoding,
    AOT compiler GLSL 430 / C++17 / WebGPU WGSL + HTML emission (`compile_model` tool #22 +
    `/compile`), and `Q4_0`/`Q4_K` uint32 shader decoding parity against `quant::matvec_parallel`.
- Host CLI smoke checks (`tegranova.exe`):
  - `hybrid-plan -m build/cli_compile_smoke/tiny.gguf --mode hybrid_stream --switch --json`
    and `compile -m build/cli_compile_smoke/tiny.gguf --target wgsl --switch` (emitted
    `.wgsl`, `.html`, `_compiled_plan.json`, then removed temporary test GGUF artifacts).
  - Regenerated EN + DE screenshots via `tegranova.exe ui --root testdata/sd --all` and
    visually inspected `docs/screens/settings.png` & `docs/screens/de/settings.png`.
- Clean WSL2 devkitA64 GCC 16.1.0 cross-compile (`make clean` + `make -j4` in `/tmp/tnbuild/switch/app`):
  - `uam -s comp` compiled expanded 4-mode `switch/app/source/gpu_q8_matvec.comp` (`Q8_0`/`F32`/`Q4_0`/`Q4_K`)
    into `gpu_q8_matvec.dksh`; ARM64 NEON `dot_q4_0`/`dot_q4_K` and all sources built cleanly with **0 errors and 0 warnings**.
  - Built `TegraNova.nro` (**3,110,030 bytes**).
- Packaged `dist/TegraNova-Switch-v0.1.0.zip` (**1,685,949 bytes**) via `scripts/package_switch.sh`,
  and verified `dist/SHA256SUMS` (`OK` on both ZIP and NRO).

## 2026-12-08 Offline BM25 RAG, Multi-Step Workflows, Graphite Web Companion & Chat Compactor

- MSVC Release passed **165 tests, 2293 checks, 0 failures** (`tn_tests.exe`):
  - `tests/test_rag_workflows.cpp` (3 tests): `RagIndex` indexing across `workspace/`, PDF 1.4
    (`handbook.pdf` via `load_file_for_render`), `outputs/artifacts/`, and `chats/` with BM25
    ranking & `cache/rag_index.json` persistence; `WorkflowManager` 5 built-in presets
    (`cinema_trailer`, `research_report`, `code_lab`, `audio_pack`, `daily_snapshot`), custom JSON
    roundtrip, `{{input}}`/`{{prev_output}}`/`{{prev_file}}` chaining, and `workflows/last_run.json`;
    21-tool `ToolRegistry` (`rag_index_rebuild`, `rag_query`, `list_workflows`, `run_workflow`);
    `compact_chat_history` and `/reindex`, `/rag`, `/ask`, `/workflow`, `/compact`, `/help` slash commands.
  - `tests/test_api.cpp` (`api_web_companion_ui_and_tools_rag_workflow_routes`): verified `GET /ui`
    Graphite Web Companion HTML shell, Bearer `401` enforcement on `/api/tools`, and live execution
    of `/api/tools`, `/api/tools/run`, `/api/rag/reindex`, `/api/rag/query`, `/api/workflows`, and
    `/api/workflows/run`.
- Host CLI smoke checks (`tegranova.exe`):
  - `rag index --root build/cli_smoke` (`Indexed 1 files (1 chunks, 90 bytes)`) and `rag query -p "Maxwell Tegra X1"`.
  - `workflow list` (all 5 presets) and `workflow run research_report -p "Maxwell Tegra X1"`
    (generated `outputs/documents/research_brief.pdf`).
  - Regenerated all 21 EN + 21 DE screens + `vkb_overlay.png` via `tegranova.exe ui --root testdata/sd --all`
    and visually inspected `docs/screens/extensions.png` & `docs/screens/de/extensions.png`.
- Clean WSL2 devkitA64 GCC 16.1.0 cross-compile (`make clean` + `make -j4` in `/tmp/tnbuild/switch/app`):
  - Built `TegraNova.nro` (**3,007,630 bytes**) with **0 errors and 0 warnings**.
- Packaged `dist/TegraNova-Switch-v0.1.0.zip` (**1,653,731 bytes**) via `scripts/package_switch.sh`,
  and verified `dist/SHA256SUMS` (`OK` on both ZIP and NRO).

## 2026-12-08 `unslop-anything` Graphite UI redesign, module consolidation & cleanup

- MSVC Release passed **161 tests, 2179 checks, 0 failures** (`tn_tests.exe`) after consolidating
  8 fragmented `.cpp` files (`time.cpp` -> `status.cpp`, `benchmark.cpp` -> `thread_pool.cpp`,
  `language.cpp` -> `state.cpp`, `hub_search.cpp` -> `hub.cpp`, `memory_store.cpp` ->
  `tool_registry.cpp`, `hybrid_planner.cpp` -> `backend_registry.cpp`, `http_stream.cpp` ->
  `http.cpp`, `cinema_engine.cpp` -> `video_gen.cpp`), deleting unused scripts (`dkp_install` /
  `update_counts`) plus dead C++ helpers (`last_error`, `format_bytes`, unused icon glyphs),
  and applying the `erkamyaman/unslop-anything` (`monochrome` + brand accent) UI redesign.
  - Added WCAG AA relative-luminance contrast test in `tests/test_ui.cpp` verifying `>= 10.0` on
    background and `>= 4.5` on `muted`, `faint`, and `on_accent` across all 4 themes (`midnight`,
    `aurora`, `paper`, `contrast`), plus Dashboard Zone 1 touch navigation.
- Regenerated all 21 EN + 21 DE screens + `vkb_overlay.png` via `tegranova.exe ui --all` and
  visually inspected `dashboard.png`, `chat.png`, `video.png`, `connectors.png`, `tools.png`,
  `audio.png`, `hardware.png`, `settings.png`, `benchmarks.png`, `setup.png`, `logs.png`,
  `vkb_overlay.png`, and German variants (`de/dashboard.png`, `de/settings.png`).
- Clean WSL2 devkitA64 GCC 16.1.0 cross-compile (`make clean` + `make -j4` in `/tmp/tnbuild/switch/app`):
  - Built `TegraNova.nro` (**2,864,270 bytes**) with **0 errors and 0 warnings**.
- Packaged `dist/TegraNova-Switch-v0.1.0.zip` (**1,584,227 bytes**) via `scripts/package_switch.sh`,
  verified `dist/SHA256SUMS` (`OK` on ZIP and NRO), and ran `python scripts/check_claims.py`
  (`34 tasks; 153 markdown checks`, 0 errors).

## 2026-12-08 MCP connectors, offline Cinema AVI studio, 10-format renderers & Pop-Up VirtualKeyboard

- MSVC Release passed **160 tests, 2156 checks, 0 failures** (`tn_tests.exe`).
  - `tests/test_mcp.cpp` (3 tests): 8 MCP presets, YouTube URL extraction, HTTPS/LAN URL validation,
    atomic `mcp_servers.json` & `mcp_tokens` persistence without log leakage, `MockTransport`
    JSON-RPC 2.0 `initialize`/`Mcp-Session-Id`/`tools/list`/`tools/call` across plain JSON and
    `text/event-stream` SSE framing, dynamic `ToolRegistry` `mcp_*` bridging, and `/mcp` slash commands.
  - `tests/test_cinema.cpp` (3 tests): `Canvas::encode_jpeg` SOI/EOI check, spec-compliant RIFF
    `AVI1`/`MJPG` (`hdrl`/`avih`/`strh`/`MJPG`/`movi`/`00dc`/`idx1`) encoding, all 12 camera
    presets + 6 LUT looks + Keyframe A->B `keyframe_morph`, `.avi`/`.gif`/PNG/`.json` generation,
    `generate_cinema_video` tool, and `/cinema` slash command.
  - `tests/test_renderers.cpp` (2 tests): detection & rendering across all 10 formats (Markdown,
    Code, JSON, CSV/TSV, SVG vector shapes, PNG/BMP/PPM images, decoded WAV PCM16 waveform peaks,
    PDF 1.4 text preview, Hex dump, PlainText).
  - `tests/test_vkb.cpp` (2 tests): `VirtualKeyboard` controller navigation/typing, DE QWERTZ
    UTF-8 umlaut single-press backspace, `Lower`/`Upper`/`Symbols` cycling, touch keycaps and
    suggestion chips, submit/cancel, and non-blank dock rendering.
  - `tests/test_ui.cpp`: updated screen table (`Screen::Count == 21`, 18 expert / 10 simple) plus
    `Connectors` screen, `Cinema` screen, `Tools` multi-format viewer overlay, and `VirtualKeyboard`
    input interception coverage.
- Host CLI smoke checks (`tegranova.exe`):
  - `cinema --camera bullet_time --look cyberpunk --title "TEGRANOVA" --frames 8 --fps 12`:
    generated `.avi` (`104,274` bytes), `.gif` (`71,773` bytes), and 8 PNG frames.
  - `mcp list`: listed 5 seeded MCP presets; `render-file`: rendered `smoke.pdf` (`PDF 1.4`) to PNG.
  - `ui --all --lang de`: generated all 21 screens + `vkb_overlay.png`; visually inspected
    `dashboard.png`, `connectors.png`, `video.png`, `tools.png`, `chat.png`, `settings.png`,
    `vkb_overlay.png`, and `render_pdf.png`.
- Clean WSL2 devkitA64 GCC 16.1.0 cross-compile (`make clean` + `make -j4` in `/root/tnbuild/switch/app`):
  - Built `TegraNova.nro` (**2,892,942 bytes**) with **0 errors and 0 warnings**, including
    UAM compilation of `gpu_probe.dksh` + `gpu_q8_matvec.dksh` and `audout` support.
- Packaged `dist/TegraNova-Switch-v0.1.0.zip` (**1,596,462 bytes**) via `scripts/package_switch.sh` and verified
  `dist/SHA256SUMS` via `sha256sum -c`. Physical Nintendo Switch hardware tests remain pending.

## 2026-12-08 multimodal studio, agentic tools & hybrid GPU shader update

- MSVC Release passed **150 tests, 1954 checks, 0 failures** (`tn_tests.exe`).
  - `tests/test_pdf.cpp` (5 tests): `%PDF-1.4` header/xref offset verification, Markdown headings,
    shaded code blocks, escaping, German WinAnsi encoding, multi-page pagination, and chat-to-PDF /
    chat-to-Markdown atomic export.
  - `tests/test_media.cpp` (5 tests): deterministic rendering across all 9 image presets + JSON
    vector scene PNG round-trip, valid `GIF89a` NETSCAPE2.0 animation encoding, Stage-A video
    frame generation + `ken_burns` over PNG, WAV PCM16 RIFF round-trip, and `melody`/`sfx`/`ambient`/
    `speech` synthesis.
  - `tests/test_tools.cpp` (6 tests): sandbox traversal rejection, scientific math parser, atomic
    `MemoryStore` persistence, all 15 `ToolRegistry` tools, `<think>` & `<tool_call>` parsers,
    slash command dispatch, and multi-step `cloud_chat_agent` with `MockTransport`.
  - `tests/test_hybrid.cpp` (4 tests): default `choose_backend()` remains CPU, `plan_hybrid_execution`
    for `CpuOnly` / `HybridExperimental` / `GpuExperimental`, `Engine` `MatvecAccelerator` logit
    parity against CPU on tiny GGUF, and new `Settings` persistence/validation.
  - `tests/test_ui.cpp`: updated screen table (`Screen::Count == 20`, 17 expert / 9 simple) and
    render tests covering `Audio`, `Tools`, `Video`, and `Settings`.
- Host CLI smoke checks (`tegranova.exe`):
  - Generated 1-page PDF (`1,591` bytes), `circuit` 512×512 PNG (`17,595` bytes), `orbit` 24-frame
    GIF89a (`60,547` bytes) + PNG frames, `melody` stereo WAV (`414,584` bytes), evaluated
    `sqrt(144)+2^5` -> `44`, and rendered all 20 screens via `tegranova.exe ui --all --switch`.
    Inspected `audio.png`, `tools.png`, `video.png`, `settings.png`, and `image.png`.
- Clean WSL2 devkitA64 GCC 16.1.0 cross-compile (`make clean && make -j4` in `/root/tnbuild/switch/app`):
  - Built `TegraNova.nro` (**2,679,950 bytes**) with **0 errors and 0 warnings**, including
    UAM compilation of `gpu_probe.comp` and `gpu_q8_matvec.comp` plus libnx `audout` support.
- Packaged `dist/TegraNova-Switch-v0.1.0.zip` (**1,482,042 bytes**) via `scripts/package_switch.sh`
  and verified `dist/SHA256SUMS` with `sha256sum -c`. On-console execution of `TegraNova.nro`,
  `audout` WAV playback, and the deko3d Q8_0 parity self-test remain `CROSS_COMPILED` pending hardware.

## 2026-12-08 single-NRO library acceptance

- MSVC Release passed **1447 checks in 129 tests**. Coverage includes streamed chunked HTTP,
  redirect credential handling, range validation, catalog file filtering and cache records,
  touch selection and activation, language switching, and Lua execution with resource limits.
- TegraNova downloaded the 144,811,360-byte SmolLM2-135M-Instruct Q8_0 from the public
  Bartowski Hugging Face repository and verified its SHA-256. A fresh CPU run from the exact
  installed file produced “The capital of France is Paris.” in seven tokens.
- The Civitai live search returned eight rows. Real model detail returned four valid
  Safetensors files for model 402462. Anonymous download of the 16.6 MiB asset received
  HTTP 401. The authenticated transfer and native image-model execution remain unverified.
- The real first Qwen4-35B-A3B Q2_K GGUF shard is 10,948,256 bytes with SHA-256
  `6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1`.
  Header inspection identifies `qwen4exp`. The estimated Switch profile reports `remote_only`
  and the native Windows engine refuses that architecture. The advertised three shard sizes
  total 27,864,673,920 bytes, beyond both Switch RAM and the development host's free storage.
  No Qwen4 text was generated in this run.
- A Lua calculation printed `sum of squares 55`. The host snapshot showed the source and
  real output. The host also rendered live Hugging Face and Civitai results, Turkish navigation
  and the complete English screen set.
- The integrated app and GPU diagnostics cross-compiled as a single devkitA64 NRO. The
  2,335,886-byte NRO and ZIP passed SHA-256 verification. The ZIP and a staging run of
  the PowerShell installer each contained exactly one NRO. The physical Switch was
  disconnected. Native TLS, download and resume, Lua execution and the GPU probe still
  need hardware acceptance.

## 2026-12-08 studio and model acceptance

- Windows MSVC Release completed **1392 checks in 116 tests with zero failures**. The Qwen3
  width regression failed before the engine change. Coverage includes KV metadata, Zephyr
  formatting, setup navigation and settings migration, provider selection, PNG decode and
  preview pixel output, invalid image encoding, credential persistence and rendered notices.
  The compiler still reports its pre-existing float conversion warning in the tokenizer.
- Real Windows CPU generation in TegraNova used local GGUF files and temperature 0.

  | Model | Answer | Generated tokens |
  | --- | --- | ---: |
  | Qwen2.5 0.5B Instruct Q4_0 | The capital of Germany is Berlin. | 7 |
  | Qwen3 0.6B Q4_K_M | The capital of Italy is Rome. | 11 |
  | SmolLM2 135M Instruct Q8_0 (`llama` architecture) | The capital of France is Paris. | 7 |
  | TinyLlama 1.1B Chat Q4_K_M | The capital of France is Paris. | 7 |

- Applying a synthetic rank-one GGUF LoRA to the real TinyLlama output projection changed the
  same deterministic prompt from Paris to repeated Tokyo and Berlin tokens. This fixture was
  deliberately constructed to change logits and is not a trained adapter.
- Kilo Auto Free answered a live prompt without a key through the Windows HTTPS client.
  NVIDIA NIM and Gemini live generation were not run because no project keys were configured.
  The Google test used an Interactions API fixture with a decodable PNG.
- Windows stable-diffusion.cpp generated a fresh 256×256 lighthouse PNG with Tiny SD, 20
  steps and seed 42. CPU ran the text encoder and VAE, and Vulkan ran diffusion on Intel
  Iris Xe. The shared gallery renderer displayed the decoded file at 1280×720. FFprobe
  confirmed its video export is 1280×720 H.264 with 96 frames. The video regression script
  passed its fixture and existing-file checks. The host also rendered the
  actual Qwen3 reply in the local chat and generated EN and DE captures of all 17 screens.
- devkitA64 and libnx built both NROs without compiler warnings or errors. The application
  is 1,913,998 bytes and diagnostics is 540,705 bytes. `sha256sum -c dist/SHA256SUMS`
  verified the archive and both NROs. The isolated Eden instance stopped at emulator
  initialization before launching this build. No new Horizon runtime evidence was recorded.
- Native offline image/video generation, legacy Qwen and Qwen4 execution and additional Llama
  architectures remain unverified or unsupported. Image generation through Nano Banana
  requires online access.

## 2026-12-08 earlier acceptance run

- Windows MSVC Release: 1077 checks in 108 tests, 0 failures. New checks cover log redaction in
  every sink, preserved sessions, the bounded exit touch target, embedded raster clipping,
  the loopback llama.cpp request and the read-only tool round trip with scripted responses.
- Both NROs cross-compiled under WSL2 with devkitA64 and libnx. The app is 1,815,694 bytes and
  the diagnostic build is 540,705 bytes. Both build logs contained zero compiler warnings.
- Eden 0.2.1, OpenGL on Intel Iris Xe, using a local virtual SD with the SmolLM2 Q8_0 fixture.
  The packaged app displayed the dashboard, Models and Chat. The SD log contains the session start,
  first frame and screen transitions. The emulated kernel reported 2 MiB outside the libnx reservation,
  while the app heap probe found 3277 MiB available inside it. The model was listed and passed
  compatibility preflight. Token generation and a graceful exit were not confirmed in Eden.
- Windows llama.cpp b13071 returned Berlin from Qwen2.5-0.5B Q4_0 and reported 4 of 25 layers
  assigned to Vulkan, with the remaining layers on CPU. SmolLM2 also returned Berlin in a
  separate llama.cpp CLI run. The new TegraNova loopback client and tool call use mock-transport
  checks. The attempt to start the live server as part of the composite command was blocked
  by the execution policy.
- Windows stable-diffusion.cpp generated a fresh 256×256 PNG with Tiny SD, 12 steps, CPU
  text encoder and VAE, and Vulkan diffusion on Intel Iris Xe. FFmpeg exported 96 frames of
  1280×720 H.264. The video regression script verified a 48-frame fixture and preserved an
  existing output on a repeated call.
- Verified ImageGen artwork as decoded JPEGs and rendered the 1280×720 German chat screen on
  Windows. The README banner shows a Nintendo Switch. The app embeds the launcher mark and
  indexed chat artwork.
- Nintendo Switch hardware measurements, diagnostic GPU parity, Qwen4 generation, native Switch
  hybrid LLM execution and text-to-video inference remain open.

## Smoke test, parity and Switch API wiring

- Host suite at HEAD `d66d7b3`: 1042 checks in 101 tests, 0 failures (`tn_tests.exe`, MSVC Release).
- Parity: llama, qwen2 and qwen3 tiny checkpoints match an independent float64 reference within 1e-5 (observed maximum about 1.2e-7). Synthetic weights only.
- Switch NRO `TegraNova.nro` (WSL, devkitA64, rsync copy of the repo): 0 warnings, 1757217 bytes. `TegraNovaDiag.nro`: 0 warnings, 532513 bytes. Not run on hardware.
- Host UI render (`tegranova ui --all`): Settings and Civitai screens checked visually. Settings shows server state, port 11434, LAN and required bearer token. Civitai shows the offline-cache empty state. This is a host render, not a device screenshot.
- Image generation for banners and logos (Nano Banana Pro/2): no image tool available in this session. Blocked; nothing was generated.

## Local chat, model installation and image update

- Downloaded the official Qwen2.5-0.5B-Instruct Q4_0 GGUF through the Windows library and verified its SHA-256. After correcting Qwen RoPE, it answered `The capital of Germany is Berlin.` on the same prompt as llama.cpp. Peak engine memory was 456.4 MiB on Windows.
- Generated and decoded 256×256 PNGs using Tiny SD, 12 steps, seed 42, and stable-diffusion.cpp `master-1203-da1c031`. CPU sampling took 73.52 s and CPU/Vulkan sampling took 25.91 s in these individual runs. The hybrid result was visually inspected.
- Archive tests cover legacy migration, active chat selection and recovering a backup after an interrupted rename. Both Switch binaries were rebuilt, the package was verified, and both test models were copied to a local SD staging directory.
- Added mocked provider requests for TryFlama, Ollama and the authenticated loopback preset. Account-key calls to TryFlama were not run.

## CPU scheduling and hosted chat update

- Windows, SmolLM2-135M-Instruct Q8_0, three CPU participants. Greedy generation answered the capital-of-France question with Paris. The single run measured 19.33 prompt tok/s, 17.03 generated tok/s and 230.8 MiB peak engine memory.
- Windows WinHTTP smoke: `cloud-chat --provider kilo` using `kilo-auto/free` returned `HELLO` without an API key. The other three providers were exercised with mock HTTP only.
- The PowerShell SD installer passed a dry run, a verified copy of both NROs and a locally available SmolLM2 GGUF, a repeat install and an NRO update against a staging directory.
- Both NROs cross-compiled with devkitA64. The diagnostic NRO compiled its compute shader with UAM 1.1.0 and linked deko3d 0.5.0. The optional Y test writes CPU/GPU FP32 parity and elapsed times. Console execution is pending.

## 1. Environment

| Item | Value |
|---|---|
| Host | Dell Latitude 5530, Intel Core i5-1245U (2P+8E), 16 GB RAM, Windows 11 Pro |
| Host compiler | MSVC 2022 (19.4x), CMake 4.x, Visual Studio 17 2022 generator, x64 |
| Cross toolchain | devkitA64 GCC 16.1.0, binutils, switch-tools, libnx (switch-dev), WSL2 Ubuntu |
| devkitPro path | `/opt/devkitpro`; build tree `/root/tnbuild` (space-free copy) |
| Test model | SmolLM2-135M-Instruct Q8_0 and Q4_K_M GGUF (HuggingFaceTB) |

## 2. Automated host tests

Command: `./build/host/Release/tn_tests.exe`
Earlier Windows result: **77 tests, 876 checks, 0 failures**. Coverage includes archive recovery, the two RoPE pairing layouts, the Qwen4 compatibility verdict and provider request handling.

| Suite | Tests | What is covered |
|---|---|---|
| `test_core.cpp` | 10 | JSON parse/serialize/unicode/depth-limit rejection, SHA-256 known vectors + streaming, fs atomic write/space/path join/list sorted, malformed/truncated GGUF rejection |
| `test_api_socket.cpp` | 2 | Real listener on an ephemeral port: HTTP 200 for `/api/version` and `/api/tags`, 404 for an unknown route, 401 without a token and 200 with it; server stops cleanly |
| `test_quant.cpp` | 8 | All 65,536 fp16 bit patterns vs an independent `ldexp` decoder, bf16 known values, Q4_0/Q4_1/Q5_1/Q8_0 dequant layouts, fused dots vs references decoded from the raw blocks |
| `test_chat_history.cpp` | 7 | Context-window trimming: keeps everything when it fits, drops oldest first, truncates an oversized newest message, empty history, chronological order, refuses a non-positive budget and a budget below template overhead |
| `test_api.cpp` | 8 | `/api/version`, `/api/tags`, `/v1/models` shape, 404/wrong method, honest 503/501, 400 on bad JSON, bearer auth accept/reject, LAN opt-in forces auth, loopback detection, token uniqueness, param parsing, single-key `/api/pull` body |
| `test_download.cpp` | 8 | Free-space preflight, enqueue refusal when disk too small (no HTTP), resume with `Range: bytes=9-` + atomic finish, SHA-256 mismatch removes `.part`, size mismatch keeps `.part`, cancel removes `.part`, already-complete detection, queue roundtrip + malformed task rejection |
| `test_hub.cpp` | 5 | HF search URL + query encoding + auth header, list parsing with `Link` cursor, malformed JSON and 401/403/500/transport errors, model info siblings/LFS/gating, percent-encoded resolve paths, Civitai search/NSFW filter/versions/files/images |
| `test_lora.cpp` | 11 | Synthetic GGUF adapter parser, per-pair `alpha/rank` and missing-alpha scale, both A/B orientations, F16/BF16 tensors, mixed ranks, incompatible-base rejection, architecture/type rejection, and generated tiny llama/qwen2 models whose F32 LoRA overrides change logits |
| `test_compat.cpp` | 5 | Diffusion GGUF never activatable, small llama activatable, insufficient memory, unsupported tensor type and Qwen4 MoE host-only verdict |
| `test_ui.cpp` | 6 | 15-screen table with unique slugs, EN/DE titles, simple (5) vs expert (14) sidebar, `handle_input` navigation/wrap/modes, `build_ui_state` from a synthetic Horizon profile, settings roundtrip, notice expiry |
| Inline in `test_core.cpp` | — | `json_*`, `sha256_*`, `fs_*` groups counted above |

Not covered (honest gaps): live network (tests use `MockTransport`), real GGUF inference in the
suite (done manually, §4), SSE streaming through a real socket, UI pixels (manual review),
on-device behaviour (blocked).

## 3. Cross-compilation

| Target | Command | Result |
|---|---|---|
| `TegraNova.nro` | `make -j6` in `switch/app` | **built**, 995,361 bytes |
| `TegraNovaDiag.nro` | `make -j6` in `switch/diag` | **built**, 532,513 bytes |

Warnings on AArch64: GCC `-Wdangling-pointer`/`-Wmaybe-uninitialized` notes from `Json` copies.
Reviewed; the real cases (iterating `to_json().members()` in `server.cpp`) were fixed. No errors.

NROs are not a runtime test. They prove the code compiles and links against libnx; they do not
prove the app boots, renders, allocates or infers on a console.

## 4. Manual verification performed

| Check | Method | Outcome |
|---|---|---|
| Real CPU inference | `tegranova run -m …Q8_0.gguf --prompt "The capital of France is" -n 40 --temp 0` | `The capital of France is Paris.` (14 prompt tokens, 7 generated, EOS); matches llama.cpp greedy output for the same model |
| LoRA CLI smoke | `tegranova run -m …SmolLM2…Q8_0.gguf --lora /tmp/tn-lora-smoke.gguf -p "The capital of France is" -n 8 --stats` | `The capital of France is Paris.` (14 prompt, 7 generated, 28.98 tok/s); synthetic adapter loaded, no crash |
| HTTP API over a socket | `tegranova serve -m … --port 11559`, then `curl /api/version` and `/api/generate` | `{"version":"0.1.0"}`; real completion `", and I'm"` for 4 tokens at 48.5 tok/s |
| Tokenizer parity | `tegranova tokenize` vs `llama-tokenize` on the same GGUF | identical IDs for tested prompts |
| Streaming chat | `tegranova chat` and `--screen chat` capture | tokens streamed; 37.5 tok/s sample on 1600×900 render |
| Benchmark | `tegranova bench -t 4` | Q8_0 40.2 pp / 29.7 tg tok/s; Q4_K_M 16.3 pp / 20.4 tg tok/s (host) |
| Live HF search | `tegranova ui --online` with WinHTTP | real results (HuggingFaceTB/SmolLM2-135M etc.) with download counts |
| UI rendering | `tegranova ui --all --lang en|de` | 15 screens + DE set; layout reviewed at 1280×720 and 1600×900 |
| Packaging | `bash scripts/package_switch.sh` | ZIP with both NROs, 27 SD dirs, German docs plus `LICENSE`, `THIRD_PARTY_NOTICES.md` and `licenses/{Inter-OFL-1.1,stb-LICENSE}.txt`; `sha256sum -c dist/SHA256SUMS` OK |
| API smoke (host) | `tn_tests` in-process `handle()` and `test_api_socket.cpp` | routing/auth/shape as above; `test_api_socket.cpp` starts a real loopback listener |

## 5. Explicitly NOT tested

- Any execution on Nintendo Switch hardware (no console; `BLOCKED`).
- Switch GPU compute, native image/video generation, Switch LoRA controls and the Switch prompt-template UI.
- On-device TLS/HTTPS, on-device API server, real SD card performance, FAT32 4 GiB behaviour,
  thermals/battery, docked 1080p, sleep/resume.
- Full emulator generation and real-hardware acceptance are pending. See the 2026-12-08 emulator smoke results above.

## 6. How to re-run everything

```bash
cmake --build build/host --config Release && ./build/host/Release/tn_tests.exe
bash scripts/package_switch.sh
# cross-compile: see HANDOFF.md §2
```

A future on-console run must replace §5 with measured results and change the evidence level of
M0/M1/M2 from `CROSS_COMPILED` to `HARDWARE_TESTED` in TASK_LEDGER.json, ROADMAP.md and
PROJECT_STATE.md.
