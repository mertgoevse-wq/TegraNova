# PROJECT_STATE.md — snapshot 2026-12-09, v0.1.0

This file is the single-page truth of where the project stands. Update it every work cycle.

## One-line status

Native Switch homebrew (Atmosphère/libnx) with a 3-tier hybrid CPU/GPU/RAM GGUF engine
(AirLLM/FlexGen layer streaming, FP16/Q8_0 KV cache, cooperative CPU+GPU split matvec,
ARM64 NEON Q4_0/Q4_K kernels, multi-quant deko3d shader Q8_0/Q4_0/Q4_K/F32, and AOT GGUF->GLSL/C++/WGSL
compiler), MCP Connector hub (ChatGPT/YouTube/GitHub/Notion/Slack/Brave/LAN), Higgsfield-style offline
2.5D Cinema `.avi`/`.gif` engine, 10-format native File Viewer, PDF 1.4, procedural Image & WAV Audio +
`audout`, Pop-Up Virtual Keyboard (`VirtualKeyboard`), offline BM25 local RAG indexer, declarative
5-preset workflow runner (`Extensions` UI), zero-config Graphite Web Companion (`GET /ui` + REST
endpoints), offline `/compact` chat compactor, and unified 22-tool agent runtime.
**Host-tested and cross-compiled. Nintendo Switch hardware acceptance is pending.**

## Artifacts

The [Switch ZIP](dist/TegraNova-Switch-v0.1.0.zip) packages one NRO including Diagnostics.
[SHA256SUMS](dist/SHA256SUMS) records the current checksums. The Windows build produces the CLI
and test runner under `build/host/Release`.

## Current cycle — 2026-12-09 CPU wave 3

- Added **batched prompt projection, streaming online softmax and a zero-allocation token
  loop** (`include/tn/quant.hpp`, `src/backends/cpu/quant.cpp`, `include/tn/engine.hpp`,
  `src/engines/llm/engine.cpp`, `tests/test_quant_wave2.cpp`):
  - `quant::matmul_parallel` reads one weight row once and applies it to a tile of prompt
    activations. `Engine::eval_tile` batches Q/K/V, attention-output, gate/up and down
    projections for dense Llama/Qwen/Mistral/Gemma layers (default 4 tokens). MoE,
    fused-QKV Phi-3, layer streaming and accelerator runs keep the token-serial loop.
    Host-tested for exact logits parity against the serial path. No speed measurement.
  - `quant::online_softmax_push` implements a FlashAttention-style running softmax.
    Attention keeps one output vector per head and no `n_head * ctx` score array for F32,
    FP16, Q8_0 and Q4_0 KV caches. Host-tested against two-pass softmax and the independent
    float64 reference.
  - The MoE top-k mask and the sampling score/index scratch are allocated at load.
    `Engine::hot_path_allocations()` reports 0 in the token-loop test.
  - Fixed the Q3_K NEON sign extension (`0 - 4` was widened as +252 instead of -4) and
    removed the unused `swiglu_f32_fast`. The fused RMSNorm/SwiGLU kernels are scalar.
  - The token-serial path still carries the Wave 2 int8 activation option
    (`--int8-activations`, default off), 256 KiB pinned workers on cores 0-2, and NEON
    `dot_q3_K`/`dot_q6_K`; all NEON code is `CROSS_COMPILED` only.
- Host build: MSVC 2022, zero errors. **214 tests, 8204 checks, 0 failures** (`tn_tests.exe`).
- Cross-compile: `dist/switch/TegraNova.nro` **3,458,190 bytes**, SHA-256
  `38300041d8f8d0be6d27cadfbd0f4a04f70bfd20dff764cfb78b2fa7a1e24c35`, devkitA64 GCC 16.1.0,
  **0 errors and 0 warnings**. Not run on hardware or in an emulator in this cycle: NEON
  execution and core pinning are `CROSS_COMPILED` only.
- Corrected earlier overclaims: #17 is scalar fused RMSNorm/SwiGLU (not NEON), #13 keeps
  argmax parity with <=2% logit drift (not exact logit parity), and the prior test count
  was 171 tests / 3660 checks, not 172.

## Earlier cycle — 3-Tier Hybrid CPU/GPU/RAM Execution, Quantized KV Cache & AOT Model Compiler

- Added **3-Tier Hybrid CPU/GPU/RAM Execution, Quantized KV Cache & AOT Model Compiler** (`include/tn/engine.hpp`,
  `include/tn/hybrid.hpp`, `include/tn/model_compiler.hpp`, `src/engines/llm/engine.cpp`,
  `src/engines/llm/model_compiler.cpp`, `src/backends/cpu/backend_registry.cpp`,
  `src/backends/cpu/quant.cpp`, `src/memory/memory.cpp`, `switch/app/source/gpu_q8_matvec.comp`,
  `switch/app/source/gpu_probe.cpp`, `docs/upstream-research.md`):
  - **AirLLM/FlexGen 3-tier layer streaming** (`Hybrid+Stream` / `allow_layer_streaming`): keeps
    embeddings + fitting layers resident in GPU/RAM and streams remaining `blk.<l>.*` layers on demand
    through one reusable `stream_layer_buf_` buffer.
  - **FP16 & Q8_0 KV cache quantization**, parallel multi-head attention, **cooperative CPU+GPU
    intra-layer row split (`hybrid_gpu_split`)**, **PowerInfer SwiGLU sparsity gating**, lossless
    **Prompt-Lookup speculative prediction**, and **ARM64 NEON Q4_0/Q4_K** dot kernels.
  - **Multi-quant Maxwell deko3d shader**: extended `switch/app/source/gpu_q8_matvec.comp` &
    `SwitchGpuAccelerator` with `Q8_0`, `F32`, `Q4_0`, and `Q4_K` modes, 3-format runtime parity
    checks, and automatic row-chunk tiling across 16 MiB staging memory.
  - **Ahead-of-Time Model Compiler (`compile`, `/compile`, `compile_model`)**: compiles GGUF headers
    + hybrid schedule to GLSL 430 (`uam`/Vulkan), C++17 native runtime, or portable WebGPU WGSL +
    HTML runner without loading model weights into RAM.
- Added **Offline BM25 RAG Knowledge Base** (`include/tn/rag.hpp`, `src/tools/rag_index.cpp`):
  - Bounded local indexer (`kMaxFiles = 64`, `kMaxFileBytes = 128 KiB`, `kMaxChunks = 600`) scanning
    `workspace/`, `outputs/documents/` (incl. PDF 1.4), `outputs/artifacts/`, and `chats/`, saved
    atomically to `cache/rag_index.json`. Exposed via `rag_index_rebuild`/`rag_query`, `/reindex`,
    `/rag`, `/ask`, CLI `rag`, and HTTP `/api/rag/*`.
- Added **Declarative Multi-Step Workflows & Offline Chat Compactor** (`include/tn/workflows.hpp`,
  `src/tools/workflows.cpp`, `include/tn/agent.hpp`, `src/tools/agent_chat.cpp`,
  `src/ui/screens.cpp`, `src/ui/state.cpp`):
  - Auto-seeds 5 presets (`cinema_trailer`, `research_report`, `code_lab`, `audio_pack`,
    `daily_snapshot`) plus custom `workflows/*.json` specs, chained `ToolRegistry` execution
    (21 built-in tools), 2-column `Extensions` UI (`ZL/ZR` select, `Y` run), `/workflow`,
    CLI `workflow`, and `compact_chat_history` (`/compact`).
- Added **Zero-Config Graphite Web Companion UI & Remote REST API** (`include/tn/api.hpp`,
  `src/api/server.cpp`, `switch/app/source/main.cpp`, `tools/cli/main.cpp`):
  - Offline `GET /ui` single-page companion plus Bearer-authenticated `/api/tools`, `/api/tools/run`,
    `/api/rag/reindex`, `/api/rag/query`, `/api/workflows`, and `/api/workflows/run`.
- Applied **unslop-anything UI Redesign, Source Consolidation & Dead-Code Cleanup** (`include/tn/theme.hpp`, `src/ui/ui.cpp`, `src/ui/screens.cpp`, `src/ui/virtual_keyboard.cpp`, `docs/upstream-research.md`):
  - Replaced dark-navy glow blobs, gradient banners, tinted `[icon-tile]` boxes, non-status dots, tracked ALL-CAPS eyebrows, nested card-in-card chrome, and empty `n/a` stat cards with flat Graphite Instrument monochrome surfaces (`radius = 6px`), `1px` hairline structural grouping, inline Switch hardware keycaps (`A`/`B`/`X`/`Y`/`L`/`R`/`ZL`/`ZR`/`-`), and WCAG AA >= 4.5:1 text contrast across all 4 themes (`tests/test_ui.cpp`).
  - Consolidated 8 small/fragmented source files into their domain owners (`time.cpp` -> `status.cpp`, `benchmark.cpp` -> `thread_pool.cpp`, `language.cpp` -> `state.cpp`, `hub_search.cpp` -> `hub.cpp`, `memory_store.cpp` -> `tool_registry.cpp`, `hybrid_planner.cpp` -> `backend_registry.cpp`, `http_stream.cpp` -> `http.cpp`, `cinema_engine.cpp` -> `video_gen.cpp`) and deleted unused scripts (`dkp_install.sh`, `update_counts.py`) plus dead C++ symbols (`last_error`, `format_bytes`, unused icon glyphs).
- **MCP Connector System** (`include/tn/mcp.hpp`, `src/tools/mcp_client.cpp`):
  - JSON-RPC 2.0 Streamable-HTTP & SSE (`text/event-stream`) client with `Mcp-Session-Id` handling,
    LAN HTTP / remote HTTPS validation, atomic `config/mcp_servers.json` persistence, redacted
    `Credentials::mcp_tokens` in `config/credentials.json`, and 8 built-in presets (`chatgpt`,
    `youtube`, `github`, `notion`, `slack`, `brave`, `higgsfield_lan`, `custom`).
  - Dynamic `ToolRegistry` bridge (`mcp_<server>_<tool>`), `/mcp` slash commands, and dedicated
    **MCP Connectors** (`Screen::Connectors`) UI screen.
- **Higgsfield-style Offline Cinema Studio & pure-C++17 MJPEG AVI muxer**
  (`include/tn/cinema.hpp`, `src/engines/media/video_gen.cpp`, `Canvas::encode_jpeg`):
  - 12 virtual camera kinematics presets (`bullet_time`, `dolly_in`, `crash_zoom`, `fpv_drone`,
    `vertigo_dolly`, `arc_orbit`, `whip_pan`, `keyframe_morph`, etc.), 6 color LUT looks,
    4 procedural 3D set-pieces, shutter motion blur, anamorphic lens flare, 2.39:1 letterbox,
    and pure-C++17 RIFF `AVI1`/`MJPG` + `GIF89a` + PNG frame output. Local neural diffusion video
    does not fit in Switch 4 GB RAM (`docs/upstream-research.md`).
- Added **10-format Native File Renderer Suite** (`include/tn/renderers.hpp`, `src/ui/file_renderers.cpp`):
  - Renders Markdown, syntax-highlighted Code, JSON, CSV/TSV tables, SVG vector graphics,
    PNG/JPG/BMP/PPM images, decoded WAV PCM16 waveforms, PDF 1.4 text preview, Hex dumps, and text
    directly on canvas (`Tools -> R` overlay, real `Audio Studio` waveform bars, and CLI `render-file`).
- Upgraded UI visuals & added **Built-in Pop-Up Virtual Keyboard** (`include/tn/vkb.hpp`,
  `src/ui/virtual_keyboard.cpp`):
  - Elevated 21-screen UI (`18` expert / `10` simple) with Hero Dashboard + 6 Quick-Launch tiles,
    chat bubble accent styling, Connectors & Cinema views, plus controller (D-Pad/Stick + A/X/Y/L/R/ZL/ZR/+/B)
    AND direct-touch Pop-Up `VirtualKeyboard` (DE QWERTZ + umlauts, EN QWERTY, Symbols, suggestion chips)
    with optional `swkbd` toggle in Settings.
- Host build: MSVC 2022, zero errors. **171 tests, 3660 checks, 0 failures** (`tn_tests.exe`).
- Cross-compile: single `TegraNova.nro` (**3,110,030 bytes**) built cleanly with devkitA64 GCC 16.1.0,
  libnx, deko3d, and UAM (`gpu_probe.dksh` + `gpu_q8_matvec.dksh`) with **zero errors and zero warnings**;
  packaged in `dist/TegraNova-Switch-v0.1.0.zip` (**1,685,949 bytes**, `SHA256SUMS` OK).

## Earlier multimodal & agentic cycle

- Offline multimodal & agentic toolkit added to the single NRO and host CLI:
  - Pure-C++17 **PDF 1.4 generator** (`src/tools/pdf_writer.cpp`) with Markdown layout, headings,
    shaded fenced code blocks, WinAnsi German umlauts, and chat-to-PDF / chat-to-Markdown export.
  - Offline **procedural image generator** (`src/engines/media/image_gen.cpp`) supporting 9 presets
    (`aurora`, `sunset`, `nebula`, `terrain`, `fractal`, `circuit`, `poster`, `chart`, `pixel_art`)
    and custom vector JSON scenes.
  - Offline **Stage-A video & GIF89a encoder** (`src/engines/media/video_gen.cpp`) producing looping
    animated GIFs + PNG frame sequences (`aurora`, `plasma`, `starfield`, `waves`, `orbit`, `matrix`,
    `title_card`, and `ken_burns` on gallery images) with live UI frame playback.
  - Offline **16-bit stereo WAV synthesizer** (`src/engines/media/audio_gen.cpp`) supporting MML
    melodies, SFX, ambient soundscapes, and formant speech, plus Switch `audout` playback
    (`switch/app/source/audio_out.cpp`).
  - **Unified sandboxed agent runtime** (`src/tools/tool_registry.cpp`,
    `src/tools/agent_chat.cpp`) with persistent `config/memory.json`,
    6 personas (`agent`, `default`, `coder`, `planner`, `creative`, `fast`), slash commands
    (`/pdf`, `/pdf-chat`, `/md-chat`, `/img`, `/vid`, `/cinema`, `/audio`, `/mcp`, `/lua`, `/calc`, ...),
    local `<tool_call>` loop, and multi-step `cloud_chat_agent`.
  - **Experimental CPU/GPU/Hybrid execution planner & Q8_0/F32 deko3d shader**
    (`src/backends/cpu/backend_registry.cpp`, `switch/app/source/gpu_q8_matvec.comp`,
    `switch/app/source/gpu_probe.cpp`): CPU remains the default (`CpuOnly`), while `Hybrid (Exp.)`
    and `GPU (Exp.)` are opt-in in Settings and gated by an automatic runtime Q8_0 self-parity check.
- Hugging Face offers starter GGUFs sized against current memory and storage, selectable online
  results, and verified downloads. Successful GGUF loads open the chat.
- The Civitai library installs verified image checkpoints and LoRAs as desktop workflow assets.
  Settings, local chats, cached results, download jobs and Lua source persist on SD.
- The Qwen4 Q2_K set totals 27,864,673,920 bytes. The real first shard identifies itself as
  `qwen4exp`. The Switch profile reports it as remote-only and the native CPU engine does not load it.
- The dashboard and catalogue UI prioritize the available actions. English is the default.
  German and Turkish are selectable in Settings, with English fallback for some Turkish strings.

## Earlier studio cycle

- The Windows CPU engine generated answers from Qwen2.5 0.5B, Qwen3 0.6B, SmolLM2 135M and
  TinyLlama 1.1B. Qwen3 now uses its actual attention head width for loading and KV estimates.
  TinyLlama selects the Zephyr conversation format.
- Windows generated a new Tiny SD image and displayed it in the gallery renderer. Both studio
  screens and the setup guide cross-compiled with the app. Kilo Auto Free answered live on
  Windows. Nano Banana response handling was tested with mock HTTPS and real PNG decoding.

- Eden 0.2.1 displayed the freshly built app via OpenGL. The virtual SD trace contains a startup
  and first frame marker, lists SmolLM2, and records navigation to Models and Chat.
- The corrected Horizon heap preflight reported 3277 MiB available under emulation. This is
  evidence for the allocator accounting, with hardware figures still to be measured.
- Windows Tiny SD generated a PNG with CPU/Vulkan. FFmpeg exported a 96-frame 720p H.264 clip.
  The clip animates a still image.

- Host build: MSVC 2022, CMake VS17 generator, zero errors.
- Tests: **150 tests, 1954 checks, 0 failures** (`tn_tests.exe`), including PDF 1.4 xref/WinAnsi,
  procedural image/GIF89a/WAV audio, sandboxed 15-tool registry/math/memory/slash/cloud-agent,
  hybrid planner & accelerator hook, hub URL/parse, download resume/hash/atomic, API routing/auth
  **over a real socket**, chat trimming, UI state/input and JSON/SHA/fs core.
- Cross-compile: both NROs link against libnx with devkitA64 GCC 16.1.0 (WSL Ubuntu, devkitPro).
- Packaging: ZIP contains both NROs, the complete SD directory tree and the German docs; `SHA256SUMS`
  verifies.
- Real inference on host: SmolLM2-135M Q8_0 and Q4_K_M, greedy output parity with llama.cpp.
- Live Hugging Face search and verified Qwen2.5-0.5B Q4_0 installation on Windows. The corrected engine answered the same test prompt as llama.cpp.
- Hosted chat in the Windows companion: Kilo returned a live reply without a key. Mock tests cover authenticated request construction and provider errors for NVIDIA NIM, Groq and OpenRouter.

## Not verified (deliberately)

- Any execution on Nintendo Switch hardware (no console available).
- GPU execution on the console. The diag NRO includes a cross-compiled FP32 matvec experiment. Model generation still uses the CPU.
- Switch diffusion, video, ControlNet and executable extensions. The Windows companion generated images on CPU and CPU/Vulkan.
- On-device HTTPS/TLS (mbedTLS is linked) and on-device API server start.
- FAT32/exFAT behaviour with real SD cards, thermals, battery, docked 1080p output.

## Open issues / risks

1. **No hardware evidence.** The central acceptance criterion of M0–M2 is unmet until someone
   runs the NROs. HANDOFF.md contains the procedure and the report template.
2. **Applet memory.** hbmenu applet mode gives ~442 MB; SmolLM2-135M Q8_0 (231 MiB peak on host)
   should fit, Qwen2.5-0.5B Q4_K_M is borderline. Title override is required for ≥1B models.
3. **TLS on device.** `PosixTransport` refuses HTTPS without `TEGRANOVA_WITH_MBEDTLS`; the hub
   screen must show the offline message. Next step: link `switch-mbedtls` and embed a CA bundle.
4. **Tokenizer coverage.** GPT-2 BPE + SentencePiece-style normalisation covers llama/qwen;
   gemma/phi tokenizers are unimplemented and those models are rejected, not mis-parsed.
5. **LoRA and prompt templates.** The Switch build lists and applies local LLM GGUF adapters through
   the engine's compatibility and memory checks. The Extensions screen opens local text templates
   for review in the composer. Both controls await a console run.
6. **API pull.** `/api/pull` needs a hub client + download manager injected; otherwise 501.
7. **Performance on A57.** Host numbers do not transfer. Expect substantially lower tok/s on
   console; measure before quoting anything.
8. **Warning debt.** A clean AArch64 build now reports **zero warnings**: dead helpers were
   removed, `-Wparentheses` sites in the quant kernels were parenthesised, `Json` member order
   was fixed, and the unused static helpers in the vendored stb header are suppressed locally in
   `font.cpp` (with a comment) instead of globally. Keep it at zero; a new warning in our own
   files is a bug.
9. **Build reproducibility.** NRO hashes are not bit-identical across build directories because
   `-g` embeds absolute paths. Rebuilding in `/root/tnbuild` reproduces the sizes and behaviour,
   and the shipped `dist/` hashes are for the binaries in this tree only. A reproducible-build
   pass (path stripping, `-ffile-prefix-map`) is a future task; do not present the ZIP as
   byte-reproducible yet.

## Working commands

```bash
# host
cmake --build build/host --config Release
./build/host/Release/tn_tests.exe

# switch (WSL, space-free copy at /root/tnbuild)
export DEVKITPRO=/opt/devkitpro PORTLIBS_PATH=/opt/devkitpro/portlibs
export PATH="/opt/devkitpro/tools/bin:/opt/devkitpro/devkitA64/bin:$PATH"
cd /root/tnbuild/switch/app && make -j4

# package
bash scripts/package_switch.sh
```

devkitPro make breaks on paths containing spaces; always build from `/root/tnbuild` (or another
space-free path) and copy the NROs back.

## Next milestone gate

M2 is not "done" until a log line like this exists from a console:

```
[info] loaded SmolLM2-135M-Instruct-Q8_0.gguf arch=llama layers=30 ctx=2048
[info] generated 32 tokens in 12.4 s (2.6 tok/s), peak 231 MiB
```

Until then every release note must say "cross-compiled, not hardware-tested".
