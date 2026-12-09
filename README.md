# TegraNova AI Studio

![TegraNova AI Studio](data/brand/readme-banner.jpg)

The Switch app records lifecycle and error events in `sdmc:/switch/TegraNova/logs/tegranova.log`.
The Logs screen shows whether the SD file is open. The [desktop companion guide](docs/LOCAL_WORKFLOWS.md)
covers text models, read-only chat tools, image generation and MP4 export.

[Deutsch](docs/README_DE.md) · [On-console library and Lua workspace](docs/LIBRARY_AND_SANDBOX.md) · [Chat providers](docs/CLOUD_CHAT.md)

A native, offline-first AI inference platform for **Nintendo Switch V1 (Erista, HAC-001,
Tegra X1 T210)** running **Atmosphère** and **Horizon OS**. C++17, no Python, no Electron, no
browser engine, no leaked SDKs.

> Text inference runs on the desktop CPU. The Switch NRO is cross-compiled and await
> their first hardware run. Open Logs → A for the hardware report and GPU probe.
> The Switch model runtime uses the CPU. Switch GPU inference, images and video are pending.
> The separate Windows image companion uses a local CPU or GPU. See [TEST_REPORT.md](TEST_REPORT.md).

---

## What actually works

| Capability | Evidence | Notes |
|---|---|---|
| GGUF v2/v3 reader, metadata + tensor table | `HOST_TESTED` | Parses real SmolLM2 GGUF files; rejects malformed headers |
| Quant kernels F32/F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q4_K/Q6_K | `HOST_TESTED` / `CROSS_COMPILED` | Dedicated numeric tests incl. Q4_0 & Q4_K shader parity (`tests/test_quant.cpp`, `tests/test_hybrid_compiler.cpp`), AArch64 NEON paths for F32/F16/Q8_0/Q4_0/Q4_K |
| 3-Tier Hybrid Execution (`Hybrid+Stream`), KV Quant (`Fp16`/`Q8_0`), Split Matvec & Prompt-Lookup | `HOST_TESTED` / `CROSS_COMPILED` | AirLLM/FlexGen GPU+RAM+Disk layer streaming, FP16/Q8_0 KV cache, intra-layer CPU+GPU row splitting, SwiGLU sparsity gate, lossless Prompt-Lookup greedy prediction (`tests/test_hybrid_compiler.cpp`) |
| Ahead-of-Time Model Compiler (`compile`, `/compile`, `compile_model`) | `HOST_TESTED` / `CROSS_COMPILED` | Compiles GGUF header + Hybrid schedule to GLSL 430 (deko3d/Vulkan), C++17 native runtime, or portable WebGPU WGSL + HTML runner without loading model weights into RAM (`src/engines/llm/model_compiler.cpp`) |
| llama / qwen2 / qwen3 forward pass (RoPE, GQA, SwiGLU, KV cache) | `HOST_TESTED` | Real greedy output parity with llama.cpp on SmolLM2-135M |
| CPU LoRA adapters (llama/qwen2 GGUF) | `HOST_TESTED` / `CROSS_COMPILED` | Apply or remove a local GGUF adapter in the Switch LoRA screen. Adapter shape and memory checks run in the engine. CLI activation has been tested. |
| Tokenizer (GPT-2 BPE + SentencePiece-style pre-tokenizer) | `HOST_TESTED` | Token IDs match `llama-tokenize` for the test prompts |
| Chat templates (llama2/3, qwen2, qwen3, chatml, gemma) | `HOST_TESTED` | Selected from GGUF metadata, overridable in settings |
| Streaming generation | `HOST_TESTED` | SSE `/api/chat`, NDJSON and CLI `chat` verified with live output |
| Cancellation and model unload | `IMPLEMENTED` | B sets the engine cancel flag, now also during prefill; unload frees the arena. No automated test and no console run yet |
| Native UI: 21 screens, 4 themes, EN/DE/TR, controller + touch + Built-in Pop-Up VKB | `HOST_TESTED` | Graphite Instrument `unslop-anything` design (`>= 4.5:1` contrast, hairline structure, Switch hardware keycaps), `MCP Apps`, `Cinema Studio`, `Audio Studio`, `Tools & Viewer`, DE/EN Pop-Up `VirtualKeyboard` (`include/tn/vkb.hpp`) + `swkbd` toggle |
| Offline PDF 1.4 & Chat Export (`pdf`, `/pdf`, `/pdf-chat`, `/md-chat`) | `HOST_TESTED` / `CROSS_COMPILED` | Pure-C++17 writer with Markdown, code blocks, WinAnsi umlauts and exact `xref` table (`tests/test_pdf.cpp`) |
| Offline Cinema Studio (`.avi` MJPEG + `.gif` + PNGs) & Image/WAV Audio | `HOST_TESTED` / `CROSS_COMPILED` | Higgsfield-style offline 12 camera presets, 6 LUT looks, 4 procedural 3D scenes, 2.5D keyframe morph & pure-C++17 RIFF MJPG `.avi` muxer (`tests/test_cinema.cpp`), 9 image presets (`tests/test_media.cpp`), WAV PCM + `audout` (`switch/app/source/audio_out.cpp`). Local neural video diffusion does not run on Switch 4 GB RAM (`docs/upstream-research.md`) |
| 10-Format Native File Renderer (`render-file`, `Tools -> R`) | `HOST_TESTED` / `CROSS_COMPILED` | Native Switch/host canvas rendering for Markdown, Code, JSON, CSV/TSV, SVG vectors, PNG/JPG/BMP/PPM, WAV PCM waveforms, PDF 1.4 text preview, Hex dumps & text (`tests/test_renderers.cpp`) |
| MCP Connectors (`mcp`, `/mcp`, `MCP Apps` screen) | `HOST_TESTED` / `CROSS_COMPILED` | Streamable-HTTP JSON-RPC 2.0 & SSE client with presets (`chatgpt`, `youtube`, `github`, `notion`, `slack`, `brave`, `higgsfield_lan`, `custom`), `Mcp-Session-Id`, token redaction & `ToolRegistry` bridge (`tests/test_mcp.cpp`) |
| Sandboxed 22-tool Agent, Memory, Workflows & Compactor | `HOST_TESTED` / `CROSS_COMPILED` | `MemoryStore`, `ToolRegistry` (22 tools incl. `rag_*`, workflows, `compile_model`), `WorkflowManager` (5 presets + `workflows/*.json`), `compact_chat_history`, `<tool_call>` & slash commands (`/rag`, `/ask`, `/workflow`, `/compact`, `/compile`, ...) (`tests/test_tools.cpp`, `tests/test_rag_workflows.cpp`, `tests/test_hybrid_compiler.cpp`) |
| Offline BM25 Local RAG Index (`rag`, `/reindex`, `/rag`, `/ask`) | `HOST_TESTED` / `CROSS_COMPILED` | Bounded BM25 indexer over `workspace/`, PDF 1.4 docs, artifacts & chats (`include/tn/rag.hpp`, `src/tools/rag_index.cpp`, `cache/rag_index.json`) (`tests/test_rag_workflows.cpp`) |
| Diagnostics (M0): measured vs documented vs unavailable | `CROSS_COMPILED` | Logs → A opens Diagnostics. A writes `diagnostics/report.json` on SD. |
| Hugging Face + Civitai search and verified downloads | `HOST_TESTED` | Switch TLS streams files to SD. Inference, architecture and memory checks run before activation. |
| Ollama-compatible API & Web Companion (`/ui`, `/api/*`, `/v1/*`) | `HOST_TESTED` / `CROSS_COMPILED` | Loopback only by default; LAN requires Bearer token; includes offline Web Companion (`GET /ui`), `/api/tools*`, `/api/rag/*`, and `/api/workflows*` (`tests/test_api.cpp`) |
| deko3d GPU diagnostics & multi-quant hybrid offload (`Q8_0`/`Q4_0`/`Q4_K`/`F32`) | `EXPERIMENTAL` / `CROSS_COMPILED` | `Diagnostics -> Y` + `SwitchGpuAccelerator` verify Q8_0/Q4_0/Q4_K shader parity with automatic row tiling over 16 MiB staging; opt-in `Hybrid (Exp.)` / `Hybrid+Stream` / `GPU (Exp.)` in Settings (`tests/test_hybrid.cpp`, `tests/test_hybrid_compiler.cpp`) |
| Chat archive | `HOST_TESTED` / `CROSS_COMPILED` | Separate local transcripts, active-chat restore, legacy migration and SD backup recovery. |
| Windows chat providers | `HOST_TESTED` | Local Ollama, TegraNova's token-protected loopback API and hosted provider integration. See [provider setup](docs/CLOUD_CHAT.md). |
| Image generation on Windows | `HOST_TESTED` | Local stable-diffusion.cpp companion produced 256×256 PNGs on CPU and on CPU/Vulkan. |
| Switch diffusion / video generation | `RESEARCHED` | Requires a native engine and device validation. |
| On-console inference benchmark | `BLOCKED` | Needs physical hardware; procedure documented in [HANDOFF.md](HANDOFF.md) |

Evidence vocabulary: `RESEARCHED` < `IMPLEMENTED` < `HOST_TESTED` < `CROSS_COMPILED` <
`HARDWARE_TESTED` < `VERIFIED`; plus `EXPERIMENTAL`, `UNSUPPORTED`, `BLOCKED`.

## Screenshots (rendered from the real UI code, host)

| Dashboard | Chat — real SmolLM2 output, German UI, 1600×900 |
|---|---|
| ![Dashboard](docs/screens/dashboard.png) | ![Chat](docs/screens/chat.png) |

| Installed models | Hugging Face — live search (`--online`) |
|---|---|
| ![Models](docs/screens/models.png) | ![Hugging Face](docs/screens/huggingface.png) |

| Hardware Center | Benchmark Center |
|---|---|
| ![Hardware](docs/screens/hardware.png) | ![Benchmarks](docs/screens/benchmarks.png) |

| Settings | Diagnostics |
|---|---|
| ![Settings](docs/screens/settings.png) | ![Diagnostics](docs/screens/diagnostics.png) |

German variants live in `docs/screens/de/`. These PNGs are produced by
`tegranova ui --all`, i.e. by the same widgets the NRO draws with libnx.

---

## Repository layout

```
TegraNova/
  include/tn/            public headers (core, engine, media, pdf, tools, agent, hybrid, ui, hub, api, platform)
  src/core/              status/Result, log, JSON, SHA-256, fs, clock, thread pool
  src/engines/llm/       GGUF reader, tokenizer, chat templates, transformer engine
  src/engines/media/     offline procedural image, Stage-A GIF89a video, WAV audio generators
  src/tools/             PDF 1.4 writer, MemoryStore, BM25 RAG indexer, workflows, sandboxed 21-tool ToolRegistry, agent/slash & compactor
  src/backends/cpu/      quant kernels (portable + NEON), backend registry, hybrid planner
  src/runtime/           scheduler, memory budget, profiles
  src/memory/            arena, preflight, kv-cache estimate
  src/modelhub/          compatibility engine, catalogue
  src/providers/         HTTP (WinHTTP/POSIX/Mock), HF + Civitai clients, download manager
  src/api/               Ollama/OpenAI-compatible HTTP service
  src/ui/                canvas rasterizer, font, theme, screens, state
  src/diag/              M0 report (text + JSON)
  src/platform/horizon/  libnx platform (heap probe, services, pad, touch, swkbd)
  src/platform/desktop/  host harness
  tools/cli/             `tegranova` desktop CLI
  tests/                 host unit/integration tests
  switch/app/            libnx application NRO (framebuffer UI)
  scripts/               font embedding, Switch packaging
  docs/                  German guides, screenshots, upstream research
  dist/                  release ZIP, SHA256SUMS, NROs
```

## Build (host, Windows)

```bash
cmake -S . -B build/host -G "Visual Studio 17 2022" -A x64
cmake --build build/host --config Release
./build/host/Release/tn_tests.exe
```

Requirements: CMake ≥ 3.21, MSVC 2022. No third-party runtime dependencies; `ws2_32` and
`winhttp` are the only system libraries linked (WinHTTP is used for HTTPS on Windows).

## Build (Switch, devkitPro)

Linux/WSL with devkitPro installed at `/opt/devkitpro`:

```bash
export DEVKITPRO=/opt/devkitpro
export PORTLIBS_PATH=/opt/devkitpro/portlibs
export PATH="/opt/devkitpro/tools/bin:/opt/devkitpro/devkitA64/bin:$PATH"
# devkitPro make cannot handle spaces in the path: build from a copy without spaces
cd switch/app && make -j4      # -> TegraNova.nro
```

Built with devkitA64 GCC 16.1.0 and libnx from `switch-dev`, plus deko3d 0.5.0 and UAM 1.1.0 for the integrated probe. The Makefile includes
`$(DEVKITPRO)/libnx/switch_rules` at the top (the `LD := $(CXX)` export is required, otherwise the
host `ld` is used and fails with "unrecognised emulation mode").

## Run (host)

```bash
./build/host/Release/tegranova.exe info
./build/host/Release/tegranova.exe inspect testdata/models/SmolLM2-135M-Instruct-Q8_0.gguf
./build/host/Release/tegranova.exe run -m testdata/models/SmolLM2-135M-Instruct-Q8_0.gguf \
    --prompt "The capital of France is" -n 16 --temp 0
./build/host/Release/tegranova.exe chat -m testdata/models/SmolLM2-135M-Instruct-Q8_0.gguf
./build/host/Release/tegranova.exe bench -m testdata/models/SmolLM2-135M-Instruct-Q8_0.gguf -t 4
./build/host/Release/tegranova.exe serve --port 11434        # API off unless started explicitly
./build/host/Release/tegranova.exe ui --root testdata/sd --all --out docs/screens --lang en
```

`selftest` runs the deterministic host checks; `diag` prints the capability report.

## Install on the console

1. Copy `switch/TegraNova/` from `dist/TegraNova-Switch-v0.1.0.zip` to the SD card root
   (`sdmc:/switch/TegraNova/`).
2. Put a GGUF file into `sdmc:/switch/TegraNova/models/llm/`.
3. Launch `TegraNova.nro` from hbmenu (Album) or via title override (hold R while starting a
   game) for full application memory.
4. Logs → A opens Diagnostics in `TegraNova.nro`. Press A to export the report and Y for the GPU test
   and `diagnostics/gpu-probe.json`. Press + to exit.

Windows can also install the two verified NRO files and an optional local model onto a mounted SD
volume. Run `./scripts/Install-Switch.ps1 -SdRoot E:\ -WhatIf` to preview. Replace `E:` with
Windows' assigned SD drive and optionally add `-Model` with a local GGUF path.

In Chat, press **X** to send, **Y** for a new conversation, **L/R** to switch, and **ZL/ZR** to scroll.
In Models, **X** rescans storage, **L/R** selects a GGUF, and **A** loads it. In LoRA, press **A**
on a selected local adapter to apply it or return to the base model.

The full German guide, troubleshooting and model-download help are in
[INSTALL_DE.md](docs/INSTALL_DE.md), [TROUBLESHOOTING_DE.md](docs/TROUBLESHOOTING_DE.md) and
[MODEL_DOWNLOAD_DE.md](docs/MODEL_DOWNLOAD_DE.md). Installation never formats the SD card,
changes the CFW or touches other directories.

## SD card layout

```
sdmc:/switch/TegraNova/
  TegraNova.nro
  config/  models/{llm,diffusion,video,vision,embeddings}/  loras/{llm,image,video}/
  vae/  controlnet/  upscalers/  extensions/  workflows/  chats/
  outputs/{images,videos,frames}/  cache/  downloads/  benchmarks/  logs/  diagnostics/
```

## Local API

Disabled by default. `tegranova serve -m <model.gguf> --port 11434` (host) enables an
Ollama-shaped API on loopback: `/api/version`, `/api/tags`, `/api/ps`, `/api/show`,
`/api/generate`, `/api/chat` (NDJSON streaming), `/api/pull` (requires a configured hub +
download manager), `/api/delete`, plus `/v1/models` and `/v1/chat/completions` (SSE).
`/v1/images/generations` answers `501` with an explanation — no diffusion engine exists.

Loopback serving performs **no authentication at all**. LAN binding is opt-in with `--lan`
(`--token <value>` or a generated token that is printed once) and is logged visibly; `--lan`
combined with `--no-token` is rejected. There is no background service on Horizon, so the API
dies with the process. The console NRO does not start the listener yet — `serve` is the host CLI.

```bash
curl -s http://127.0.0.1:11434/api/tags
curl -s http://127.0.0.1:11434/api/generate -d '{"model":"smollm2","prompt":"Hello","stream":false}'
```

## Measured numbers (host, not Switch)

Intel Core i5-1245U, 4 threads, ctx 2048, 32 generated tokens — see [BENCHMARKS.md](BENCHMARKS.md):

| Model | pp tok/s | tg tok/s | Peak RSS |
|---|---|---|---|
| SmolLM2-135M Q8_0 | 40.2 | 29.7 | 231 MiB |
| SmolLM2-135M Q4_K_M | 16.3 | 20.4 | 193 MiB |

Switch projections are **estimates only** and are labelled as such; no Switch number has been
measured.

## Documentation map

| File | Purpose |
|---|---|
| [AGENTS.md](AGENTS.md) | Working rules for any coding agent resuming this repo |
| [ROADMAP.md](ROADMAP.md) | M0–M10 with evidence and blockers |
| [ARCHITECTURE.md](ARCHITECTURE.md) | Module map, data flow, engine internals |
| [HARDWARE_RESEARCH.md](HARDWARE_RESEARCH.md) | Tegra X1 / Horizon facts with sources |
| [MODEL_COMPATIBILITY.md](MODEL_COMPATIBILITY.md) | Compatibility states and per-model math |
| [GPU_OPERATOR_MATRIX.md](GPU_OPERATOR_MATRIX.md) | Operator-by-operator GPU plan and limits |
| [TASK_LEDGER.json](TASK_LEDGER.json) | Machine-readable task graph |
| [PROJECT_STATE.md](PROJECT_STATE.md) | Current snapshot, open issues |
| [NEXT_ACTION.md](NEXT_ACTION.md) | Next executable steps |
| [HANDOFF.md](HANDOFF.md) | How to resume, including on-console test procedure |
| [TEST_REPORT.md](TEST_REPORT.md) | What was tested, how, and what was not |
| [BENCHMARKS.md](BENCHMARKS.md) | Every measurement with environment |
| [SECURITY.md](SECURITY.md) | Threat model, tokens, untrusted model data |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Licences and derived formats |
| [CHANGELOG.md](CHANGELOG.md) | Version history |
| [docs/upstream-research.md](docs/upstream-research.md) | Upstream projects, commits, portability |

## Release artifacts

`dist/TegraNova-Switch-v0.1.0.zip` contains a single launcher at
`switch/TegraNova/TegraNova.nro`. The standalone binary and the archive
are listed in `dist/SHA256SUMS`.

Rebuild the ZIP with `bash scripts/package_switch.sh` (regenerates `dist/SHA256SUMS`).

## License

GPL-3.0-or-later (`SPDX-License-Identifier: GPL-3.0-or-later` in every source file). The full
text is in [LICENSE](LICENSE). Third-party components (stb, Inter) and derived formats are listed
in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Nintendo, Tegra, Switch and related marks belong to their owners; this project ships no
Nintendo code, keys or firmware.
