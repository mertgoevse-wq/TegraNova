# ROADMAP.md — TegraNova AI Studio

Version 0.1.0, 2026-12-07. Evidence levels follow the project vocabulary. A milestone is only
"done" at the level stated; nothing here is `HARDWARE_TESTED` or `VERIFIED` because no console
has run this code yet.

Legend: `DONE` = implemented and host-tested; `PARTIAL` = implemented in part; `RESEARCH` =
documented only; `BLOCKED` = needs hardware/credentials.

## M0 — Hardware discovery — **PARTIAL / CROSS_COMPILED**

Delivered:
- `TegraNovaDiag.nro` (414 KB) prints a console report and writes `diagnostics/report.json`.
- Collects: SoC/board string, HOS version (`hosversionGet` + `HOSVER_*`), core mask
  (`InfoType_CoreMask`; logical cores documented as 4), NEON/FP16 capability, applet vs
  application mode (`appletGetAppletType`), operation mode (handheld/docked), heap size
  (`svcGetInfo` HeapSize/TotalMemoryAvailable), free SD space, and which of the probed services
  (nifm/socket/clkrst) are available. GPU values are documented-only and labelled as such.
- Every field is tagged `measured`, `documented`, `derived` or `unavailable`.

Explicitly **not implemented yet** (do not claim them): an SD read/write throughput probe, CPU
integer/FP32/NEON microbenchmarks, a GPU microbenchmark, and temperature/clock readings on
services that deny access. `TegraNovaDiag.nro` reports what it actually read and marks the rest
`unavailable`.

Missing / next: on-console run, recorded report in `docs/hardware/`, and the throughput and
microbenchmark code above (each must then be validated on hardware).

## M1 — Application foundation — **DONE (host) / CROSS_COMPILED**

- libnx lifecycle, NRO packaging with icon (256×256 JPG) and NACP (title/author/version).
- Native graphical shell on the libnx framebuffer, pad + touch + swkbd, 15 screens.
- SD storage management, atomic settings/log/chat persistence, generation on the main thread
  with token-callback redraws (no background thread yet), cancellation during prefill and
  generation, graceful exit on +.
- Host harness (`tegranova ui`) renders the identical widget tree to PNG.
- nxlink deployment documented; boot config untouched.

## M2 — CPU inference — **DONE on host / CROSS_COMPILED for Switch**

- GGUF reader, 10 quant formats, llama/qwen2/qwen3 forward pass, KV cache reuse, chat templates,
  streaming, cancellation, unload, sampling controls, system prompts, seeds.
- Real parity check against llama.cpp: greedy `The capital of France is Paris.` (14 prompt
  tokens, 7 generated, EOS), identical in both engines.
- Measured host throughput in BENCHMARKS.md.
- LoRA: CPU adapter parser + application for llama/qwen GGUF is implemented and host-tested
  (`--lora`, F32 tensor overrides, `alpha/rank`). The LoRA UI has no activation path; no GPU or
  console LoRA run exists.

Acceptance still open: a token generated on physical Switch hardware. Procedure in HANDOFF.md.

## M3 — GPU acceleration — **RESEARCH**

- **No deko3d or Vulkan backend code exists** (the empty directories were removed). The backend
  interface and registry exist, report `NotImplemented` for GPU, and `choose_backend()` always
  returns CPU.
- GPU_OPERATOR_MATRIX.md lists every operator with feasibility, data layout, expected bottleneck
  and verification method; docs/upstream-research.md records deko3d/NVK/mesa-switch status.
- No Vulkan ICD ships with Atmosphère; NVK under Horizon is unproven. Do not advertise GPU.

## M4 — Hybrid runtime and memory — **PARTIAL**

- Arena allocator, preflight (weights + KV + scratch + UI), hard refusal on insufficient memory,
  96 MiB reserve, applet vs application budgets, performance profiles, thermal/power notes.
- mmap on Horizon: **not available** in the way desktop uses it; the design is explicit bounded
  buffers, not fake paging. Tensor streaming from SD is **PLANNED** and unimplemented.
- Layer/operator offload: interface only (no GPU backend to offload to).

## M5 — Hugging Face and Civitai hub — **DONE on host / not enabled on device**

- Search, trending, filters, model detail, file lists, licences, revisions, gated flags.
- Download queue with resume (HTTP Range), pause/cancel/retry+backoff, SHA-256, size check,
  atomic completion, free-space preflight, deletion, offline metadata cache, token auth.
- Live HF search verified on the Windows host (WinHTTP, TLS).
- On Switch: plain sockets only; HTTPS needs mbedTLS, which is **not** compiled in yet, so the
  device build reports "TLS not enabled" instead of pretending to browse.

## M6 — Native UI — **DONE (host) / CROSS_COMPILED**

15 screens (Dashboard, Chat, Image, Video, Hugging Face, Civitai, Models, Downloads, LoRA,
Extensions, Hardware, Benchmarks, Settings, Logs, Diagnostics), 4 themes, EN/DE, controller-first
with visible focus, touch targets, Simple/Expert mode, live status line, honest disabled cards.
Screenshots: `docs/screens/*.png` and `docs/screens/de/*.png`.

## M7 — Image generation — **RESEARCH / UI SHELL**

No diffusion engine. The Image Studio screen shows the planned pipeline and disables generation.
`/v1/images/generations` returns 501. Required work: port a minimal UNet/VAE/CLIP stack
(smallest SD1.x or Tiny SD), quantised weights, sequential component loading, VAE tiling,
attention slicing, 128×128 first. Any claim before a real image exists is forbidden.

## M8 — LoRA and extensions — **PARTIAL (CPU LoRA)**

- **LLM LoRA:** implemented for llama/qwen2 GGUF adapters: GGUF parser (`lora_a`/`lora_b`),
  architecture check, `alpha/rank` scaling, both tensor orientations, F32 overrides of adapted
  tensors and CLI `--lora FILE [--lora-strength F]`. Host tests cover the math, parser, both A/B
  orientations, F16/BF16 tensors and generated tiny llama and qwen2 models whose logits change;
  a SmolLM2 CLI smoke produced 7 tokens with a synthetic adapter. No UI activation and no console run.
- **Extensions/workflows:** still only screens. No extension manifest parser, no ControlNet, no
  textual inversion, no workflow format and no executor.
- Safety policy for the future: safetensors/GGUF data only, no pickle, no downloaded scripts.

## M9 — Video — **RESEARCH**

- UI shell and SD frame layout (`outputs/frames/`). Stage A procedural frame writing is planned;
  no temporal diffusion, no AnimateDiff, no encoder. Do not call transitions "AI video".

## M11 — Hybrid runtime, authenticated API, release verification — **PARTIAL**

- CPU-only memory planning and profiles exist (`src/memory/memory.cpp`): weights + KV + scratch
  + UI budget, hard refusal, Battery saver/Balanced/Performance/Custom.
- **No hybrid CPU/GPU scheduling exists** because there is no GPU backend to schedule on. The
  backend registry returns CPU only; call this CPU-only, not hybrid.
- The authenticated API is the host `serve` path (loopback unauthenticated, LAN token forced).
  The NRO does not start it; no background execution on Horizon.
- Release verification: ZIP, `dist/SHA256SUMS`, German guides and reproducible-content check; NRO
  hashes are not bit-identical across build directories (debug paths).

## M10 — Local API — **DONE on host / implemented in shared code**

- Ollama-shaped endpoints, SSE/NDJSON streaming, token auth, loopback default, LAN opt-in with
  visible status, honest 501s for pull/images, desktop CLI companion (`list/search/pull/run/chat/
  generate/benchmark/status` — where `search/pull` need network and a configured hub).
- Not enabled inside the Switch NRO yet: no TLS/HTTP server start path on device; the API dies
  with the process by design.

## Version plan

- **0.1.0 (this release):** CPU-first native foundation, M0/M1/M2/M5/M6/M10 host-level, honest
  stubs elsewhere.
- **0.2.0:** on-console validation of M0/M1/M2, mbedTLS in the Switch build, in-app hub on
  device, LoRA UI activation and console testing (the CPU parser/application already exists; the
  NRO does not expose it).
- **0.3.0:** deko3d compute kernels for matmul/RMSNorm/softmax with numerical parity harness;
  backend selection stays CPU-by-default until parity and speed are proven.
- **0.4.0:** smallest diffusion path at 128×128, or a documented blocker with reproducible
  evidence.
- **Later:** video research, extension workflow executor, more architectures (gemma/phi) if
  memory allows.
