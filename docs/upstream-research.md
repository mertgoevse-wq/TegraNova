# Upstream research — dependencies, references and rejected routes

Status: verified 2026-12-07 against the GitHub REST API
(`/repos/{owner}/{repo}` and `/commits?per_page=1`). Every repository in the
mission brief was queried. **All 17 repositories exist**; none returned 404.

TegraNova does not yet link any of these projects into the NRO. The table
records what each project is, what its licence is, the pinned observation, and
what TegraNova does with it: *reference* (format/algorithm derivation),
*planned dependency*, or *rejected for the console*.

> Pinned revision = latest commit on the default branch on 2026-12-07.
> These are observation points, not yet build pins; when a dependency is
> actually linked, the pin moves into `third_party/` and `THIRD_PARTY_NOTICES.md`.

## 1. Summary table

| Repository | Licence | Default branch | Latest commit | Commit date | TegraNova use |
|---|---|---|---|---|---|
| [switchbrew/libnx](https://github.com/switchbrew/libnx) | **ISC** | master | `34f912a26472` | 2026-11-29 | Planned: the only supported Horizon userland API |
| [switchbrew/nx-hbmenu](https://github.com/switchbrew/nx-hbmenu) | **ISC** | master | `089fdf85ff82` | 2025-11-16 | Reference: heap/title-override behaviour, thermal status code |
| [Atmosphere-NX/Atmosphere](https://github.com/Atmosphere-NX/Atmosphere) | **GPL-2.0** | master | `7945d7ab5031` | 2026-12-04 | Target CFW. Not linked, not modified, not bundled |
| [devkitPro/deko3d](https://github.com/devkitPro/deko3d) | **Zlib** | master | `373bfd43d8b2` | 2026-10-17 | Planned: native graphics + future compute backend |
| [devkitPro/uam](https://github.com/devkitPro/uam) | NOASSERTION (Mesa/nouveau-derived) | master | `5a5afc2bae8b` | 2020-12-16 | Planned: offline GLSL→Maxwell shader compiler for deko3d compute |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | **MIT** | master | `aace1f59402c` | 2026-12-07 | Reference + host-side parity oracle. Not linked |
| [ggml-org/ggml](https://github.com/ggml-org/ggml) | **MIT** | master | `4b326040f930` | 2026-12-04 | Reference: GGUF layout and quant block layouts |
| [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | **MIT** | master | `da1c031c0b1b` | 2026-12-06 | Future reference for M7 diffusion |
| [MineNiteYT/Switch-Alpaka](https://github.com/MineNiteYT/Switch-Alpaka) | **MIT** | main | `f097a0589728` | 2026-10-03 | Reference: proven CPU-only Switch LLM UX and limits. Rejected as a base |
| [danfromtico/mesa-switch](https://github.com/danfromtico/mesa-switch) | None declared | main | `4a04094393d9` | 2026-12-02 | Experimental Vulkan/GL route; not adopted |
| [jhuz0/nvk-switch](https://github.com/jhuz0/nvk-switch) | NOASSERTION (MIT wrapper, Mesa inside) | main | `080a647b0eb4` | 2026-07-25 | Prebuilt NVK archive; not adopted |
| [HayatoG/switch-nvk](https://github.com/HayatoG/switch-nvk) | **GPL-2.0** | master | `6eec707da3ad` | 2026-06-26 | Alternative NVK tree; not adopted |
| [GGLinnk/nxdiag](https://github.com/GGLinnk/nxdiag) | **MIT** | main | `0d49333d0103` | 2026-05-23 | Reference for diagnostics scope; not linked |
| [huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub) | **Apache-2.0** | main | `560855f40fe1` | 2026-12-07 | API reference (REST). Python library not usable on console |
| [civitai/civitai-developer-docs](https://github.com/civitai/civitai-developer-docs) | None declared (docs site) | main | `1b86b68c7433` | 2026-12-04 | API reference |
| [civitai/cli](https://github.com/civitai/cli) | **Apache-2.0** | main | `a84c455a82bb` | 2026-12-06 | Behaviour reference for Civitai browsing/download |
| [ollama/ollama](https://github.com/ollama/ollama) | **MIT** | main | `5823000cfc7c` | 2026-12-07 | Wire-protocol reference for the optional local API |

## 2. Per-project notes

### switchbrew/libnx (ISC)
The userland library for Horizon homebrew: NRO startup, heap setup
(`svcSetHeapSize`), services (`fs`, `hid`, `applet`, `socket`, `ts`, `apm`,
`pcv`, `clkrst`), and the `switch.specs` link setup. TegraNova's Horizon
platform layer is written against libnx only; no Nintendo SDK is used.
Relevance: `svcGetInfo` descriptors are the source of truth for the M0 memory
and core-mask measurements.

### switchbrew/nx-hbmenu (ISC)
Homebrew menu. Two implementation details matter:
- its loader sets the homebrew heap from `TotalMemorySize − UsedMemorySize`
  minus a 2 MiB reserve;
- its thermal-status provider shows the firmware-dependent path for `ts`
  (`tsOpenSession` on 17.0.0+, `tsGetTemperature` before).
TegraNova reimplements these calls directly and does not bundle hbmenu.

### Atmosphere-NX/Atmosphere (GPL-2.0)
The CFW TegraNova targets. GPL-2.0: TegraNova does not link or redistribute
Atmosphère code, and does not install system modules. Because Atmosphère is
GPL-2.0 and TegraNova is GPL-3.0-or-later, the two are separate programs that
communicate only through the documented Horizon interfaces.

### devkitPro/deko3d (Zlib)
Low-level Switch graphics API. The Primer confirms compute support:
`DkQueueFlags_Compute`, compute pipelines, `dkCmdBufDispatchCompute`,
`dkCmdBufDispatchComputeIndirect`, SSBO/UBO binding. Capture mode explicitly
disallows compute commands, which is a diagnostic limitation, not a runtime one.
A ggml-deko3d backend is therefore *possible*, not proven.

### devkitPro/uam (Mesa/nouveau-derived, NOASSERTION)
Offline shader compiler producing `.dksh` for deko3d. Supports `-s comp`
(compute) and documents compute-stage limits: UBO bindings 0–5 native, 6–15
emulated as SSBOs, 16 SSBOs, 32 samplers, 8 images. This is the practical
prerequisite for a compute backend: shaders are compiled on the host and shipped
as data, so no shader compiler runs on the console.

### ggml-org/llama.cpp and ggml-org/ggml (MIT)
TegraNova's engine is an independent C++17 implementation, but the **file
format and the quantisation block layouts are derived from these MIT-licensed
sources** (see `THIRD_PARTY_NOTICES.md`). llama.cpp is also used as the
verification oracle on the host: the same model file, the same prompt and
greedy sampling must produce the same token ids. That parity test found two real
bugs (a GPT-2 pre-tokenizer loop and the Q4_0/Q5_0 nibble layout), which is why
it is a permanent part of the test suite. llama.cpp is not linked into the NRO.

### leejet/stable-diffusion.cpp (MIT)
Candidate reference for M7. Same ggml dependency, same GGUF ecosystem, but a
much larger memory footprint (UNet + VAE + text encoder). Not evaluated on
Switch hardware. Any GPU path would need the same deko3d/Vulkan work as the LLM
engine.

### MineNiteYT/Switch-Alpaka (MIT)
The closest prior art: a native NRO that runs GGUF models with llama.cpp
CPU-only, custom software UI, persistent chats on SD. Its README states:
- CPU-only, no CUDA on Horizon;
- **1–3 tokens/second** depending on model and quantisation, attributed to
  Tegra X1 memory bandwidth;
- a `ggml-deko3d` compute backend is "in progress" and "validated in isolated
  hardware tests" but not wired into the app.

Decision: **reference, not base.** Reasons: it is a single-app llama.cpp port
without a portable engine abstraction, its model size range and threading model
are not documented in a way we can verify, and TegraNova needs a host-testable
core with numeric parity tests. The performance claim is the useful data point:
it sets a realistic expectation of ~1–3 tok/s on Erista for small models.

### danfromtico/mesa-switch (licence not declared)
Mesa port for Horizon with NVK Vulkan, OpenGL, GLES and EGL. Its own docs list
hard platform limits: no POSIX file descriptors, no DMA-BUF, no fixed-address or
reserved mappings, external memory extensions unsupported. Decision: **not
adopted** for M0–M2. Vulkan remains an experimental M3 route; any adoption would
first require a licence file and a reproducible build.

### jhuz0/nvk-switch (NOASSERTION) and HayatoG/switch-nvk (GPL-2.0)
Prebuilt NVK `libvulkan.a` archives used by emulator ports. They prove Vulkan
can be linked into an NRO, not that ggml's Vulkan compute backend works. GPL-2.0
on switch-nvk would impose additional obligations if linked into a GPL-3.0
project through a combined work; Mesa itself is MIT. Decision: **not adopted**
until there is a hardware-verified compute path and a licence review.

### GGLinnk/nxdiag (MIT)
Experimental diagnostics suite. Useful scope reference (what a Switch diagnostic
can and cannot read). Not linked: TegraNova's M0 is written against libnx
directly so its output schema can be stable and machine-readable.

### huggingface/huggingface_hub (Apache-2.0)
Official Python CLI/client. TegraNova cannot run Python on the console, so the
provider layer reimplements only the documented REST endpoints it needs:
model search, model info (files, siblings, sha256, licence, gated flag), and
`resolve/{revision}/{path}` downloads with Range support. Terms of service and
rate limits apply; tokens are optional and redacted from logs.

### civitai/civitai-developer-docs and civitai/cli (docs none / Apache-2.0)
The developer docs describe the orchestration API; the CLI shows practical
browse/download flows and model-version metadata. TegraNova implements a small
REST client (search, model version files, download URL, hash) and never bypasses
age gates, login requirements or terms.

### ollama/ollama (MIT)
Wire protocol reference for the optional local HTTP service
(`/api/tags`, `/api/show`, `/api/generate`, `/api/chat`, `/api/pull`,
`/api/delete`, `/api/ps`, `/api/version`) plus the OpenAI-compatible subset.
TegraNova does not claim full compatibility; compatibility is only claimed for
endpoints covered by protocol tests.

## 3. Rejected or blocked routes (summary)

| Route | Why |
|---|---|
| CUDA on Horizon | No CUDA driver stack exists for Horizon homebrew. |
| Running Python/Node on console | Not viable under 442 MB/3.2 GB and NRO constraints; all providers are native C++. |
| Linking llama.cpp wholesale | Would import a large CMake project and its GPU backends; we need a host-testable, exception-free core with our own memory accounting. |
| Running ComfyUI nodes / SD WebUI extensions | Python code; not executable on Horizon. Extensions are data-only or converted. |
| Vulkan as the first GPU path | No hardware verification; NVK is experimental; deko3d + uam compute is the better-understood route. |
| Installing sysmodules for clocks/temperature control | Out of scope by policy; requires explicit user approval and is never automatic. |

## 4. What still needs verification

1. Whether a uam-compiled compute shader can be dispatched from an NRO and
   produce numerically correct results (needs hardware).
2. Whether `pcv`/`clkrst` clock reads succeed from an applet on current firmware.
3. Whether `ts` temperature reads succeed on current firmware (nx-hbmenu's code
   suggests yes, but our own measurement is pending).
4. The actual core mask and usable heap in both launch modes.
5. Whether Mesa/NVK-based ggml Vulkan could ever beat the CPU path on a
   25.6 GB/s memory-bound device (likely not for token generation; possibly for
   prompt processing).

## 5. Higgsfield-style Cinema Studio & MCP Connector Research

Reviewed open-source Higgsfield / AI cinema ecosystems for offline feasibility
on Nintendo Switch V1 (Erista, 4 GiB LPDDR4 shared memory, no CUDA):

- **higgsfield-ai/higgsfield-video-engineer**: code-driven film pipeline where
  virtual camera moves, lighting, and set-pieces are scripted parametrically and
  rendered into frames.
- **higgsfield-ai/skills**: documents the structured **MCSLA** prompt/shot spec
  (*Model, Camera, Subject, Look, Action*) and named camera choreography presets
  (`bullet_time`, `dolly_in`, `crash_zoom`, `fpv_drone`, `crane_up`, `whip_pan`,
  `vertigo_dolly`, `arc_orbit`, etc.).
- **Open-Higgsfield / Wan2.1 / LTX-Video / CameraCtrl** wrappers: neural diffusion
  video backbones require 8–24 GiB dedicated GPU VRAM and PyTorch/CUDA stacks.
  Running neural video diffusion locally inside Horizon OS's ~3.2 GiB Title Mode
  RAM budget is **not feasible**.

TegraNova therefore adopts a two-tier honest architecture:
1. **Offline Cinema Studio (`src/engines/media/video_gen.cpp`)**: deterministic C++17 2.5D
   projective homography, multi-tap motion blur, procedural 3D set-pieces,
   color LUT looks (`teal_orange`, `cyberpunk`, `noir`, `vintage_35mm`,
   `anamorphic`), 2.39:1 letterbox, and pure-C++17 RIFF AVI1 / MJPG + GIF89a +
   PNG export runnable completely offline on Switch.
2. **Optional LAN MCP Bridge (`higgsfield_lan`)**: via `McpManager` (JSON-RPC 2.0
   Streamable-HTTP / SSE), users can optionally point TegraNova at an
   Open-Higgsfield / ComfyUI / Wan2.1 server running on a PC on their local network.

## 5. Design System & Anti-Slop Audit (`erkamyaman/unslop-anything`, 2026-12-08)

Reviewed [github.com/erkamyaman/unslop-anything](https://github.com/erkamyaman/unslop-anything)
and applied its `monochrome` + single brand accent discipline (`tells.md`, `treatment.md`,
`styles/monochrome.md`) to TegraNova's 21-screen UI (`include/tn/theme.hpp`,
`src/ui/ui.cpp`, `src/ui/screens.cpp`, `src/ui/virtual_keyboard.cpp`):

- Replaced generic dark-navy gradients, ambient glow blobs, tinted icon tiles, decorative
  non-status dots, tracked ALL-CAPS micro-eyebrows, and nested card-in-card shadows with flat
  Graphite Instrument monochrome surfaces, `1px` hairline structural grouping, and Switch
  hardware keycap pills (`A`, `B`, `X`, `Y`, `L`, `R`, `ZL`, `ZR`, `-`).
- Enforced WCAG AA >= 4.5:1 relative-luminance contrast across all 4 themes (`midnight`,
  `aurora`, `paper`, `contrast`) with unit test verification in `tests/test_ui.cpp`.

## 6. Low-Hardware Hybrid Execution & AOT Model Compilation Research (2026-12-09)

Reviewed open-source low-RAM / edge / laptop-without-dGPU inference architectures on GitHub and
ported compatible, exception-free C++17 strategies directly into TegraNova:

| Repository | Adopted Strategy in TegraNova | Implementation |
|---|---|---|
| `lyogavin/airllm` | 3-tier layer streaming (`GPU + RAM + disk`) for models larger than physical RAM using one bounded layer buffer (`stream_layer_buf_`) | `Engine::resolve_layer` in `src/engines/llm/engine.cpp`, `plan_hybrid_execution` in `src/backends/cpu/backend_registry.cpp` |
| `FMInference/FlexGen` | Explicit RAM/GPU/KV/streaming memory budgeting (`usable_model_memory`, reusable scratch & single stream buffer) | `include/tn/hybrid.hpp`, `src/memory/memory.cpp` |
| `kvcache-ai/ktransformers` | Cooperative intra-layer CPU + GPU row split (`hybrid_gpu_split`) sharing matrix rows between GPU compute and CPU thread pool | `Engine::matvec` in `src/engines/llm/engine.cpp` |
| `Tiiny-AI/PowerInfer` | Dynamic SwiGLU FFN activation sparsity thresholding (`ffn_sparsity_threshold`) + hot/cold compute routing | `Engine::eval` in `src/engines/llm/engine.cpp` |
| `mlc-ai/mlc-llm` | Ahead-of-time GGUF compiler lowering model dimensions + hybrid schedule to GLSL 430 (`uam`/`Vulkan`), standalone C++17, or WebGPU WGSL + HTML runner | `include/tn/model_compiler.hpp`, `src/engines/llm/model_compiler.cpp` |
| `ggml-org/llama.cpp` | ARMv8.0 NEON `Q4_0` / `Q4_K` dot kernels, parallel attention heads, FP16 / Q8_0 KV cache quantization, and lossless greedy Prompt-Lookup speculative prediction | `src/backends/cpu/quant.cpp`, `src/engines/llm/engine.cpp` |
| `microsoft/BitNet` | Low-bit quantized integer arithmetic design principles (applied to native GGUF `Q4_0` / `Q4_K` shaders in Maxwell deko3d + NEON) | `switch/app/source/gpu_q8_matvec.comp`, `switch/app/source/gpu_probe.cpp` |

