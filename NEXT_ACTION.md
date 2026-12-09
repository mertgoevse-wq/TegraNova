# NEXT_ACTION.md

Ordered, executable. Each item has an acceptance check. Do the first unblocked item; update this
file and PROJECT_STATE.md when it is done.

## CPU wave 2 follow-ups (2026-12-09)

1. Measure the int8 activation path on a console: run the same prompt with and without
   `--int8-activations`, record tok/s and logit drift, then decide whether to expose a Settings
   toggle. Acceptance: paired numbers in TEST_REPORT.md.
2. Audit the remaining libnx threads (app main, HTTP/download); record thread name, stack size and
   owner. Acceptance: table in TEST_REPORT.md. This closes #8.
3. Done in CPU wave 3: #12 batched prefill, #16 online softmax and #20 zero-allocation
   decode are host-tested; the NRO links. Next: measure batched prefill tok/s against the
   token-serial path on a console. Acceptance: paired numbers in TEST_REPORT.md.

## Single-NRO library acceptance

- On a connected Switch, test the new multimodal studios and tools in `TegraNova.nro`:
  - Open **Image** → press **Y** to generate an offline procedural PNG (`aurora`, `circuit`, etc.).
  - Open **Cinema** (`Screen::Video`) → cycle Camera (`ZL`) and Look (`ZR`), press **X** for a Higgsfield-style offline 3D/2.5D `.avi` + `.gif` + PNG clip and **A** to toggle live frame playback; try **Y** to animate a gallery PNG.
  - Open **Audio** → press **Y** (or **X**) to synthesize a WAV track, view the decoded PCM waveform, and press **A** to play it over `audout`.
  - Open **Tools** → press **X** to create a PDF 1.4 file, **R** to open the 10-format native Viewer (`PDF`, `MD`, `Code`, `JSON`, `CSV`, `SVG`, `BMP`/`PPM`/`PNG`, `WAV`, `Hex`), **Y** to export chat to PDF, and **A** to persist a memory entry.
  - Open **MCP Apps** (`Screen::Connectors`) → edit a server URL with **Y** using the built-in Pop-Up Virtual Keyboard (D-Pad/Joy-Con + Touch), toggle with **A**, and sync tools with **X**; test `/mcp`, `/cinema`, `/calc`, `/pdf` in Chat.
  - Open **Logs → A** (Diagnostics) → press **Y** to run both the FP32 and Q8_0 deko3d parity probes and inspect `diagnostics/gpu-probe.json` before testing `Hybrid (Exp.)` in **Settings** (`< / >` toggles Built-in VKB vs System `swkbd`).
- On a connected Switch, open Hugging Face through the dashboard. Download a starter model,
  pause and resume the transfer across a restart, then generate a reply in Local Chat.
- Run Civitai with an authorized token for a file that allows access. Verify its digest and
  installation in the image workflow folder. Record the test with the provider response status.
- Run a Lua script from the workspace. Restart and check the saved source and language.
  Open Logs → A and export both diagnostic reports from the same NRO.

## Studio integration acceptance

- Open the first-run guide on hardware, follow its model link, load Qwen3 and send a local prompt
  with networking disabled. Record the answer and benchmark. Repeat with a compatible LoRA.
- Open Images and read a PC-generated PNG and JPEG from SD. Use a configured Gemini project to
  send a Nano Banana prompt, verify the saved file, then reopen it with networking disabled.
- Verify Kilo Auto Free and a configured NVIDIA NIM model over Horizon TLS. Switch providers
  and verify that the previous session clears while local chat history remains available.

## Emulator and SD-log follow-up

The app reached its dashboard and model list in Eden 0.2.1. Inspect
`sdmc:/switch/TegraNova/logs/tegranova.log` after the hardware run. An orderly exit records
`Session ended`. When the process stops abruptly, share the log through its last recorded
checkpoint. Use the application's diagnostic JSON reports with the same SD session log.

## 1. On-console acceptance of M0 + M1 + M2 (needs hardware)

1. Copy `dist/TegraNova-Switch-v0.1.0.zip` contents to the SD root.
2. Launch `TegraNova.nro` and use Logs → A, then Diagnostics → A to export the report.
3. Press Y in Diagnostics to run the GPU probe. Copy `sdmc:/switch/TegraNova/diagnostics/report.json` and `sdmc:/switch/TegraNova/diagnostics/gpu-probe.json` back to the PC.
4. Launch `TegraNova.nro` in **applet mode** and again via **title override** (hold R on a game).
5. Load `models/llm/SmolLM2-135M-Instruct-Q8_0.gguf`, open Chat, ask one question, press B during
   generation once, then Y for the benchmark.
6. Record: tok/s (pp + tg), peak memory as reported by the app, mode (applet/application),
   HOS/Atmosphère version, SD card model, thermals if the diag reports them.

Acceptance: a real generated sentence and a benchmark record exist in `benchmarks/latest.json`
on the SD card, and the report is committed under `docs/hardware/` with the hashes.

## 2. Verify TLS on Switch hardware

The app already links mbedTLS and embeds the Mozilla CA bundle. The remaining check is a live
console request with certificate and hostname verification.

- Link `switch-mbedtls` and `switch-curl`-free plain sockets with `TEGRANOVA_WITH_MBEDTLS`.
- Embed a CA bundle (Mozilla, `third_party/cacert.pem`), record its licence.
- Implement `PosixTransport` TLS handshake + certificate verification (hostname check).
- Acceptance: `tegranova` NRO performs a live HF search on the console; failure paths (no
  network, bad cert) show explicit messages; no token in logs.

## 3. Start the API server inside the NRO (optional, visible, loopback)

Done in code (`d66d7b3`, `CROSS_COMPILED` and `HOST_TESTED`): poll-driven server on the UI loop, no
thread on Horizon; X toggles on Settings, L toggles LAN (token required); token is 256 random bits
stored in `credentials.json`. Remaining, needs hardware: `curl` from another device fails without
LAN+token, loopback works while the app is open, server stops cleanly on exit.

## 4. LoRA application for llama/qwen

- CPU LoRA through the host CLI is covered with generated llama and qwen2 GGUF fixtures.
- The console UI now lists local GGUF adapters and uses the existing engine checks when applying or removing one. Verify that the adapter changes a response, and then restore the base model on real hardware.
- Verify archive persistence across restart: create two chats with Y, switch with L/R, exit, then reopen. Open an UTF-8 prompt template from Extensions and edit before sending.

## 5. deko3d operator evaluation

- Run the cross-compiled FP32 matvec probe in applet and application mode first. Compare `allowed_cpu_core_mask`, `observed_cpu_core_mask`, `mismatched_rows` and wall-clock timings.
- After parity on hardware, benchmark a quantized projection with resident weights. Measure submission cost and use sustained tests with multiple matrix sizes before model integration.

## 6. Smallest diffusion path

- Port only the minimal SD1.x UNet/VAE/CLIP needed for 128×128, quantised, sequential component
  loading, VAE tiling.
- Acceptance: one image written to `outputs/images/` on hardware, with seed/settings metadata and
  peak memory; if blocked, record the exact failing operator/allocation.

## 7. Housekeeping

- Add `LICENSE` full text (GPL-3.0) next to the SPDX headers.
- CI: GitHub Actions job for host build + tests on Ubuntu (CMake, no MSVC-specific code) and a
  devkitPro container cross-compile.
- Fuzz `gguf.cpp` metadata parser with libFuzzer on host (corpus: real GGUFs + truncations).

## Known traps for the next agent

- Build Switch from a space-free path (`/root/tnbuild`), copy the NRO back, regenerate
  `dist/SHA256SUMS` via `scripts/package_switch.sh`.
- `hosversionGet()` + `HOSVER_*` macros; no `hosversionGetMajor`.
- Use `tn::Result`/`::Result` explicitly inside `switch/app`.
- Do not iterate `json.to_json().members()` without binding the `Json` first.
