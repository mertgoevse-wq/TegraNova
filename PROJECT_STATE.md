# PROJECT_STATE.md — snapshot 2026-12-08, v0.1.0

This file is the single-page truth of where the project stands. Update it every work cycle.

## One-line status

Native Switch homebrew (Atmosphère/libnx) with a CPU GGUF engine, guided setup, model downloads,
offline chat and image gallery, a Lua workspace, optional hosted features and integrated diagnostics.
**Host-tested and cross-compiled. Nintendo Switch hardware acceptance is pending.**

## Artifacts

The [Switch ZIP](dist/TegraNova-Switch-v0.1.0.zip) packages one NRO including Diagnostics.
[SHA256SUMS](dist/SHA256SUMS) records the current checksums. The Windows build produces the CLI
and test runner under `build/host/Release`.

## Current cycle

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
- Tests: **116 tests, 1392 checks, 0 failures** (`tn_tests.exe`), including hub URL/parse, download
  resume/hash/atomic, API routing/auth **over a real socket**, chat trimming, UI state/input and
  JSON/SHA/fs core.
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
