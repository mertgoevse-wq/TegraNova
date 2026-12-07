# PROJECT_STATE.md — snapshot 2026-12-07, v0.1.0

This file is the single-page truth of where the project stands. Update it every work cycle.

## One-line status

Native Switch homebrew (Atmosphère/libnx) with a real CPU GGUF engine, 15-screen native UI,
Ollama-shaped local API, Hugging Face/Civitai clients and a diagnostics NRO — **host-tested and
cross-compiled, never run on a console; no GPU, diffusion or video engine.**

## Artifacts

| Artifact | Size | SHA-256 |
|---|---|---|
| `dist/switch/TegraNova.nro` | 929,825 B | `13f1b44e5af64d59247d7dc488cc8828fce903b9403a1e7af34bba40d8719071` |
| `dist/switch/TegraNovaDiag.nro` | 413,729 B | `1bf52c528511ead3f2fe547ac8e8cd17546c38b2c13e2ce790e2804f085d0909` |
| `dist/TegraNova-Switch-v0.1.0.zip` | 655,409 B | `17211f5d118792140cbc66b193dc48e2f04f6f378bf0b9e35416abecd788b5d1` |
| `build/host/Release/tegranova.exe` | host CLI | n/a (development build) |
| `build/host/Release/tn_tests.exe` | host tests | n/a |

Hashes change whenever sources change; regenerate with `bash scripts/package_switch.sh`.

## Verified in this cycle

- Host build: MSVC 2022, CMake VS17 generator, zero errors.
- Tests: **37 tests, 375 checks, 0 failures** (`tn_tests.exe`), including hub URL/parse, download
  resume/hash/atomic, API routing/auth **over a real socket**, UI state/input and JSON/SHA/fs core.
- Cross-compile: both NROs link against libnx with devkitA64 GCC 16.1.0 (WSL Ubuntu, devkitPro).
- Packaging: ZIP contains both NROs, the 27-directory SD tree and the German docs; `SHA256SUMS`
  verifies.
- Real inference on host: SmolLM2-135M Q8_0 and Q4_K_M, greedy output parity with llama.cpp.
- Live Hugging Face search on host over WinHTTP.

## Not verified (deliberately)

- Any execution on Nintendo Switch hardware (no console available).
- GPU of any kind; the backends return `NotImplemented` and are never selected.
- Diffusion, video, LoRA application, extension workflows.
- On-device HTTPS/TLS (mbedTLS not compiled in) and on-device API server start.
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
5. **LoRA.** Manifests parse and compatibility is checked, but adapter tensors are not applied;
   the UI must not offer an "apply" action until it is.
6. **API pull.** `/api/pull` needs a hub client + download manager injected; otherwise 501.
7. **Performance on A57.** Host numbers do not transfer. Expect substantially lower tok/s on
   console; measure before quoting anything.
8. **Warning debt.** The clean AArch64 build emits ~200 warnings, mostly from the vendored stb
   headers and GCC's template diagnostics (`-Wdangling-pointer`, `-Wmaybe-uninitialized`) around
   small `Json` copies. The one real defect behind that family (iterating
   `to_json().members()` on a temporary) is fixed and covered by tests. `Json` member-order
   warnings were fixed by matching the constructor initialiser order. New warnings in our own
   files should be treated as bugs; vendored-header noise is documented, not silenced.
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
cd /root/tnbuild/switch/diag && make -j4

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
