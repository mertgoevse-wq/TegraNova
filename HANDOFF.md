# HANDOFF.md — resuming TegraNova AI Studio

Written for a fresh agent or developer with no access to the original conversation. Read
AGENTS.md, PROJECT_STATE.md and NEXT_ACTION.md, then this file for the physical-test procedure.

## 1. Where things are

- Source: this directory (`TegraNova/`), C++17, no submodules, no vendored engine.
- Host binaries: `build/host/Release/tegranova.exe`, `tn_tests.exe`.
- Switch binaries: `dist/switch/TegraNova.nro`, `TegraNovaDiag.nro`; ZIP `dist/TegraNova-Switch-v0.1.0.zip`.
- Test model on the dev machine: `testdata/models/SmolLM2-135M-Instruct-{Q8_0,Q4_K_M}.gguf`
  (not committed; ~239 MB, download from Hugging Face `HuggingFaceTB/SmolLM2-135M-Instruct-GGUF`).
- Screenshots: `docs/screens/*.png`, German set in `docs/screens/de/`.
- WSL build tree (space-free): `/root/tnbuild` — a copy, not a mount. Re-copy sources after edits.

## 2. Reproduce the current state

```bash
# host
cmake -S . -B build/host -G "Visual Studio 17 2022" -A x64
cmake --build build/host --config Release
./build/host/Release/tn_tests.exe            # expect 391 checks / 42 tests / 0 failures

# real inference (host)
./build/host/Release/tegranova.exe run \
  -m testdata/models/SmolLM2-135M-Instruct-Q8_0.gguf \
  --prompt "The capital of France is" -n 16 --temp 0

# switch
wsl -d Ubuntu -u root -- bash -lc '
  export DEVKITPRO=/opt/devkitpro PORTLIBS_PATH=/opt/devkitpro/portlibs
  export PATH="/opt/devkitpro/tools/bin:/opt/devkitpro/devkitA64/bin:$PATH"
  cd /root/tnbuild/switch/app && make -j4 && cd ../diag && make -j4'
```

Run it with `-n 40 --temp 0`: the expected greedy completion is `The capital of France is Paris.`
(14 prompt tokens, 7 generated, then EOS), identical to llama.cpp for the same GGUF and sampler
settings.

## 3. On-console test procedure (the missing evidence)

**Preparation**

1. Atmosphère already installed; SD card FAT32 or exFAT with ≥ 1 GB free.
2. Extract `dist/TegraNova-Switch-v0.1.0.zip` to the SD root; verify
   `switch/TegraNova/TegraNova.nro` exists.
3. Copy `SmolLM2-135M-Instruct-Q8_0.gguf` (≈ 145 MB) into `switch/TegraNova/models/llm/`.
   Keep the SHA-256 of the file; record it with the results.
4. Optional: `nxlink -s -a <PC-IP> TegraNova.nro` for logs over the network.

**Diagnostics run (M0)**

5. Launch `TegraNovaDiag.nro` from hbmenu. Wait for "JSON written". Press +.
6. Copy `switch/TegraNova/diagnostics/report.json` to the PC and store it as
   `docs/hardware/<date>-diag.json`.

**Application run (M1/M2)**

7. Launch `TegraNova.nro` from hbmenu (applet mode). Note whether the title bar/memory warning
   appears.
8. Go to Models (sidebar), select the GGUF, press A to load. Expect a load time and a memory line.
9. Open Chat, press X, type a question with the on-screen keyboard, confirm. Watch tokens stream.
10. During generation press B: streaming must stop, UI must stay responsive.
11. Press Y on the Dashboard/Models to run the benchmark; it appends `benchmarks/latest.json`.
12. Exit with +. Then repeat 7–11 via **title override** (hold R while launching a game) to get
    application memory. Record both.

**What to record (template)**

```
Device: HAC-001 (Erista) | HOS: <x.y.z> | Atmosphère: <x.y.z>
Mode: applet | application (title override)
SD: <vendor/model, capacity, fs>
Model: SmolLM2-135M-Instruct-Q8_0.gguf  sha256=<hash>
Load: <s>  Peak memory: <MiB>  Threads: <n>  ctx: <n>
Prompt processing: <tok/s>  Generation: <tok/s>  Tokens: <n>
Cancellation: works | fails
Crashes/artifacts: <none | description + log excerpt>
```

**Where to put it**: `docs/hardware/` (JSON + notes), update PROJECT_STATE.md, TEST_REPORT.md,
BENCHMARKS.md and TASK_LEDGER.json, then commit with the evidence level changed to
`HARDWARE_TESTED`.

## 4. If it does not boot

- Black screen → check hbmenu sees the NRO, check Atmosphère version, try `nxlink -s` for stderr.
- Crash on start → almost always heap: the UI allocates a 1280×720 RGBA canvas (~3.7 MB) plus the
  font atlas; applet mode has ~442 MB. Log via nxlink.
- Crash on model load → preflight should have refused; check `logs/tegranova.log` for the
  allocation size and the budget.
- No models listed → `models/llm/` is empty or files are not `.gguf`.
- API unreachable → expected; the NRO does not start a listener yet (NEXT_ACTION item 3).

## 5. Deliberate limitations to preserve

- Do not advertise GPU, diffusion, video, LoRA application or extension execution: none exist.
- Do not remove the "cross-compiled, not hardware-tested" wording until a report exists.
- Do not enable LAN API without a token and a visible status indicator.
- Do not add a homebrew forwarder or modify boot config without explicit user approval.
