# HARDWARE_RESEARCH.md — Tegra X1 / Horizon OS Platform Facts

Status: research document for TegraNova AI Studio.
Last updated: 2026-12-07.
Scope: the physical and operating-system constraints that shape a native
Nintendo Switch (V1, Erista, HAC-001) AI inference application.

## 0. Evidence policy

Every statement below carries one of these labels:

| Label | Meaning |
|---|---|
| **RESEARCHED** | Taken from a public source (vendor document, upstream source code, project documentation). Not verified on our own console. |
| **MEASURED** | Measured by TegraNova code on a specific machine, with the machine named. |
| **UNVERIFIED** | Plausible but not confirmed by any source we could cite. Must be measured before it is used in product decisions. |
| **BLOCKED** | Cannot be obtained with public homebrew interfaces; must be reported as unavailable at runtime. |

TegraNova must never present a RESEARCHED or UNVERIFIED number as if it had
been measured on the console. The diagnostic NRO (M0) exports every field with
its own evidence label, and `HardwareProfile::*_measured` flags exist so the UI
can distinguish them.

**No Nintendo Switch hardware test of TegraNova has been performed yet.** All
MEASURED values in this repository so far come from the x86-64 Windows
development host (Intel Core i5-1245U) and are labelled as such.

---

## 1. Target hardware at a glance

| Component | Specification | Evidence |
|---|---|---|
| SoC | NVIDIA Tegra X1 (T210), codename Erista, TSMC 20 nm, ~117.6 mm² | RESEARCHED — [NVIDIA Tegra X1 whitepaper](https://images.nvidia.com/content/pdf/tegra/Tegra-X1-whitepaper-v1.0.pdf), [Chips and Cheese](https://chipsandcheese.com/p/cortex-a57-nintendo-switchs-cpu) |
| CPU | 4× ARM Cortex-A57 (ARMv8-A, AArch64), one cluster, 2 MB shared L2, 48 KB L1I + 32 KB L1D per core | RESEARCHED — NVIDIA whitepaper |
| CPU (unused) | 4× Cortex-A53 cluster present in the SoC but not exposed by Horizon | RESEARCHED — [Wikipedia: Tegra X1](https://en.wikipedia.org/wiki/Nvidia_Tegra_X1), [Chips and Cheese](https://chipsandcheese.com/p/cortex-a57-nintendo-switchs-cpu) |
| GPU | NVIDIA Maxwell GM20B, 2 SMs, 256 CUDA cores, 16 TMUs, 16 ROPs, 256 KB L2 | RESEARCHED — NVIDIA whitepaper |
| Memory | 4 GB LPDDR4, 64-bit bus, shared between CPU and GPU | RESEARCHED — NVIDIA whitepaper |
| Memory bandwidth | 25.6 GB/s theoretical (LPDDR4-1600) | RESEARCHED — NVIDIA whitepaper |
| Storage | microSD (UHS-I), FAT32 or exFAT | RESEARCHED — Nintendo support, switchbrew |
| Display | 6.2" 1280×720 LCD, 10-point capacitive touch; 1080p when docked | RESEARCHED — Digital Foundry spec table |
| Input | Joy-Con (split/attached), Pro Controller, touchscreen | RESEARCHED — Nintendo documentation |
| Revision | HAC-001 (Erista) is the primary target; Mariko (HAC-001(-01)) has the same ISA and stock clocks | RESEARCHED — Digital Foundry, Chips and Cheese |

Note on the SoC name: "Tegra X1" covers both the original T210 (Erista) and the
later die-shrunk Mariko variant used in newer consoles. Both run at the same
stock clocks; Erista reaches thermal limits sooner. TegraNova must not assume
one revision when reporting thermals or sustained clocks.

### 1.1 Why Cortex-A57 matters for an inference engine

Cortex-A57 is an Armv8.0-A, 3-wide, out-of-order core with a 128-bit NEON
pipeline. It has **no** Armv8.2 features. That single fact decides the shape of
the CPU kernels:

| Feature | Cortex-A57 | Source | Consequence for TegraNova |
|---|---|---|---|
| AArch64 | yes | [Cortex-A57 TRM](https://documentation-service.arm.com/static/5e906b9fc8052b1608760b6b) | 64-bit build, `-march=armv8-a+crc+crypto` |
| NEON / Advanced SIMD | yes (128-bit) | Cortex-A57 TRM | fp32 `FMLA` matvec kernels |
| fp16 **conversion** (`FCVT`) | yes | Cortex-A57 TRM, [Armv8.x extensions](https://documentation-service.arm.com/static/618bfdbbf45f0b1fbf3a7d58) | `vcvt_f32_f16` used to expand F16 weights |
| fp16 **arithmetic** (Armv8.2-FP16) | **no** | Armv8.2 feature list; A57 listed as Armv8.0-A | never use `vfmaq_f16`; F16 is storage only |
| `SDOT`/`UDOT` dot product (Armv8.2) | **no** | Armv8.2 feature list | quantised dot products use widening integer multiply + fp32 FMA |
| `i8mm` (Armv8.6) | **no** | Architecture level | no int8 matmul intrinsics |
| AES/SHA crypto extensions | optional in the core; present on Tegra X1 (UNVERIFIED for Switch) | Cortex-A57 TRM | do not rely on them for SHA-256 of models |
| CRC32 | optional; enabled by devkitA64 `+crc` | Cortex-A57 TRM | used by the toolchain flags, not by us |
| Cache line | 64 B | Cortex-A57 TRM | 64-byte weight alignment in the model blob |

The CPU kernel design that follows: dequantise-and-dot in one pass, fp32
accumulators, 64-byte aligned weight rows, no fp16 arithmetic, no dot-product
instructions. All of this is implemented in `src/backends/cpu/quant.cpp`; the
NEON paths are guarded by `__ARM_NEON` and compile to scalar code elsewhere.

### 1.2 CPU cores actually available to homebrew

The SoC has eight cores but Horizon exposes only the A57 cluster. Digital
Foundry reports that one of the four A57 cores is reserved for the system, so
applications usually receive three cores.

- **RESEARCHED:** "one of the four ARM cores is reserved for the system"
  ([Digital Foundry](https://www.digitalfoundry.net/articles/digitalfoundry-2016-nintendo-switch-spec-analysis)).
- **RESEARCHED:** the A53 cluster cannot be used while the A57 cluster is on
  ([Wikipedia: Tegra X1](https://en.wikipedia.org/wiki/Nvidia_Tegra_X1)).
- **UNVERIFIED:** whether an applet-mode homebrew process is additionally
  restricted to three cores, and whether core 3 is schedulable at all.

By default, the inference pool uses one participant per allowed core, including the caller.
A lower explicit thread count remains available for comparison.

### Runtime implementation

The CPU pool uses the Horizon process mask through libnx. It starts workers on the allowed
cores other than the caller's current core, with a single-thread fallback when the mask is
unavailable. The diagnostic report persists the mask and the Y probe records the cores
observed during the test. The app does not change the process's allowed mask. The A53 cluster
has no exposure as additional CPUs to homebrew; NVIDIA's embedded data sheet describes a
four-core A57 SMP complex. The 256 documented Maxwell lanes are exercised by compute shader
dispatch. Parallel work, occupancy and memory bandwidth determine their use.
[NVIDIA embedded data sheet](https://cdck-file-uploads-global.s3.dualstack.us-west-2.amazonaws.com/nvidia/original/2X/1/1eecf66463f700c4515bfe091b2a0f6527d13571.pdf) ·
[NVIDIA Tegra X1 whitepaper](https://images.nvidia.com/content/pdf/tegra/Tegra-X1-whitepaper-v1.0.pdf) ·
[deko3d compute API](https://github.com/devkitPro/deko3d/blob/master/Primer.md)

The public Tegra210 Linux device tree used as a comparison describes four Cortex-A57 CPUs.
The V1 Switch CPU analysis reports that Nintendo leaves the A53 cluster unused. Neither source
establishes a way to make it an additional SMP cluster on Erista. Console-side acceptance will
record the process and observed CPU masks under Horizon.
[Tegra210 CPU nodes](https://android.googlesource.com/kernel/common/%2B/61deafa9ecf3f6d00c570774b0b38f439be543ac/arch/arm64/boot/dts/nvidia/tegra210.dtsi) ·
[Switch A57 analysis](https://old.chipsandcheese.com/2023/12/12/cortex-a57-nintendo-switchs-cpu/comment-page-1/)

### 1.3 Clock behaviour

| Mode | CPU | GPU | EMC (memory) | Evidence |
|---|---|---|---|---|
| Handheld (default) | 1020 MHz | 307.2 MHz | 1331.2 MHz | RESEARCHED — [Digital Foundry](https://www.digitalfoundry.net/articles/digitalfoundry-2016-nintendo-switch-spec-analysis) |
| Handheld (boost GPU mode) | 1020 MHz | 384 MHz | 1331.2 MHz | RESEARCHED — same |
| Handheld (performance mode, 2019+) | 1020 MHz | 460 MHz | 1331.2 MHz | RESEARCHED — [DF overclocking analysis](https://www.digitalfoundry.net/articles/digitalfoundry-2019-switch-overclocking-analysis) |
| Docked | 1020 MHz | 768 MHz | 1600 MHz | RESEARCHED — same |
| CPU boost (some titles) | 1785 MHz | mode dependent | mode dependent | RESEARCHED — DF 2019 table; UNVERIFIED for homebrew |
| Full overclock (sys-clk style) | up to 1785–2397 MHz | up to 921 MHz+ | 1600 MHz max | RESEARCHED — DF 2019; **out of scope** |

Consequences:

1. **Bandwidth does not change much between modes** (1331 vs 1600 MHz is ~20 %),
   so token generation speed is roughly similar handheld and docked. This is a
   memory-bound workload, not an ALU-bound one.
2. **The 25.6 GB/s figure is theoretical.** Real streaming bandwidth is lower.
   `M0` includes a read-bandwidth benchmark and reports achieved GB/s.
3. TegraNova ships **stock clocks only**. It never changes voltage, never
   writes to `pcv`/`clkrst`, and never assumes overclocking. Performance
   profiles (`Battery Saver`, `Balanced`, `Performance`) select thread counts,
   context size and backend, not clocks.

---

## 2. GPU: Maxwell GM20B

| Property | Value | Evidence |
|---|---|---|
| Architecture | Maxwell (2nd gen), GM20B | RESEARCHED — NVIDIA whitepaper |
| SMs | 2 | RESEARCHED — whitepaper |
| CUDA cores | 256 (128 per SM) | RESEARCHED — whitepaper |
| Peak fp32 | ~512 GFLOP/s at 1 GHz | RESEARCHED — whitepaper ("512 GFLOPs") |
| Peak fp16 | ~1024 GFLOP/s packed, at 1 GHz | RESEARCHED — whitepaper |
| Switch GPU clock | 307.2 / 384 / 460 (handheld), 768 MHz (docked) | RESEARCHED — Digital Foundry |
| Memory | shared LPDDR4, no dedicated VRAM | RESEARCHED — whitepaper |
| L2 | 256 KB | RESEARCHED — whitepaper |

### 2.1 Which compute APIs exist on Horizon

| Route | Status | Evidence |
|---|---|---|
| CUDA | **Not available.** Nintendo never shipped an NVIDIA CUDA driver stack in Horizon OS; homebrew has no CUDA runtime. | RESEARCHED — [Switch-Alpaka README](https://github.com/MineNiteYT/Switch-Alpaka) states "no CUDA (Nintendo never shipped the proprietary Nvidia CUDA driver stack on Horizon OS)" |
| deko3d compute | **Possible in principle.** deko3d exposes `DkStage_Compute`, compute pipelines, `dkCmdBufDispatchCompute`, SSBO/UBO bindings, and requires a queue created with `DkQueueFlags_Compute`. | RESEARCHED — [deko3d Primer](https://github.com/devkitPro/deko3d/blob/master/Primer.md), [deko3d.h](https://github.com/devkitPro/deko3d/blob/master/include/deko3d.h) |
| Shader compilation for deko3d | `uam` compiles GLSL to Maxwell bytecode/`.dksh`, including a `comp` stage (`-s comp`), with UBO bindings 0–5 natively supported in compute. | RESEARCHED — [uam README](https://github.com/devkitPro/uam) |
| OpenGL / GLES compute | Mesa `switch-mesa` provides GL 4.3 / GLES; compute via GL ES 3.1 is not a documented, tested path for homebrew compute. | RESEARCHED (OpenGL support) / UNVERIFIED (compute) — [mesa-switch](https://github.com/danfromtico/mesa-switch) |
| Vulkan (NVK) | Experimental: Mesa's NVK cross-compiled for Horizon. Mesa-switch documents no POSIX fds, no DMA-BUF, no fixed-address mappings; external memory extensions are reported unsupported. | RESEARCHED — [mesa-switch docs](https://github.com/danfromtico/mesa-switch/blob/main/docs/switch-opengl.rst), [nvk-switch](https://github.com/jhuz0/nvk-switch) |
| NVDEC / NVENC (video) | Not exposed through public homebrew interfaces we could verify. | BLOCKED / UNVERIFIED |

Important: "the GPU has 256 CUDA cores" does **not** mean CUDA is usable.
Compute on this device requires either a deko3d compute backend with offline
shader compilation, or an experimental Vulkan driver. TegraNova's GPU backends
are therefore stubs that report `UNSUPPORTED` until real operators run on
hardware.

### 2.2 GPU limits relevant to a deko3d backend

- Workgroup size is bounded by Maxwell's per-SM limits (1024 threads/SM,
  ~48 KB shared memory per SM). **UNVERIFIED** for the exact values Horizon
  exposes; must be read from the driver at runtime.
- Storage buffers are SSBOs bound through `dkCmdBufBindComputeBuffers`; the
  binding table limits are 16 SSBOs / 16 UBOs / 32 samplers / 8 images per
  stage, with compute UBO 0–5 native (uam README).
- fp16 storage is supported by Maxwell; fp16 arithmetic is packed and available
  on GM20B (unlike the CPU). **UNVERIFIED** whether deko3d exposes the packed
  fp16 mode we would need.
- Timestamp queries: **UNVERIFIED**.

A deko3d backend must validate every operator numerically against the CPU
reference before it may be reported as accelerated. The operator matrix lives in
`GPU_OPERATOR_MATRIX.md`.

---

## 3. Memory: 4 GB shared, and much less for homebrew

This is the single most important constraint for an on-device LLM runtime.

### 3.1 Where the memory goes

| Pool | Size | Evidence |
|---|---|---|
| Physical DRAM | 4 GB LPDDR4, shared CPU/GPU | RESEARCHED — whitepaper |
| System reservation | ~0.8 GB (system, applets, services) | RESEARCHED (derived) — 4 GB − 3.2 GB application |
| **Application mode** (title override) | **~3.2 GB** usable by the application | RESEARCHED — [Kosmos/Atmosphère loader docs](https://github.com/AtlasNX/Kosmos-Atmosphere/blob/master/docs/modules/loader.md?plain=1) |
| **Applet mode** (album) | **442 MB** | RESEARCHED — Kosmos/Atmosphère loader docs; corroborated by [Atmosphère issue #1010](https://github.com/Atmosphere-NX/Atmosphere/issues/1010) (~345 MB used by HBL, ~354 MB by Album, out of ~472 MB available) |

The heap itself is granted by the loader with `svcSetHeapSize`:

```c
svcGetInfo(&mem_available, InfoType_TotalMemorySize, CUR_PROCESS_HANDLE, 0);
svcGetInfo(&mem_used,      InfoType_UsedMemorySize,  CUR_PROCESS_HANDLE, 0);
size = (mem_available - mem_used - 0x200000) & ~0x1FFFFF;   // libnx init.c
```

Source: [libnx `nx/source/runtime/init.c`](https://github.com/switchbrew/libnx/blob/master/nx/source/runtime/init.c),
[nx-hbloader `main.c`](https://github.com/switchbrew/nx-hbloader/blob/master/source/main.c).

Implications:

1. An applet-mode TegraNova can hold a 135 M-parameter Q4_K_M model (~100 MB)
   plus a 512-token KV cache (~12 MB at fp32 for GQA) and the UI comfortably.
2. A 1.1 B Q4_K_M model is ~700 MB of weights and **cannot** run in applet
   mode. It needs title override. TegraNova must detect the mode, refuse to
   load with a clear explanation, and offer the title-override instructions.
3. The `used memory` counter includes the whole heap, so "free memory" must be
   computed from the heap size granted at startup, not from `UsedMemorySize`.
4. There is no swap. Out-of-memory means the process dies. Preflight estimation
   is mandatory (`memory/estimator`).

### 3.2 Model memory budget

```
budget = heap_granted − UI_reserve − runtime_scratch − safety_margin
weights = Σ GGUF tensor bytes
kv      = n_layer × 2 × n_head_kv × head_dim × 4 B × n_ctx
scratch ≈ n_embd·4 + n_ff·4 + n_head·head_dim·8·4 + n_vocab·4
```

For `SmolLM2-135M-Instruct` (30 layers, 576 embd, 9 heads, 3 KV heads, 64
head-dim, 49152 vocab):

| Context | KV cache (fp32) | Weights Q8_0 | Weights Q4_K_M |
|---|---|---|---|
| 512 | 11.8 MB | 143 MB | 105 MB |
| 1024 | 23.6 MB | 143 MB | 105 MB |
| 2048 | 47.2 MB | 143 MB | 105 MB |

(METADATA from the GGUF files; arithmetic is deterministic. 30·2·3·64·4 B =
46 080 B/token.)

### 3.3 No mmap

Horizon has no `mmap` for homebrew: libnx exposes no mmap wrapper, and several
independent ports document the absence.

- RESEARCHED — [libnx issue #503](https://github.com/switchbrew/libnx/issues/503)
  discusses PhysicalMemory SVCs precisely because mmap-like behaviour is
  missing.
- RESEARCHED — [mesa-switch docs](https://github.com/danfromtico/mesa-switch/blob/main/docs/switch-opengl.rst):
  "cannot create fixed-address or reserved CPU mappings".
- RESEARCHED — third-party port notes: "Horizon has no mmap"
  ([example](https://github.com/nixentric/rpynx/blob/main/runtime/python/README.md)).

Therefore TegraNova reads weights into an explicitly allocated heap blob
(`Engine::load` → one aligned `std::vector<uint8_t>`), and streaming from SD is
implemented as bounded buffered reads, never as fake virtual memory.

---

## 4. Operating system: Horizon and Atmosphère

| Topic | Fact | Evidence |
|---|---|---|
| CFW | Atmosphère (GPL-2.0), latest commit `7945d7ab` on 2026-12-04 at the time of writing | RESEARCHED — GitHub API |
| Homebrew format | NRO (Nintendo Relocatable Object), loaded by hbmenu / hbloader | RESEARCHED — libnx docs |
| Applet vs application | Album launch = applet (442 MB, applet services); holding **R** while launching a game = title override → application mode (~3.2 GB) | RESEARCHED — Kosmos/Atmosphère loader docs; [Atmosphère config docs](https://github.com/Atmosphere-NX/Atmosphere/blob/master/docs/features/configurations.md) |
| Background execution | None after the NRO exits. A persistent service requires a sysmodule (out of scope, and never installed without explicit approval). | RESEARCHED — libnx program model |
| `ts:` temperature | libnx has `ts.h`. `tsGetTemperature` returns `LibnxError_IncompatSysVer` on 17.0.0+; nx-hbmenu uses `tsOpenSession(TsDeviceCode_LocationInternal)` there instead. | RESEARCHED — [libnx `ts.c`](https://github.com/switchbrew/libnx/blob/master/nx/source/services/ts.c), [nx-hbmenu thermalstatus](https://deepwiki.com/switchbrew/nx-hbmenu/8-system-status) |
| `pcv:` / `clkrst:` clocks | libnx has wrappers. Whether an applet may open them is **UNVERIFIED**; clock control is normally done by sysmodules such as sys-clk. | RESEARCHED (wrappers exist) / UNVERIFIED (permission) |
| `apm:` performance mode | libnx `apm.h`; `apmGetPerformanceMode` distinguishes handheld/docked in many homebrews | RESEARCHED (wrapper) / UNVERIFIED (applet permission) |
| `svcGetInfo` | Core mask, total/used memory, ASLR region | RESEARCHED — [libnx `svc.h`](https://github.com/switchbrew/libnx/blob/master/nx/include/switch/kernel/svc.h) |

### 4.1 Reporting policy for restricted data

TegraNova's diagnostic report uses three states per field:

- `measured`: a value obtained from an API at runtime.
- `unavailable`: the API exists but the call failed; the error code is recorded.
- `unknown`: no public API exists (e.g. silicon revision without `setsys`).

CPU frequency and temperature are **never** guessed. If `clkrst`/`pcv` cannot be
opened, the field says `unavailable` with the `Result` code. Temperature may be
readable through `ts` on many firmware versions — the M0 diagnostic attempts it
and records the outcome.

### 4.2 SD card filesystem

| Fact | Evidence |
|---|---|
| Switch supports microSDHC (4–32 GB) and microSDXC (64 GB–2 TB); microSDXC needs a system update | RESEARCHED — [Nintendo microSD FAQ](https://en-americas-support.nintendo.com/app/answers/detail/a_id/22481) |
| exFAT support was added by a Nintendo system update; FAT32 and exFAT are both usable | RESEARCHED — [Hacks Guide: exFAT](https://wiki.hacks.guide/wiki/Switch:ExFAT) |
| FAT32 has a 4 GiB **per-file** limit; exFAT removes it | RESEARCHED — Hacks Guide, [switchbrew SD filesystem](https://www.switchbrew.org/wiki/SD_Filesystem) |
| The Switch's exFAT driver has a reputation for corruption; community guidance prefers FAT32 | RESEARCHED — Hacks Guide (editorial, but widely repeated) |
| Nintendo's own content is split at 4 GB even on exFAT | RESEARCHED — switchbrew SD filesystem |

TegraNova policy:

1. **Never format or convert the SD card.** Detect the filesystem, report it.
2. Model files larger than 4 GiB are only allowed when the detected filesystem
   supports them; on FAT32 the UI refuses with an explanation instead of
   producing a truncated file.
3. Sharded GGUF (multiple files) is the supported route for >4 GiB models on
   FAT32; concatenation is never attempted.
4. All metadata is written with `write temp → fsync → rename`, so a crash never
   leaves a half-written settings file.

### 4.3 SD throughput

Sequential read throughput of the microSD slot is **UNVERIFIED**. It matters
for model load time and for any streaming design. `M0` therefore includes a
buffered 64 MiB read benchmark writing `read_mib_s` and `write_mib_s` into the
diagnostic JSON, with the file size and mount point.

---

## 5. Thermal and power

| Topic | Fact | Evidence |
|---|---|---|
| Thermal throttling exists on Erista | Long sessions heat up sooner than Mariko | RESEARCHED — third-party port notes summarising Erista/Mariko behaviour; UNVERIFIED as a numeric curve |
| Temperature API | `ts` service; firmware-dependent entry point (see above) | RESEARCHED |
| Fan control | `fan` service exists in libnx; not needed by an application | RESEARCHED (wrapper) |
| Overclocking | sys-clk is a sysmodule. TegraNova will not install, call or recommend it. | RESEARCHED — sys-clk is a homebrew sysmodule |
| Battery Saver | 3 threads, 512 ctx, no speculative work | Design decision |

Thermal policy in the runtime: if temperature is readable and exceeds a
configurable threshold, the scheduler reduces thread count (never clocks) and
the UI shows the reason. If temperature is unavailable, the UI says so.

---

## 6. What this means for the product

1. **CPU-first is not a compromise, it is the only proven path.** The only
   public evidence of real LLM inference on Switch hardware is CPU-only:
   Switch-Alpaka reports **1–3 tokens/s** for small models and attributes the
   limit to memory bandwidth
   ([README](https://github.com/MineNiteYT/Switch-Alpaka)). TegraNova's host
   parity tests show the engine is correct; the device number is still unknown
   and must be measured.
2. **Model size is bounded by applet memory first, bandwidth second.**
   135 M–360 M parameter models in Q4_K_M/Q8_0 are the realistic launch set.
   1.1 B+ requires title override and must be gated behind a measured check.
3. **GPU acceleration is research, not a launch feature.** deko3d compute is
   possible, but no verified ggml-deko3d backend exists in this repository.
   The backend registry reports it as `UNSUPPORTED` with a reason string.
4. **Every number in the UI must be labelled.** Measured, estimated or
   unavailable. No simulated GPU utilisation, no fake download buttons.

---

## 7. M0 measurement plan (what the diagnostic NRO must do)

| Measurement | API / method | Field in JSON |
|---|---|---|
| Hardware revision | `setsysGetFirmwareVersion` + heuristics; `UNVERIFIED` if not readable | `soc.revision`, `soc.revision_measured` |
| CFW / OS version | `setsysGetFirmwareVersion`, `envGetAtmosphereVersion` | `os.atmosphere`, `os.version` |
| Allowed cores | `svcGetInfo(InfoType_CoreMask)` | `cpu.core_mask`, `cpu.usable_cores` |
| Thread creation | create N threads, join | `cpu.threads_created` |
| CPU frequency | `clkrstGetClockRate` / `pcvGetClockRate` (attempt) | `cpu.frequency_hz`, `cpu.frequency_measured` |
| Temperature | `tsOpenSession`/`tsSessionGetTemperature`, fallback `tsGetTemperature` | `thermal.cpu_c`, `thermal.available` |
| Docked state | `apmGetPerformanceMode` (attempt), `appletGetOperationMode` | `display.docked` |
| Heap | `InfoType_TotalMemorySize` − `InfoType_UsedMemorySize` | `memory.app_heap_bytes` |
| Applet vs application | `appletGetAppletType()` | `applet_mode` |
| SD filesystem + space | `fsdevGetDeviceFileSystem`, `statvfs` | `storage.fs_type`, `storage.free_bytes` |
| SD throughput | buffered 64 MiB read/write test | `storage.read_mib_s`, `write_mib_s` |
| GPU info | `nvdrv`/deko3d device creation, `dkDeviceGetInfo` | `gpu.max_workgroup`, etc. |
| NEON/fp16 flags | compile-time + `getauxval(AT_HWCAP)` where available | `cpu.neon`, `cpu.fp16_arithmetic` |
| Microbenchmarks | fp32 FMA, fp16 conversion, memcpy, quantised matvec | `bench.*` |

All fields are written to `sdmc:/switch/TegraNova/diagnostics/hardware.json`
with `schema`, `created_at`, `app_version`, and per-field evidence.

---

## 8. Evidence table

| # | Claim | Value | Source | Evidence |
|---|---|---|---|---|
| 1 | SoC | Tegra X1 T210, 20 nm | NVIDIA whitepaper | RESEARCHED |
| 2 | CPU | 4× Cortex-A57, 2 MB L2 | NVIDIA whitepaper | RESEARCHED |
| 3 | A53 cluster unusable while A57 on | — | Wikipedia Tegra X1 | RESEARCHED |
| 4 | One A57 reported reserved for the system (leaked SDK docs, per DF) | games use 3 cores; homebrew mask unverified | Digital Foundry | RESEARCHED (report) |
| 5 | Core mask for homebrew | unknown until measured | `svcGetInfo` | UNVERIFIED |
| 6 | CPU clock | 1020 MHz stock | Digital Foundry | RESEARCHED |
| 7 | GPU clocks | 307.2 / 384 / 460 / 768 MHz | Digital Foundry | RESEARCHED |
| 8 | EMC clocks | 1331.2 / 1600 MHz | Digital Foundry | RESEARCHED |
| 9 | Memory bandwidth | 25.6 GB/s theoretical | NVIDIA whitepaper | RESEARCHED |
| 10 | Achieved bandwidth | unknown | M0 benchmark | UNVERIFIED |
| 11 | Applet memory | 442 MB | Kosmos/Atmosphère docs | RESEARCHED |
| 12 | Application memory | ~3.2 GB | Kosmos/Atmosphère docs | RESEARCHED |
| 13 | Heap source | `svcSetHeapSize` | libnx init.c | RESEARCHED |
| 14 | mmap available | no | libnx #503, mesa-switch | RESEARCHED |
| 15 | `ts` temperature | firmware-dependent | libnx ts.c, nx-hbmenu | RESEARCHED |
| 16 | `pcv`/`clkrst` for applets | unknown | — | UNVERIFIED |
| 17 | FAT32 max file | 4 GiB | Hacks Guide, switchbrew | RESEARCHED |
| 18 | exFAT supported | yes, via system update | Nintendo FAQ | RESEARCHED |
| 19 | SD sequential read | unknown | M0 benchmark | UNVERIFIED |
| 20 | deko3d compute | exposed (pipelines + dispatch) | deko3d Primer/header | RESEARCHED |
| 21 | uam compute stage | yes (`-s comp`) | uam README | RESEARCHED |
| 22 | CUDA on Horizon | absent | Switch-Alpaka README | RESEARCHED |
| 23 | NVK Vulkan | experimental | mesa-switch docs | RESEARCHED |
| 24 | Switch LLM speed (reference project) | 1–3 tok/s | Switch-Alpaka README | RESEARCHED (author claim) |
| 25 | TegraNova host speed | 21 tok/s, 4 threads, i5-1245U | local run | MEASURED (host only) |
| 26 | TegraNova Switch speed | not measured | — | BLOCKED until hardware test |

---

## 9. Open questions that only hardware testing can answer

1. Actual `InfoType_CoreMask` in applet and application mode.
2. Whether `clkrstGetClockRate` succeeds from an applet; if not, whether `pcv`
   does.
3. Whether `ts` temperature reads succeed on current firmware from an applet.
4. Achieved SD sequential read rate (affects load time of 100–700 MB models).
5. Achieved LPDDR4 bandwidth from a homebrew process (the difference between
   the theoretical 25.6 GB/s and reality decides tokens/s).
6. Real tokens/s for SmolLM2-135M Q8_0 and Q4_K_M on Erista, handheld and docked.
7. Whether deko3d compute dispatch works from an NRO with a uam-compiled
   compute shader, and whether its numerical output matches the CPU reference.
8. Thermal throttling curve during a sustained 10-minute generation.
