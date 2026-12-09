# TegraNova 100-Point Switch-Readiness & Enhancement Roadmap

Status legend (strictly verified, never overstated):
- `[x]` Implemented in code AND verified via host tests (`tn_tests.exe`) and/or devkitA64 `.nro` cross-compile (`HOST_TESTED` / `CROSS_COMPILED`).
- `[~]` Implemented in code / Switch Horizon shell (`CROSS_COMPILED`); requires physical Nintendo Switch console to verify runtime OS behavior (`HARDWARE_TESTED` pending).
- `[ ]` Planned for follow-up implementation waves (ready for `freebuff` or subsequent sessions).

---

## Quick Resume Guide for Next Session / `freebuff`
1. Build & test host: `cmake -B build/host -DCMAKE_BUILD_TYPE=Release ; cmake --build build/host --config Release -j ; .\build\host\Release\tn_tests.exe`
2. Cross-compile `.nro` via WSL2 devkitA64 (`DEVKITPRO=/opt/devkitpro`).
3. Pick up open `[ ]` items below cleanly per TDD (add tests first, then implementation).

---

## 1. Hardware-Sicherheit, Boot-Stabilitaet & Switch-OS-Compliance (1-10)
- [~] #1 Applet-Mode vs. Title-Override detection (`src/platform/horizon/platform_horizon.cpp`, `src/modelhub/compat.cpp`, startup warning in `switch/app/source/main.cpp`)
- [x] #2 Pre-Exit Crash-/Fatal-Logger (`include/tn/safety.hpp`, `src/core/safety.cpp`: `write_crash_snapshot`, `install_crash_hooks` -> `logs/crash_last.txt`)
- [x] #3 Atomare SD-Writes + `_commit`/`fsync` (`src/core/fs.cpp`: `write_file_atomic`, `fsync` on POSIX/Horizon & `_commit` on Win32)
- [x] #4 FAT32 4-GiB check + Split-GGUF discovery (`is_fat32_oversize`, `discover_gguf_splits` in `src/core/safety.cpp`, `src/providers/download.cpp`)
- [~] #5 Sleep-/Wake- & Dock-/Undock-Hooks (`on_applet_hook` registered via `appletHook` in `switch/app/source/main.cpp`)
- [~] #6 Battery & thermal guard (`psmInitialize`/`psmGetBatteryChargePercentage` periodic thread cap <=2 at <=10%; note retail Horizon denies `tc` thermal service honestly)
- [x] #7 Explicit Horizon core affinity pinning (`svcSetThreadCoreMask(worker->thread.handle, core, 1ull << core)` for workers pinned to cores 0-2 in `src/runtime/thread_pool.cpp`; policy constants host-tested, scheduler effect `CROSS_COMPILED` only)
- [~] #8 Explicit libnx thread stack-size audit & bump (worker threads use a 256 KiB stack via `ThreadPool::kWorkerStackBytes` and `threadCreate`; host-tested policy constants; audit of the remaining app/HTTP threads not done)
- [x] #9 Safe-Mode launch (`HidNpadButton_L` held at boot skips auto-load & plugin instructions in `switch/app/source/main.cpp`)
- [x] #10 Graceful-OOM reserve headroom probe (`check_oom_headroom` in `src/core/safety.cpp`, guarded in `load_model`)

## 2. CPU-Inferenz, ARMv8 NEON & Quantisierungs-Speedups (11-20)
- [~] #11 ARMv8 NEON K-quant kernels (`dot_q4_K`, `dot_q5_K`, `dot_q3_K` and `dot_q6_K` NEON paths in `src/backends/cpu/quant.cpp`; Q6_K scalar parity host-tested, NEON paths `CROSS_COMPILED` only because no ARM64 runner is available for execution tests)
- [~] #12 Batched prompt projection (multi-token prefill) (`quant::matmul_parallel` reuses one weight row across a token tile; `Engine::eval_tile` batches Q/K/V, attention-output and FFN projections for dense Llama/Qwen/Mistral/Gemma layers, default tile 4; host-tested for exact logits parity against the serial path. MoE, fused-QKV Phi-3 and accelerator runs keep the token-serial loop, and there is no tok/s measurement yet)
- [~] #13 Int8/`vmlal_s16` online activation quantization against `Q4_0`/`Q4_K` (opt-in `--int8-activations`; `quant::quantize_activation_q8_0` plus `dot_q8_0_q8`/`dot_q4_0_q8`/`dot_q4_K_q8`, engine dispatch host-tested for argmax parity and <=2% logit drift; no Switch UI toggle and no hardware speed measurement yet)
- [ ] #14 64-byte aligned arena buffers for Cortex-A57 cache lines
- [x] #15 Software prefetching (`TN_PREFETCH` / `__builtin_prefetch` in `Q8_0`, `Q4_0`, `Q3_K`, `Q5_K`, `Q6_K` loops in `src/backends/cpu/quant.cpp`)
- [x] #16 FlashAttention-style online softmax (avoid O(ctx) score buffer allocations) (`quant::online_softmax_push` running max/sum; the attention loop keeps one output vector per head and no score array across F32/FP16/Q8_0/Q4_0 KV caches; host-tested against two-pass softmax and the float64 reference; NEON path is `CROSS_COMPILED` only)
- [~] #17 Fused scalar RMSNorm + Scale and SwiGLU kernels (`quant::rmsnorm_f32`, `quant::swiglu_f32` in `src/backends/cpu/quant.cpp`; the engine uses both; host-tested against scalar references. The NEON versions are not written yet, so this is scalar code, not a NEON kernel)
- [x] #18 `Q4_0` KV cache (`KvQuant::Q4_0` implemented end-to-end in `include/tn/engine.hpp`, `src/engines/llm/engine.cpp`, `src/memory/memory.cpp`, Settings cycle)
- [x] #19 Fast `expf`/`siluf` approximation (`quant::fast_expf` & `quant::fast_siluf` in `include/tn/quant.hpp`, `src/backends/cpu/quant.cpp`)
- [x] #20 Zero-allocation token loop audit across decode step (MoE top-k mask and sampling score/index scratch are preallocated at load; `Engine::hot_path_allocations()` stays 0 in the token-loop test. Tokenizer `decode` still builds the output string, which is outside the model step)

## 3. Hybrid-Engine, GPU (deko3d Maxwell GM20B) & Grosse Modelle (21-30)
- [ ] #21 Direct deko3d compute shaders for `Q4_K` and `Q4_0` (currently `gpu_q8_matvec.comp` exists)
- [ ] #22 Double-buffered CPU<->GPU ringbuffer
- [ ] #23 GPU RMSNorm & RoPE compute shaders
- [ ] #24 Async layer-streaming prefetcher thread for large 3B-7B GGUFs
- [ ] #25 Dynamic free-heap pressure controller adjusting `resident_layers`
- [ ] #26 Persistent system-prompt KV snapshot on SD
- [ ] #27 Draft-model speculative decoding alongside lookup speculation
- [ ] #28 Multi-LoRA live hot-swap & slider without full base model reload
- [x] #29 Extended architecture validation (`src/engines/llm/engine.cpp`, `src/modelhub/compat.cpp` support Qwen2/Qwen3/MoE/Llama/Gemma/Phi3/Granite/SmolLM)
- [ ] #30 Live GPU vs CPU AutoTuner crossover benchmark on console (`gpu_probe.cpp`)

## 4. Speicherverwaltung, Downloads & Dateisystem (31-40)
- [ ] #31 Monolithic inference scratch arena allocator
- [ ] #32 Lazy-loading full transcripts in `ChatArchive`
- [ ] #33 Binary/compact serialized RAG index (`cache/rag_index.bin`)
- [x] #34 Download HTTP Range resume + 416 recovery + SHA-256 verification (`src/providers/download.cpp`)
- [ ] #35 Bandwidth cap / multi-chunk downloader option
- [x] #36 Bounded cache directory pruner (`prune_cache_dir` in `src/core/safety.cpp`, `/cache-prune`, `tegranova cache-prune`)
- [x] #37 Central FAT32/exFAT filename sanitizer (`sanitize_fat32_filename` + `src/modelhub/library.cpp` filter)
- [~] #38 Hot-reload rescan button (`R3` / `HidNpadButton_StickR` outside Chat/Cloud in `switch/app/source/main.cpp`)
- [~] #39 Live battery & RAM telemetry pills in topbar (`src/ui/ui.cpp`)
- [x] #40 Pre-download SD free space check (`DownloadManager::storage_preflight` in `src/providers/download.cpp`)

## 5. Switch-UI, Ergonomie, Controller & Touch-UX (41-50)
- [ ] #41 Dirty-rect partial framebuffer blitting
- [ ] #42 Kinetic touch & right-stick analog scrolling
- [ ] #43 Fenced Markdown codeblock boxes & Copy/Export-to-Sandbox action in Chat
- [ ] #44 Inline media thumbnails for generated `/img`, `/vid`, `/pdf` inside Chat
- [x] #45 Toggleable Performance HUD overlay (`state_.show_perf_hud` in `src/ui/ui.cpp`, toggled on Switch via `L + Minus`)
- [ ] #46 Global Command Palette (`Plus` / quick jump menu)
- [ ] #47 Configurable font scale (`Small` / `Normal` / `Large`)
- [~] #48 Optional subtle HD Rumble feedback (`pulse_rumble` using `hidSendVibrationValue` in `switch/app/source/main.cpp`)
- [x] #49 OLED pure-black `#000000` theme & High-Contrast WCAG AA themes (`include/tn/theme.hpp`, Settings theme cycle)
- [ ] #50 Interactive Dashboard quick-launch resume cards

## 6. Virtuelle Tastatur & Eingabekomfort (51-60)
- [x] #51 Toggleable DE-QWERTZ & EN-QWERTY layout (`VirtualKeyboard` in `src/ui/virtual_keyboard.cpp`)
- [ ] #52 Live `/` command & `/skill` autocomplete bar in `VirtualKeyboard`
- [ ] #53 Prompt & URL input history ring
- [x] #54 Developer / slash quick-pick chips (`ask_text` suggestion chips in `switch/app/source/main.cpp`)
- [ ] #55 Hardware USB/BT keyboard (`hidInitializeKeyboard`) integration
- [ ] #56 QR-Code bridge from Web Companion into active Switch input field
- [ ] #57 Multi-line cursor jump & Undo/Redo in `VirtualKeyboard`
- [ ] #58 Pinned favorite prompt snippets
- [ ] #59 Context-sensitive URL/number/code keyboard layers
- [x] #60 Sensitive API-key masking during keyboard input (`VirtualKeyboard::sensitive`, `swkbdConfigMakePresetPassword`)

## 7. GitHub Plugins, MCP-Oekosystem, Claude Code & Codex (61-70)
- [ ] #61 Commit-SHA tracking + 1-click plugin update button
- [ ] #62 Dedicated inspectable plugin detail screen on Switch (toggle/remove individual plugins)
- [ ] #63 Dynamic form runner from MCP tool `inputSchema` JSON
- [ ] #64 GitHub OAuth Device Flow (`github.com/login/device`)
- [ ] #65 UDP LAN auto-discovery for desktop `run_mcp_bridge` instances
- [x] #66 Curated starter GitHub plugin catalog (`starter_github_plugins` + `/plugin catalog`)
- [ ] #67 Strict `<plugin>/<skill>` namespace disambiguation
- [ ] #68 Pre-enable permission summary preview modal
- [x] #69 Secret-free plugin & MCP backup bundles (`export_plugin_bundle`, `import_plugin_bundle`, `/plugin export|import`)
- [x] #70 Batch sync for all enabled MCP servers (`McpManager::sync_all_enabled`, `/mcp sync-all`)

## 8. Cloud-Provider, NVIDIA NIM, ChatGPT & Hybrid-Routing (71-80)
- [x] #71 Live SSE streaming (`stream: true`) in Cloud Chat (`cloud_chat` `on_delta` + `switch/app/source/main.cpp`)
- [ ] #72 Complexity-based automatic Local <-> Cloud routing rule
- [~] #73 Cloud `/models` query (`fetch_cloud_models` + presets wired on `A` button; live Switch picker drawer queued)
- [ ] #74 Collapsible `<think>` / `reasoning_content` block UI in Cloud Chat
- [ ] #75 Per-turn token & latency metadata badge under each Cloud answer
- [x] #76 Bounded automatic retry on transient HTTP `502`/`503` / network failure (`src/providers/cloud_chat.cpp`)
- [ ] #77 Configurable LAN Ollama / vLLM / LM Studio endpoint editor on Cloud screen
- [ ] #78 Multimodal Base64 image attachment from `outputs/images/` in Cloud Chat
- [x] #79 ChatGPT Custom GPT / OpenAPI 3.1.0 schema & Web Companion Dev bridge (`src/api/server.cpp`)
- [x] #80 Full-text search across local & cloud chats (`ChatArchive::search`, `/search`, `GET /api/chats/search`)

## 9. Kreativ-Studios, Renderer, RAG & Offline-Workflows (81-90)
- [ ] #81 PCM audio stream muxing inside Cinema MJPEG AVIs
- [ ] #82 deko3d shader acceleration for Cinema/Image Studio color grades
- [ ] #83 Multi-page PDF page jumper & zoom in Viewer
- [ ] #84 Language-specific syntax highlighting in File Viewer
- [ ] #85 Interactive Joy-Con live synth mode in Audio Studio
- [x] #86 Hybrid RAG (BM25 + trigram fuzzy matching in `src/tools/rag_index.cpp`)
- [ ] #87 Clickable RAG hit source jump into File Viewer at matching line
- [ ] #88 Interactive workflow parameter editor on Switch
- [ ] #89 Cancellable workflow execution queue with per-step progress bar
- [ ] #90 Colorized visual patch diff preview before workspace/GitHub apply

## 10. Diagnose, Automatisierung, Sicherheit & Deploy (91-100)
- [x] #91 Pre-Flight Hardware & SD I/O Selftest (`run_preflight_selftest` in `src/diag/diag.cpp`, `/preflight`, `POST /api/dev/preflight`, `tegranova preflight`)
- [x] #92 Online TLS / CA bundle check (`--online` / `test_online` probing GitHub, HuggingFace, NVIDIA NIM)
- [ ] #93 Optional Switch PIN encryption for `credentials.json` on removable SD
- [~] #94 Clock / mode hint (honest note: retail Horizon denies homebrew `clkrst` clock queries)
- [ ] #95 Live log tail & remote framebuffer screenshot in Web Companion (`/ui`)
- [x] #96 One-click WSL2 build + USB SD / `nxlink` deploy script (`scripts/deploy_switch.ps1`)
- [ ] #97 NRO self-updater checking GitHub Releases + `SHA256SUMS`
- [x] #98 Persistent local benchmark logging & view (`src/runtime/autotuner.cpp` + `Screen::Benchmarks`)
- [ ] #99 One-click diagnostics export bundle (`diag + crash_last + logs` for ChatGPT/GitHub)
- [ ] #100 First-boot guided hardware + AutoTuner + starter model / NIM onboarding wizard
