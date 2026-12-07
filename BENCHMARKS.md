# BENCHMARKS.md — TegraNova AI Studio

> **No Nintendo Switch benchmark exists.** Every number in §1 was measured on an x86-64 laptop.
> §3 contains labelled estimates derived from memory bandwidth, not measurements. Quoting a
> projection as a console result would violate the project's evidence rules.

## 1. Measured — host (only real numbers)

Environment: Dell Latitude 5530, Intel Core i5-1245U (2 performance + 8 efficiency cores),
16 GB RAM, Windows 11 Pro, MSVC Release build, 4 threads, ctx 2048, 32 generated tokens,
greedy sampling, SmolLM2-135M-Instruct from `HuggingFaceTB/SmolLM2-135M-Instruct-GGUF`.
Recorded by `tegranova bench` into `benchmarks/latest.json` (copy in `testdata/sd/`).

| Model | Quant | Load (s) | pp tok/s | tg tok/s | Peak memory | Timestamp |
|---|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | Q8_0 | 0.149 | 40.17 | 29.74 | 242,006,016 B (230.8 MiB) | 2026-12-07T13:32:14Z |
| SmolLM2-135M-Instruct | Q4_K_M | 0.150 | 16.30 | 20.40 | 202,649,088 B (193.3 MiB) | 2026-12-07T13:32:16Z |

Notes:
- PP (prompt processing) for Q4_K_M is lower because the short 4-token prompt is dominated by
  dequantisation of K-quants; generation is memory-bound and Q4_K_M is smaller.
- Earlier interactive runs measured ~21 tok/s at 4 threads for Q8_0 and 37.5 tok/s for a 28-token
  chat sample rendered in the UI (different prompt length/context), consistent with the table.
- These are `HOST_TESTED`. They say nothing about Cortex-A57 performance.

## 2. Correctness checks tied to the numbers

- Greedy parity with llama.cpp (`llama-cli`, same GGUF, `--temp 0`): both answer
  `The capital of France is Paris.` (14 prompt tokens, 7 generated, EOS) for
  `"The capital of France is"`.
- Tokenizer IDs match `llama-tokenize` for the tested prompts.
- KV cache reuse across turns produces identical logits to a fresh prefill in the manual chat run
  (same seed, temp 0).

## 3. Estimates — Switch V1 (not measured, clearly labelled)

Basis: two independent bounds, neither measured on a console.

1. **Bandwidth.** Moving the weights once per generated token: 145 MB/token at an assumed
   8-12 GB/s effective LPDDR4 bandwidth for one A57 cluster gives 55-83 tok/s as a ceiling.
2. **Compute.** 2 FLOP per parameter (multiply + add): 135M params = 0.27 GFLOP/token. Four A57
   cores at ~1 GHz with NEON realistically deliver 8-20 GFLOP/s, i.e. 30-75 tok/s as a ceiling.

Both ceilings are far above the listed ranges because real engines add dequantisation, attention
and memory latency, and because no published homebrew measurement exists for this exact kernel.
The ranges below apply a deliberately wide 10-20% efficiency factor to the tighter (compute)
bound and round outward. They exist to set expectations and must be replaced by measurements.

| Model (quant) | Weight bytes | Est. tg tok/s handheld | Est. tg tok/s docked | Est. model memory |
|---|---|---|---|---|
| SmolLM2-135M Q8_0 | ~145 MB | 6–10 | 10–16 | ~231 MiB peak |
| SmolLM2-135M Q4_K_M | ~101 MB | 8–13 | 13–21 | ~193 MiB peak |
| SmolLM2-360M Q4_K_M | ~230 MB | 4–7 | 6–11 | ~330 MiB |
| Qwen2.5-0.5B Q4_K_M | ~398 MB | 2.5–4 | 4–6.5 | ~560 MiB |
| TinyLlama-1.1B Q4_K_M | ~670 MB | 1.5–2.5 | 2.5–4 | ~900 MiB (title override) |
| Llama-3.2-1B Q4_K_M | ~800 MB | 1.2–2 | 2–3.5 | ~1.0 GiB (title override) |

These ranges exist to set expectations; they are **not** results. The first hardware run must
replace this table with measured values and the exact test conditions below.

## 4. Required record for any future benchmark

Every entry must carry: hardware revision (HAC-001), HOS and Atmosphère versions, backend
(CPU/…), model repository + revision, file SHA-256, quantisation, context size or resolution,
thread count, clock configuration (stock, unless explicitly noted), peak memory, runtime, wall
temperature if measurable, output validation (prompt, seed, sampler, completion or image hash),
and the test environment. Entries missing any of these are marked `INCOMPLETE` and must not be
quoted in release notes.

## 5. Storage / IO numbers to collect (M0)

Not yet measured on console: sequential SD read (large GGUF), random 128 KiB reads, write
throughput for logs/outputs, free space reporting. The diagnostic NRO performs a bounded read
probe; results go into `diagnostics/report.json` and then here.

## 6. Reproduce

```bash
./build/host/Release/tegranova.exe bench \
  -m testdata/models/SmolLM2-135M-Instruct-Q8_0.gguf -t 4 --ctx 2048 -n 32
```

The command appends to `benchmarks/latest.json` under the data root (`testdata/sd` by default for
the UI harness, `sdmc:/switch/TegraNova` on device).
