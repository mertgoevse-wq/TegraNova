# THIRD_PARTY_NOTICES.md

TegraNova AI Studio is licensed **GPL-3.0-or-later**.
This file records every third-party component, reference and dataset that
influences the shipped code, with its licence and the pinned revision where a
revision is known.

No leaked Nintendo SDKs, proprietary keys, firmware blobs or unauthorised system
files are used anywhere in this repository. The build targets the public
devkitPro toolchain and libnx. The diagnostic NRO also links the public deko3d library.

---

## 1. Code linked into the application

| Component | Version / pin | Licence | Use |
|---|---|---|---|
| **libnx** | planned: devkitA64 `switch-dev`, observed upstream `34f912a26472` (2026-11-29) | **ISC** (not MIT — corrected here) | Horizon userland API: startup, heap, services, input, sockets, threads |
| **deko3d** | devkitPro `deko3d-0.5.0-1`, upstream `5cc144dcf5606fbcd78430f6c62923546e5f9cf4` | **Zlib** ([licence text](third_party/deko3d/LICENSE)) | FP32 compute in the diagnostic NRO |
| **newlib (devkitA64)** | shipped with devkitA64 | BSD-style / LGPL-with-exception (toolchain runtime) | C runtime |
| **devkitPro toolchain** (GCC for AArch64, binutils, switch-tools) | installed via devkitPro pacman | GPL-family with the standard toolchain exceptions | Build only; not linked into the NRO beyond the runtime above |

### 1.1 Vendored source (compiled into the binaries)

| Component | Location | Revision | Licence | Use |
|---|---|---|---|---|
| **stb_truetype.h** (nothings/stb) | `third_party/stb/stb_truetype.h` | upstream `f4a71b1` era, v1.26 API | **Public domain / MIT (dual)** | TTF glyph rasterisation for the UI font |
| **stb_image_write.h** (nothings/stb) | `third_party/stb/stb_image_write.h` | same era, v1.16 API | **Public domain / MIT (dual)** | PNG export of UI screenshots on the host |
| **stb_image.h** (nothings/stb) | `third_party/stb/stb_image.h` | `1da9ade1e66195252114f5da497f244704a6c58d`, v2.30 | **Public domain / MIT (dual)** | Bounded PNG and JPEG decoding for the image gallery |
| **Lua** (Lua.org and PUC-Rio) | `third_party/lua/` | 5.4.8, source archive SHA-256 `4f18ddae154e793e46eeab727c59ef1c0c0c2b744e7b94219710d76f530629ae` | **MIT** | Bounded offline workspace with an explicit set of standard libraries |
| **Inter typeface subset** | `data/fonts/Inter-Regular-subset.ttf`, embedded via `scripts/embed_font.py` into `src/ui/font_data.cpp` | Inter 4.x, Latin subset generated for this project | **SIL Open Font License 1.1** | UI text in the NRO and screenshots |
| **mbedTLS 2.28.10** | devkitPro portlib `switch-mbedtls`; linked with `TEGRANOVA_WITH_MBEDTLS=1` | **Apache-2.0** (the portlib is also offered under GPL-2.0-or-later; TegraNova uses the Apache-2.0 option) | TLS 1.2 client with certificate and hostname verification for the console build |
| **Mozilla CA certificate store** (curl.se extract, 2026-12-03, 113 roots) | `third_party/cacert.pem`, embedded via `scripts/embed_cacert.py` into `src/providers/cacert_data.cpp` | **MPL-2.0** (per-file copyleft; the bundle file is unchanged) | Trust anchors for HTTPS on the console |

These files are tracked in git and compiled into the NRO. Their licence texts are
in `third_party/stb/LICENSE.stb` and `data/fonts/OFL.txt`; the Inter subset keeps
the font's reserved name requirements (the subset is not sold and is used only as
part of this GPL-3.0-or-later application).

The optional local HTTP service uses no third-party HTTP library: the server and
client are written against BSD sockets (libnx `socket` on Horizon, Winsock/POSIX
on the host).

## 2. Format and algorithm references (independent implementation)

TegraNova's inference engine is written from scratch in C++17. Its file format
and quantisation layouts are, however, derived from MIT-licensed public sources.
That derivation is acknowledged here and the upstream MIT notices apply to the
descriptions we used.

| Source | Licence | What was derived |
|---|---|---|
| [ggml-org/ggml](https://github.com/ggml-org/ggml) — upstream GGUF format documentation and `src/ggml-quants.c` | **MIT** | GGUF v2/v3 container layout (metadata types, tensor-info records, alignment, data offset); the byte layout of Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K and Q6_K blocks; the `get_scale_min_k4` packing for Q4_K |
| [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | **MIT** | Reference behaviour for tokenisation, chat-template detection, RoPE scaling, sampling semantics, and the golden outputs used by the parity test |
| [GGUF specification](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md) | **MIT** | Metadata key naming (`general.*`, `llama.*`, `tokenizer.ggml.*`) |

Pinned observation for both repositories (2026-12-07):
`ggml-org/ggml@4b326040f930`, `ggml-org/llama.cpp@aace1f59402c`.

The MIT licence text that governs those upstream projects:

```
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

TegraNova's C++ files are independent implementations: different structure,
different APIs, no copied source files. Byte layouts are facts of the file
format and must match for interoperability.

## 3. Platform / CFW

| Component | Licence | Relationship |
|---|---|---|
| Atmosphère (`Atmosphere-NX/Atmosphere@7945d7ab5031`) | **GPL-2.0** | Target runtime only. Not linked, not redistributed, not modified. TegraNova is a separate NRO that uses documented Horizon interfaces. |
| nx-hbmenu / nx-hbloader | **ISC** | Not bundled. Behaviour (heap sizing, title override) is documented and reimplemented. |
| Nintendo Horizon OS | proprietary | Not redistributed. No Nintendo code, keys or firmware in this repository. |

## 4. Models and datasets

| Asset | Licence | Notes |
|---|---|---|
| SmolLM2-135M-Instruct (HuggingFaceTB) | **Apache-2.0** | Used only as a test model on the development host. Not redistributed in this repository; `testdata/` is git-ignored. |
| SmolLM2 GGUF quantisations by bartowski | derived from the above, Apache-2.0 | Test artefact, downloaded at test time. |

Model weights downloaded by users keep their own licences. TegraNova's model
manager displays the licence from provider metadata and never re-licenses
weights. Gated or login-only repositories are accessed only with the user's own
token and only through the provider's documented API.

## 5. Provider APIs and terms

| Provider | API docs | Terms |
|---|---|---|
| Hugging Face Hub | `https://huggingface.co/docs/hub/api` (REST) | Hugging Face Terms of Service and model licences; gated models require the user's token and accepted access terms |
| Civitai | `developer.civitai.com` (orchestration API) | Civitai Terms of Service; age-restricted content is never bypassed |

TegraNova implements a conservative client: documented endpoints only, no
scraping beyond the public API, no bypassing of gating, retries with backoff,
SHA-256 verification when the provider publishes a hash, and tokens redacted
from logs.

## 6. Protocol compatibility

| Protocol | Licence | Note |
|---|---|---|
| Ollama HTTP API (`ollama/ollama@5823000cfc7c`) | **MIT** | Wire-protocol reimplementation for the optional local service. Not linked. Compatibility is claimed only for endpoints covered by tests. |
| OpenAI-compatible chat/completions subset | — | Implemented as an HTTP shape, not by copying SDK code. |

## 7. Planned but not yet integrated

These are recorded so the licence position is decided before code lands.

| Component | Licence | Planned use | Status |
|---|---|---|---|
| Mesa / NVK (`danfromtico/mesa-switch`, `jhuz0/nvk-switch`) | MIT (Mesa); wrapper repos: NOASSERTION / GPL-2.0 | Experimental Vulkan route | Not adopted; licence review required before adoption |
| `uam` shader compiler | Mesa/nouveau-derived (NOASSERTION upstream); used as a **build-time tool**, output is data | Compile GLSL compute shaders to `.dksh` for deko3d | devkitPro `uam-1.1.0-1` for the diagnostic NRO |

## 8. Attribution in binaries

The release ZIP (`scripts/package_switch.sh`) ships `LICENSE` (GPL-3.0 full text),
this file, `licenses/Inter-OFL-1.1.txt` and `licenses/stb-LICENSE.txt` next to the
NROs. The NRO's NACP metadata carries the application name, author and version.
At minimum the distribution credits:

- TegraNova AI Studio — GPL-3.0-or-later.
- libnx — ISC.
- deko3d — Zlib (diagnostic NRO).
- stb_truetype/stb_image_write — Public domain / MIT (dual).
- Inter typeface subset — SIL Open Font License 1.1.
- GGUF format and quantisation layouts derived from ggml (MIT); see this file.
- Any model licence displayed by the model manager.

## 9. Compliance checklist for releases

- [ ] `THIRD_PARTY_NOTICES.md` updated for every new dependency.
- [ ] No secret, token or private key in the repository or the release ZIP.
- [ ] Model files never bundled with the application.
- [ ] GPL-3.0-or-later source offer included with every binary release.
- [ ] No Nintendo proprietary material in the tree (verified by review).
