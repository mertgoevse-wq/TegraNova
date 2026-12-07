# SECURITY.md — TegraNova AI Studio

Scope: the NRO, the host CLI, the optional HTTP API, model/provider data and the SD card layout.
There is no server-side multi-tenancy: this is a single-user console application.

## 1. Assets and trust boundaries

| Asset | Trust |
|---|---|
| User's Hugging Face / Civitai token | secret; must never be logged, committed or shown unmasked |
| Model files (GGUF, safetensors) | **untrusted input** from the network/SD |
| Provider JSON (HF/Civitai) | untrusted input; size-capped and depth-limited parsing |
| HTTP API requests | untrusted; auth required off-loopback |
| SD card contents | user-controlled; other homebrew can read them |
| Console firmware/keys | out of scope; never touched, never bundled |

## 2. Threats and mitigations

### 2.1 Malicious model files
- GGUF header parsing validates magic/version, caps string length (64 MiB), tensor count, rank and
  dimension products against overflow, and checks every offset against the file size before
  reading. Unknown quant types are rejected by name.
- Tensor data is read-only; the model file is never rewritten or executed.
- Safetensors-only policy for adapters; **pickle/PyTorch `.pt`/`.bin` are refused** because they
  can execute code on deserialisation. Python extensions and shell scripts from model hubs are
  never executed.
- Arithmetic: dequant offsets/sizes use checked 64-bit math; a malformed block size fails the load
  instead of reading out of bounds.

### 2.2 Network-provided metadata
- JSON parser has a depth limit (64) and rejects trailing garbage; HTTP bodies are bounded by the
  transport before parsing.
- Downloads verify declared size and, when the provider publishes one, SHA-256. Mismatch deletes
  the `.part` file and marks the task failed; a size mismatch keeps the partial file for resume
  but never marks it complete.
- Redirects are followed only by the WinHTTP/plain-socket client; the final URL is not used to
  derive local paths. Local filenames are derived from the repository/file name after rejecting
  path separators (`..`, `/`, `\`), so a hostile name cannot escape `models/`.

### 2.3 Credentials
- Tokens live in `config/settings.json` on the SD card. **They are not encrypted**; anyone with the
  card can read them. The settings screen states this explicitly and offers "clear token".
- Logs redact `hf_…`, `Bearer …` and `X-API-Key` values (`src/core/log.cpp`).
- The repository contains no tokens, no `.env`, no keys. `.gitignore` excludes build outputs,
  models and local settings.
- HTTPS on the host uses WinHTTP with system certificate validation. On the Switch build TLS is
  **not compiled in yet**; plain sockets refuse `https://` rather than silently downgrading.

### 2.4 Local API
- Disabled unless the user starts `serve`. Default bind is `127.0.0.1`.
- Non-loopback peers require `Authorization: Bearer <token>` or `X-API-Key`; the token is generated
  with 128 bits of entropy and compared in constant time. Missing/invalid → 401 with no detail.
- LAN mode logs a visible warning and shows the bound address in the UI/CLI; there is no UPnP,
  no port forwarding, no public default.
- `/api/delete` only deletes **the currently loaded model**: the requested `model`/`name` must
  match the served model name or the loaded file's basename, the path must start with the data
  root **including its trailing separator**, must not contain `..`, and must end in `.gguf`.
  Deleting arbitrary models by name is deliberately unsupported.
- Request bodies are size-capped; streaming responses are cancelled when the client disconnects.
- No shell, file-read or arbitrary-path endpoint exists.

### 2.5 Filesystem
- All writes go through `fs::write_file_atomic` (temp file + rename) for config, chat, queue and
  benchmark JSON, so a power loss cannot leave a half-written critical file.
- The application only writes under its own root; it does not touch other SD directories.
- Downloads are staged in `downloads/` and renamed into `models/` only after verification.

### 2.6 Memory safety
- C++17, no exceptions/RTTI on device. All buffers are `std::vector`/`std::string`; raw pointers
  only in kernels with explicit lengths.
- Kernel loops are bounded by tensor dims validated at load; tests include malformed headers.
- The API server never trusts `Content-Length` beyond the configured cap.

## 3. Out of scope / residual risk

- A compromised console (malicious sysmodules, Atmosphère plugins) can read or alter everything;
  no application can defend against that.
- SD cards are removable and unencrypted; tokens and chats are readable by anyone holding the card.
- Homebrew runs with userland privileges; a memory-safety bug could crash the app or corrupt its
  own data, but the app installs no system modules and requests no privileged services.
- DoS by huge models/downloads is mitigated by free-space preflight, not by quotas.
- The HTTP API has no rate limiting beyond a single in-flight generation; on a console that is a
  feature, not a hardening gap.

## 4. Reporting

Open an issue with reproduction steps, the affected component and the evidence level. Do not
attach proprietary ROMs, keys or tokens. Security fixes are released as patch versions with a
CHANGELOG entry that avoids exploit detail until users can update.

## 5. Checklist for future changes

- [ ] New parser: fuzz or table-test malformed input; bound every length.
- [ ] New endpoint: auth check off-loopback, body cap, no path traversal, no secret echo.
- [ ] New download: size + hash verification, atomic rename, cleanup on failure.
- [ ] New log line: no tokens, no full URLs with query tokens.
- [ ] New dependency: licence recorded, revision pinned, no GPL-incompatible code.
