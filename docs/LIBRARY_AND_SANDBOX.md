# Switch setup, library and Lua workspace

Install `switch/TegraNova/TegraNova.nro` from the ZIP. Open **Logs → A** for
diagnostics in the main app. **A** writes the hardware report and **Y** runs
the FP32 GPU probe. Both JSON reports are saved to `diagnostics/`.

## Find and run a text model

1. Open **Hugging Face** from the sidebar, **Y** on the dashboard or **X** in
   the setup guide. The starter list uses the detected memory and free space.
   The listed files were tested with the Windows CPU runtime.
2. Press **X** to search online for another GGUF. Use **L/R** or tap a result,
   then **A** to list its downloadable files. **Y** returns to the starter list.
3. Select a file and press **A** or tap **Download**. The app streams the file,
   verifies its size and SHA-256, then inspects its architecture and memory needs.
   A compatible GGUF that passes its first inference check opens Local Chat.
4. Press **X** in Local Chat to enter a prompt. Installed files remain available
   offline. Model selection and local conversations are saved on SD.

Use **B** during a transfer to pause it. On **Downloads**, select a saved job
with **L/R** and press **A** to resume. The app keeps the partial file and queue
on SD. Search results are also cached for offline browsing. The Civitai tab
opens the public catalogue and supports search and verified Safetensors
downloads for desktop image workflows. Some listings require the provider's
API key. Tokens use `hf_token` or `civitai_token` in `config/credentials.json`.

For the Album/applet environment, begin with a small SmolLM2. Launch via
Atmosphère title override for the larger application memory budget. The
recommendations are estimates. The downloaded GGUF must still pass preflight
and its initial inference check. Qwen4-35B-A3B requires a compatible runtime
and substantially more memory. [Qwen4 release details](https://huggingface.co/blog/qwen4)

## Try code offline

Open **Extensions → X**, or press **A** in **Local Chat**. If the latest
assistant message contains a Lua code block, it opens in the workspace.
Review or edit the source with **X**, then press **A** to run it and read
the output. Try `for i = 1, 5 do print(i, i * i) end`.
With a model loaded, **Y** sends a coding request to Local Chat. Press
**A** in that chat to review the resulting Lua block in the workspace.

Source is saved atomically to `workflows/sandbox.lua`. Execution starts a
fresh Lua interpreter with a memory and instruction budget. It exposes
arithmetic, strings, tables and printed output. Files, sockets, shell commands
and module loading are unavailable to Lua scripts.

## Choose a language

New installations open in English. In **Settings**, press **A** to cycle
English, Deutsch and Türkçe. The selected language survives a restart. Turkish
translates the primary navigation and controls, with English used for the
remaining labels and diagnostics.
