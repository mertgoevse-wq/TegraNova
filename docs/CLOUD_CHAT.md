# Hosted text chat on Windows

Run the Windows companion with the provider selected explicitly. Hosted presets send the current
prompt and up to eight previous turns over HTTPS. Both local presets use loopback. The interactive session is kept
in memory. Use `/clear` to clear it and `/exit` to quit.

| `--provider` | Default model | Key environment variable | Availability |
| --- | --- | --- | --- |
| `kilo` | `kilo-auto/free` | `KILO_API_KEY` | Free routing. Kilo restricts use to adults under its terms. [Terms](https://kilo.ai/terms) |
| `openrouter` | `openrouter/free` | `OPENROUTER_API_KEY` | Free routing with rate limits. OpenRouter requires users to be at least 18. [Terms](https://openrouter.ai/terms/) |
| `groq` | `openai/gpt-oss-20b` | `GROQ_API_KEY` | Account limits and pricing apply. [Groq limits](https://console.groq.com/docs/rate-limits) |
| `tryflama` | `qwen3.8-27b` | `TRYFLAMA_API_KEY` | Free hosted tier. The provider applies its local minimum-age and account terms. [Terms](https://ai.tryflama.com/legal) |
| `ollama` | `qwen2.5:0.5b` | None | Free local chat at `127.0.0.1:11434`, requires an already installed model. [Ollama API](https://docs.ollama.com/api/openai-compatibility) |
| `local-api` | `tegranova` | `TEGRANOVA_API_KEY` | Free local chat through TegraNova's authenticated loopback API. Start `tegranova serve -m MODEL` with the same environment variable. |
| `nim` | `stepfun-ai/step-5-preview` | `NVIDIA_API_KEY` | Hosted NVIDIA API Catalog access and trial terms apply. [API documentation](https://docs.api.nvidia.com/nim/reference/stepfun-ai-step-5-preview-infer) · [Trial terms](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf) |

Examples from a Windows checkout:

```powershell
.\build\host\Release\tegranova.exe cloud-chat --provider ollama
.\build\host\Release\tegranova.exe cloud-chat --provider local-api -p "Say hello" -n 128
```

The public Kilo and OpenRouter catalogs listed `recursive/flint-v1.1:free` and
`scaledown/toolcall:free` when checked. Their inventories and quotas can change. Explicit
`-m` overrides can select billable models, depending on the provider and account. Use the
free model IDs above to request free routing.
[Kilo catalog API](https://ai-gateway.kilo.ai/api/v1/models) ·
[OpenRouter catalog API](https://openrouter.ai/api/v1/models)

The native Switch chat runs locally. Hosted TLS chat uses the Windows companion.
## Nintendo Switch

Open **Cloud Chat** from the sidebar. Use **L/R** to cycle between Kilo, NVIDIA NIM,
Groq, TryFlama and OpenRouter. **A** edits the selected model ID and **X** opens the
keyboard to send a message. **ZL/ZR** scroll, and **Y** clears the current session.
Cloud history lives in memory and is separate from the local GGUF chat archive.
Switching provider or model clears that history. Each send shares recent turns
with the active provider. Kilo accepts `kilo-auto/free` and model IDs ending in
`:free` in the Switch UI.

Copy this structure into `switch/TegraNova/config/credentials.json` on your SD
card. If the file exists, add the relevant fields to the existing JSON object.
Only fill entries for providers you use. Keys are stored in plaintext on the SD card.

~~~json
{
  "cloud_keys": {
    "nim": "YOUR_NVIDIA_API_KEY",
    "groq": "YOUR_GROQ_API_KEY",
    "tryflama": "YOUR_TRYFLAMA_API_KEY",
    "openrouter": "YOUR_OPENROUTER_API_KEY"
  },
  "gemini_api_key": "YOUR_GEMINI_API_KEY"
}
~~~

Kilo Auto Free can connect without a key. Other endpoints use their own
accounts, limits and pricing. **Images → X** sends an image prompt to Google
Nano Banana 2.1 using the Gemini key above. The app saves the returned PNG or
JPEG under `outputs/images` for later offline viewing. Google may charge for
generation. [Gemini API documentation](https://ai.google.dev/gemini-api/docs/image-generation)
