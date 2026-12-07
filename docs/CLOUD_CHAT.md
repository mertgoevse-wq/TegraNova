# Hosted text chat on Windows

Run the Windows companion with the provider selected explicitly. It sends the current prompt
and up to eight previous turns to that provider over HTTPS. The interactive session is kept
in memory. Use `/clear` to clear it and `/exit` to quit.

| `--provider` | Default model | Key environment variable | Availability |
| --- | --- | --- | --- |
| `kilo` | `kilo-auto/free` | `KILO_API_KEY` | Free routing. Kilo documents optional authentication for free models. [Authentication](https://kilo.ai/docs/gateway/authentication) |
| `openrouter` | `openrouter/free` | `OPENROUTER_API_KEY` | Free routing with rate limits. [Free models](https://openrouter.ai/collections/free-models) |
| `groq` | `openai/gpt-oss-20b` | `GROQ_API_KEY` | Account limits and pricing apply. [Groq limits](https://console.groq.com/docs/rate-limits) |
| `nim` | `stepfun-ai/step-5-preview` | `NVIDIA_API_KEY` | Hosted NVIDIA API Catalog access and trial terms apply. [API documentation](https://docs.api.nvidia.com/nim/reference/stepfun-ai-step-5-preview-infer) · [Trial terms](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf) |

Examples from a Windows checkout:

```powershell
.\build\host\Release\tegranova.exe cloud-chat --provider kilo
.\build\host\Release\tegranova.exe cloud-chat --provider openrouter -m recursive/flint-v1.1:free -p "Say hello" -n 128
```

The public Kilo and OpenRouter catalogs listed `recursive/flint-v1.1:free` and
`scaledown/toolcall:free` when checked. Their inventories and quotas can change. Explicit
`-m` overrides can select billable models, depending on the provider and account. Use the
free model IDs above to request free routing.
[Kilo catalog API](https://ai-gateway.kilo.ai/api/v1/models) ·
[OpenRouter catalog API](https://openrouter.ai/api/v1/models)

The native Switch chat runs locally. Hosted TLS chat uses the Windows companion.
