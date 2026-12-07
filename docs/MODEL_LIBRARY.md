# Model library and local image generation

## Text on Nintendo Switch V1

Copy a supported GGUF to `switch/TegraNova/models/llm/`. Open Models and use **X** to
scan, **L/R** to select, and **A** to load. Compatibility is determined from the file's GGUF
metadata, architecture, tensor types and available memory. **Expected** indicates a model
that passed preflight and still needs a device run.

SmolLM2-135M-Instruct Q8_0 is the first device smoke model. Qwen2.5-0.5B-Instruct Q4_0
should be tested in application mode for more memory. The published Qwen4-35B-A3B
requires a runtime with `qwen4_moe`; even a published IQ1_M checkpoint is about 22 GB.
TegraNova marks that architecture as host-only on Switch. A computer with adequate
memory can run it using a compatible llama.cpp build.
[Qwen4 release](https://huggingface.co/blog/qwen4) · [Official GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) · [Quantized example](https://huggingface.co/Xylolabs/Qwen4-35B-A3B-GGUF)

## Download from Hugging Face with the Windows companion

```powershell
$tn = '.\build\host\Release\tegranova.exe'
& $tn library --query 'Qwen2.5-0.5B-Instruct'
& $tn library --image --query 'Stable Diffusion'
& $tn library -m Qwen/Qwen2.5-0.5B-Instruct-GGUF
& $tn library -m Qwen/Qwen2.5-0.5B-Instruct-GGUF --file qwen2.5-0.5b-instruct-q4_0.gguf --install --root build/model-library
```

Installation selects one public file by its exact name, pins the repository revision reported
by the Hub, checks the file size and SHA-256, and preserves any different file at that path.
Use an explicitly mounted app folder as `--root` to stage a model for the Switch. Use
`--adapter` when installing an adapter. GGUF adapters go to `loras/llm`, and Safetensors
adapters go to `loras/image`. The library covers general-purpose models.

## LoRA and prompt templates on Switch

1. Place a GGUF text LoRA in `switch/TegraNova/loras/llm/` and start TegraNova.
2. Load the base model first. In LoRA use **L/R** to select and **A** to apply the adapter.
3. Press **A** on the active adapter again to reload the base model. The adapter's architecture,
   tensor shapes and additional memory must pass the engine's checks.

Place a UTF-8 `.txt` file of up to 512 bytes in `switch/TegraNova/extensions/` to use it as
a reusable prompt. Press **A** in Extensions to review and edit it before sending.

## Local image generation on Windows

Use PowerShell 7.3 or later and the Windows stable-diffusion.cpp CLI. Use a single-file
compatible GGUF or Safetensors checkpoint you have permission to use. The command writes
a checked PNG to the requested path and refuses to replace an existing output.

```powershell
./scripts/Invoke-LocalImage.ps1 -SdCli 'C:/tools/sd/sd-cli.exe' `
    -Checkpoint './models/diffusion/tiny-sd.safetensors' `
    -Prompt 'A watercolor landscape with a red lighthouse' `
    -Backend hybrid-vulkan -Out './outputs/images/lighthouse.png'
```

Choose `cpu`, `vulkan0`, `cuda0` or `hybrid-vulkan`. In hybrid mode the text encoder and VAE
run on CPU and the diffusion network runs on Vulkan. For a compatible image LoRA add
`-LoraDir` and use the upstream prompt syntax. TegraNova does not need an account to
run this image pipeline with local files.
[Engine and binaries](https://github.com/leejet/stable-diffusion.cpp) ·
[LoRA documentation](https://github.com/leejet/stable-diffusion.cpp/blob/master/docs/lora.md)
