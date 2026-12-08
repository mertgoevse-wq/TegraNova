# Local workflows

## Nintendo Switch without internet

On first launch the app opens its setup guide. From the dashboard, press **X**
to reopen it. The guide covers the SD-card layout, installing the first
model, submitting a prompt, connecting optional providers and using the image
gallery. Use **L/R** to change steps and **A** to open the current feature.

Copy a compatible dense GGUF to `switch/TegraNova/models/llm`. In **Models**
press **X** to rescan, **L/R** to select, and **A** to load and run the first
inference check. In **Local Chat** press **X** and type a prompt. Title override
gives the app access to more memory than album/applet mode.

The native engine supports dense GGUF architectures `llama`, `qwen2` and
`qwen3` subject to tensor types, model layout and available memory. Qwen4
MoE and other unimplemented architectures need their own compatible runtime.
In the full menu (**−**), **LoRA** applies compatible text GGUF adapters from
`loras/llm` and **Extensions** opens editable `.txt` prompt templates from
`extensions`. Each adapter must match its base model.

To display a PC-generated image, copy the PNG or JPEG to
`switch/TegraNova/outputs/images`. **A** rescans the directory and **L/R**
browse it. Images up to 2048 × 2048 and 10 MiB open without an internet
connection. The console NRO also includes offline procedural **Image Studio**,
**Cinema Studio** (`.avi` MJPEG + `.gif` + PNG frames), **Audio Studio** (`.wav`
+ `audout`), a **10-format File Viewer**, and **MCP Connectors** for LAN/HTTPS
servers; local neural video/diffusion inference remains desktop-only.

## Windows chat with CPU and GPU

Use a Vulkan-enabled [llama.cpp server build](https://github.com/ggml-org/llama.cpp/releases).
Run it on loopback. Assign an alias to the GGUF and repeat the alias in the TegraNova client.

~~~powershell
.\llama-server.exe --host 127.0.0.1 --port 8080 --alias local-model -m .\model.gguf --gpu-layers 4
.\build\host\Release\tegranova.exe cloud-chat --provider llamacpp --model local-model
~~~

The server logs how many layers were actually offloaded. Its GGUF support and system memory
determine which Llama or Qwen checkpoints can run. Check the [Qwen4 upstream support](https://github.com/QwenLM/Qwen4)
for model-specific requirements. The Switch runtime uses its own CPU engine.

With a model that supports function calling, add `--tools` to enable `chat_message_count`.
The model can request one read-only call per turn. The tool returns the number of messages in
the current request. The client sends that result back to the same model for a final answer.

## Local media on Windows

Use the existing stable-diffusion.cpp image workflow with an installed model. With
`hybrid-vulkan`, the text encoder and VAE use the CPU and diffusion uses the Vulkan GPU.

~~~powershell
.\scripts\Invoke-LocalImage.ps1 -SdCli .\sd-cli.exe -Checkpoint .\model.safetensors -Prompt "Blue-hour lake" -Backend hybrid-vulkan -Out .\outputs\images\lake.png
.\scripts\Invoke-LocalVideo.ps1 -Image .\outputs\images\lake.png -Out .\outputs\videos\lake.mp4
~~~

The video script needs FFmpeg with libx264 on PATH. It animates the still with a centered zoom,
exports H.264 at 1280×720 and 24 fps, and preserves existing output files. Text-to-video model
inference and Switch media generation remain open.

## Artwork

The README banner, Switch launcher mark and chat background were made with ImageGen.
Pillow 13.0.0 regenerates the embedded indexed rasters with `python scripts/embed_brand.py`.
The build uses the checked-in raster data and has no Pillow dependency.
