# Local workflows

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
