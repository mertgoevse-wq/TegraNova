#requires -Version 7.3
# SPDX-License-Identifier: GPL-3.0-or-later
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$SdCli,
    [Parameter(Mandatory)][string]$Checkpoint,
    [Parameter(Mandatory)][string]$Prompt,
    [string]$Out = 'outputs/images/image.png',
    [string]$LoraDir,
    [ValidateSet('cpu','vulkan0','cuda0','hybrid-vulkan')][string]$Backend = 'cpu',
    [ValidateRange(64, 1024)][int]$Width = 256,
    [ValidateRange(64, 1024)][int]$Height = 256,
    [ValidateRange(1, 100)][int]$Steps = 20,
    [int]$Seed = 42
)

$ErrorActionPreference = 'Stop'
if ($Width % 64 -or $Height % 64) { throw 'Width and height must be multiples of 64.' }
$engine = Get-Item -LiteralPath $SdCli
$model = Get-Item -LiteralPath $Checkpoint
if ($engine.PSIsContainer -or $engine.Name -notin 'sd-cli.exe','sd-cli') { throw 'Select the sd-cli executable.' }
if ($model.PSIsContainer -or $model.Extension -notin '.safetensors','.gguf') { throw 'Select a Safetensors or GGUF checkpoint.' }
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
if ([IO.Path]::GetExtension($output) -ne '.png' -or (Test-Path -LiteralPath $output)) {
    throw 'Select a new .png output path.'
}

$directory = Split-Path -Parent $output
[void][IO.Directory]::CreateDirectory($directory)
$partial = Join-Path $directory ('.tegranova-' + [Guid]::NewGuid().ToString('N') + '.png')
$runtime = if ($Backend -eq 'hybrid-vulkan') { 'te=cpu,vae=cpu,diffusion=vulkan0' } else { $Backend }
$arguments = @('--model', $model.FullName, '--prompt', $Prompt, '--output', $partial,
    '--backend', $runtime, '--width', $Width, '--height', $Height, '--steps', $Steps, '--seed', $Seed)
if ($LoraDir) {
    $lora = Get-Item -LiteralPath $LoraDir
    if (!$lora.PSIsContainer) { throw 'Choose a LoRA directory.' }
    $arguments += @('--lora-model-dir', $lora.FullName)
}

try {
    & $engine.FullName @arguments
    if ($LASTEXITCODE -ne 0) { throw "sd-cli failed with exit code $LASTEXITCODE." }
    $png = [IO.File]::OpenRead($partial)
    try {
        $signature = [byte[]]::new(8)
        if ($png.Read($signature, 0, 8) -ne 8 -or [Convert]::ToHexString($signature) -ne '89504E470D0A1A0A') {
            throw 'The generation produced no valid PNG signature.'
        }
    } finally {
        $png.Dispose()
    }
    [IO.File]::Move($partial, $output)
    Write-Output $output
} finally {
    if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial }
}
