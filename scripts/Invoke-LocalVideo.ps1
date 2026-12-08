
#requires -Version 7.3
# SPDX-License-Identifier: GPL-3.0-or-later
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Image,
    [string]$Out = 'outputs/videos/clip.mp4',
    [ValidateRange(1, 15)][int]$Seconds = 4
)

$ErrorActionPreference = 'Stop'
$source = Get-Item -LiteralPath $Image
if ($source.PSIsContainer -or $source.Extension -notin '.png', '.jpg', '.jpeg', '.webp') {
    throw 'Select a PNG, JPEG or WebP image.'
}
$output = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Out)
if ([IO.Path]::GetExtension($output) -ne '.mp4' -or (Test-Path -LiteralPath $output)) {
    throw 'Select a new .mp4 output path.'
}
$ffmpeg = Get-Command ffmpeg -CommandType Application
$directory = Split-Path -Parent $output
[void][IO.Directory]::CreateDirectory($directory)
$partial = Join-Path $directory ('.tegranova-' + [Guid]::NewGuid().ToString('N') + '.mp4')
$frames = $Seconds * 24
$filter = "scale=2560:1440:force_original_aspect_ratio=increase,crop=2560:1440," +
    ('zoompan=z=1+0.12*on/{0}:x=iw/2-iw/zoom/2:y=ih/2-ih/zoom/2:d={0}:s=1280x720:fps=24' -f $frames)
$args = @('-hide_banner', '-loglevel', 'error', '-nostdin', '-i', $source.FullName,
    '-vf', $filter, '-frames:v', $frames, '-an', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart', '-n', $partial)
try {
    & $ffmpeg.Source @args
    if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $partial) -or (Get-Item -LiteralPath $partial).Length -eq 0) {
        throw 'FFmpeg could not render the clip.'
    }
    [IO.File]::Move($partial, $output)
    Write-Output $output
} finally {
    if (Test-Path -LiteralPath $partial) { Remove-Item -LiteralPath $partial }
}
