
#requires -Version 7.3
# SPDX-License-Identifier: GPL-3.0-or-later
$ErrorActionPreference = 'Stop'
$root = Join-Path ([IO.Path]::GetTempPath()) ('tegranova-video-' + [Guid]::NewGuid().ToString('N'))
[void][IO.Directory]::CreateDirectory($root)
$inputPath = Join-Path $root 'input.png'
$clip = Join-Path $root 'clip.mp4'
try {
    & ffmpeg -hide_banner -loglevel error -f lavfi -i 'testsrc2=size=128x72' -frames:v 1 -threads 1 $inputPath
    if ($LASTEXITCODE -ne 0) { throw 'Fixture render failed.' }
    & "$PSScriptRoot/../scripts/Invoke-LocalVideo.ps1" -Image $inputPath -Out $clip -Seconds 2 | Out-Null
    $info = & ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames -of json $clip | ConvertFrom-Json
    $stream = $info.streams[0]
    if ($stream.codec_name -ne 'h264' -or $stream.width -ne 1280 -or $stream.height -ne 720 -or $stream.nb_frames -ne '48') {
        throw 'Unexpected video parameters.'
    }
    $original = (Get-FileHash -LiteralPath $clip).Hash
    $overwriteBlocked = $false
    try {
        & "$PSScriptRoot/../scripts/Invoke-LocalVideo.ps1" -Image $inputPath -Out $clip -Seconds 2
    } catch { $overwriteBlocked = $true }
    if (!$overwriteBlocked -or (Get-FileHash -LiteralPath $clip).Hash -ne $original) {
        throw 'Existing clip must be preserved.'
    }
    'Video export checks passed.'
} finally {
    foreach ($path in $inputPath, $clip) {
        if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path }
    }
    Remove-Item -LiteralPath $root
}
