# SPDX-License-Identifier: GPL-3.0-or-later
[CmdletBinding(SupportsShouldProcess)]
param(
    [Parameter(Mandatory)][string]$SdRoot,
    [string]$Model
)

$ErrorActionPreference = 'Stop'
$root = Get-Item -LiteralPath $SdRoot
if ($root.PSProvider.Name -ne 'FileSystem' -or -not $root.PSIsContainer) {
    throw 'Select the mounted SD volume or an existing staging folder.'
}
if ($root.FullName -eq ($env:SystemDrive + '\')) {
    throw 'Select the Switch SD volume or a staging folder outside the Windows volume root.'
}
$dist = Join-Path (Split-Path -Parent $PSScriptRoot) 'dist'
$target = Join-Path $root.FullName 'switch/TegraNova'

function Assert-RealPath([string]$Path) {
    $entry = Get-Item -LiteralPath $Path -ErrorAction SilentlyContinue
    if ($entry -and ($entry.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        throw "Refusing to install through a redirected path: $Path"
    }
}

$ancestor = $root
while ($ancestor) {
    Assert-RealPath $ancestor.FullName
    $ancestor = $ancestor.Parent
}
Assert-RealPath (Join-Path $root.FullName 'switch')
Assert-RealPath $target

$manifest = Get-Content -LiteralPath (Join-Path $dist 'SHA256SUMS')
$files = @(foreach ($name in 'TegraNova.nro', 'TegraNovaDiag.nro') {
    $source = Join-Path $dist "switch/$name"
    $hash = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash
    if ($manifest -notcontains "$hash  switch/$name") {
        throw "Checksum mismatch for $name."
    }
    [pscustomobject]@{Source = $source; Destination = (Join-Path $target $name); Hash = $hash; IsModel = $false}
})

if ($Model) {
    $modelFile = Get-Item -LiteralPath $Model
    if ($modelFile.PSIsContainer -or $modelFile.Extension -ne '.gguf') { throw 'Select a local GGUF model file.' }
    Assert-RealPath (Join-Path $target 'models')
    $modelDir = Join-Path $target 'models/llm'
    Assert-RealPath $modelDir
    $files += [pscustomobject]@{
        Source = $modelFile.FullName
        Destination = (Join-Path $modelDir $modelFile.Name)
        Hash = (Get-FileHash -LiteralPath $modelFile.FullName -Algorithm SHA256).Hash
        IsModel = $true
    }
}

$pending = foreach ($file in $files) {
    Assert-RealPath $file.Destination
    if (Test-Path -LiteralPath $file.Destination) {
        if ((Get-FileHash -LiteralPath $file.Destination -Algorithm SHA256).Hash -eq $file.Hash) {
            Write-Host "Already installed: $($file.Destination)"
            continue
        }
        if ($file.IsModel) { throw "A different model already exists at $($file.Destination)." }
    }
    $file
}

foreach ($file in $pending) {
    if (-not $PSCmdlet.ShouldProcess($file.Destination, 'Install verified file')) { continue }
    $parent = Split-Path -Parent $file.Destination
    [void][IO.Directory]::CreateDirectory($parent)
    $temp = Join-Path $parent ([IO.Path]::GetRandomFileName())
    try {
        Copy-Item -LiteralPath $file.Source -Destination $temp
        if ((Get-FileHash -LiteralPath $temp -Algorithm SHA256).Hash -ne $file.Hash) {
            throw "Copy verification failed for $($file.Destination)."
        }
        Move-Item -LiteralPath $temp -Destination $file.Destination -Force
    } finally {
        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp }
    }
}
