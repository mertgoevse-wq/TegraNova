param(
    [ValidateSet("nxlink", "sd")]
    [string]$Mode = "nxlink",
    [string]$Ip = "",
    [string]$Drive = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$NroPath = Join-Path $RepoRoot "dist\switch\TegraNova.nro"

if (-not $SkipBuild) {
    Write-Host "[1/3] Cross-compiling TegraNova.nro via WSL2 devkitA64..."
    $WslRoot = ($RepoRoot -replace '\\', '/') -replace '^([A-Za-z]):', { "/mnt/" + $_.Groups[1].Value.ToLower() }
    wsl bash -lc "set -e; export DEVKITPRO=/opt/devkitpro DEVKITARM=/opt/devkitpro/devkitARM DEVKITA64=/opt/devkitpro/devkitA64 PATH=/opt/devkitpro/tools/bin:/opt/devkitpro/devkitA64/bin:`$PATH; rm -rf /tmp/tn_deploy_build; mkdir -p /tmp/tn_deploy_build; cp -r '$WslRoot/switch/app' '$WslRoot/include' '$WslRoot/src' /tmp/tn_deploy_build/; mkdir -p /tmp/tn_deploy_build/switch/app; cd /tmp/tn_deploy_build/switch/app; make -j`$(nproc); cp TegraNova.nro '$WslRoot/dist/switch/TegraNova.nro'"
}

if (-not (Test-Path $NroPath)) {
    throw "TegraNova.nro not found at $NroPath"
}

$Hash = (Get-FileHash -Algorithm SHA256 $NroPath).Hash.ToLower()
$Size = (Get-Item $NroPath).Length
Write-Host "[2/3] Built NRO: $Size bytes, SHA-256=$Hash"

if ($Mode -eq "nxlink") {
    if ([string]::IsNullOrWhiteSpace($Ip)) {
        throw "Specify -Ip <Switch-IP> for nxlink deploy (start hbmenu and press Y on Switch first)."
    }
    Write-Host "[3/3] Deploying via nxlink to $Ip ..."
    $WslNro = ($NroPath -replace '\\', '/') -replace '^([A-Za-z]):', { "/mnt/" + $_.Groups[1].Value.ToLower() }
    wsl bash -lc "/opt/devkitpro/tools/bin/nxlink -a '$Ip' -s '$WslNro'"
} else {
    if ([string]::IsNullOrWhiteSpace($Drive)) {
        throw "Specify -Drive <E:> (mounted Switch SD card drive) for SD deploy."
    }
    $TargetDir = Join-Path $Drive "switch\TegraNova"
    New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
    $DstNro = Join-Path $TargetDir "TegraNova.nro"
    Copy-Item -Force $NroPath $DstNro
    $DstHash = (Get-FileHash -Algorithm SHA256 $DstNro).Hash.ToLower()
    if ($DstHash -ne $Hash) {
        throw "SHA-256 mismatch after copy to SD card ($DstHash != $Hash)!"
    }
    Write-Host "[3/3] Copied & verified SHA-256 on $DstNro"
}
