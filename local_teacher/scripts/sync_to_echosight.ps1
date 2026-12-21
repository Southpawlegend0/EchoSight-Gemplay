<#
.SYNOPSIS
    Syncs local_teacher/ from this repo to C:\EchoSight (Hermes Docker /workspace mount).
.DESCRIPTION
    Creates the C:\EchoSight directory tree without deleting existing queue/ or receipts/ data.
    Copies soul.md, scripts/*.py, and config/*.json (preserving existing config files unless -OverwriteConfig is set).
    Optionally creates C:\EchoSight\.venv_audio and installs the CPU Audio Team dependencies.
#>
[CmdletBinding()]
param(
    [string]$TargetRoot = "C:\EchoSight",
    [switch]$OverwriteConfig,
    [switch]$SetupAudioVenv
)

$ErrorActionPreference = "Stop"

$SourceRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Write-Host "Syncing EchoSight Local Teacher pipeline:"
Write-Host "  Source: $SourceRoot"
Write-Host "  Target: $TargetRoot"

$Dirs = @(
    $TargetRoot,
    (Join-Path $TargetRoot "config"),
    (Join-Path $TargetRoot "scripts"),
    (Join-Path $TargetRoot "queue\raw"),
    (Join-Path $TargetRoot "queue\pass1_audio"),
    (Join-Path $TargetRoot "queue\pass1_visual"),
    (Join-Path $TargetRoot "queue\pass1_narration"),
    (Join-Path $TargetRoot "queue\pass2_final"),
    (Join-Path $TargetRoot "receipts")
)

foreach ($Dir in $Dirs) {
    if (-not (Test-Path -Path $Dir)) {
        New-Item -ItemType Directory -Path $Dir -Force | Out-Null
    }
}

# Copy soul.md, README.md, and Docker hardening files
foreach ($TopFile in @("soul.md", "README.md", "Dockerfile", "docker-compose.yml")) {
    $SrcFile = Join-Path $SourceRoot $TopFile
    if (Test-Path -Path $SrcFile) {
        Copy-Item -Path $SrcFile -Destination (Join-Path $TargetRoot $TopFile) -Force
    }
}

# Copy Python worker scripts
Get-ChildItem -Path (Join-Path $SourceRoot "scripts") -Filter "*.py" | ForEach-Object {
    Copy-Item -Path $_.FullName -Destination (Join-Path $TargetRoot ("scripts\" + $_.Name)) -Force
}

# Copy config JSONs (preserve existing user edits unless -OverwriteConfig)
Get-ChildItem -Path (Join-Path $SourceRoot "config") -Filter "*.json" | ForEach-Object {
    $Dest = Join-Path $TargetRoot ("config\" + $_.Name)
    if ($OverwriteConfig -or -not (Test-Path -Path $Dest)) {
        Copy-Item -Path $_.FullName -Destination $Dest -Force
        Write-Host "  Config synced: $($_.Name)"
    } else {
        Write-Host "  Config preserved (pass -OverwriteConfig to replace): $($_.Name)"
    }
}

if ($SetupAudioVenv) {
    $VenvDir = Join-Path $TargetRoot ".venv_audio"
    $VenvPython = Join-Path $VenvDir "Scripts\python.exe"
    if (-not (Test-Path -Path $VenvPython)) {
        Write-Host "Creating isolated CPU audio venv at $VenvDir ..."
        & python -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to create .venv_audio" }
    }
    Write-Host "Installing CPU Audio Team dependencies into $VenvDir ..."
    & $VenvPython -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
    & $VenvPython -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchaudio torchvision
    if ($LASTEXITCODE -ne 0) { throw "Failed installing CPU torch/torchaudio/torchvision" }
    & $VenvPython -m pip install soundfile==0.14.0 numpy
    if ($LASTEXITCODE -ne 0) { throw "Failed installing soundfile/numpy" }
    & $VenvPython -m pip install "optimum[onnxruntime]==2.1.0" transformers==4.57.6
    if ($LASTEXITCODE -ne 0) { throw "Failed installing optimum[onnxruntime]/transformers (CED)" }
    & $VenvPython -m pip install open_clip_torch==4.3.0
    if ($LASTEXITCODE -ne 0) { throw "Failed installing open_clip_torch (CLAP2)" }
    & $VenvPython -m pip install qwen-asr==0.0.6
    if ($LASTEXITCODE -ne 0) { throw "Failed installing qwen-asr (Qwen3-ASR + ForcedAligner)" }
}

Write-Host "Sync complete. Mount '$TargetRoot' into Hermes Docker as /workspace."
