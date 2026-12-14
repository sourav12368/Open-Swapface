<#
.SYNOPSIS
    Downloads and verifies the standalone open-source Gyan.FFmpeg 9.1 release into scripts\ffmpeg\.
.DESCRIPTION
    Clean-room, offline-friendly installer helper for open-swapface.
    Verifies SHA-256 checksum against the official Gyan.FFmpeg 9.1 release before extracting.
#>
[CmdletBinding()]
param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$Version = "9.1"
$Url = "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-full_build.zip"
$ExpectedSha256 = "f9a83be8f97b8989a223a15e4af234accd0842bacf7c126af5a3aae759785e48"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DestDir = Join-Path $ScriptDir "ffmpeg"
$BinDir = Join-Path $DestDir "bin"
$FfmpegExe = Join-Path $BinDir "ffmpeg.exe"
$FfprobeExe = Join-Path $BinDir "ffprobe.exe"

if ((Test-Path $FfmpegExe) -and (Test-Path $FfprobeExe) -and (-not $Force)) {
    Write-Host "FFmpeg already installed at $BinDir"
    & $FfmpegExe -version | Select-Object -First 2
    exit 0
}

$TempZip = Join-Path $ScriptDir "_ffmpeg-9.1-full_build.zip"
$ExtractDir = Join-Path $ScriptDir "_ffmpeg_extract"

try {
    Write-Host "Downloading Gyan.FFmpeg $Version..."
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -fL --retry 3 -o $TempZip $Url
        if ($LASTEXITCODE -ne 0) {
            throw "curl.exe failed with exit code $LASTEXITCODE"
        }
    }
    else {
        Invoke-WebRequest -Uri $Url -OutFile $TempZip -UseBasicParsing
    }

    $ActualSha256 = (Get-FileHash -Path $TempZip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($ActualSha256 -ne $ExpectedSha256) {
        throw "SHA-256 mismatch! Expected $ExpectedSha256, got $ActualSha256"
    }
    Write-Host "Verified SHA-256: $ActualSha256"

    if (Test-Path $ExtractDir) {
        Remove-Item -Path $ExtractDir -Recurse -Force
    }
    Expand-Archive -Path $TempZip -DestinationPath $ExtractDir -Force

    $RootFolder = Get-ChildItem -Path $ExtractDir -Directory | Select-Object -First 1
    if (-not $RootFolder) {
        throw "Unexpected archive structure inside $TempZip"
    }

    New-Item -ItemType Directory -Force -Path $BinDir | Out-Null
    Copy-Item -Path (Join-Path $RootFolder.FullName "bin\ffmpeg.exe") -Destination $BinDir -Force
    Copy-Item -Path (Join-Path $RootFolder.FullName "bin\ffprobe.exe") -Destination $BinDir -Force

    foreach ($MetaFile in @("LICENSE", "README.txt")) {
        $SrcMeta = Join-Path $RootFolder.FullName $MetaFile
        if (Test-Path $SrcMeta) {
            Copy-Item -Path $SrcMeta -Destination $DestDir -Force
        }
    }

    Write-Host "Installed FFmpeg to $BinDir"
    & $FfmpegExe -version | Select-Object -First 2
}
finally {
    if (Test-Path $TempZip) { Remove-Item -Path $TempZip -Force -ErrorAction SilentlyContinue }
    if (Test-Path $ExtractDir) { Remove-Item -Path $ExtractDir -Recurse -Force -ErrorAction SilentlyContinue }
}
