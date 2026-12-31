<#
.SYNOPSIS
    Push converted Anima-Turbo `.tflite` models (or full-scale 1-block probe) to the
    connected Dimensity 9400+ / 9500 phone's app-private external storage.
#>
param(
    [Parameter(Mandatory = $true)]
    [string]$LocalModelDir,
    [string]$AdbPath = "D:\Android\Sdk\platform-tools\adb.exe",
    [switch]$IsProbe
)

$ErrorActionPreference = "Stop"

$targetSubDir = if ($IsProbe) { "models/probes" } else { "models/anima" }
$deviceDir = "/sdcard/Android/data/com.dimensity.anima/files/$targetSubDir"

Write-Host "Creating device directory: $deviceDir" -ForegroundColor Cyan
& $AdbPath shell "mkdir -p $deviceDir"

$files = Get-ChildItem -Path $LocalModelDir -File
if ($files.Count -eq 0) {
    throw "No files found in $LocalModelDir"
}

foreach ($f in $files) {
    Write-Host ("Pushing {0} ({1:N1} MB)..." -f $f.Name, ($f.Length / 1MB)) -ForegroundColor Yellow
    & $AdbPath push $f.FullName "$deviceDir/$($f.Name)"
}

Write-Host "`nDone! Files on device:" -ForegroundColor Green
& $AdbPath shell "ls -lh $deviceDir"
