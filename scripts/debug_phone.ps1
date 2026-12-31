<#
.SYNOPSIS
    One-click ADB diagnostic, APK install, auto-benchmark launch, and logcat capture
    for MediaTek Dimensity 9400+ (MT6991) / 9500 (MT6993).
#>
param(
    [string]$AdbPath = "D:\Android\Sdk\platform-tools\adb.exe",
    [string]$ApkPath = "$PSScriptRoot\..\android-app\app\build\outputs\apk\debug\app-debug.apk",
    [switch]$SkipInstall,
    [switch]$AutoBench
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $AdbPath)) {
    throw "ADB not found at $AdbPath"
}

Write-Host "=== 1. Checking Connected Devices ===" -ForegroundColor Cyan
& $AdbPath devices -l

Write-Host "`n=== 2. Device SoC & MediaTek Neuron Driver Fingerprint ===" -ForegroundColor Cyan
& $AdbPath shell "echo brand=$(getprop ro.product.brand) model=$(getprop ro.product.model) android=$(getprop ro.build.version.release) sdk=$(getprop ro.build.version.sdk)"
& $AdbPath shell "echo soc_model=$(getprop ro.soc.model) board=$(getprop ro.board.platform) hardware=$(getprop ro.hardware) mtk=$(getprop ro.mediatek.platform)"
& $AdbPath shell "free -h 2>/dev/null || cat /proc/meminfo | head -n 3"
Write-Host "--- Vendor / System_ext Neuron & APU Libraries ---" -ForegroundColor Yellow
& $AdbPath shell "ls -la /system_ext/lib64/*neuron* /vendor/lib64/*neuron* /vendor/lib64/*apu* /system_ext/lib64/*apu* 2>/dev/null || true"

if (-not $SkipInstall) {
    if (-not (Test-Path $ApkPath)) {
        throw "APK not found at $ApkPath. Build debug APK first."
    }
    Write-Host "`n=== 3. Installing Dimensity Anima Debug APK ===" -ForegroundColor Cyan
    & $AdbPath install -r -t $ApkPath
}

Write-Host "`n=== 4. Clearing Logcat & Launching App ===" -ForegroundColor Cyan
& $AdbPath logcat -c
if ($AutoBench) {
    & $AdbPath shell am start -n com.dimensity.anima/.MainActivity --ez auto_bench true
} else {
    & $AdbPath shell am start -n com.dimensity.anima/.MainActivity
}

Write-Host "`n=== 5. Streaming DimensityAnima / LiteRT / NeuroPilot Logs (Ctrl+C to stop) ===" -ForegroundColor Green
& $AdbPath logcat -v time DimensityAnima:I DimensityAnima.NPU:I DimensityAnima.Bench:I DimensityAnima.Pipe:I litert:I tflite:I Neuron:I neuron:I AndroidRuntime:E *:S
