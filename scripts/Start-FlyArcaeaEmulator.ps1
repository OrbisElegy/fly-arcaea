[CmdletBinding(SupportsShouldProcess = $true)]
param(
    [string]$Avd = "FlyArcaea",
    [switch]$Window,
    [string]$EmulatorDirectory
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$emulatorDir = Join-Path $root "runtime\sdk\emulator"
if ($EmulatorDirectory) {
    $emulatorDir = (Resolve-Path -LiteralPath $EmulatorDirectory).ProviderPath
}
$emulator = Join-Path $emulatorDir "emulator.exe"
$sdk = Join-Path $root "runtime\sdk"
$avdHome = Join-Path $root "runtime\avd"
$androidHome = Join-Path $root "runtime\android-home"

foreach ($path in @($emulator, $sdk, $avdHome, $androidHome)) {
    if (-not (Test-Path -LiteralPath $path)) {
        throw "Required path is missing: $path"
    }
}

$names = @(
    "ANDROID_HOME",
    "ANDROID_SDK_ROOT",
    "ANDROID_AVD_HOME",
    "ANDROID_USER_HOME",
    "ANDROID_EMULATOR_HOME"
)
$saved = @{}
foreach ($name in $names) {
    $saved[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}

$exitCode = 0
try {
    $env:ANDROID_HOME = $sdk
    $env:ANDROID_SDK_ROOT = $sdk
    $env:ANDROID_AVD_HOME = $avdHome
    $env:ANDROID_USER_HOME = $androidHome
    $env:ANDROID_EMULATOR_HOME = $androidHome

    # Host GPU avoids the SwiftShader fallback seen with -gpu auto on this host.
    $emulatorArgs = @(
        "-avd", $Avd, "-port", "5554", "-no-snapshot",
        "-gpu", "host", "-no-metrics"
    )
    if (-not $Window) {
        $emulatorArgs += "-no-window"
    }

    Push-Location -LiteralPath $emulatorDir
    try {
        if ($PSCmdlet.ShouldProcess("$emulator -avd $Avd", "Start Android Emulator")) {
            & $emulator @emulatorArgs
            $exitCode = $LASTEXITCODE
        }
    }
    finally {
        Pop-Location
    }
}
finally {
    foreach ($name in $names) {
        [Environment]::SetEnvironmentVariable($name, $saved[$name], "Process")
    }
}

exit $exitCode
