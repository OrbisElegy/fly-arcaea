[CmdletBinding()]
param(
    [string] $AndroidSdk = $(if ($env:ANDROID_SDK_ROOT) { $env:ANDROID_SDK_ROOT }
        elseif ($env:ANDROID_HOME) { $env:ANDROID_HOME }
        else { Join-Path ([Environment]::GetFolderPath('LocalApplicationData')) 'Android/Sdk' }),
    [string] $Jdk = $env:JAVA_HOME,
    [string] $Platform = 'android-37.0',
    [string] $BuildTools = '36.0.0'
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not $Jdk) {
    $reg = Get-ItemProperty 'HKLM:/SOFTWARE/Microsoft/Windows/CurrentVersion/Uninstall/Android Studio'
    $studio = Split-Path -Parent (Split-Path -Parent $reg.DisplayIcon.Trim('"'))
    $Jdk = Join-Path $studio 'jbr'
}
$androidJar = Join-Path $AndroidSdk "platforms/$Platform/android.jar"
$tools = Join-Path $AndroidSdk "build-tools/$BuildTools"
$src = Join-Path $PSScriptRoot 'src/com/flyarcaea/calibration/CalibrationActivity.java'
$manifest = Join-Path $PSScriptRoot 'AndroidManifest.xml'
$out = Join-Path $PSScriptRoot 'build'
$stage = Join-Path $out ('work-' + [Guid]::NewGuid().ToString('N'))
$classes = Join-Path $stage 'classes'
$dex = Join-Path $stage 'dex'
$jar = Join-Path $stage 'classes.jar'
$unsigned = Join-Path $stage 'resources.apk'
$aligned = Join-Path $stage 'aligned.apk'
$signed = Join-Path $stage 'calibration.apk'
$key = Join-Path $out 'local-debug.p12'

function Invoke-BuildTool([string] $tool, [string[]] $arguments) {
    & $tool @arguments
    if ($LASTEXITCODE -ne 0) {
        throw "$tool exited with status $LASTEXITCODE"
    }
}

foreach ($required in @($androidJar, "$tools/aapt2.exe", "$tools/d8.bat",
        "$tools/zipalign.exe", "$tools/apksigner.bat", "$Jdk/bin/javac.exe",
        "$Jdk/bin/jar.exe", "$Jdk/bin/keytool.exe")) {
    if (-not (Test-Path -LiteralPath $required -PathType Leaf)) {
        throw "Missing build tool or platform file: $required"
    }
}
New-Item -ItemType Directory -Force $classes, $dex | Out-Null
$previousJdk = $env:JAVA_HOME
try {
    $env:JAVA_HOME = $Jdk
    Invoke-BuildTool "$Jdk/bin/javac.exe" @('-encoding','UTF-8','--release','8',
        '-classpath',$androidJar,'-d',$classes,$src)
    Invoke-BuildTool "$Jdk/bin/jar.exe" @('--create','--file',$jar,'-C',$classes,'.')
    Invoke-BuildTool "$tools/d8.bat" @('--min-api','34','--lib',$androidJar,'--output',$dex,$jar)
    Invoke-BuildTool "$tools/aapt2.exe" @('link','-I',$androidJar,'--manifest',$manifest,'-o',$unsigned)
    Invoke-BuildTool "$Jdk/bin/jar.exe" @('--update','--file',$unsigned,'-C',$dex,'classes.dex')
    Invoke-BuildTool "$tools/zipalign.exe" @('-f','4',$unsigned,$aligned)
    if (-not (Test-Path -LiteralPath $key)) {
        Invoke-BuildTool "$Jdk/bin/keytool.exe" @('-genkeypair','-storetype','PKCS12','-keystore',$key,
            '-alias','calibration','-storepass','android','-keypass','android','-keyalg','RSA',
            '-keysize','2048','-validity','3650','-dname','CN=Fly Arcaea Local Calibration')
    }
    Invoke-BuildTool "$tools/apksigner.bat" @('sign','--ks',$key,'--ks-key-alias','calibration',
        '--ks-pass','pass:android','--v4-signing-enabled','false','--out',$signed,$aligned)
    Invoke-BuildTool "$tools/apksigner.bat" @('verify','--verbose',$signed)
    Invoke-BuildTool "$tools/zipalign.exe" @('-c','4',$signed)
    Copy-Item -LiteralPath $signed -Destination (Join-Path $out 'calibration.apk') -Force
    Write-Output (Join-Path $out 'calibration.apk')
} finally {
    $env:JAVA_HOME = $previousJdk
    $resolved = Get-Item -LiteralPath $stage
    if ($resolved.Parent.FullName -eq (Get-Item -LiteralPath $out).FullName -and
        $resolved.Name -match '^work-[0-9a-f]{32}$') {
        Remove-Item -LiteralPath $resolved.FullName -Recurse -Force
    }
}
