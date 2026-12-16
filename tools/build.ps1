param(
    [switch]$NoLocalRepositoryRefresh,
    [switch]$Offline,
    [switch]$NoDaemon,
    # A release build (tools/release.ps1): its own native tree, native\build-release,
    # with no path of this machine in the DLL; the DLL is installed in that tree
    # and the jar takes it from there. The development DLL in the mod's
    # resources is left as it is.
    [switch]$Release
)

$ErrorActionPreference = 'Stop'

if ($Release) {
    $env:RADSER2_NATIVE_BUILD = 'build-release'
}
. (Join-Path $PSScriptRoot 'build-env.ps1')

Initialize-Radser2BuildEnvironment | Out-Null
if ($NoLocalRepositoryRefresh) {
    Write-Host 'Skipping local Fabric/Loom repository refresh (-NoLocalRepositoryRefresh).'
} else {
    Initialize-Radser2GradleLocalRepository
}

$NativeBuild = Get-Radser2NativeBuildDir
$Config = 'Release'
$ReleaseNative = Join-Path $NativeBuild 'install'
$ConfigureArguments = if ($Release) {
    @('-DRADSER2_EMBED_DEV_SDK_PATHS=OFF', '-DRADSER2_GPU_COST=OFF', "-DRADSER2_INSTALL_DIR=$ReleaseNative")
} else {
    @()
}

Invoke-Radser2NativeConfigure -Config $Config -ExtraArguments $ConfigureArguments
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$NativeTestTargets = Get-Radser2NativeTestTargets
Invoke-Radser2NativeBuildTargets -Targets $NativeTestTargets -Config $Config
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Invoke-Radser2NativeCTestTargets -Targets $NativeTestTargets -Config $Config
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Invoke-Radser2NativeBuildTarget -Target 'renderer_runtime' -Config $Config
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$CMake = Get-Radser2CMakeCommand
& $CMake --install $NativeBuild --config $Config
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

$GradleCommand = Get-Radser2GradleCommand
$GradleArguments = Get-Radser2GradleArguments `
    -Tasks @('clean', 'build') `
    -ForceOffline:($NoLocalRepositoryRefresh -or $Offline) `
    -OfflineIfReady `
    -NoDaemon:$NoDaemon
if ($Release) {
    $GradleArguments = @($GradleArguments) + "-Pradser2.releaseNative=$ReleaseNative"
}
Invoke-Radser2Gradle -GradleCommand $GradleCommand -Arguments $GradleArguments
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}
