param(
    [string[]]$Targets = @('renderer_runtime'),
    [string]$CTestRegex = '',
    [ValidateSet('Debug', 'Release', 'RelWithDebInfo', 'MinSizeRel')]
    [string]$Config = 'Release',
    [switch]$AllNativeTests,
    [switch]$SkipConfigure,
    [switch]$SkipBuild,
    [switch]$SkipCTest,
    [switch]$Install,
    [switch]$CleanFirst,
    [int]$BuildJobs = 0,
    [int]$CTestJobs = 0
)

$ErrorActionPreference = 'Stop'

. (Join-Path $PSScriptRoot 'build-env.ps1')

Initialize-Radser2BuildEnvironment | Out-Null

if ($AllNativeTests) {
    $Targets = Get-Radser2NativeTestTargets
    if ([string]::IsNullOrWhiteSpace($CTestRegex)) {
        $CTestRegex = '^native_.*_tests$'
    }
} else {
    $Targets = Expand-Radser2ListArgument $Targets
}

if (-not $SkipConfigure) {
    Invoke-Radser2NativeConfigure -Config $Config
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if (-not $SkipBuild) {
    Invoke-Radser2NativeBuildTargets -Targets $Targets -Config $Config -Jobs $BuildJobs -CleanFirst:$CleanFirst
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

if (-not $SkipCTest) {
    if (-not [string]::IsNullOrWhiteSpace($CTestRegex)) {
        Invoke-Radser2NativeCTest -Regex $CTestRegex -Config $Config -Jobs $CTestJobs
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    } else {
        $TestTargets = @($Targets | Where-Object { $_ -match '^native_.+_tests$' })
        Invoke-Radser2NativeCTestTargets -Targets $TestTargets -Config $Config -Jobs $CTestJobs
        if ($LASTEXITCODE -ne 0) {
            exit $LASTEXITCODE
        }
    }
}

if ($Install) {
    $CMake = Get-Radser2CMakeCommand
    & $CMake --install (Get-Radser2NativeBuildDir) --config $Config
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}
