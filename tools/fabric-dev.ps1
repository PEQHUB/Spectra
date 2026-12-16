param(
    [switch]$RunClient,
    [string]$QuickPlaySingleplayer = '',
    [switch]$InitializeData,
    [string]$SourceGameDir = '',
    [switch]$SkipNativeBuild
)

# Isolated Fabric dev client (Loom runClient) with its game directory in .tmp/fabric-dev.
#   -InitializeData -SourceGameDir <dir>   copy saves, resource packs and shader packs once
#   -RunClient [-QuickPlaySingleplayer <world>] [-SkipNativeBuild]
#       builds and installs the native renderer, starts Minecraft and waits until it exits.
# Close the game window normally so the world saves. This script never stops a process.

$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'build-env.ps1')

$RepoRoot = Get-Radser2RepoRoot
$DevDir = Join-Path $RepoRoot '.tmp\fabric-dev'
$BridgePort = 19846
$ContentDirectories = @('saves', 'resourcepacks', 'shaderpacks')
$WindowOptions = [ordered]@{
    fullscreen = 'false'
    exclusiveFullscreen = 'false'
    pauseOnLostFocus = 'false'
    overrideWidth = '1280'
    overrideHeight = '720'
}

function Initialize-DevContent {
    if ([string]::IsNullOrWhiteSpace($SourceGameDir)) {
        throw '-InitializeData needs -SourceGameDir <game directory to copy from>.'
    }
    $Source = [System.IO.Path]::GetFullPath($SourceGameDir)
    if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
        throw "Source game directory not found: $Source"
    }
    if ($Source.TrimEnd('\') -ieq $DevDir) {
        throw 'The dev game directory cannot be its own source.'
    }
    foreach ($Name in $ContentDirectories) {
        $From = Join-Path $Source $Name
        $To = Join-Path $DevDir $Name
        if (-not (Test-Path -LiteralPath $From -PathType Container)) {
            continue
        }
        if (Test-Path -LiteralPath $To) {
            Write-Host "Keeping existing $To"
            continue
        }
        New-Item -ItemType Directory -Force -Path $To | Out-Null
        foreach ($Entry in @(Get-ChildItem -LiteralPath $From -Force)) {
            Copy-Item -LiteralPath $Entry.FullName -Destination $To -Recurse -Force
        }
        Write-Host "Copied $From"
    }
}

function Set-WindowedOptions {
    New-Item -ItemType Directory -Force -Path $DevDir | Out-Null
    $OptionsPath = Join-Path $DevDir 'options.txt'
    $Lines = [System.Collections.Generic.List[string]]::new()
    if (Test-Path -LiteralPath $OptionsPath -PathType Leaf) {
        foreach ($Line in Get-Content -LiteralPath $OptionsPath) { $Lines.Add([string]$Line) }
    }
    foreach ($Name in $WindowOptions.Keys) {
        $Entry = "${Name}:$($WindowOptions[$Name])"
        $Index = $Lines.FindIndex([Predicate[string]] { param($Line) $Line.StartsWith("${Name}:") })
        if ($Index -ge 0) { $Lines[$Index] = $Entry } else { $Lines.Add($Entry) }
    }
    [System.IO.File]::WriteAllLines($OptionsPath, $Lines.ToArray(), (New-Object System.Text.UTF8Encoding($false)))
}

function Assert-NoDevClientRunning {
    $Listening = @(Get-NetTCPConnection -LocalPort $BridgePort -State Listen -ErrorAction SilentlyContinue)
    if ($Listening.Count -gt 0) {
        throw "Port $BridgePort is in use (PID $($Listening[0].OwningProcess)): a RADSER2 client is already running. Close its window first."
    }
}

function Invoke-NativeBuild {
    Invoke-Radser2NativeConfigure -Config 'Release'
    if ($LASTEXITCODE -ne 0) { throw "Native configure failed with exit code $LASTEXITCODE." }
    Invoke-Radser2NativeBuildTarget -Target 'renderer_runtime' -Config 'Release'
    if ($LASTEXITCODE -ne 0) { throw "Native build failed with exit code $LASTEXITCODE." }
    & (Get-Radser2CMakeCommand) --install (Get-Radser2NativeBuildDir) --config Release
    if ($LASTEXITCODE -ne 0) { throw "Native install failed with exit code $LASTEXITCODE." }
}

function Invoke-DevClient {
    $Arguments = Get-Radser2GradleArguments -Tasks @(':mod:runClient') -OfflineIfReady -NoDaemon
    if (-not [string]::IsNullOrWhiteSpace($QuickPlaySingleplayer)) {
        $World = $QuickPlaySingleplayer.Replace('"', '\\"')
        # --args replaces the run's program args, so repeat the fixed dev name.
        $Arguments += '--args=--username RADSER2Dev --quickPlaySingleplayer "' + $World + '"'
    }
    $Started = Start-Radser2Gradle -GradleCommand (Get-Radser2GradleCommand) -Arguments $Arguments
    Write-Host "Minecraft is starting. Gradle log: $($Started.logPath)"
    try {
        $Started.process.WaitForExit()
        if ($Started.process.ExitCode -ne 0) {
            throw "runClient exited with code $($Started.process.ExitCode). See $($Started.logPath)."
        }
    } finally {
        $Started.process.Dispose()
    }
}

if ($InitializeData) {
    Initialize-DevContent
    return
}
if (-not $RunClient) {
    throw 'Use -RunClient [-QuickPlaySingleplayer <world>] [-SkipNativeBuild], or -InitializeData -SourceGameDir <dir>.'
}
Initialize-Radser2BuildEnvironment | Out-Null
Assert-NoDevClientRunning
Set-WindowedOptions
if (-not $SkipNativeBuild) {
    Invoke-NativeBuild
}
Invoke-DevClient
