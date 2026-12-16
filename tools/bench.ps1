param(
    [string]$Route = 'standard',
    # The target profile (GOAL.md): render distance 32, 3840x2160 output, Ray
    # Reconstruction in Performance mode (1920x1080 rendered).
    [int]$RenderDistance = 32,
    [int]$Width = 3840,
    [int]$Height = 2160,
    [string]$Template = 'C:\RADSER2\.tmp\bench-worlds\RADSER2 Creative',
    [switch]$Pregenerate,
    [string]$ExtraMod = '',
    [string]$Label = '',
    [ValidateSet('dxgi', 'vanilla')]
    [string]$Present = 'dxgi',
    [ValidateSet('sdr', 'hdr')]
    [string]$Output = 'sdr',
    # Streamline (native/src/present/streamline.h) for this run only:
    # -Reflex off|on|boost, -FrameGeneration off|2x..6x|auto|dynamic.
    [string]$Reflex = '',
    [string]$FrameGeneration = '',
    # Ray Reconstruction's mode for this run: off, ultra-performance,
    # performance, balanced, quality or dlaa.
    [string]$RayReconstruction = 'performance',
    # Spectra settings for this run only, never saved: "id=value;id=value",
    # for example -Set "rtxpt.bounces=8"; a leading "defaults" starts
    # from every setting's default instead of the saved ones.
    [string]$Set = '',
    # Resource packs for this run only, as options.txt lists them, split by
    # commas: "vanilla" or "vanilla,file/<pack>.zip". Without it, the saved ones.
    [string]$ResourcePacks = '',
    [switch]$Fullscreen,
    # The game as the owner plays it: their options.txt and Spectra settings
    # as saved, so the run ignores every profile parameter above but -Set,
    # whose settings go over the saved ones.
    [switch]$PlayerSettings,
    # The route under vanilla's own renderer: the reference for what the trace shows.
    [switch]$VanillaReference,
    [switch]$Jfr,
    [switch]$SkipNativeBuild,
    # A session to look at, not to measure (a serve route's captures): it
    # starts whatever else uses the machine, and launcher.json marks the run
    # contaminated, so that its timings count nowhere.
    [switch]$Look,
    [int]$StallSeconds = 90,
    [int]$TimeoutMinutes = 30,
    [int]$MaxIdleCpuPercent = 30,
    [int]$MaxOtherCpuPercent = 25,
    [int]$MaxOtherGpuPercent = 10,
    [long]$Seed = 123456789
)

# G1 C2 benchmark (GOAL.md). Copies the pregenerated template into the isolated
# dev client, applies the bench profile, flies -Route through the mod's bench
# mode and leaves results\bench\<stamp>-<route>\summary.json plus screenshots.
# Every worktree's runs land in the main checkout's results\bench, and each
# finished run adds its line to results\bench\index.csv (bench-compare.py).
#   -Pregenerate  builds "<Template> pregen-<Route>" once: the mod walks the
#                 generated legs until their chunks are loaded, then quits.
#   -Route create opens Create New World and confirms a fresh default world
#                 with -Seed. No template, quick play or pregeneration.
#   -ExtraMod     an extra mod jar for this run only (for example C2ME).
#   -Present      dxgi (the renderer's DXGI swapchain) or vanilla, for A/B runs.
#   -Output       sdr (default) or hdr composition; presentation remains SDR.
#   -Fullscreen   Minecraft's fullscreen instead of a window (independent flip).
#   -Jfr          Java Flight Recorder's profile settings with Java stacks
#                 sampled every millisecond, and each class load (for
#                 tools/load-classes.java): <run>\game.jfr. It costs some
#                 CPU, so a profiled run is not a timing run.
# The game quits by itself. A run whose progress stalls for -StallSeconds is
# recorded as a freeze, and the processes this script started are stopped.
# It refuses to start while the GPU or CPU is busy, and launcher.json records
# how much CPU and GPU other processes used during the run (contaminated above
# -MaxOtherCpuPercent or -MaxOtherGpuPercent). The desktop compositor's GPU
# use is recorded apart: it draws the run's own window too.

$ErrorActionPreference = 'Stop'
if ($Route -eq 'create' -and $Pregenerate) { throw "The create route always generates a new world." }
. (Join-Path $PSScriptRoot 'build-env.ps1')

$RepoRoot = Get-Radser2RepoRoot
$ResultsRoot = Join-Path (Split-Path -Parent (git -C $RepoRoot rev-parse --path-format=absolute --git-common-dir)) 'results\bench'
$DevDir = Join-Path $RepoRoot '.tmp\fabric-dev'
$WorldName = 'RADSER2 Bench'
$SaveDir = Join-Path $DevDir "saves\$WorldName"
$OptionsPath = Join-Path $DevDir 'options.txt'
# The lake's routes (water-night, water-edge) share its world; clouds-serve the clouds'; sky-jumps, bolt-check and load the owner's lake's; flight-shots, load-full, coverage, travel, output and bob the standard's.
$PregenWorld = "$Template pregen-$($Route -replace '^water-.*$', 'water' -replace '^(clouds-serve|rain-impact)$', 'clouds' -replace '^scene-(hold|serve)$', 'scene' -replace '^(sky-jumps|bolt-check|load)$', 'lake' -replace '^(flight-shots|load-full|coverage|travel|output|bob|stability|relief|relief-serve)$', 'standard')"
$BridgePort = 19846
$BenchOptions = if ($PlayerSettings) {
    # Only what an unattended run needs: no pause when the window loses focus.
    [ordered]@{ pauseOnLostFocus = 'false' }
} else {
    [ordered]@{
        renderDistance = "$RenderDistance"
        maxFps = '260'
        enableVsync = 'false'
        inactivityFpsLimit = '"minimized"'
        fullscreen = $(if ($Fullscreen) { 'true' } else { 'false' })
        pauseOnLostFocus = 'false'
        overrideWidth = "$Width"
        overrideHeight = "$Height"
    }
}
if ($ResourcePacks -and -not $PlayerSettings) {
    $BenchOptions.resourcePacks = '[' + (($ResourcePacks -split ',' | ForEach-Object { '"' + $_.Trim() + '"' }) -join ',') + ']'
    $BenchOptions.incompatibleResourcePacks = '[' + (($ResourcePacks -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ -like 'file/*' } | ForEach-Object { '"' + $_ + '"' }) -join ',') + ']'
}

function Assert-Idle {
    if (@(Get-NetTCPConnection -LocalPort $BridgePort -State Listen -ErrorAction SilentlyContinue).Count -gt 0) {
        throw "Port $BridgePort is in use: a RADSER2 client is running. Close it first."
    }
    # Per-process GPU use (GOAL.md runtime safety), averaged over 3 s. A
    # process that has exited can leave its counters behind with invalid
    # data; only valid samples count.
    $use = @{}
    $samples = @((Get-Counter '\GPU Engine(*)\Utilization Percentage' -SampleInterval 1 -MaxSamples 3 `
        -ErrorAction SilentlyContinue).CounterSamples | Where-Object { $_.Status -eq 0 })
    if ($samples.Count -eq 0) {
        throw 'The GPU utilization counters gave no valid sample.'
    }
    foreach ($sample in $samples) {
        if ($sample.InstanceName -match '^pid_(\d+)_') {
            $id = [int]$Matches[1]
            $use[$id] = [double]$use[$id] + $sample.CookedValue / 3
        }
    }
    $busy = @($use.GetEnumerator() | Where-Object { $_.Value -ge 10 } | ForEach-Object {
        "$((Get-Process -Id $_.Key -ErrorAction SilentlyContinue).ProcessName) (pid $($_.Key), $([math]::Round($_.Value))%)"
    })
    if ($busy.Count -gt 0) {
        throw "The GPU is busy: $($busy -join ', '). Measure when it is idle."
    }
    # Other work on the CPU skews every CPU timing the bench records.
    $Cpu = ((Get-Counter '\Processor(_Total)\% Processor Time' -SampleInterval 1 -MaxSamples 3).CounterSamples |
        Measure-Object CookedValue -Average).Average
    if ($Cpu -gt $MaxIdleCpuPercent) {
        $Before = Get-CpuSeconds
        Start-Sleep -Seconds 2
        $After = Get-CpuSeconds
        $Top = @($After.Keys | Where-Object { $Before.ContainsKey($_) } |
            Sort-Object { $After[$_] - $Before[$_] } -Descending | Select-Object -First 4 | ForEach-Object {
                $Share = ($After[$_] - $Before[$_]) / 2 / [Environment]::ProcessorCount * 100
                "$((Get-Process -Id $_ -ErrorAction SilentlyContinue).ProcessName) (pid $_, $([math]::Round($Share, 1))%)"
            })
        throw "The CPU is busy ($([math]::Round($Cpu))% for 3 s; most: $($Top -join ', ')). Measure when the machine is idle."
    }
}

# The GPU the run measures, as nvidia-smi reports it at the start (GOAL.md:
# clocks differ by day): name, driver, SM clock now and at most, power limit.
function Get-GpuFacts {
    if (-not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) { return $null }
    $Lines = @(nvidia-smi --query-gpu=name,driver_version,clocks.sm,clocks.max.sm,power.limit --format=csv,noheader,nounits)
    $Fields = @("$($Lines[0])" -split ',\s*')
    if ($LASTEXITCODE -ne 0 -or $Fields.Count -ne 5) { return $null }
    # A field the GPU does not report ("[N/A]") is null.
    $Number = @(foreach ($Text in $Fields[2..4]) {
        $Value = 0.0
        if ([double]::TryParse($Text, 'Float', [cultureinfo]::InvariantCulture, [ref]$Value)) { $Value } else { $null }
    })
    return [ordered]@{ name = $Fields[0]; driver = $Fields[1]; smClockMHz = $Number[0]; maxSmClockMHz = $Number[1]
        powerLimitWatts = $Number[2] }
}

# Total processor seconds per process id, for processes that report it.
function Get-CpuSeconds {
    $Seconds = @{}
    foreach ($Process in Get-Process) {
        if ($null -ne $Process.CPU) { $Seconds[$Process.Id] = [double]$Process.CPU }
    }
    return $Seconds
}

function Set-BenchOptions {
    $Lines = [System.Collections.Generic.List[string]]::new()
    if (Test-Path -LiteralPath $OptionsPath) {
        foreach ($Line in Get-Content -LiteralPath $OptionsPath) { $Lines.Add([string]$Line) }
    }
    foreach ($Name in $BenchOptions.Keys) {
        $Entry = "${Name}:$($BenchOptions[$Name])"
        $Index = $Lines.FindIndex([Predicate[string]] { param($Line) $Line.StartsWith("${Name}:") })
        if ($Index -ge 0) { $Lines[$Index] = $Entry } else { $Lines.Add($Entry) }
    }
    [System.IO.File]::WriteAllLines($OptionsPath, $Lines.ToArray(), (New-Object System.Text.UTF8Encoding($false)))
}

# What a -PlayerSettings run played with: the options and Spectra settings
# that shape its frames, as saved.
function Get-PlayerSettings {
    $Record = [ordered]@{}
    $Names = @('renderDistance', 'simulationDistance', 'fullscreen', 'enableVsync', 'maxFps',
        'entityDistanceScaling', 'particles', 'resourcePacks')
    foreach ($Line in Get-Content -LiteralPath $OptionsPath) {
        $Name, $Value = $Line -split ':', 2
        if ($Names -contains $Name) { $Record[$Name] = $Value }
    }
    $SpectraPath = Join-Path $DevDir 'config\spectra.json'
    if (Test-Path -LiteralPath $SpectraPath) {
        $Settings = (Get-Content -LiteralPath $SpectraPath -Raw | ConvertFrom-Json).settings
        $Record.output = $Settings.display.output
        $Record.rayReconstruction = $Settings.upscaling.ray_reconstruction
        $Record.reflex = $Settings.frames.reflex
        $Record.frameGeneration = $Settings.frames.generation
    }
    return $Record
}

function Get-ProcessTree([int]$RootId) {
    $all = @(Get-CimInstance Win32_Process)
    $tree = [System.Collections.Generic.List[object]]::new()
    $frontier = @($RootId)
    while ($frontier.Count -gt 0) {
        $children = @($all | Where-Object { $frontier -contains [int]$_.ParentProcessId })
        foreach ($child in $children) { $tree.Add($child) }
        $frontier = @($children | ForEach-Object { [int]$_.ProcessId })
    }
    return $tree
}

# DLSS-G generates only while the game is the foreground window (sl.dlss_g.dll:
# "DLSS-G disabled: window not focused"), and a game this script starts from a
# background process does not get it: 2 of 4 frame generation runs of 12-14
# generated nothing. The game gets it as soon as its window appears, before
# Streamline's swapchain exists: a focus change while DLSS-G presents can hang
# Present (FG sections 12.0 and 17.0), as one of 12-14 did. Taking the foreground needs
# the input queue of the window that has it.
Add-Type -Namespace Radser2Bench -Name Foreground -MemberDefinition @'
[DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
[DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr window);
[DllImport("user32.dll")] public static extern bool BringWindowToTop(IntPtr window);
[DllImport("user32.dll")] public static extern uint GetWindowThreadProcessId(IntPtr window, IntPtr process);
[DllImport("user32.dll")] public static extern bool AttachThreadInput(uint from, uint to, bool attach);
[DllImport("kernel32.dll")] public static extern uint GetCurrentThreadId();
public static bool Take(IntPtr window) {
    IntPtr current = GetForegroundWindow();
    if (current == window) return true;
    uint mine = GetCurrentThreadId();
    uint theirs = current == IntPtr.Zero ? 0 : GetWindowThreadProcessId(current, IntPtr.Zero);
    bool attached = theirs != 0 && theirs != mine && AttachThreadInput(mine, theirs, true);
    BringWindowToTop(window);
    SetForegroundWindow(window);
    if (attached) AttachThreadInput(mine, theirs, false);
    return GetForegroundWindow() == window;
}
'@

function Set-GameForeground($Started) {
    $Deadline = (Get-Date).AddMinutes(3)
    while (-not $Started.process.HasExited -and (Get-Date) -lt $Deadline) {
        $Game = @(Get-ProcessTree $Started.process.Id | Where-Object { $_.CommandLine -like '*KnotClient*' }) |
            ForEach-Object { Get-Process -Id ([int]$_.ProcessId) -ErrorAction SilentlyContinue } |
            Where-Object { $_.MainWindowHandle -ne [IntPtr]::Zero } | Select-Object -First 1
        if ($Game) {
            return [ordered]@{
                taken = [Radser2Bench.Foreground]::Take($Game.MainWindowHandle)
                afterSeconds = [math]::Round(((Get-Date) - $StartTime).TotalSeconds, 1)
            }
        }
        Start-Sleep -Milliseconds 100
    }
    return [ordered]@{ taken = $false; afterSeconds = $null }
}

function Wait-Bench($Started) {
    $Progress = Join-Path $OutDir 'progress.json'
    $Deadline = (Get-Date).AddMinutes($TimeoutMinutes)
    # CPU used by every process outside this run, as a share of all cores, and
    # GPU used by them (dwm apart), summed over their engines.
    $Script:OtherCpu = [System.Collections.Generic.List[double]]::new()
    $Script:OtherGpu = [System.Collections.Generic.List[double]]::new()
    $Script:DwmGpu = [System.Collections.Generic.List[double]]::new()
    $Before = Get-CpuSeconds
    $BeforeTime = Get-Date
    while (-not $Started.process.HasExited) {
        Start-Sleep -Seconds 5
        $Now = Get-CpuSeconds
        $NowTime = Get-Date
        $Ours = @{ $Started.process.Id = $true; $PID = $true }
        foreach ($Process in Get-ProcessTree $Started.process.Id) { $Ours[[int]$Process.ProcessId] = $true }
        $Other = 0.0
        foreach ($Id in $Now.Keys) {
            if ($Id -eq 0 -or $Ours.ContainsKey($Id) -or -not $Before.ContainsKey($Id)) { continue }
            $Other += [math]::Max(0.0, $Now[$Id] - $Before[$Id])
        }
        $Script:OtherCpu.Add($Other / (($NowTime - $BeforeTime).TotalSeconds * [Environment]::ProcessorCount) * 100)
        $Before = $Now
        $BeforeTime = $NowTime
        $GpuOther = 0.0
        $GpuDwm = 0.0
        $Gpu = @((Get-Counter '\GPU Engine(*)\Utilization Percentage' -MaxSamples 1 -ErrorAction SilentlyContinue).CounterSamples |
            Where-Object { $_.Status -eq 0 })
        foreach ($Sample in $Gpu) {
            if ($Sample.InstanceName -match '^pid_(\d+)_' -and -not $Ours.ContainsKey([int]$Matches[1])) {
                if ((Get-Process -Id ([int]$Matches[1]) -ErrorAction SilentlyContinue).ProcessName -eq 'dwm') {
                    $GpuDwm += $Sample.CookedValue
                } else {
                    $GpuOther += $Sample.CookedValue
                }
            }
        }
        if ($Gpu.Count -gt 0) {
            $Script:OtherGpu.Add($GpuOther)
            $Script:DwmGpu.Add($GpuDwm)
        }
        $Stalled = (Test-Path -LiteralPath $Progress) -and
            ((Get-Date) - (Get-Item -LiteralPath $Progress).LastWriteTime).TotalSeconds -gt $StallSeconds
        if ($Stalled -or (Get-Date) -gt $Deadline) {
            # Only processes started by this script: the game JVM first, then Gradle.
            $Tree = @(Get-ProcessTree $Started.process.Id)
            $Game = @($Tree | Where-Object { $_.CommandLine -like '*KnotClient*' })
            foreach ($Process in @($Game) + @($Tree) + @($Started.process.Id)) {
                $Id = if ($Process -is [int]) { $Process } else { [int]$Process.ProcessId }
                Stop-Process -Id $Id -Force -ErrorAction SilentlyContinue
            }
            return [ordered]@{ result = $(if ($Stalled) { 'froze' } else { 'timeout' }); exitCode = $null }
        }
    }
    return [ordered]@{ result = 'exited'; exitCode = $Started.process.ExitCode }
}

function Read-Json([string]$Path) {
    if (Test-Path -LiteralPath $Path) { return Get-Content -LiteralPath $Path -Raw | ConvertFrom-Json }
    return $null
}

function Add-IndexLine {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        python -I (Join-Path $PSScriptRoot 'bench-compare.py') --append $OutDir
    } else {
        Write-Warning 'No python: the run is not in index.csv until bench-compare.py --index rebuilds it.'
    }
}

Initialize-Radser2BuildEnvironment | Out-Null
if (-not $Look) {
    Assert-Idle
}
$GpuFacts = Get-GpuFacts
$Source = if ($Route -eq 'create') { "New world (seed $Seed)" } elseif ($Pregenerate) { $Template } else { $PregenWorld }
if ($Route -ne 'create' -and -not (Test-Path -LiteralPath (Join-Path $Source 'level.dat'))) {
    if ($Pregenerate) { throw "No template world at '$Template'." }
    throw "No pregenerated world at '$PregenWorld'. Run tools\bench.ps1 -Pregenerate first."
}
$Stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
$RunName = if ($Pregenerate) { "pregen-$Route-$Stamp" } else { "$Stamp-$Route" + $(if ($Label) { "-$Label" } else { '' }) }
$OutDir = Join-Path $ResultsRoot $RunName
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

if (-not $SkipNativeBuild) {
    Invoke-Radser2NativeConfigure -Config 'Release'
    if ($LASTEXITCODE -ne 0) { throw "Native configure failed with exit code $LASTEXITCODE." }
    Invoke-Radser2NativeBuildTarget -Target 'renderer_runtime' -Config 'Release'
    if ($LASTEXITCODE -ne 0) { throw "Native build failed with exit code $LASTEXITCODE." }
    & (Get-Radser2CMakeCommand) --install (Get-Radser2NativeBuildDir) --config Release
    if ($LASTEXITCODE -ne 0) { throw "Native install failed with exit code $LASTEXITCODE." }
}

# The bench save and the extra mod copy are this script's own scratch files.
if (Test-Path -LiteralPath $SaveDir) { Remove-Item -LiteralPath $SaveDir -Recurse -Force }
if ($Route -ne 'create') { Copy-Item -LiteralPath $Source -Destination $SaveDir -Recurse }
$OptionsBackup = "$OptionsPath.bench-backup"
if (Test-Path -LiteralPath $OptionsPath) { Copy-Item -LiteralPath $OptionsPath -Destination $OptionsBackup -Force }
$ExtraModCopy = $null
$StartTime = Get-Date
try {
    Set-BenchOptions
    if ($ExtraMod) {
        $ExtraModCopy = Join-Path $DevDir ('mods\' + (Split-Path -Leaf $ExtraMod))
        Copy-Item -LiteralPath $ExtraMod -Destination $ExtraModCopy -Force
    }
    $Mode = if ($Pregenerate) { "pregen:$Route" } else { $Route }
    $Arguments = Get-Radser2GradleArguments -Tasks @(':mod:runClient') -OfflineIfReady -NoDaemon
    $Arguments += "-Pradser2.bench=$Mode"
    $Arguments += "-Pradser2.benchOut=$OutDir"
    if (-not $PlayerSettings) {
        $Arguments += "-Pradser2.present=$Present"
        $Arguments += "-Pradser2.output=$Output"
        if ($Reflex) { $Arguments += "-Pradser2.reflex=$Reflex" }
        if ($FrameGeneration) { $Arguments += "-Pradser2.frameGeneration=$FrameGeneration" }
        if ($RayReconstruction) { $Arguments += "-Pradser2.rayReconstruction=$RayReconstruction" }
        if ($VanillaReference) { $Arguments += "-Pradser2.vanillaReference=true" }
    }
    if ($Set) { $Arguments += "-Pradser2.benchSet=$Set" }
    if ($Jfr) {
        $JfrTool = Join-Path (Get-Radser2JavaRuntimeSelection).javaHome 'bin\jfr.exe'
        & $JfrTool configure --input profile 'jdk.ExecutionSample#period=1 ms' 'jdk.JavaMonitorEnter#threshold=1 ms' 'jdk.ThreadPark#threshold=1 ms' 'jdk.ClassLoad#enabled=true' 'jdk.ClassLoad#stackTrace=false' --output (Join-Path $OutDir 'jfr-1ms.jfc') | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "jfr configure failed with exit code $LASTEXITCODE." }
        $Arguments += "-Pradser2.jfr=$OutDir"
    }
    if ($Route -in 'load', 'create') {
        # A player's load: the world opens from the title screen once the game has
        # idled there (Bench.openFromTitle), not by quick play during the game's start.
        $Arguments += "-Pradser2.benchOpen=$WorldName"
        if ($Route -eq 'create') { $Arguments += "-Pradser2.benchSeed=$Seed" }
        $Arguments += '--args=--username RADSER2Dev'
    } else {
        $Arguments += '--args=--username RADSER2Dev --quickPlaySingleplayer "' + $WorldName + '"'
    }
    $Started = Start-Radser2Gradle -GradleCommand (Get-Radser2GradleCommand) -Arguments $Arguments
    $null = $Started.process.Handle
    Write-Host "Bench '$Mode' is running. Results: $OutDir"
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $PowerLog = Start-Process python -PassThru -WindowStyle Hidden -ArgumentList @(
            '-I', (Join-Path $PSScriptRoot 'gpu-power-log.py'), (Join-Path $OutDir 'power.csv'))
    }
    $Foreground = Set-GameForeground $Started
    $Outcome = Wait-Bench $Started
} finally {
    if ($PowerLog) { Stop-Process -Id $PowerLog.Id -Force -ErrorAction SilentlyContinue }
    if (Test-Path -LiteralPath $OptionsBackup) { Move-Item -LiteralPath $OptionsBackup -Destination $OptionsPath -Force }
    if ($ExtraModCopy -and (Test-Path -LiteralPath $ExtraModCopy)) { Remove-Item -LiteralPath $ExtraModCopy -Force }
}

$GameLog = Join-Path $DevDir 'logs\latest.log'
if (Test-Path -LiteralPath $GameLog) { Copy-Item -LiteralPath $GameLog -Destination (Join-Path $OutDir 'game.log') }
$EngineLog = Join-Path $DevDir 'renderer\logs\engine.log'
if (Test-Path -LiteralPath $EngineLog) { Get-Content -LiteralPath $EngineLog -Tail 20000 | Set-Content -LiteralPath (Join-Path $OutDir 'engine-tail.log') }
$GcLog = Join-Path $DevDir 'bench-gc.log'
if (Test-Path -LiteralPath $GcLog) { Move-Item -LiteralPath $GcLog -Destination (Join-Path $OutDir 'gc.log') -Force }

$OtherCpuMean = $null
$OtherCpuMax = $null
if ($Script:OtherCpu -and $Script:OtherCpu.Count -gt 0) {
    $OtherCpuStats = $Script:OtherCpu | Measure-Object -Average -Maximum
    $OtherCpuMean = [math]::Round($OtherCpuStats.Average, 1)
    $OtherCpuMax = [math]::Round($OtherCpuStats.Maximum, 1)
}
$OtherGpuMean = $null
$OtherGpuMax = $null
$DwmGpuMean = $null
if ($Script:OtherGpu -and $Script:OtherGpu.Count -gt 0) {
    $OtherGpuStats = $Script:OtherGpu | Measure-Object -Average -Maximum
    $OtherGpuMean = [math]::Round($OtherGpuStats.Average, 1)
    $OtherGpuMax = [math]::Round($OtherGpuStats.Maximum, 1)
    $DwmGpuMean = [math]::Round(($Script:DwmGpu | Measure-Object -Average).Average, 1)
}
$Contaminated = $Look -or ($null -ne $OtherCpuMean -and $OtherCpuMean -gt $MaxOtherCpuPercent) -or
    ($null -ne $OtherGpuMean -and $OtherGpuMean -gt $MaxOtherGpuPercent)
# A run on uncommitted changes names them by the hash of their diff and of
# the new files' contents. git diff, unlike git status, normalises line
# endings, so the generated JNI header checked out with CRLF is not a change.
$Untracked = @(git -C $RepoRoot ls-files --others --exclude-standard)
git -C $RepoRoot diff HEAD --quiet
$Dirty = $LASTEXITCODE -ne 0 -or $Untracked.Count -gt 0
$DirtyDiff = $null
if ($Dirty) {
    $Diff = (@(git -C $RepoRoot diff HEAD) + @($Untracked | ForEach-Object { "$_ $(git -C $RepoRoot hash-object -- $_)" })) -join "`n"
    $DirtyDiff = [System.BitConverter]::ToString(
        [System.Security.Cryptography.SHA256]::Create().ComputeHash([System.Text.Encoding]::UTF8.GetBytes($Diff))
    ).Replace('-', '').Substring(0, 16).ToLowerInvariant()
}
$Launcher = [ordered]@{
    otherCpuPercentMean = $OtherCpuMean
    otherCpuPercentMax = $OtherCpuMax
    otherGpuPercentMean = $OtherGpuMean
    otherGpuPercentMax = $OtherGpuMax
    dwmGpuPercentMean = $DwmGpuMean
    contaminated = $Contaminated
    commit = (git -C $RepoRoot rev-parse HEAD)
    dirty = $Dirty
    dirtyDiff = $DirtyDiff
    gpu = $GpuFacts
    world = $Source
    extraMod = $(if ($ExtraMod) { Split-Path -Leaf $ExtraMod } else { $null })
    present = $Present
    output = $Output
    reflex = $(if ($Reflex) { $Reflex } else { $null })
    frameGeneration = $(if ($FrameGeneration) { $FrameGeneration } else { $null })
    rayReconstruction = $(if ($RayReconstruction) { $RayReconstruction } else { $null })
    settings = $(if ($Set) { $Set } else { $null })
    options = $BenchOptions
    playerSettings = $(if ($PlayerSettings) { Get-PlayerSettings } else { $null })
    foreground = $Foreground
    result = $Outcome.result
    exitCode = $Outcome.exitCode
    wallSeconds = [math]::Round(((Get-Date) - $StartTime).TotalSeconds)
    gradleLog = $Started.logPath
}
$Launcher | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $OutDir 'launcher.json') -Encoding utf8

if ($Pregenerate) {
    if ($Outcome.result -ne 'exited' -or -not (Test-Path -LiteralPath (Join-Path $OutDir 'pregen.json'))) {
        throw "Pregeneration did not finish ($($Outcome.result)). See $OutDir."
    }
    # The previous pregenerated copy is this script's own output.
    if (Test-Path -LiteralPath $PregenWorld) { Remove-Item -LiteralPath $PregenWorld -Recurse -Force }
    Move-Item -LiteralPath $SaveDir -Destination $PregenWorld
    Write-Host "Pregenerated world: $PregenWorld"
    return
}

$SummaryPath = Join-Path $OutDir 'summary.json'
$Summary = Read-Json $SummaryPath
if ($null -eq $Summary) {
    # No summary from the mod: the game crashed, froze or never finished, or
    # it quit cleanly (exit 0) without the bench writing one.
    $Last = Read-Json (Join-Path $OutDir 'progress.json')
    $Failure = Read-Json (Join-Path $OutDir 'error.json')
    $Run = [ordered]@{
        route = $Route
        outcome = $(if ($Outcome.result -ne 'exited') { $Outcome.result }
            elseif ($Outcome.exitCode -eq 0) { 'no-summary' } else { 'crashed' })
        atSeconds = $(if ($Last) { $Last.atSeconds } else { $null })
        step = $(if ($Last) { $Last.step } else { $null })
        leg = $(if ($Last) { $Last.leg } else { $null })
        error = $(if ($Failure) { $Failure.error } else { $null })
    }
    [ordered]@{ run = $Run } | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $SummaryPath -Encoding utf8
    Add-IndexLine
    Write-Host "Bench $($Run.outcome) at $($Run.atSeconds) s (leg $($Run.leg)). See $OutDir."
    exit 1
}
Add-IndexLine

if ($Route -eq 'create') {
    Write-Host "New world seed $($Summary.run.seed), setup ready in $($Summary.run.createSetupMillis) ms."
    if ($null -ne $Summary.run.createScreenMillis -and $null -ne $Summary.run.createPlayMillis) {
        Write-Host "DXGI presents after opening $($Summary.run.createScreenMillis) ms, after confirmation $($Summary.run.createPlayMillis) ms."
    } else {
        Write-Warning 'Missing a creation-screen or gameplay present. See the load timeline in game.log.'
    }
}
$Cpu = $Summary.cpu.all.beginPlusPresentMillis
$Interval = $Summary.frameIntervalMillis.all
# Only runs whose output reports the owner's hardware composition state count (GOAL.md).
$Flags = $Summary.run.hwComposition
$Composition = if ($null -eq $Flags -or $Flags -lt 0) { 'unknown' } else { '0x{0:X}' -f [int]$Flags }
Write-Host ("Bench {0} in {1} s, hwComposition {2}. Frame time p50 {3} ms, p95 {4} ms, p99 {5} ms, p99.9 {6} ms, max {7} ms; skip rate {8}" -f
    $Summary.run.outcome, $Summary.run.durationSeconds, $Composition, $Interval.p50, $Interval.p95, $Interval.p99,
    $Interval.p999, $Interval.max, $Summary.frames.skipRate)
Write-Host ("Native begin+present mean {0} ms, p95 {1} ms, p99 {2} ms" -f $Cpu.mean, $Cpu.p95, $Cpu.p99)
Write-Host ("VRAM {0} -> {1} MiB; time to visible p50 {2} ms, p95 {3} ms" -f
    [math]::Round($Summary.vram.atLoadBytes / 1MB), [math]::Round($Summary.vram.atEndBytes / 1MB),
    $Summary.timeToVisibleMillis.all.p50, $Summary.timeToVisibleMillis.all.p95)
foreach ($Waypoint in $Summary.waypoints) {
    Write-Host ("  {0,-18} settled={1,-5} {2,6} ms  holes {3}/{4}/{5}" -f $Waypoint.name, $Waypoint.settled,
        $Waypoint.settleMillis, $Waypoint.holesUnknown, $Waypoint.holesPending, $Waypoint.holesOverBudget)
}
foreach ($Burst in @($Summary.flicker.PSObject.Properties)) {
    Write-Host ("  flicker at {0}: {1}/{2} frames, mean luma {3}, per-pixel std mean {4}, p99 {5}" -f $Burst.Name,
        $Burst.Value.measured, $Burst.Value.frames, $Burst.Value.meanLuma, $Burst.Value.meanStdDev, $Burst.Value.p99StdDev)
    $Bias = $Burst.Value.bias
    if ($Bias) {
        Write-Host ("  bias at {0}: reference of {1} frames (noise {2} mean, {3} p95), burst of {4} frames: energy {5} +/- {6}, mean |relative| {7} over {8} blocks ({9} of them)" -f
            $Burst.Name, $Bias.referenceFrames, $Bias.referenceNoise, $Bias.referenceNoiseP95, $Bias.burstFrames,
            $Bias.energy, $Bias.energyReferenceError, $Bias.meanAbsRelative, $Bias.blocks, $Bias.coverage)
    }
}
$Pacing = $Summary.pacing
if ($Pacing -and $Pacing.framesRendered -gt 0) {
    Write-Host ("Pacing: Reflex {0}, Frame Generation {1}: {2} shown per rendered frame, Reflex sleep {3} ms, simulation to GPU end {4} ms, status {5}, Streamline failures {6}" -f
        $Pacing.reflex, $Pacing.frameGeneration, $Pacing.shownPerRendered, $Pacing.reflexSleepMillisMean,
        $Pacing.simulationToGpuEndMillisMean, $Pacing.frameGenerationStatus, $Pacing.streamlineFailures)
    Write-Host ("  pacer: {0} frames slept, {1} ms a frame; {2} traces timed, {3} ms queued each, {4} began on an idle queue ({5} ms idle each)" -f
        $Pacing.pacedFrames, $Pacing.pacerSleepMillisMean, $Pacing.tracesTimed, $Pacing.traceQueuedMillisMean,
        $Pacing.tracesStarved, $Pacing.starvedIdleMillisMean)
}
$Slow = $Summary.slowFrames
if ($Slow) {
    Write-Host ("Frames over {0} ms: {1} of {2}, {3} with GC ({4} ms GC). Largest phases in them:" -f
        $Slow.thresholdMillis, $Slow.frames, $Slow.ofFrames, $Slow.withGc, $Slow.gcMillis)
    foreach ($Phase in @($Slow.byPhase) | Select-Object -First 8) {
        Write-Host ("  {0,-60} {1,8} ms  over 1 ms in {2} frames, max {3} ms" -f $Phase.phase, $Phase.millis,
            $Phase.framesOver1ms, $Phase.maxMillis)
    }
}
if ($Contaminated) {
    Write-Warning ("Other processes used $OtherCpuMean% of the CPU (peak $OtherCpuMax%) and $OtherGpuMean% of the GPU " +
        "(peak $OtherGpuMax%) on average: this run is contaminated.")
}
Write-Host "Summary: $SummaryPath"
