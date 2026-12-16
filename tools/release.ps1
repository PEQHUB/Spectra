# A tagged release of Spectra (GOAL.md: "tagged releases built by a script").
#
# Run it from a clean checkout of the commit tagged v<Version>, inside a GPU
# lease: tools/build.ps1, which it runs, tests the path tracer on the GPU.
#
#   git tag -a v0.1.0 -m "<what this release brings>"
#   powershell -ExecutionPolicy Bypass -File tools/release.ps1 -Version 0.1.0
#
# It builds with tools/build.ps1 -Release (its own native tree,
# native\build-release, with no path of this machine in the DLL) and the
# version <Version>+<minecraft_version>; checks every mixin against that
# Minecraft jar; checks the jar (its version, the DLL it carries against the
# one just built, no developer path in that DLL, the licences, no development
# bridge, and that it nests every mod it and its nested mods depend on); and
# writes results/release/<Version>/: the jar as
# spectra-<version>-windows.jar, SHA256SUMS.txt and release-notes.md (the
# tag's message, then the commits since the previous release tag), with the
# DLL's PDB under symbols/, never to be published. Nothing it writes is
# committed; results/ is ignored. Last it gives the development client its
# own DLL back (the release build's Gradle run copied the release one).
param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?$')]
    [string]$Version,
    # A trial build from an untagged or modified tree; its notes say so.
    [switch]$Trial,
    # Package the jar a build with this version already made (tools/build.ps1
    # -Release with ORG_GRADLE_PROJECT_mod_version=<Version>+<minecraft_version>),
    # without building again.
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

function Fail([string]$Message) {
    Write-Host "RELEASE FAILED: $Message"
    exit 1
}

# 1. A clean tree at the release's tag.
$Tag = "v$Version"
$Dirty = @(git status --porcelain --untracked-files=no)
$Tagged = @(git tag --points-at HEAD) -contains $Tag
if (-not $Trial) {
    if ($Dirty.Count -gt 0) { Fail 'the working tree has uncommitted changes (or run with -Trial)' }
    if (-not $Tagged) { Fail "HEAD is not tagged $Tag (git tag -a $Tag -m '<notes>'), or run with -Trial" }
}

# 2. The versions.
$Properties = @{}
foreach ($Line in Get-Content (Join-Path $Root 'gradle.properties')) {
    if ($Line -match '^\s*([\w.]+)\s*=\s*(.*)$') { $Properties[$Matches[1]] = $Matches[2].Trim() }
}
$Minecraft = $Properties['minecraft_version']
if (-not $Minecraft) { Fail 'gradle.properties names no minecraft_version' }
$FullVersion = "$Version+$Minecraft"

# 3. The canonical build, with the release's version for Gradle (an
# ORG_GRADLE_PROJECT_ variable outranks gradle.properties).
if (-not $SkipBuild) {
    $env:ORG_GRADLE_PROJECT_mod_version = $FullVersion
    try {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'build.ps1') -Release
        $BuildExit = $LASTEXITCODE
    } finally {
        Remove-Item Env:ORG_GRADLE_PROJECT_mod_version -ErrorAction SilentlyContinue
    }
    if ($BuildExit -ne 0) { Fail "tools/build.ps1 exited $BuildExit" }
}

# 4. Every mixin against this Minecraft's jar, as Loom keeps it in the
# build's Gradle home.
. (Join-Path $PSScriptRoot 'build-env.ps1')
Initialize-Radser2BuildEnvironment | Out-Null
$MinecraftJar = Join-Path $env:GRADLE_USER_HOME (
    "caches\fabric-loom\minecraftMaven\net\minecraft\minecraft-merged-deobf\$Minecraft\minecraft-merged-deobf-$Minecraft.jar")
if (-not (Test-Path $MinecraftJar)) { Fail "no $MinecraftJar to check the mixins against" }
& python -I (Join-Path $PSScriptRoot 'mixin-check.py') $MinecraftJar | Select-Object -Last 1
if ($LASTEXITCODE -ne 0) { Fail 'the mixin check found a missing target' }

# 5. The DLL and the jar.
$Jar = Join-Path $Root "mod/build/libs/renderer-client-$FullVersion-fabric-$Minecraft-windows.jar"
if (-not (Test-Path $Jar)) { Fail "no jar at $Jar" }
$BuiltDll = Join-Path $Root 'native/build-release/Release/renderer_runtime.dll'
if (-not (Test-Path $BuiltDll)) { Fail "no DLL at $BuiltDll" }
# No path of the machine that built it (RADSER2_EMBED_DEV_SDK_PATHS=OFF and
# /PDBALTPATH), in either string encoding.
$DllBytes = [System.IO.File]::ReadAllBytes($BuiltDll)
$Narrow = [System.Text.Encoding]::ASCII.GetString($DllBytes)
$Wide = [System.Text.Encoding]::Unicode.GetString($DllBytes)
foreach ($Marker in @('.tmp/sdk', '.tmp\sdk', $Root, $Root.Replace('\', '/'))) {
    if ($Narrow.IndexOf($Marker, [StringComparison]::OrdinalIgnoreCase) -ge 0 -or
        $Wide.IndexOf($Marker, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
        Fail "the DLL names a path of this machine ($Marker)"
    }
}
Add-Type -AssemblyName System.IO.Compression, System.IO.Compression.FileSystem
$Archive = [System.IO.Compression.ZipFile]::OpenRead($Jar)
try {
    $Names = @($Archive.Entries | ForEach-Object { $_.FullName })
    foreach ($Required in @('fabric.mod.json', 'renderer_runtime.dll', 'LICENSE', 'THIRD_PARTY_NOTICES.md',
            'LICENSES/Apache-2.0.txt', 'LICENSES/NVIDIA-RTX-SDKs.txt', 'LICENSES/MIT-NVIDIA-Donut-NVRHI.txt',
            'LICENSES/MIT-NVIDIA-Streamline.txt')) {
        if ($Names -notcontains $Required) { Fail "the jar lacks $Required" }
    }
    $DevOnly = @($Names | Where-Object {
        $_ -like 'renderer/bridge/*' -or $_ -like 'renderer/client/bench/*' -or $_ -like 'renderer/mixin/*BenchMixin*.class'
    })
    if ($DevOnly.Count -gt 0) { Fail "the jar carries development classes: $($DevOnly[0])" }

    $Reader = New-Object System.IO.StreamReader($Archive.GetEntry('fabric.mod.json').Open())
    $ModJson = $Reader.ReadToEnd() | ConvertFrom-Json
    $Reader.Dispose()
    if ($ModJson.entrypoints.client -match 'renderer\.client\.bench') { Fail 'development client entrypoint in jar' }
    $Reader = New-Object System.IO.StreamReader($Archive.GetEntry('client.mixins.json').Open())
    try { $Mixins = $Reader.ReadToEnd() | ConvertFrom-Json } finally { $Reader.Dispose() }
    if ($Mixins.client -match 'BenchMixin$') { Fail 'development mixin in jar' }
    if ($ModJson.version -ne $FullVersion) { Fail "fabric.mod.json says $($ModJson.version), not $FullVersion" }

    # A player installs Fabric Loader and this jar alone: what the mod and
    # each jar nested in it depend on is nested too, or is the loader,
    # Minecraft or Java.
    $Present = @{ 'fabricloader' = $true; 'minecraft' = $true; 'java' = $true }
    $Needs = @(@($ModJson.depends.PSObject.Properties) | ForEach-Object { "$($ModJson.id) needs $($_.Name)" })
    foreach ($Entry in @($Archive.Entries | Where-Object { $_.FullName -like 'META-INF/jars/*.jar' })) {
        $Buffer = New-Object System.IO.MemoryStream
        $Stream = $Entry.Open()
        $Stream.CopyTo($Buffer)
        $Stream.Dispose()
        $Inner = New-Object System.IO.Compression.ZipArchive($Buffer)
        try {
            $InnerJson = $Inner.GetEntry('fabric.mod.json')
            if ($null -eq $InnerJson) { Fail "$($Entry.FullName) has no fabric.mod.json" }
            $Reader = New-Object System.IO.StreamReader($InnerJson.Open())
            $Nested = $Reader.ReadToEnd() | ConvertFrom-Json
            $Reader.Dispose()
        } finally {
            $Inner.Dispose()
        }
        $Present[$Nested.id] = $true
        foreach ($Provided in @($Nested.provides)) { if ($Provided) { $Present[$Provided] = $true } }
        if ($Nested.depends) {
            $Needs += @(@($Nested.depends.PSObject.Properties) | ForEach-Object { "$($Nested.id) needs $($_.Name)" })
        }
    }
    foreach ($Need in $Needs) {
        if (-not $Present.ContainsKey(($Need -split ' needs ')[1])) { Fail "the jar does not nest what $Need" }
    }

    $Sha = [System.Security.Cryptography.SHA256]::Create()
    $Stream = $Archive.GetEntry('renderer_runtime.dll').Open()
    $JarDll = -join ($Sha.ComputeHash($Stream) | ForEach-Object { $_.ToString('x2') })
    $Stream.Dispose()
    $Sha.Dispose()
    $BuiltDllHash = (Get-FileHash $BuiltDll -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($JarDll -ne $BuiltDllHash) { Fail 'the jar carries another DLL than the one just built' }
} finally {
    $Archive.Dispose()
}

# 6. The release's folder.
$Out = Join-Path $Root "results/release/$Version"
New-Item -ItemType Directory -Force $Out | Out-Null
$Pdb = Join-Path $Root 'native/build-release/Release/renderer_runtime.pdb'
if (Test-Path $Pdb) {
    New-Item -ItemType Directory -Force (Join-Path $Out 'symbols') | Out-Null
    Copy-Item -Force $Pdb (Join-Path $Out 'symbols')
}
$Published = Join-Path $Out "spectra-$FullVersion-windows.jar"
Copy-Item -Force $Jar $Published
$JarHash = (Get-FileHash $Published -Algorithm SHA256).Hash.ToLowerInvariant()
Set-Content -Encoding ascii (Join-Path $Out 'SHA256SUMS.txt') "$JarHash  $(Split-Path $Published -Leaf)"

# The previous release tag; Windows PowerShell 5.1 makes git's stderr an
# error under Stop, and the first release has none.
$ErrorActionPreference = 'Continue'
$Previous = git describe --tags --abbrev=0 --match 'v[0-9]*' 'HEAD^' 2>$null
$DescribeExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
$Range = if ($DescribeExit -eq 0 -and $Previous) { "$Previous..HEAD" } else { $null }
$Notes = New-Object System.Collections.Generic.List[string]
$Notes.Add("# Spectra $FullVersion")
$Notes.Add('')
$Notes.Add("For Minecraft $Minecraft with Fabric Loader $($Properties['loader_version']) or later, on Windows")
$Notes.Add('with an NVIDIA RTX GPU. Fabric API is not required: the modules the mod uses are inside it.')
$Notes.Add('')
if ($Tagged) {
    $Message = @(git tag -l --format='%(contents)' $Tag)
    foreach ($Line in $Message) { $Notes.Add($Line) }
} else {
    $Notes.Add("Trial build of $(git rev-parse --short HEAD)$(if ($Dirty.Count -gt 0) { ' with uncommitted changes' }); not a release.")
}
$Notes.Add('')
if ($Range) {
    $Notes.Add("## Changes ($Range)")
    $Notes.Add('')
    foreach ($Subject in @(git log --no-merges --format='- %s' $Range)) { $Notes.Add($Subject) }
    $Notes.Add('')
}
$Notes.Add("SHA-256 of $(Split-Path $Published -Leaf): $JarHash")
Set-Content -Encoding utf8 (Join-Path $Out 'release-notes.md') $Notes

# 7. The development client's own DLL back in its resources (the release
# build's Gradle run copied the release DLL there).
if (-not $SkipBuild) {
    $Gradle = Get-Radser2GradleCommand
    Invoke-Radser2Gradle -GradleCommand $Gradle -Arguments @(
        Get-Radser2GradleArguments -Tasks @(':mod:processResources') -OfflineIfReady)
    if ($LASTEXITCODE -ne 0) { Write-Host 'WARNING: the development client still has the release DLL' }
}

Write-Host "RELEASE $FullVersion ready in $Out"
Write-Host "  $(Split-Path $Published -Leaf)  $([math]::Round((Get-Item $Published).Length / 1MB, 1)) MB  sha256 $JarHash"
