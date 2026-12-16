param(
    [string]$Destination = ''
)

# Fetches NVIDIA's RTX Path Tracing (github.com/NVIDIA-RTX/RTXPT) at the pinned
# tag into the main checkout's .tmp/sdk/rtxpt, with the submodules the
# renderer builds from, each at the commit RTXPT pins. Nothing here is ever
# committed (GOAL.md, "Licence"). Run it again after changing the pin; it
# leaves a checkout that is already at the pinned commits alone.
#
# The checkout is shallow and sparse: no Assets, Support or Docs images.
# Skipped submodules: NVAPI and OMM (DX12 only on Vulkan builds), cxxopts and
# Donut's own (ShaderMake, imgui, glfw, stb, cgltf).

$ErrorActionPreference = 'Stop'

$RtxptUrl = 'https://github.com/NVIDIA-RTX/RTXPT.git'
$RtxptTag = 'v.1.9.0'
$RtxptCommit = '303b408ab81790a5051abd7573830b7a4112eb8e'
# Submodule path in RTXPT (or in the named parent), URL.
$Submodules = @(
    @{ Path = 'External/Donut'; Url = 'https://github.com/NVIDIA-RTX/Donut.git' },
    @{ Path = 'External/Donut/nvrhi'; Parent = 'External/Donut'; Entry = 'nvrhi'; Url = 'https://github.com/NVIDIA-RTX/NVRHI.git' },
    @{ Path = 'External/Rtxdi'; Url = 'https://github.com/NVIDIA-RTX/RTXDI-Library.git' },
    @{ Path = 'External/SHARC'; Url = 'https://github.com/NVIDIA-RTX/SHARC.git' },
    @{ Path = 'External/Rtxtf'; Url = 'https://github.com/NVIDIA-RTX/RTXTF-Library.git' },
    @{ Path = 'External/Nrd'; Url = 'https://github.com/NVIDIA-RTX/NRD.git' }
)

# Git reports progress on stderr, which Windows PowerShell turns into errors
# under 'Stop'; the exit code decides instead.
function Invoke-Git {
    param([string]$WorkingDirectory, [string[]]$Arguments, [switch]$AllowFailure)
    $Previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $Output = & git -C $WorkingDirectory @Arguments 2>&1
    } finally {
        $ErrorActionPreference = $Previous
    }
    if ($LASTEXITCODE -ne 0 -and -not $AllowFailure) {
        throw "git $($Arguments -join ' ') failed in ${WorkingDirectory}: $Output"
    }
    return $Output
}

function Get-HeadCommit {
    param([string]$Directory)
    if (-not (Test-Path -LiteralPath (Join-Path $Directory '.git'))) { return '' }
    $Head = Invoke-Git $Directory @('rev-parse', 'HEAD') -AllowFailure
    if ($LASTEXITCODE -ne 0) { return '' }
    return ([string]$Head).Trim()
}

# A shallow checkout of one commit; replaces whatever the directory held.
function Sync-Commit {
    param([string]$Directory, [string]$Url, [string]$Commit)
    if ((Get-HeadCommit $Directory) -eq $Commit) {
        Write-Host "Up to date: $Directory ($($Commit.Substring(0, 8)))"
        return
    }
    if (Test-Path -LiteralPath $Directory) {
        Remove-Item -LiteralPath $Directory -Recurse -Force
    }
    New-Item -ItemType Directory -Force -Path $Directory | Out-Null
    Invoke-Git $Directory @('init', '-q') | Out-Null
    Invoke-Git $Directory @('remote', 'add', 'origin', $Url) | Out-Null
    Invoke-Git $Directory @('fetch', '-q', '--depth', '1', 'origin', $Commit) | Out-Null
    Invoke-Git $Directory @('checkout', '-q', 'FETCH_HEAD') | Out-Null
    Write-Host "Fetched: $Directory ($($Commit.Substring(0, 8)))"
}

# The commit a gitlink in $Repo's HEAD tree pins.
function Get-Gitlink {
    param([string]$Repo, [string]$Entry)
    $Line = Invoke-Git $Repo @('ls-tree', 'HEAD', $Entry)
    $Fields = ([string]$Line) -split '\s+'
    if ($Fields.Count -lt 3 -or $Fields[1] -ne 'commit') {
        throw "$Entry is not a submodule of $Repo"
    }
    return $Fields[2]
}

if ([string]::IsNullOrWhiteSpace($Destination)) {
    $CommonDir = ([string](Invoke-Git $PSScriptRoot @('rev-parse', '--path-format=absolute', '--git-common-dir'))).Trim()
    $Destination = Join-Path (Split-Path -Parent $CommonDir) '.tmp\sdk\rtxpt'
}
$Destination = [System.IO.Path]::GetFullPath($Destination)

if ((Get-HeadCommit $Destination) -ne $RtxptCommit) {
    if (Test-Path -LiteralPath $Destination) {
        Remove-Item -LiteralPath $Destination -Recurse -Force
    }
    $Parent = Split-Path -Parent $Destination
    New-Item -ItemType Directory -Force -Path $Parent | Out-Null
    Invoke-Git $Parent @('clone', '-q', '--depth', '1', '--branch', $RtxptTag, '--filter=blob:none',
        '--no-checkout', $RtxptUrl, $Destination) | Out-Null
    Invoke-Git $Destination @('sparse-checkout', 'set', '--no-cone', '/*', '!/Assets/', '!/Support/', '!/Docs/*.png') | Out-Null
    Invoke-Git $Destination @('checkout', '-q', $RtxptCommit) | Out-Null
    Write-Host "Fetched: $Destination ($RtxptTag)"
} else {
    Write-Host "Up to date: $Destination ($RtxptTag)"
}
if ((Get-HeadCommit $Destination) -ne $RtxptCommit) {
    throw "$Destination is not at $RtxptTag ($RtxptCommit)."
}

foreach ($Module in $Submodules) {
    $Repo = $Destination
    $Entry = $Module.Path
    if ($Module.ContainsKey('Parent')) {
        $Repo = Join-Path $Destination $Module.Parent
        $Entry = $Module.Entry
    }
    $Commit = Get-Gitlink $Repo $Entry
    Sync-Commit (Join-Path $Destination $Module.Path) $Module.Url $Commit
}
