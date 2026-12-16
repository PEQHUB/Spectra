[CmdletBinding(PositionalBinding = $false)]
param(
    # key=value pairs for MenuPreview: page=<id> | pages=a,b,... mouse=<x>,<y> scroll=<n> out=<png> size=<w>x<h> scale=<n> timing=1
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$View = @(),
    # Inputs shared by every checkout: classpath.txt (the mod's test runtime classpath),
    # spectra.json (settings), options.txt and background.png (a 4K screenshot).
    [string]$Shared = $env:RADSER2_MENU_PREVIEW
)

# Renders the Spectra menu offline, without the game or a GPU: this checkout's
# renderer.client.spectra sources, compiled when changed, drawn by
# MenuPreview (mod/src/test) into results/menu/.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Work = Join-Path $Root '.tmp\menu-preview'
if ([string]::IsNullOrWhiteSpace($Shared)) { $Shared = $Work }
$ClassPathFile = Join-Path $Shared 'classpath.txt'
if (-not (Test-Path -LiteralPath $ClassPathFile)) {
    throw "No $ClassPathFile. Write it once: the :mod test runtime classpath, joined with ';'."
}
$JavaHome = if ($env:RADSER2_JAVA_HOME) { $env:RADSER2_JAVA_HOME } else { 'C:\Program Files\Eclipse Adoptium\jdk-25.0.1.8-hotspot' }
$ClassPath = (Get-Content -LiteralPath $ClassPathFile -Raw).Trim()
$Classes = Join-Path $Work 'classes'
New-Item -ItemType Directory -Force -Path $Classes | Out-Null

$Sources = @(Get-ChildItem (Join-Path $Root 'mod\src\main\java\renderer\client\spectra') -Filter *.java) +
    @(Get-Item (Join-Path $Root 'mod\src\test\java\renderer\client\spectra\MenuPreview.java'))
$Stamp = Join-Path $Work 'compiled.stamp'
$Newest = ($Sources | Measure-Object -Property LastWriteTimeUtc -Maximum).Maximum
# Native tools write warnings to stderr; that is not a failure here, the exit code is.
$ErrorActionPreference = 'Continue'
if (-not (Test-Path -LiteralPath $Stamp) -or (Get-Item -LiteralPath $Stamp).LastWriteTimeUtc -lt $Newest) {
    & (Join-Path $JavaHome 'bin\javac.exe') -nowarn -XDsuppressNotes -encoding UTF-8 --release 25 -proc:none `
        -cp "$Classes;$ClassPath" -d $Classes @($Sources | ForEach-Object FullName) 2>&1 |
        ForEach-Object { "$_" } | Where-Object { $_ -notmatch 'Unsafe|^\s+\^|^\s+(private|Field|UNSAFE)|^\d+ warnings?$' }
    if ($LASTEXITCODE -ne 0) { throw 'Compile failed.' }
    Set-Content -LiteralPath $Stamp -Value $Newest.ToString('o')
}

$Arguments = @("root=$Root", "config=$(Join-Path $Shared 'spectra.json')", "bg=$(Join-Path $Shared 'background.png')") + $View
& (Join-Path $JavaHome 'bin\java.exe') --enable-native-access=ALL-UNNAMED --sun-misc-unsafe-memory-access=allow `
    -cp "$Classes;$ClassPath" renderer.client.spectra.MenuPreview @Arguments 2>&1 |
    ForEach-Object { "$_" } | Where-Object { $_ -match '^(menu |  \w|Exception|Caused by|\s+at )' }
if ($LASTEXITCODE -ne 0) { throw 'MenuPreview failed.' }
