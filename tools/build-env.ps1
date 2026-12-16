$ErrorActionPreference = 'Stop'

$script:Radser2ToolsRoot = $PSScriptRoot
$script:Radser2RepoRoot = Split-Path -Parent $script:Radser2ToolsRoot
# The native build tree: native\build, or native\<RADSER2_NATIVE_BUILD> (tools/build.ps1
# -Release builds in its own tree, without the developer's SDK paths).
$script:Radser2NativeBuild = Join-Path $script:Radser2RepoRoot ('native\' + $(
    if ([string]::IsNullOrWhiteSpace($env:RADSER2_NATIVE_BUILD)) { 'build' } else { $env:RADSER2_NATIVE_BUILD }))
$script:Radser2StableBuildTemp = $null
$script:Radser2StableGradleUserHome = $null

function Normalize-Radser2ProcessPathEnvironment {
    $PathValue = [System.Environment]::GetEnvironmentVariable('Path', 'Process')
    if ([string]::IsNullOrWhiteSpace($PathValue)) {
        $PathValue = [System.Environment]::GetEnvironmentVariable('PATH', 'Process')
    }
    if (-not [string]::IsNullOrWhiteSpace($PathValue)) {
        [System.Environment]::SetEnvironmentVariable('PATH', $null, 'Process')
        [System.Environment]::SetEnvironmentVariable('Path', $PathValue, 'Process')
    }
}

function Get-Radser2JavaRuntimeSelection {
    # One JDK 25 serves Gradle, the dev client and the native JNI build.
    $JavaHome = $env:RADSER2_JAVA_HOME
    if ([string]::IsNullOrWhiteSpace($JavaHome)) {
        $JavaHome = 'C:\Program Files\Eclipse Adoptium\jdk-25.0.1.8-hotspot'
    }
    $JavaExecutable = Join-Path $JavaHome 'bin\java.exe'
    if (-not (Test-Path -LiteralPath $JavaExecutable -PathType Leaf)) {
        throw "Java 25 JDK not found at $JavaHome. Install one or set RADSER2_JAVA_HOME."
    }

    $JavaVersionCommand = '"' + $JavaExecutable + '" -version 2>&1'
    $VersionText = (@(& cmd.exe /d /c $JavaVersionCommand) | ForEach-Object { [string]$_ }) -join [Environment]::NewLine
    $VersionMatch = [regex]::Match($VersionText, 'version\s+"(?<version>[^"]+)"')
    if ($LASTEXITCODE -ne 0 -or -not $VersionMatch.Success) {
        throw "Could not read the Java version from $JavaExecutable. Output: $VersionText"
    }
    $Version = $VersionMatch.Groups['version'].Value
    if ($Version -notmatch '^25(\.|$)') {
        throw "RADSER2 needs Java 25; $JavaExecutable reports $Version."
    }

    return [pscustomobject]@{
        javaHome = [System.IO.Path]::GetFullPath($JavaHome)
        javaExecutable = [System.IO.Path]::GetFullPath($JavaExecutable)
        version = $Version
    }
}

function Get-Radser2NativeJniToolchain {
    param([Parameter(Mandatory = $true)][string]$JavaHome)

    $JdkHome = [System.IO.Path]::GetFullPath($JavaHome)
    $JniInclude = Join-Path $JdkHome 'include'
    $JniIncludeWin32 = Join-Path $JniInclude 'win32'
    $JawtLibrary = Join-Path $JdkHome 'lib\jawt.lib'
    $JvmLibrary = Join-Path $JdkHome 'lib\jvm.lib'
    foreach ($Required in @((Join-Path $JniInclude 'jni.h'), (Join-Path $JniIncludeWin32 'jni_md.h'), $JawtLibrary, $JvmLibrary)) {
        if (-not (Test-Path -LiteralPath $Required -PathType Leaf)) {
            throw "Native JNI toolchain is incomplete: $Required is missing. JAVA_HOME must be a full JDK 25."
        }
    }
    return [pscustomobject]@{
        home = $JdkHome
        selection = 'java-home'
        includePath = $JniInclude
        includePath2 = $JniIncludeWin32
        awtLibrary = $JawtLibrary
        jvmLibrary = $JvmLibrary
    }
}

function Initialize-Radser2BuildEnvironment {
    Normalize-Radser2ProcessPathEnvironment

    $JavaRuntime = Get-Radser2JavaRuntimeSelection
    $JavaHome = [string]$JavaRuntime.javaHome
    $NativeJni = Get-Radser2NativeJniToolchain -JavaHome $JavaHome

    $env:JAVA_HOME = $JavaHome
    $JavaBin = Join-Path $JavaHome 'bin'
    if ($env:Path -notlike "$JavaBin*") {
        $env:Path = $JavaBin + ';' + $env:Path
    }
    Normalize-Radser2ProcessPathEnvironment

    $BuildTemp = $env:RADSER2_BUILD_TEMP
    if ([string]::IsNullOrWhiteSpace($BuildTemp)) {
        $BuildTemp = Join-Path $script:Radser2RepoRoot '.tmp\build-temp'
    }
    $BuildTemp = [System.IO.Path]::GetFullPath($BuildTemp)
    New-Item -ItemType Directory -Force -Path $BuildTemp | Out-Null
    $env:TEMP = $BuildTemp
    $env:TMP = $BuildTemp
    $script:Radser2StableBuildTemp = $BuildTemp

    $GradleUserHome = $env:RADSER2_GRADLE_USER_HOME
    if ([string]::IsNullOrWhiteSpace($GradleUserHome)) {
        $GradleUserHome = Join-Path $script:Radser2RepoRoot '.tmp\gradle-home'
    }
    $GradleUserHome = [System.IO.Path]::GetFullPath($GradleUserHome)
    New-Item -ItemType Directory -Force -Path $GradleUserHome | Out-Null
    $env:GRADLE_USER_HOME = $GradleUserHome
    $script:Radser2StableGradleUserHome = $GradleUserHome

    return [pscustomobject]@{
        Root = $script:Radser2RepoRoot
        NativeBuild = $script:Radser2NativeBuild
        JavaHome = $JavaHome
        JavaExecutable = [string]$JavaRuntime.javaExecutable
        JavaVersion = [string]$JavaRuntime.version
        NativeJniHome = [string]$NativeJni.home
        BuildTemp = $BuildTemp
        GradleUserHome = $GradleUserHome
    }
}

function Get-Radser2RepoRoot {
    return $script:Radser2RepoRoot
}

function Get-Radser2NativeBuildDir {
    return $script:Radser2NativeBuild
}

function Get-Radser2BuildTemp {
    if ([string]::IsNullOrWhiteSpace($script:Radser2StableBuildTemp)) {
        Initialize-Radser2BuildEnvironment | Out-Null
    }
    return $script:Radser2StableBuildTemp
}

function Get-GradleUserHome {
    $GradleUserHome = $env:GRADLE_USER_HOME
    if ([string]::IsNullOrWhiteSpace($GradleUserHome)) {
        $GradleUserHome = Join-Path $env:USERPROFILE '.gradle'
    }
    return $GradleUserHome
}

function Get-GradleCacheSearchHomes {
    $Homes = New-Object System.Collections.Generic.List[string]
    $Primary = Get-GradleUserHome
    if (-not [string]::IsNullOrWhiteSpace($Primary)) {
        $Homes.Add($Primary)
    }
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        $Homes.Add((Join-Path $env:USERPROFILE '.gradle'))
    }

    $Seen = New-Object System.Collections.Generic.HashSet[string]([System.StringComparer]::OrdinalIgnoreCase)
    $Result = New-Object System.Collections.Generic.List[string]
    foreach ($CandidateHome in $Homes) {
        if ([string]::IsNullOrWhiteSpace($CandidateHome)) {
            continue
        }
        $FullHome = [System.IO.Path]::GetFullPath($CandidateHome)
        if ($Seen.Add($FullHome)) {
            $Result.Add($FullHome)
        }
    }
    return $Result.ToArray()
}

function Get-GradlePropertyValue {
    param([Parameter(Mandatory = $true)][string]$Name)

    $PropertiesPath = Join-Path $script:Radser2RepoRoot 'gradle.properties'
    if (-not (Test-Path -LiteralPath $PropertiesPath)) {
        return $null
    }

    $Line = Get-Content -LiteralPath $PropertiesPath |
        Where-Object { $_ -match "^\s*$([regex]::Escape($Name))\s*=" } |
        Select-Object -First 1
    if ([string]::IsNullOrWhiteSpace($Line)) {
        return $null
    }

    return ($Line -replace "^\s*$([regex]::Escape($Name))\s*=", '').Trim()
}

function Find-GradleModuleArtifact {
    param(
        [Parameter(Mandatory = $true)][string]$Group,
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$Version,
        [Parameter(Mandatory = $true)][string]$Extension,
        [string]$Classifier = ''
    )

    $ArtifactName = "$Name-$Version.$Extension"
    if (-not [string]::IsNullOrWhiteSpace($Classifier)) {
        $ArtifactName = "$Name-$Version-$Classifier.$Extension"
    }

    foreach ($GradleUserHome in Get-GradleCacheSearchHomes) {
        $ModuleRoot = Join-Path $GradleUserHome "caches\modules-2\files-2.1\$Group\$Name\$Version"
        if (-not (Test-Path -LiteralPath $ModuleRoot)) {
            continue
        }

        $Artifact = Get-ChildItem -LiteralPath $ModuleRoot -Recurse -File -Filter $ArtifactName -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if ($null -ne $Artifact) {
            return $Artifact
        }
    }

    return $null
}

function ConvertTo-MavenGroupPath {
    param([Parameter(Mandatory = $true)][string]$Group)
    return $Group.Replace('.', [System.IO.Path]::DirectorySeparatorChar)
}

function Write-LocalMavenArtifact {
    param(
        [Parameter(Mandatory = $true)][string]$LocalRepo,
        [Parameter(Mandatory = $true)][string]$Group,
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$Version,
        [string]$Classifier = '',
        [array]$Dependencies = @()
    )

    $Jar = Find-GradleModuleArtifact -Group $Group -Name $Name -Version $Version -Extension 'jar' -Classifier $Classifier
    if ($null -eq $Jar) {
        $Coordinate = "$Group`:$Name`:$Version"
        if (-not [string]::IsNullOrWhiteSpace($Classifier)) {
            $Coordinate = "$Coordinate`:$Classifier"
        }
        Write-Host "Cached artifact $Coordinate was not found. Gradle repositories must resolve it."
        return $false
    }

    $ArtifactDir = Join-Path $LocalRepo (Join-Path (ConvertTo-MavenGroupPath $Group) "$Name\$Version")
    New-Item -ItemType Directory -Force -Path $ArtifactDir | Out-Null
    $JarName = "$Name-$Version.jar"
    if (-not [string]::IsNullOrWhiteSpace($Classifier)) {
        $JarName = "$Name-$Version-$Classifier.jar"
    }
    Copy-Item -LiteralPath $Jar.FullName -Destination (Join-Path $ArtifactDir $JarName) -Force

    $PomPath = Join-Path $ArtifactDir "$Name-$Version.pom"
    $DependencyBlock = ''
    $DependencyList = @($Dependencies)
    if ($DependencyList.Count -gt 0) {
        $DependencyXml = ($DependencyList | ForEach-Object {
            $ScopeXml = ''
            if (-not [string]::IsNullOrWhiteSpace($_.Scope)) {
                $ScopeXml = "<scope>$($_.Scope)</scope>"
            }
            "    <dependency><groupId>$($_.Group)</groupId><artifactId>$($_.Name)</artifactId><version>$($_.Version)</version>$ScopeXml</dependency>"
        }) -join [Environment]::NewLine
        $DependencyBlock = @"
  <dependencies>
$DependencyXml
  </dependencies>
"@
    }
    @"
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
  <modelVersion>4.0.0</modelVersion>
  <groupId>$Group</groupId>
  <artifactId>$Name</artifactId>
  <version>$Version</version>
$DependencyBlock
</project>
"@ | Set-Content -LiteralPath $PomPath -Encoding UTF8

    return $true
}

function Read-CachedPomDependencies {
    param(
        [Parameter(Mandatory = $true)][string]$Group,
        [Parameter(Mandatory = $true)][string]$Name,
        [Parameter(Mandatory = $true)][string]$Version
    )

    $Pom = Find-GradleModuleArtifact -Group $Group -Name $Name -Version $Version -Extension 'pom'
    if ($null -eq $Pom) {
        return @()
    }

    [xml]$PomXml = Get-Content -LiteralPath $Pom.FullName -Raw
    $Dependencies = @()
    foreach ($Dependency in $PomXml.project.dependencies.dependency) {
        $DependencyGroup = ([string]$Dependency.groupId).Trim()
        $DependencyName = ([string]$Dependency.artifactId).Trim()
        $DependencyVersion = ([string]$Dependency.version).Trim()
        if ([string]::IsNullOrWhiteSpace($DependencyGroup) -or
            [string]::IsNullOrWhiteSpace($DependencyName) -or
            [string]::IsNullOrWhiteSpace($DependencyVersion)) {
            continue
        }

        $Dependencies += @{
            Group = $DependencyGroup
            Name = $DependencyName
            Version = $DependencyVersion
            Classifier = ''
            Scope = ([string]$Dependency.scope).Trim()
        }
    }
    return $Dependencies
}

function Copy-DirectoryContents {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination
    )

    if (-not (Test-Path -LiteralPath $Source)) {
        return
    }

    New-Item -ItemType Directory -Force -Path $Destination | Out-Null
    Get-ChildItem -LiteralPath $Source -Force | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $Destination -Recurse -Force
    }
}

function Sync-WorkspaceFabricLoomCache {
    $MinecraftVersion = Get-GradlePropertyValue 'minecraft_version'
    if ([string]::IsNullOrWhiteSpace($MinecraftVersion)) {
        return
    }

    $TargetCache = Join-Path (Get-GradleUserHome) 'caches\fabric-loom'
    $TargetVersionDir = Join-Path $TargetCache $MinecraftVersion
    $TargetInfo = Join-Path $TargetVersionDir 'mojang_minecraft_info.json'
    $TargetMergedJar = Join-Path $TargetVersionDir 'minecraft-merged.jar'
    $TargetManifest = Join-Path $TargetCache 'mojang_versions_manifest.json'
    if ((Test-Path -LiteralPath $TargetInfo) -and
        (Test-Path -LiteralPath $TargetMergedJar) -and
        (Test-Path -LiteralPath $TargetManifest)) {
        return
    }

    foreach ($GradleHome in Get-GradleCacheSearchHomes) {
        $SourceCache = Join-Path $GradleHome 'caches\fabric-loom'
        $SourceVersionDir = Join-Path $SourceCache $MinecraftVersion
        if ($SourceVersionDir -ieq $TargetVersionDir) {
            continue
        }
        if ((Test-Path -LiteralPath (Join-Path $SourceVersionDir 'mojang_minecraft_info.json')) -and
            (Test-Path -LiteralPath (Join-Path $SourceVersionDir 'minecraft-merged.jar')) -and
            (Test-Path -LiteralPath (Join-Path $SourceCache 'mojang_versions_manifest.json'))) {
            New-Item -ItemType Directory -Force -Path $TargetCache | Out-Null
            Copy-Item -LiteralPath (Join-Path $SourceCache 'mojang_versions_manifest.json') -Destination $TargetManifest -Force
            Copy-DirectoryContents -Source $SourceVersionDir -Destination $TargetVersionDir
            return
        }
    }
}

function Test-MinecraftLibraryAllowedOnWindows {
    param($Rules)

    if ($null -eq $Rules) {
        return $true
    }

    $SawRule = $false
    $Allowed = $false
    foreach ($Rule in @($Rules)) {
        $SawRule = $true
        $Matches = $true
        if ($null -ne $Rule.os -and
            $null -ne $Rule.os.name -and
            ([string]$Rule.os.name) -ne 'windows') {
            $Matches = $false
        }
        if (-not $Matches) {
            continue
        }

        if (([string]$Rule.action) -eq 'allow') {
            $Allowed = $true
        } elseif (([string]$Rule.action) -eq 'disallow') {
            $Allowed = $false
        }
    }

    if (-not $SawRule) {
        return $true
    }
    return $Allowed
}

function Read-MinecraftLibraryDependencies {
    $MinecraftVersion = Get-GradlePropertyValue 'minecraft_version'
    if ([string]::IsNullOrWhiteSpace($MinecraftVersion)) {
        return @()
    }

    $InfoPath = $null
    foreach ($GradleHome in Get-GradleCacheSearchHomes) {
        $Candidate = Join-Path $GradleHome "caches\fabric-loom\$MinecraftVersion\mojang_minecraft_info.json"
        if (Test-Path -LiteralPath $Candidate) {
            $InfoPath = $Candidate
            break
        }
    }
    if ([string]::IsNullOrWhiteSpace($InfoPath)) {
        return @()
    }

    $Info = Get-Content -LiteralPath $InfoPath -Raw | ConvertFrom-Json
    $Dependencies = @()
    foreach ($Library in $Info.libraries) {
        if (-not (Test-MinecraftLibraryAllowedOnWindows $Library.rules)) {
            continue
        }

        $Parts = ([string]$Library.name).Split(':')
        if ($Parts.Count -lt 3) {
            continue
        }

        $Classifier = ''
        if ($Parts.Count -ge 4) {
            $Classifier = $Parts[3]
        }
        $Dependencies += @{
            Group = $Parts[0]
            Name = $Parts[1]
            Version = $Parts[2]
            Classifier = $Classifier
            Scope = ''
        }
    }
    return $Dependencies
}

function Initialize-LocalFabricLoomPluginRepo {
    $LoomVersion = Get-GradlePropertyValue 'loom_version'
    if ([string]::IsNullOrWhiteSpace($LoomVersion)) {
        return
    }

    $LoomJar = Find-GradleModuleArtifact -Group 'net.fabricmc' -Name 'fabric-loom' -Version $LoomVersion -Extension 'jar'
    if ($null -eq $LoomJar) {
        return
    }

    if ($LoomVersion -ne '1.16.3') {
        Write-Host "Cached Fabric Loom $LoomVersion was found, but the local offline POM generator only knows 1.16.3. Falling back to Gradle repositories."
        return
    }

    $LocalRepo = Join-Path $script:Radser2RepoRoot '.tmp\gradle-local-maven'
    $ArtifactDir = Join-Path $LocalRepo (Join-Path (ConvertTo-MavenGroupPath 'net.fabricmc') "fabric-loom\$LoomVersion")
    New-Item -ItemType Directory -Force -Path $ArtifactDir | Out-Null

    Copy-Item -LiteralPath $LoomJar.FullName -Destination (Join-Path $ArtifactDir "fabric-loom-$LoomVersion.jar") -Force

    $LoomDependencies = @(
        @{ Group = 'com.google.code.gson'; Name = 'gson'; Version = '2.10.1' },
        @{ Group = 'org.ow2.asm'; Name = 'asm'; Version = '9.9' },
        @{ Group = 'org.ow2.asm'; Name = 'asm-analysis'; Version = '9.9' },
        @{ Group = 'org.ow2.asm'; Name = 'asm-commons'; Version = '9.9' },
        @{ Group = 'org.ow2.asm'; Name = 'asm-tree'; Version = '9.9' },
        @{ Group = 'org.ow2.asm'; Name = 'asm-util'; Version = '9.9' },
        @{ Group = 'net.fabricmc'; Name = 'stitch'; Version = '0.6.2' },
        @{ Group = 'net.fabricmc'; Name = 'tiny-remapper'; Version = '0.13.0' },
        @{ Group = 'net.fabricmc'; Name = 'class-tweaker'; Version = '0.3.0-beta.2' },
        @{ Group = 'net.fabricmc'; Name = 'mapping-io'; Version = '0.8.0' },
        @{ Group = 'net.fabricmc'; Name = 'lorenz-tiny'; Version = '4.0.2' },
        @{ Group = 'net.fabricmc'; Name = 'fabric-loom-native'; Version = '0.2.0' },
        @{ Group = 'net.fabricmc'; Name = 'mercury'; Version = '0.4.3' },
        @{ Group = 'net.fabricmc'; Name = 'mercurymixin'; Version = '0.2.2' },
        @{ Group = 'net.fabricmc.unpick'; Name = 'unpick'; Version = '3.0.0-beta.13' },
        @{ Group = 'net.fabricmc.unpick'; Name = 'unpick-format-utils'; Version = '3.0.0-beta.13' },
        @{ Group = 'org.jetbrains.kotlin'; Name = 'kotlin-metadata-jvm'; Version = '2.3.0' }
    )
    foreach ($Dependency in $LoomDependencies) {
        Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group $Dependency.Group -Name $Dependency.Name -Version $Dependency.Version | Out-Null
    }

    $LoaderVersion = Get-GradlePropertyValue 'loader_version'
    if (-not [string]::IsNullOrWhiteSpace($LoaderVersion)) {
        Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group 'net.fabricmc' -Name 'fabric-loader' -Version $LoaderVersion | Out-Null
    }
    Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group 'net.fabricmc' -Name 'sponge-mixin' -Version '0.17.2+mixin.0.8.7' | Out-Null
    Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group 'io.github.llamalad7' -Name 'mixinextras-fabric' -Version '0.5.4' | Out-Null
    Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group 'net.fabricmc' -Name 'dev-launch-injector' -Version '0.2.1+build.8' | Out-Null
    Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group 'net.fabricmc' -Name 'fabric-log4j-util' -Version '1.0.2' | Out-Null
    Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group 'org.jetbrains' -Name 'annotations' -Version '26.0.2' | Out-Null
    foreach ($Dependency in Read-MinecraftLibraryDependencies) {
        Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group $Dependency.Group -Name $Dependency.Name -Version $Dependency.Version -Classifier $Dependency.Classifier | Out-Null
    }

    $FabricVersion = Get-GradlePropertyValue 'fabric_version'
    if (-not [string]::IsNullOrWhiteSpace($FabricVersion)) {
        $FabricApiDependencies = Read-CachedPomDependencies -Group 'net.fabricmc.fabric-api' -Name 'fabric-api' -Version $FabricVersion
        $AvailableFabricApiDependencies = @()
        foreach ($Dependency in $FabricApiDependencies) {
            if ($null -ne (Find-GradleModuleArtifact -Group $Dependency.Group -Name $Dependency.Name -Version $Dependency.Version -Extension 'jar')) {
                $AvailableFabricApiDependencies += $Dependency
            } else {
                Write-Host "Skipping offline Fabric API dependency $($Dependency.Group)`:$($Dependency.Name)`:$($Dependency.Version) because no cached jar was found."
            }
        }

        Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group 'net.fabricmc.fabric-api' -Name 'fabric-api' -Version $FabricVersion -Dependencies $AvailableFabricApiDependencies | Out-Null
        foreach ($Dependency in $AvailableFabricApiDependencies) {
            Write-LocalMavenArtifact -LocalRepo $LocalRepo -Group $Dependency.Group -Name $Dependency.Name -Version $Dependency.Version | Out-Null
        }
    }

    $DependencyXml = ($LoomDependencies | ForEach-Object {
        "    <dependency><groupId>$($_.Group)</groupId><artifactId>$($_.Name)</artifactId><version>$($_.Version)</version></dependency>"
    }) -join [Environment]::NewLine
    $PomPath = Join-Path $ArtifactDir "fabric-loom-$LoomVersion.pom"
    @"
<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
  <modelVersion>4.0.0</modelVersion>
  <groupId>net.fabricmc</groupId>
  <artifactId>fabric-loom</artifactId>
  <version>$LoomVersion</version>
  <dependencies>
$DependencyXml
  </dependencies>
</project>
"@ | Set-Content -LiteralPath $PomPath -Encoding UTF8
}

function Initialize-Radser2GradleLocalRepository {
    Sync-WorkspaceFabricLoomCache
    Initialize-LocalFabricLoomPluginRepo
}

function Get-Radser2GradleCommand {
    $Wrapper = Join-Path $script:Radser2RepoRoot 'gradlew.bat'
    $WrapperProperties = Join-Path $script:Radser2RepoRoot 'gradle\wrapper\gradle-wrapper.properties'
    if (-not (Test-Path -LiteralPath $WrapperProperties)) {
        return $Wrapper
    }

    $DistributionLine = Get-Content -LiteralPath $WrapperProperties |
        Where-Object { $_ -like 'distributionUrl=*' } |
        Select-Object -First 1
    if ([string]::IsNullOrWhiteSpace($DistributionLine)) {
        return $Wrapper
    }

    $DistributionUrl = ($DistributionLine -replace '^distributionUrl=', '') -replace '\\:', ':'
    $DistributionZip = Split-Path -Leaf $DistributionUrl
    $DistributionName = [System.IO.Path]::GetFileNameWithoutExtension($DistributionZip)
    if ([string]::IsNullOrWhiteSpace($DistributionName)) {
        return $Wrapper
    }

    foreach ($GradleUserHome in Get-GradleCacheSearchHomes) {
        $CacheRoot = Join-Path $GradleUserHome "wrapper\dists\$DistributionName"
        if (-not (Test-Path -LiteralPath $CacheRoot)) {
            continue
        }

        $Cached = Get-ChildItem -LiteralPath $CacheRoot -Recurse -Filter 'gradle.bat' -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -like '*\bin\gradle.bat' } |
            Select-Object -First 1
        if ($null -ne $Cached) {
            return $Cached.FullName
        }
    }
    return $Wrapper
}

function Test-Radser2GradleOfflineReady {
    $ConfiguredLoomVersion = Get-GradlePropertyValue 'loom_version'
    $ConfiguredMinecraftVersion = Get-GradlePropertyValue 'minecraft_version'
    $LocalLoomPom = Join-Path $script:Radser2RepoRoot ".tmp\gradle-local-maven\net\fabricmc\fabric-loom\$ConfiguredLoomVersion\fabric-loom-$ConfiguredLoomVersion.pom"
    $WorkspaceMinecraftInfo = Join-Path (Get-GradleUserHome) "caches\fabric-loom\$ConfiguredMinecraftVersion\mojang_minecraft_info.json"
    return (Test-Path -LiteralPath $LocalLoomPom) -and (Test-Path -LiteralPath $WorkspaceMinecraftInfo)
}

function Expand-Radser2ListArgument {
    param([string[]]$Values)

    $Expanded = @()
    foreach ($Value in $Values) {
        if ([string]::IsNullOrWhiteSpace($Value)) {
            continue
        }
        foreach ($Part in ([string]$Value -split '[,\s]+')) {
            $Trimmed = $Part.Trim()
            if (-not [string]::IsNullOrWhiteSpace($Trimmed)) {
                $Expanded += $Trimmed
            }
        }
    }
    return $Expanded
}

function Get-Radser2GradleArguments {
    param(
        [string[]]$Tasks = @('clean', 'build'),
        [switch]$OfflineIfReady,
        [switch]$ForceOffline,
        [switch]$Daemon,
        [switch]$NoDaemon
    )

    $Arguments = @()
    if ($ForceOffline -or ($OfflineIfReady -and (Test-Radser2GradleOfflineReady))) {
        $Arguments += '--offline'
    }
    if ($Daemon) {
        $Arguments += '--daemon'
    } elseif ($NoDaemon) {
        $Arguments += '--no-daemon'
    }
    $Arguments += $Tasks
    return $Arguments
}

function ConvertTo-CmdArgumentString {
    param([string[]]$Arguments)

    return (($Arguments | ForEach-Object {
        $Argument = [string]$_
        if ($Argument -match '[\s"]') {
            '"' + ($Argument -replace '"', '\"') + '"'
        } else {
            $Argument
        }
    }) -join ' ')
}

function Invoke-Radser2Gradle {
    param(
        [Parameter(Mandatory = $true)][string]$GradleCommand,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    $BuildTemp = Get-Radser2BuildTemp
    $GradleArgumentString = ConvertTo-CmdArgumentString $Arguments
    $GradleCmd = @(
        "set ""JAVA_HOME=$env:JAVA_HOME""",
        "set ""PATH=$env:JAVA_HOME\bin;%PATH%""",
        "set ""TEMP=$BuildTemp""",
        "set ""TMP=$BuildTemp""",
        "cd /d ""$script:Radser2RepoRoot""",
        """$GradleCommand"" $GradleArgumentString 2>&1 & if errorlevel 1 (exit /b 1) else (exit /b 0)"
    ) -join '&& '
    cmd.exe /c $GradleCmd
}

function Start-Radser2Gradle {
    param(
        [Parameter(Mandatory = $true)][string]$GradleCommand,
        [Parameter(Mandatory = $true)][string[]]$Arguments
    )

    $BuildTemp = Get-Radser2BuildTemp
    New-Item -ItemType Directory -Force -Path $BuildTemp | Out-Null
    $GradleArgumentString = ConvertTo-CmdArgumentString $Arguments
    $logPath = Join-Path $BuildTemp ("fabric-gradle-{0}.log" -f [guid]::NewGuid().ToString('N'))
    $GradleCmd = @(
        "set ""JAVA_HOME=$env:JAVA_HOME""",
        "set ""PATH=$env:JAVA_HOME\bin;%PATH%""",
        "set ""TEMP=$BuildTemp""",
        "set ""TMP=$BuildTemp""",
        "cd /d ""$script:Radser2RepoRoot""",
        """$GradleCommand"" $GradleArgumentString > ""$logPath"" 2>&1 & if errorlevel 1 (exit /b 1) else (exit /b 0)"
    ) -join '&& '
    $process = Start-Process `
        -FilePath 'cmd.exe' `
        -ArgumentList @('/d', '/s', '/c', $GradleCmd) `
        -WorkingDirectory $script:Radser2RepoRoot `
        -WindowStyle Hidden `
        -PassThru
    return [pscustomobject]@{
        process = $process
        logPath = $logPath
        command = $GradleCmd
    }
}

function Get-Radser2CMakeCommand {
    $CMake = 'C:\Program Files\CMake\bin\cmake.exe'
    if (-not (Test-Path -LiteralPath $CMake)) {
        $CMake = 'cmake'
    }
    return $CMake
}

function Get-Radser2CTestCommand {
    $CMake = Get-Radser2CMakeCommand
    if (Test-Path -LiteralPath $CMake) {
        $CTestCandidate = Join-Path (Split-Path -Parent $CMake) 'ctest.exe'
        if (Test-Path -LiteralPath $CTestCandidate) {
            return $CTestCandidate
        }
    }
    return 'ctest'
}

function Get-Radser2MSBuildCommand {
    $VsWhere = 'C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe'
    if (Test-Path -LiteralPath $VsWhere) {
        $Candidates = & $VsWhere -latest -products * -requires Microsoft.Component.MSBuild -find 'MSBuild\**\Bin\MSBuild.exe' 2>$null
        foreach ($Candidate in @($Candidates)) {
            if (-not [string]::IsNullOrWhiteSpace($Candidate) -and (Test-Path -LiteralPath $Candidate)) {
                return $Candidate
            }
        }
    }

    $KnownCandidates = @(
        'C:\BuildTools\MSBuild\Current\Bin\MSBuild.exe',
        'C:\Program Files\Microsoft Visual Studio\2022\BuildTools\MSBuild\Current\Bin\MSBuild.exe',
        'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\MSBuild\Current\Bin\MSBuild.exe',
        'C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\MSBuild.exe',
        'C:\Program Files\Microsoft Visual Studio\2022\Professional\MSBuild\Current\Bin\MSBuild.exe',
        'C:\Program Files\Microsoft Visual Studio\2022\Enterprise\MSBuild\Current\Bin\MSBuild.exe'
    )
    foreach ($Candidate in $KnownCandidates) {
        if (Test-Path -LiteralPath $Candidate) {
            return $Candidate
        }
    }

    $Command = Get-Command MSBuild.exe -ErrorAction SilentlyContinue
    if ($null -ne $Command -and -not [string]::IsNullOrWhiteSpace($Command.Source)) {
        return $Command.Source
    }
    return $null
}

function Get-Radser2NativeSolutionPath {
    return Join-Path $script:Radser2NativeBuild 'renderer_native.sln'
}

function New-Radser2NativeBuildPlan {
    param(
        [string]$Backend,
        [bool]$DirectMSBuildBatchEligible,
        [string]$Reason,
        [string[]]$Targets = @()
    )

    return [pscustomobject]@{
        backend = $Backend
        directMSBuildBatchEligible = $DirectMSBuildBatchEligible
        reason = $Reason
        targets = @($Targets)
    }
}

function Get-Radser2NativeBuildPlan {
    param([string[]]$Targets = @())

    $ExpandedTargets = @(Expand-Radser2ListArgument $Targets)
    if ($ExpandedTargets.Count -eq 0) {
        return New-Radser2NativeBuildPlan `
            -Backend 'none' `
            -DirectMSBuildBatchEligible $false `
            -Reason 'No native targets requested.' `
            -Targets @()
    }

    $Solution = Get-Radser2NativeSolutionPath
    if (-not (Test-Path -LiteralPath $Solution)) {
        return New-Radser2NativeBuildPlan `
            -Backend 'cmake-build' `
            -DirectMSBuildBatchEligible $false `
            -Reason 'Generated Visual Studio solution not found; using CMake build fallback.' `
            -Targets $ExpandedTargets
    }

    $MSBuild = Get-Radser2MSBuildCommand
    if ([string]::IsNullOrWhiteSpace($MSBuild)) {
        return New-Radser2NativeBuildPlan `
            -Backend 'cmake-build' `
            -DirectMSBuildBatchEligible $false `
            -Reason 'MSBuild.exe not found; using CMake build fallback.' `
            -Targets $ExpandedTargets
    }

    foreach ($Target in $ExpandedTargets) {
        if ([string]::IsNullOrWhiteSpace($Target) -or $Target -notmatch '^[A-Za-z0-9_]+$') {
            return New-Radser2NativeBuildPlan `
                -Backend 'cmake-build' `
                -DirectMSBuildBatchEligible $false `
                -Reason "Native target '$Target' is not a simple Visual Studio target name; using CMake build fallback." `
                -Targets $ExpandedTargets
        }
        $ProjectPath = Join-Path $script:Radser2NativeBuild "$Target.vcxproj"
        if (-not (Test-Path -LiteralPath $ProjectPath)) {
            return New-Radser2NativeBuildPlan `
                -Backend 'cmake-build' `
                -DirectMSBuildBatchEligible $false `
                -Reason "Generated Visual Studio project for '$Target' not found; using CMake build fallback." `
                -Targets $ExpandedTargets
        }
    }

    return New-Radser2NativeBuildPlan `
        -Backend 'msbuild-solution-batch' `
        -DirectMSBuildBatchEligible $true `
        -Reason 'Generated solution, MSBuild.exe, and all requested .vcxproj files are present.' `
        -Targets $ExpandedTargets
}

function Test-Radser2NativeMSBuildBatchEligible {
    param([Parameter(Mandatory = $true)][string[]]$Targets)

    $Plan = Get-Radser2NativeBuildPlan -Targets $Targets
    return [bool]$Plan.directMSBuildBatchEligible
}

function Invoke-Radser2NativeMSBuildTargets {
    param(
        [Parameter(Mandatory = $true)][string[]]$Targets,
        [string]$Config = 'Release',
        [int]$Jobs = 0
    )

    $MSBuild = Get-Radser2MSBuildCommand
    if ([string]::IsNullOrWhiteSpace($MSBuild)) {
        throw 'MSBuild.exe was not found for native Visual Studio solution builds.'
    }

    $Solution = Get-Radser2NativeSolutionPath
    $TargetArgument = '/t:' + (($Targets | ForEach-Object { [string]$_ }) -join ';')
    $Arguments = @(
        $Solution,
        '/nologo',
        "/p:Configuration=$Config",
        '/p:Platform=x64',
        $TargetArgument
    )
    if ($Jobs -gt 0) {
        $Arguments += "/m:$Jobs"
    } else {
        $Arguments += '/m'
    }

    & $MSBuild @Arguments
}

function Invoke-Radser2NativeConfigure {
    param(
        [string]$Config = 'Release',
        # More -D options for CMake (tools/build.ps1 -Release).
        [string[]]$ExtraArguments = @()
    )

    $CMake = Get-Radser2CMakeCommand
    $JavaHome = if ([string]::IsNullOrWhiteSpace($env:JAVA_HOME)) {
        [string](Get-Radser2JavaRuntimeSelection).javaHome
    } else {
        [string]$env:JAVA_HOME
    }
    $NativeJni = Get-Radser2NativeJniToolchain -JavaHome $JavaHome
    Write-Host "Native JNI toolchain: $($NativeJni.selection) at $($NativeJni.home)"
    $Arguments = @(
        '-S', (Join-Path $script:Radser2RepoRoot 'native'),
        '-B', $script:Radser2NativeBuild,
        '-G', 'Visual Studio 17 2022',
        '-A', 'x64',
        "-DNATIVE_RENDERER_MOD_DIR=$script:Radser2RepoRoot\mod",
        "-DJAVA_HOME:PATH=$($NativeJni.home)",
        "-DJAVA_INCLUDE_PATH:PATH=$($NativeJni.includePath)",
        "-DJAVA_INCLUDE_PATH2:PATH=$($NativeJni.includePath2)",
        "-DJAVA_AWT_INCLUDE_PATH:PATH=$($NativeJni.includePath)",
        "-DJAVA_AWT_LIBRARY:FILEPATH=$($NativeJni.awtLibrary)",
        "-DJAVA_JVM_LIBRARY:FILEPATH=$($NativeJni.jvmLibrary)"
    ) + $ExtraArguments
    & $CMake @Arguments
}

function Invoke-Radser2NativeBuildTarget {
    param(
        [Parameter(Mandatory = $true)][string]$Target,
        [string]$Config = 'Release'
    )

    Invoke-Radser2NativeBuildTargets -Targets @($Target) -Config $Config
}

function Invoke-Radser2NativeBuildTargets {
    param(
        [Parameter(Mandatory = $true)][string[]]$Targets,
        [string]$Config = 'Release',
        [int]$Jobs = 0,
        [switch]$CleanFirst
    )

    $ExpandedTargets = Expand-Radser2ListArgument $Targets
    if ($ExpandedTargets.Count -eq 0) {
        return
    }

    $BuildPlan = Get-Radser2NativeBuildPlan -Targets $ExpandedTargets
    Write-Host "Native build backend: $($BuildPlan.backend) - $($BuildPlan.reason)"
    if ($BuildPlan.directMSBuildBatchEligible -and -not $CleanFirst) {
        Invoke-Radser2NativeMSBuildTargets -Targets $ExpandedTargets -Config $Config -Jobs $Jobs
        return
    }

    $CMake = Get-Radser2CMakeCommand
    $Arguments = @(
        '--build',
        $script:Radser2NativeBuild,
        '--config',
        $Config,
        '--target')
    $Arguments += $ExpandedTargets
    if ($CleanFirst) {
        $Arguments += '--clean-first'
    }
    if ($Jobs -gt 0) {
        $Arguments += @('--parallel', [string]$Jobs)
    }
    & $CMake @Arguments
}

function Invoke-Radser2NativeCTest {
    param(
        [Parameter(Mandatory = $true)][string]$Regex,
        [string]$Config = 'Release',
        [int]$Jobs = 0
    )

    $CTest = Get-Radser2CTestCommand
    $Arguments = @(
        '--test-dir',
        $script:Radser2NativeBuild,
        '-C',
        $Config,
        '--output-on-failure',
        '--no-tests=error',
        '-R',
        $Regex)
    if ($Jobs -gt 0) {
        $Arguments += @('--parallel', [string]$Jobs)
    }
    & $CTest @Arguments
}

function Get-Radser2ExactCTestRegex {
    param([Parameter(Mandatory = $true)][string[]]$Targets)

    $ExpandedTargets = @(Expand-Radser2ListArgument $Targets)
    if ($ExpandedTargets.Count -eq 0) {
        return ''
    }
    $EscapedTargets = @($ExpandedTargets | ForEach-Object { [regex]::Escape($_) })
    if ($EscapedTargets.Count -eq 1) {
        return "^$($EscapedTargets[0])$"
    }
    return "^($($EscapedTargets -join '|'))$"
}

function Invoke-Radser2NativeCTestTargets {
    param(
        [Parameter(Mandatory = $true)][string[]]$Targets,
        [string]$Config = 'Release',
        [int]$Jobs = 0
    )

    $Regex = Get-Radser2ExactCTestRegex -Targets $Targets
    if ([string]::IsNullOrWhiteSpace($Regex)) {
        return
    }
    Invoke-Radser2NativeCTest -Regex $Regex -Config $Config -Jobs $Jobs
}

function Get-Radser2NativeTestTargets {
    return @(
        'native_packet_validation_tests',
        'native_water_waves_tests',
        'native_scene_residency_proxy_batch_tests',
        'native_device_memory_budget_tests',
        'native_scene_residency_gpu_pool_tests',
        'native_section_geometry_tests',
        'native_section_proxy_resource_tests',
        'native_section_proxy_lifecycle_tests',
        'native_committed_scene_generation_tests',
        'native_scene_frame_root_tests',
        'native_section_authority_tests',
        'native_section_compile_journal_tests',
        'native_section_compile_retry_tests',
        'native_section_ready_publication_tests',
        'native_section_gpu_revision_publication_tests',
        'native_section_residency_coverage_tests',
        'native_scene_residency_worker_tests',
        'native_section_palette_ready_queue_tests',
        'native_glare_plan_tests',
        'native_frame_retire_queue_tests',
        'native_world_rt_frame_contract_tests',
        'native_chunk_publication_worker_tests',
        'native_gpu_hit_data_pack_tests',
        'native_emitter_manifest_tests',
        'native_world_rt_scene_selection_tests',
        'native_asset_png_tests',
        'native_asset_block_model_tests',
        'native_asset_block_state_definition_tests',
        'native_asset_resource_pack_stack_tests',
        'native_texture_store_tests',
        'native_asset_model_geometry_tests',
        'native_terrain_seam_tests',
        'native_block_state_registry_decoder_tests',
        'native_source_manifest_decoder_tests',
        'native_section_mesher_tests',
        'native_section_fluid_mesher_tests',
        'native_section_static_render_intent_tests',
        'native_block_render_resolver_tests',
        'native_baked_section_geometry_tests',
        'native_palette_section_admission_tests',
        'native_shared_device_tests',
        'native_prague_sky_tests',
        'native_rtxpt_bsdf_tests',
        'native_rtxpt_path_tests',
        'native_water_wave_field_tests',
        'native_world_rt_lightning_tests'
    )
}
