<#
.SYNOPSIS
    Captures a top-level window to PNG without focusing or moving it.
.PARAMETER TitleLike
    Wildcard matched against process main window titles.
.PARAMETER ProcessName
    Process that owns the window (default: the Minecraft java runtime).
.PARAMETER OutPath
    Destination PNG path.
#>
param(
    [string]$TitleLike = 'Minecraft*',
    [string]$ProcessName = 'java',
    [Parameter(Mandatory = $true)][string]$OutPath
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
Add-Type @'
using System;
using System.Runtime.InteropServices;
public static class R2Capture {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
'@
$process = Get-Process -Name $ProcessName -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -like $TitleLike } | Select-Object -First 1
if ($null -eq $process) { throw "No window titled like '$TitleLike'." }
# Physical pixels; otherwise display scaling crops the capture.
[void][R2Capture]::SetProcessDPIAware()
$rect = New-Object R2Capture+RECT
[void][R2Capture]::GetClientRect($process.MainWindowHandle, [ref]$rect)
$width = $rect.R - $rect.L
$height = $rect.B - $rect.T
$bitmap = New-Object System.Drawing.Bitmap $width, $height
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
$dc = $graphics.GetHdc()
# PW_CLIENTONLY | PW_RENDERFULLCONTENT captures DWM-composited swapchain output.
$ok = [R2Capture]::PrintWindow($process.MainWindowHandle, $dc, 3)
$graphics.ReleaseHdc($dc)
$graphics.Dispose()
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $OutPath) | Out-Null
$bitmap.Save($OutPath, [System.Drawing.Imaging.ImageFormat]::Png)
$bitmap.Dispose()
[pscustomobject]@{ title = $process.MainWindowTitle; width = $width; height = $height; printWindow = $ok; path = $OutPath }
