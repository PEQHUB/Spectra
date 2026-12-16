# Spectra

A path tracer for vanilla Minecraft Java on NVIDIA RTX graphics cards. The game
stays vanilla: the world, its rules, the GUI and other players are untouched,
and only the image of the world is replaced, traced with Vulkan ray tracing on
Minecraft's own graphics device. The build scripts use the internal project name RADSER2.

[Download Spectra RC17 for Windows](https://github.com/PEQHUB/Spectra/releases/tag/v0.1.0-rc.17) for Minecraft Java 26.4

## Requirements

- Windows 10 or 11 on an Intel or AMD processor (x64).
- An NVIDIA GeForce RTX graphics card, RTX 20 series or newer, with NVIDIA's
  latest driver. Spectra is measured on an RTX 5090; slower cards are untested
  and need lower settings.
- Minecraft Java Edition 26.4 with Fabric Loader 0.20.1 or later.
- The jar includes the Fabric API modules it uses. It also works alongside
  the full Fabric API. Remove Sodium and Iris before enabling Spectra.
- Memory: give Minecraft 8 GB (`-Xmx8G` in the launcher's JVM arguments); the
  launcher's default of 2 GB is too little at large render distances.

On a PC that cannot run Spectra (another operating system, a card without ray
tracing, an old driver), Minecraft starts as plain vanilla and Spectra says
why.

## Install

1. Install Fabric Loader for Minecraft 26.4.
2. Put the Spectra jar in the game's `mods` folder.
3. Start Minecraft. Setup lists the optional components. Choose **Download**
   for each component you want, **Choose file** for a local copy, or start
   without the remaining components. Downloads go under
   `<game folder>/renderer`.

   - DLSS Ray Reconstruction (48 MB) comes from NVIDIA's DLSS repository
     on GitHub. Without it the image is noisy.
   - DLSS Frame Generation and Reflex (10.4 MB of installed files) come from
     NVIDIA's Streamline 2.14.16 release on GitHub. Setup checks all six
     components before switching to the new version.
   - The Prague sky model dataset (108 MB) comes from the authors' Google Drive.

   To restore skipped downloads, choose **Interface ? Optional downloads ? Show setup**
   in the Spectra menu and restart Minecraft.

   The player build targets NVIDIA RTX. OpenRR is experimental and confined
   to development builds.

## Using it

- **K** opens the Spectra menu: quality presets, lighting, water, sky and
  display settings. **Z** switches the flashlight. Both can be rebound in
  Minecraft's Controls.
- Minecraft's own video settings still set the render distance, FOV, view
  bobbing, particles and the like; settings the path tracer replaces live in
  the Spectra menu.

## Privacy

Spectra uses the network for downloads you choose in setup. It keeps its files in
`<game folder>/renderer` (the downloaded files and its logs) and its settings
in `config/spectra.json`; with an HDR display, F2 saves HDR screenshots into
Minecraft's `screenshots` folder.

## Uninstall

Remove the jar from `mods`, and delete `<game folder>/renderer` and
`config/spectra.json`.

## Reporting a problem

Attach `<game folder>/renderer/logs/engine.log`, `<game folder>/logs/latest.log`
and, after a crash, any `hs_err_pid*.log` in the game folder.

## Credits and licences

Spectra's own code is under the MIT licence (`LICENSE`). Spectra uses NVIDIA
DLSS Ray Reconstruction, NVIDIA's RTX Path Tracing SDK and NVIDIA Streamline;
the NVIDIA parts of its renderer stay under the NVIDIA RTX SDKs License. The sky
is the Prague sky model (Charles University). `THIRD_PARTY_NOTICES.md` lists
every component and its licence; the licence texts are in `LICENSES/`. Spectra
is not sponsored or endorsed by NVIDIA or Mojang.

## Building from source

RC17 is the first public source snapshot. The player build targets Windows x64.
Use a short checkout path, JDK 25, Visual Studio 2022 with the C++ workload,
CMake, the Vulkan SDK with DXC, and Python 3. Set `RADSER2_JAVA_HOME` to
the JDK directory.

The first command below fetches the pinned RTXPT sources. To include Ray
Reconstruction and Frame Generation, put the NVIDIA DLSS 310.9.16 and Streamline
2.14.16 SDKs in `.tmp/sdk/dlss` and `.tmp/sdk/streamline-2.14.16`, respectively.
Keep the SDK files and downloaded runtime libraries outside version control.

Generate the three Minecraft test fixtures locally before the first native build.
The reference tasks use the game files resolved by Fabric Loom. The native
path-tracing tests require a compatible GPU.

```powershell
powershell -ExecutionPolicy Bypass -File tools/fetch-rtxpt.ps1
.\gradlew.bat :mod:faceUvReferenceTest :mod:modelApplicationReferenceTest :mod:fluidStateReferenceTest -PwriteFaceUvReference -PwriteModelApplicationReference -PwriteFluidReference
powershell -ExecutionPolicy Bypass -File tools/build.ps1 -Release
```
