# OpenRR

English | [Português (Brasil)](README.pt-BR.md) | [简体中文](README.zh-CN.md)

> **This project has ended.** The last version is 0.2.4, released in December 2026. It still works and can still be
> downloaded, but nobody maintains it: there will be no fixes and no support for new drivers or games, and issues and
> pull requests may get no answer.
>
> The code is free software under GPL-3.0-or-later. Forks are welcome: keep the license and the credits, and use a name of your
> own. Start with [BUILDING.md](BUILDING.md).
> See also [known issues](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/KNOWN-ISSUES.md)
> and [future drivers](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md).

OpenRR runs NVIDIA's DLSS Ray Reconstruction network (`nvngx_dlssd.dll` 310.9.1, preset F) on AMD Radeon RX 9000
cards (RDNA4), with kernels written from scratch. It is the Ray Reconstruction runtime of the OpenNR project and runs
inside the [OpenNR OptiScaler fork](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler): when a game asks for DLSS
Ray Reconstruction, OptiScaler hands the frame to OpenRR. RX 7000 cards and RDNA3 / RDNA 3.5 graphics are
experimental.

**Status:** 0.2.4, the last version, December 2026. Linux through Proton is experimental.

Copyright (c) 2026 Matheus Ferreira de Souza. License: GPL-3.0-or-later; 0.1.7 and earlier are MIT (see
[License](#license)).

Discord: <https://discord.gg/2Tvt9KNWTt> · Ko-fi: <https://ko-fi.com/T6T213OVFE>

## Requirements

- **Card**: an RX 9000 card (RDNA4). RX 7000 cards and RDNA3 / RDNA 3.5 graphics (Radeon 780M, 890M, 8060S) are
  experimental, with kernels built for RDNA3. Other cards are not supported yet.
- **Driver**: AMD Adrenalin 26.11.2 or newer. For drivers newer
  than this version, see [FUTURE-DRIVERS.md](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/FUTURE-DRIVERS.md). On Linux, Mesa's RADV: see
  [OpenNR on Linux](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler/blob/dlss-neural-rendering/docs/LINUX.md).
- **Game**: a D3D12 or Vulkan game that uses DLSS Ray Reconstruction.
- **NVIDIA's file**: `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 or 310.9.16. OpenRR builds its weights from this
  file when the game starts. If the game ships another version, Ray Reconstruction stays on FSR-RR. This project does
  not ship any NVIDIA file.

## Install and use

Use the [OpenNR Installer](https://github.com/zmodelerlover/OpenNR-Installer/releases). On the OptiScaler route,
OpenRR is ticked by default on RX 9000. The installer puts `OpenNrRrRuntime.dll` and `opennr-rr\shaders\` next to
OptiScaler, and adds the 310.9.1 DLL when the game doesn't have it. On RX 7000 and RDNA3 / RDNA 3.5 graphics it is
experimental and off unless ticked; those cards also get `opennr-rr\shaders-gfx11\`.

In game, OpenRR settings are in OptiScaler's `[OpenNR-RR]` section and in the upscaler list of the Insert menu.

Three modes, picked in the menu or with `Mode` in `[OpenNR-RR]` (`new`, `fast`, `legacy`), which change live:

- **New** (default): cheaper kernels.
- **Fast (experimental)**: New with more cut, and the network's deepest levels read from the previous frame.
- **Legacy**: the kernels closest to NVIDIA's.

**FP8 (experimental)**, off by default: a box under the mode in the menu, or `Fp8` in `[OpenNR-RR]`. It runs part of
the New and Fast networks in FP8 on RX 9000 (about 1-2% less GPU time) and changes live; the first time it builds its
kernels in the background. Very bright points (sparks, small lights) may look a little different. Legacy ignores it,
and RX 7000 cards don't have it.

**SSS guide values** (menu, or `ClampSssGuide` in `[OpenNR-RR]`), off by default: "Clamp negatives" makes the noise on
glass in Resident Evil Requiem less visible up close. It is a workaround: the game sends those values on purpose.

## Plugin for the official OptiScaler (`openrr-amd.asi`)

OpenRR also comes as an ASI plugin for the official OptiScaler, written by TheAutomatic (his OpenRR-ASI fork) and
merged here. The plugin carries the runtime inside it, so it needs no `OpenNrRrRuntime.dll`.

- Put `openrr-amd.asi` in OptiScaler's `plugins` folder, and `openrr-amd.ini` and the `openrr-amd` folder (kernels and
  menu texts) next to OptiScaler. Set `LoadAsiPlugins=true` in `OptiScaler.ini`. The game needs `nvngx_dlssd.dll`
  310.7.128, 310.9.0, 310.9.1 or 310.9.16. Same cards as the fork route.
- OptiScaler 0.10 (the nightly builds with the plugin API): OpenRR registers as a Ray Reconstruction provider and adds
  an OpenRR tab under PLUGINS in OptiScaler's menu (status, settings, a Re-init Upscaler button). The tab is in
  English, Simplified Chinese, Japanese and Korean (`Language`).
- OptiScaler 0.9.5 and older, without the plugin API: OpenRR takes the Ray Reconstruction feature from OptiScaler's
  NGX entry points, as the plugin did before. There is no in-game tab there: the settings are in `openrr-amd.ini`.
- OpenNR's OptiScaler has OpenRR built in; there the plugin does nothing.
- `Compiler` (the `Kernels` box in the tab): `auto` (default) is `aco` on D3D12 and `llpc` on Vulkan. `aco` runs
  TheAutomatic's kernel set with ACO records built offline (`openrr-amd\shaders-aco` and `openrr-amd\aco`) on RX 9000;
  without both folders, and on RX 7000, it falls back to `llpc` and the tab says why. `llpc` runs the kernels of OpenRR
  0.1.7, compiled by the driver. Legacy runs those LLPC kernels with either choice: the same image as ACO's Legacy,
  and about 7% less GPU time. The records are made on Linux with Mesa (`asi\build\mesa`).
- It runs beside mochizuki's `dlssnr-amd.asi`.

## Performance and quality

| Mode | Performance 1080p | Quality 1080p | Against NVIDIA's own (RTX card) |
|---|---|---|---|
| New | about 2.0 ms | about 2.9 ms | about 60.8 dB on the display |
| Fast (experimental) | about 1.8 ms | about 2.75 ms | about 55 dB on the display |
| Legacy | about 2.2 ms | about 3.27 ms | about 63 dB on the display |

Measured on an RX 9070 XT, outside a game. The first start builds the kernels of New and Fast in the background, with
the image on Legacy until they're ready. Fast changes more from frame to frame in motion and on very bright points:
look at those before keeping it.

Tested in Cyberpunk 2077, Resident Evil Requiem, Hogwarts Legacy and Neverness to Everness (D3D12), and Indiana Jones
and the Great Circle (Vulkan).

## How it works

- **D3D12 games**: the kernels run on the game's own device and are recorded into the game's command list.
- **Vulkan games**: the kernels run on the game's `VkDevice` and are recorded into its command buffer.
- The network is built on a background thread at startup. Until it is ready, frames pass through scaled.
- **NR**: in D3D12 games, mochizuki's DLSS 5 NR can run on the denoised image; its change is kept in a history of its
  own and added to the displayed image, so the network's own history stays clean.

### Clean room

- The kernels, the weight loader and the runtime are our own work. No GPL Ray Reconstruction port was opened or
  used, and no OptiScaler code is copied here.
- What the network does was worked out from captures of NVIDIA's runtime on NVIDIA hardware, and every stage is
  checked against those captures.
- No NVIDIA binaries, weights or extracted kernels are in this repository or its releases. The weights are read from
  the player's own `nvngx_dlssd.dll` on their PC.

## Building

[BUILDING.md](BUILDING.md) has every option, the other kernel sets and the tests. [DEVELOPMENT.md](DEVELOPMENT.md) explains the code, for
anyone who wants to continue it.

Needs Visual Studio 2026 (MSVC), CMake 3.24 or newer, Python 3 and the Vulkan SDK (for `glslangValidator` and `dxc`).

```
cmake -S gpu -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --target runtime_stage
```

`build\stage\` then holds what ships: `OpenNrRrRuntime.dll` and `opennr-rr\shaders\`. The C interface is in
`runtime\include\opennr_rr_api.h`.

The RX 7000 kernels come from a second build, whose `stage\opennr-rr\shaders\` ships as `opennr-rr\shaders-gfx11\`:

```
cmake -S gpu -B build-gfx11 -G "Visual Studio 18 2026" -A x64 -DONR_GFX11=ON -DONR_SPLIT_C=128
cmake --build build-gfx11 --config Release --target runtime_stage
```

The plugin and its folder (`build-asi\stage-asi\`); add `-DONR_ACO_SET=ON` to a separate build for the ACO kernel set,
whose `stage\opennr-rr\shaders\` ships as `shaders-aco`. The default kernels on RX 9000 D3D12 are that set, so a package
carries `shaders-aco` and its records, `aco\gfx1200\` and `aco\gfx1201\`, beside `shaders`:

```
cmake -S gpu -B build-asi -G "Visual Studio 18 2026" -A x64 -DONR_ASI=ON
cmake --build build-asi --config Release --target asi_stage
```

For Linux (RADV, RX 9000) the same set is built once more with `-DONR_RADV=ON`, whose `stage\opennr-rr\shaders\` ships as
`shaders-radv`: no records, RADV compiles its SPIR-V. Without the folder Linux runs `shaders`.

The records match the SPIR-V byte for byte, so `gpu/shaders-aco` stays at what they were captured from;
`python tools/check_aco_set.py <opennr-rr folder>` fails when a kernel of a package has no record.
`asi/build/mesa/WSL.md` is how the records are made again (WSL on a Windows machine is enough).

| Path | What |
|---|---|
| `gpu\` | the kernels (GLSL compute), the engine, the weight loader and a test harness |
| `runtime\` | `OpenNrRrRuntime.dll`, its C interface and the D3D12 and Vulkan validators |
| `asi\` | the OptiScaler plugin `openrr-amd.asi` |

## Known limits

- Only `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 and 310.9.16 are accepted; with another version the game stays
  on FSR-RR.
- NR on OpenRR's image does not run in Vulkan games yet.
- FP8 is RX 9000 only.
- Linux: only the RX 9070 XT has been tested.
- Noise on glass and reflections while the camera moves (Resident Evil Requiem) comes from preset F itself: NVIDIA cards
  show it too with that preset.
- DOOM: The Dark Ages is not supported: its menu hides DLSS on AMD GPUs.

## Related projects

- [OpenSR](https://github.com/OpenNeuralRendering/OpenSR): DLSS Super Resolution on AMD.
- [OpenFG](https://github.com/OpenNeuralRendering/OpenFG): DLSS Frame Generation on AMD.
- [OpenNR OptiScaler fork](https://github.com/MatheusFerreiraS/OpenNR-OptiScaler) and the
  [OpenNR Installer](https://github.com/zmodelerlover/OpenNR-Installer/releases).

## Credits

- TheAutomatic: the OptiScaler plugin, the per-command-list lifecycle and the ACO kernel set (from his OpenRR-ASI
  fork), memory, startup and DRS preallocation work (pull request #1), and the RR_Contrast reference inputs used
  to compare OpenRR with NVIDIA's runtime. 0.2.1 also takes fixes from his
  [OtterRR](https://github.com/TheAutomatic/OtterRR).
- mochizuki0323 ([DLSSNR-AMD](https://gitlab.com/mochizuki0323/DLSSNR-AMD)): the DLSS 5 NR that runs on OpenRR's image.

## License

Copyright (c) 2026 Matheus Ferreira de Souza.

From the version after 0.1.7 on, OpenRR is free software under the GNU General Public License, version 3 or (at your
option) any later version (GPL-3.0-or-later). The full text is in [`LICENSE`](LICENSE). Third-party parts keep their
own licenses, listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).

mochizuki0323 and TheAutomatic may also use this code under the MIT License: see [`MIT-PERMISSION.md`](MIT-PERMISSION.md).

OpenRR 0.1.0 to 0.1.7 were released under the MIT License and stay under it.

NVIDIA, DLSS and the DLSS model are NVIDIA's. This project is not affiliated with NVIDIA or AMD.
