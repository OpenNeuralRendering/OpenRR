# Building OpenRR

Windows. Run the commands from the root of the repository.

## What you need

| Tool | Version |
|---|---|
| Visual Studio with "Desktop development with C++" | 2026 (18) |
| CMake | 3.24 or newer |
| Vulkan SDK | 1.4.357 was used. It has `glslangValidator` and `dxc`; both are required |
| Python | 3, required |

To run it you also need an RX 9000 or RX 7000 card and an `nvngx_dlssd.dll` 310.7.128, 310.9.0, 310.9.1 or 310.9.16 from a
game you own. It is not in this repository.

The build runs `tools\fp8_mix_check.py` after the kernels. If it fails, a kernel mixes two kinds of FP8 conversion that AMD's
driver compiles wrong. Split the kernel; don't remove the check.

## Build

```
cmake -S gpu -B build -G "Visual Studio 18 2026" -A x64
cmake --build build --config Release --target runtime_stage
```

`build\stage\` then holds `OpenNrRrRuntime.dll` and `opennr-rr\shaders\`.

## Kernel sets

The kernels are GLSL files. CMake compiles them to SPIR-V. Each card family has its own set, and each set is a build of its
own in a different folder:

| Set | Extra options | Goes in the package as |
|---|---|---|
| default | none | `opennr-rr\shaders` |
| RX 9000, D3D12 (the one used there by default) | `-DONR_ACO_SET=ON` | `opennr-rr\shaders-aco` |
| RX 7000 | `-DONR_GFX11=ON -DONR_SPLIT_C=128` | `opennr-rr\shaders-gfx11` |
| Linux, RX 9000 | `-DONR_RADV=ON` | `opennr-rr\shaders-radv` |
| Linux, RX 7000 (not tested) | `-DONR_GFX11_RADV=ON -DONR_SPLIT_C=128` | `opennr-rr\shaders-gfx11-radv` |

Example:

```
cmake -S gpu -B build-gfx11 -G "Visual Studio 18 2026" -A x64 -DONR_GFX11=ON -DONR_SPLIT_C=128
cmake --build build-gfx11 --config Release --target runtime_stage
```

**Build every set you ship again, together with the DLL.** A DLL with kernels from another version can draw a wrong image.

## ACO records

On RX 9000 in D3D12 games, OpenRR runs machine code made in advance with Mesa's compiler ("records"), in
`opennr-rr\aco\gfx1200\` and `opennr-rr\aco\gfx1201\`. They are not in the repository. Two ways to get them:

- **You did not change a kernel of `gpu\shaders-aco`**: take the `aco` folder of the last release package. Each record is
  tied to the exact SPIR-V file, so use the same Vulkan SDK version.
- **You changed one**: follow `asi\build\mesa\WSL.md`. It uses WSL2, builds a patched Mesa 26.3.0 and takes about 15 minutes.
  No GPU is needed.

Without the records OpenRR still runs. The driver compiles the kernels: slower, and a longer first start.

`python tools\check_aco_set.py <opennr-rr folder>` lists the kernels of a package that have no record.

## The plugin

```
cmake -S gpu -B build-asi -G "Visual Studio 18 2026" -A x64 -DONR_ASI=ON
cmake --build build-asi --config Release --target asi_stage
```

The result is in `build-asi\stage-asi\`.

Don't use `asi\build\build_asi.sh` (MinGW). It no longer compiles: MinGW does not have `d3dkmthk.h`, which the runtime needs.

## Tests

With `-DONR_ASI=ON` a full build (no `--target`) also makes `asi-tests\`. `asi_test_pal_binary` and
`asi_test_config_reload` need no game and no GPU. `asi_test_provider` needs the stage folder, `nvngx_dlssd.dll` and a card.

With a GPU: `opennr_rr_validate` (D3D12), `opennr_rr_validate_vk` (Vulkan) and `opennr_rr_harness`. They feed saved frames to
the DLL and compare the output. The comment at the top of `runtime\validate\main.cpp` and `vk_main.cpp` has the options.
**The saved frames are not in the repository**, because they hold game images and NVIDIA output. You need your own capture:
OptiScaler can save one: set `CaptureDir=auto` in `[OpenNR-RR]` and press Pause in the game. Without NVIDIA output you can
still compare your build with the last release on the same frames.
