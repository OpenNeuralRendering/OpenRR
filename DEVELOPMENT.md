# Developing OpenRR

For someone who wants to continue this code. [BUILDING.md](BUILDING.md) says how to compile it.

## What it is

OpenRR runs the network of DLSS Ray Reconstruction (preset F) on AMD cards. It removes the noise of ray tracing and upscales in one step. The code
is ours. The weights are read from the player's own `nvngx_dlssd.dll` and never saved in this repository.

One frame is 26 kernel launches: history, exposure, encoder (`enc0` to `enc5`), decoder (`dec4` to `dec0`), the final temporal pass
(`post`) and the downsample to the output size. The state between frames lives in the engine.

## Where things are

| Path | What |
|---|---|
| `runtime\include\opennr_rr_api.h` | the C interface. The comment at the top explains each version of it (ABI 1 to 5) |
| `runtime\src\runtime.cpp` | the interface: inputs, output, choice of backend, build on a background thread, log |
| `runtime\src\vk_host.cpp` | sets up a Vulkan game's device |
| `gpu\src\engine.cpp` | one frame of the network: order of the kernels, buffers, state |
| `gpu\src\weights.cpp` | the weights, from NVIDIA's DLL |
| `gpu\src\d3d12.cpp`, `vk.cpp` | the two ways to run the kernels |
| `gpu\src\rr_pal_binary.hpp`, `rr_pipeline_binary.hpp` | load machine code made in advance (ACO records) |
| `gpu\shaders\` | the default kernels, in GLSL |
| `gpu\shaders-aco\` | TheAutomatic's version of the kernels, made for the ACO records. RX 9000 uses it by default in D3D12 games |
| `gpu\shaders.list`, `shaders-aco.list` | the kernels that go into a package |
| `gpu\fastmode*.cmake` | the kernels built a second time with cheaper maths (names end in `_lt`) |
| `gpu\harness\` | tests of single stages |
| `asi\` | `openrr-amd.asi`, the plugin for the official OptiScaler, by TheAutomatic |

## The backends

| Backend | When | How a frame goes in |
|---|---|---|
| D3D12 | D3D12 games, the default | `Record`: into the game's own command list |
| Vulkan of its own | the reserve, when the D3D12 driver refuses a kernel | `RecordInputs`, `Enqueue`, `RecordOutput`: shared buffers and a fence, with the game's list cut in two |
| Vulkan host | Vulkan games | `RecordVk`: into the game's command buffer |
| Proton | D3D12 games on Linux | `Record`, through vkd3d-proton's interop |

It can change from D3D12 to Vulkan once, while the network is being built. A host has to ask `GetBackend` every frame.

In D3D12 the machine code comes from ACO records, or from AMD's Vulkan driver, and goes to the D3D12 driver as an ELF file
(`CreateComputePipelineFromElf`). A self-test checks it on each new driver. `selftest_mark.hpp` stops trying after two runs that never
ended.

## Common changes

**A kernel.** There are two versions of most of them, in `shaders` and `shaders-aco`. Change both, build every set, and make the ACO
records again (`asi\build\mesa\WSL.md`): each record is tied to the exact SPIR-V file, and a changed kernel without a new record falls
back to the driver's compiler. `python tools\check_aco_set.py <folder>` lists what is missing.

**A new kernel.** Add it to the `.list` files too, or it is not in the package.

**A new `nvngx_dlssd.dll`.** Each known version has a table with the place of every weight in the file: `gpu\src\dlssd_layout_*.inc`, used by
`weights.cpp`. If the network is the same, a new table is enough: compare the weights with those of a known version first. Another
network needs other kernels.

**A new guide from the game.** Add it at the end of `OnrRrFrame`, with a new `ONR_RR_FRAME_SIZE_V*`. Hosts send the size of the struct and
older ones must keep working.

> **FP8:** never mix saturating and plain FP8 conversions in one kernel. AMD's compiler gets the rounding mode wrong and the image is
> damaged. The build runs `tools\fp8_mix_check.py` for this reason.

## Testing without a game

`opennr_rr_validate` (D3D12), `opennr_rr_validate_vk` (Vulkan) and `opennr_rr_harness` run the network on saved frames. The frames are not
published, so capture your own: with OptiScaler, `CaptureDir=auto` in `[OpenNR-RR]` and the Pause key in the game.

Compare your build with the last release on the same frames, byte by byte. The ACO kernels and the driver's kernels do **not** give the same
bytes as each other, and neither do D3D12 and Vulkan in the default setup. Compare each one with itself.

A still picture is not enough. The network has a long memory, so run a sequence, with camera movement and with a reset.

## Switches for finding problems

Environment variables, for tests:

| Variable | Effect |
|---|---|
| `ONR_RR_BACKEND` | asks for a backend |
| `ONR_RR_COMPILER=llpc` / `aco` | the driver's compiler, or the records |
| `ONR_RR_GUIDE_STATS=1` | writes what two of the game's guides contain to the log |
| `ONR_RR_STAMPS=1` | the time of each kernel in the log |
| `OPENNR_DRIVER_PATH=safe` | the slower path from the start, as on an unknown driver |

In OptiScaler, `Backend` and `Compiler` in `[OpenNR-RR]` do the same as the first two. `opennr_rr.log` says which path was taken and why.

## Rules that came from real bugs

- **Wrong guides look like a bad network.** When the picture is noisy, smears or flickers, check first what the game sends: motion
  scale, jitter, matrices, depth direction, packed normals, roughness.
- **Some defects are NVIDIA's.** Noise on glass in Resident Evil Requiem also shows on an RTX card with preset F. Compare before you
  "fix" it.
- **Keep the barriers between the levels.** `ONR_RR_FLOW=1` runs some kernels without them, waiting for each other inside the GPU. With two
  networks alive in one game that can hang the GPU (`g_live` in `runtime.cpp`). Packages don't carry those kernels.
- **No memory is not a failure for ever.** Errors that start with "out of memory: " let the host try again later.
- Measure at a fixed GPU clock, or alternate old and new many times.
- Keep the code free of other people's ports. The README says what "clean room" means here.

Comments cite `docs/FASE*.md`. They were internal work notes in Portuguese and are not published.
