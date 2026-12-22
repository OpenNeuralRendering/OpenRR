# Third-party code

- Contribution by TheAutomatic (OpenRR pull request #1, November 2026: memory, startup and DRS preallocation), made
  under the MIT License this repository used then. It touched `gpu/include/opennr_rr/d3d12.hpp`, `engine.hpp`,
  `vk.hpp`, `gpu/src/d3d12.cpp`, `gpu/src/engine.cpp`, `gpu/src/vk.cpp`, `runtime/include/opennr_rr_api.h` and
  `runtime/src/runtime.cpp`. Those parts stay under the MIT License:

```
MIT License

Copyright (c) 2026 TheAutomatic

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- `gpu/shaders/include/onr_block_fast.glsl`: the fp32 to e4m3 conversion with saturation follows the form of
  DLSSNR-AMD's `coopmm.glsl` (https://gitlab.com/mochizuki0323/DLSSNR-AMD), MIT License:

```
MIT License

Copyright (c) 2026 mochizuki0323

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- Contribution by TheAutomatic (OpenRR-ASI, https://github.com/TheAutomatic/OpenRR-ASI, state of 2026-11-25, commit
  6264889, published under the MIT License): the runtime and engine changes merged into `gpu/` and `runtime/` (slot
  lifecycle and host notifications, GPU identity in `gpu/include/opennr_rr/gpu_arch.hpp`, the offline ACO loader in
  `gpu/src/rr_pipeline_binary.hpp`, `rr_radv_spirv.hpp`, `rr_device_chain_sizes.hpp`, `runtime/src/aco_runtime_trace.hpp`),
  the ACO kernel set in `gpu/shaders-aco/` and `gpu/fastmode-aco.cmake`, and the OptiScaler plugin in `asi/` (its
  sources, menu texts, MinGW build and tests). Files of his keep `SPDX-License-Identifier: MIT`; where his code and ours
  share a file (`gpu/`, `runtime/`), his parts stay under the MIT License with the notice below.
  His commits after that state, up to 1d37bb7 (2026-12-01), are published in OpenRR-ASI under PolyForm Noncommercial
  1.0.0; TheAutomatic granted OpenNR in writing on 2026-12-01 the use of his commits there under the MIT License,
  also in projects under GPL-3.0-or-later, with his name and the repository URL kept (`THEAUTOMATIC-PERMISSION.md`).
  They are used here under that grant and the notice below: the OptiScaler plugin API path of `asi/`
  (`asi/src/rr_opti_plugin.*`, the DLSSD provider in `asi/src/rr_asi_main.cpp`), his later kernels in
  `gpu/shaders-aco/`, and the robustness work in `gpu/` and `runtime/`. Each commit with his work carries his name as
  author or co-author and an `OpenRR-ASI:` line with his commit.
  The ACO records `f9dd26bfe32fa41b.nrp` and `5d43c272cc5f7bfc.nrp` (gfx1201 and gfx1200, Wave64 `d3d_enc0_attr_f_*`,
  his commit a815201) and their manifest entries come from his OpenRR-ASI release v0.1.7.1plus6
  (`OpenRR-v0.1.7.1plus6-OptiScaler.zip`, sha256 502af4d304bdb8dc7b90eb7b531fe13c4f4b5e6b73f5c5dd7bacef2b3cdd5b2f),
  used under the same grant.
  The grant is continuous (it covers his later commits too). Taken under it after 0.2.0, plugin sources only (`asi/src`):
  f7681ac (new ini keys before the trailing comments, `Language =` uncommented), the plugin part of d3759c1 (fixes from
  the 0.1.7..0.2.0 review) and the config-reload part of 5d690cc (ini polled by time and size, last good config kept on
  a bad write). His runtime, presets, weight patches and the OtterRR name are not used.

```
MIT License

Copyright (c) 2026 TheAutomatic

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- DLSSNR-AMD (https://gitlab.com/mochizuki0323/DLSSNR-AMD, MIT, the notice above): the plugin shell `asi/src/rr_*`
  is adapted from its `windows/src/pe/`, and `gpu/src/rr_pal_binary.hpp` from its `windows/src/core/nr_pal_binary.hpp`.

- OptiScaler (https://github.com/optiscaler/OptiScaler, GPL-3.0): `judge_executable` in `asi/src/rr_asi_main.cpp`
  follows its engine check (`Util.cpp`) and some of its game names (`GameConfigs.cpp`), reached through DLSSNR-AMD.

- `asi/build/mesa/prepare_capture.py` and `asi/build/build_aco_records.py` (TheAutomatic) follow the design of
  OpenNR's ACO record producer (`tools/aco-records` in the OptiScaler fork, GPL-3.0); they are GPL-3.0-or-later.
  The Mesa patches in `asi/build/mesa/` carry Mesa context (MIT, the Mesa authors).

- NVIDIA Streamline (https://github.com/NVIDIA-RTX/Streamline, MIT): the `sl::` declarations in
  `asi/src/camera_and_sl.hpp` follow `sl_struct.h` and `sl_consts.h`.

```
Copyright (c) 2022-2023 NVIDIA CORPORATION. All rights reserved

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

- vkd3d-proton (https://github.com/HansKristian-Work/vkd3d-proton, LGPL-2.1-or-later, the vkd3d-proton authors):
  the COM interface declarations in `asi/src/rr_pe_vkd3d_interop.hpp` and `runtime/src/runtime.cpp` are transcribed from
  its `vkd3d_command_list_vkd3d_ext.idl` and `vkd3d_device_vkd3d_ext.idl`. LGPL-2.1 code may be used under the GPL
  (LGPL-2.1 section 3); the full text is at https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html. They stay under
  the LGPL: an MIT permission we give for this repository does not cover them.

- MinHook (`asi/third_party/minhook/`, BSD-2-Clause, Copyright (C) 2009-2017 Tsuda Kageyu, with the Hacker
  Disassembler Engine notice): full text in its `LICENSE.txt`.

- OptiScaler's plugin API header (`asi/src/optiscaler_plugin.h`, from https://github.com/optiscaler/OptiScaler
  `plugin_sdk/`, MIT, Copyright (c) 2026 OptiScaler contributors; the notice is in the file).

- Noto Sans CJK SC (CJK menu glyphs, SIL Open Font License 1.1, Google): licence in
  `asi/lang/fonts/Noto-CJK-LICENSE.txt`, the font itself is not in git.

- `asi/src/rr_ngx_abi.hpp` is ours: the result codes, feature ids, struct layouts and parameter key strings a game
  passes to an NGX implementation, written with our own names and comments, holding only what the plugin uses. It
  replaces the header of OpenRR-ASI, which was in part transcribed from NVIDIA's NGX SDK headers.

These components keep their own licenses (MIT, BSD-2-Clause, LGPL-2.1-or-later, OFL-1.1), which are compatible with the GPLv3. Everything else in this
repository is GPL-3.0-or-later (`LICENSE`).

Tools that download other projects when they run (NVIDIA's DLSS SDK and NVAPI headers, MinHook, RR_Contrast) do not
commit them; their own licenses apply.
