# ACO records on a Windows machine, through WSL

The offline ACO records (`opennr-rr\aco\gfx1201` and `gfx1200`, layout openrr-d3d12-v1) are made on Linux by the
patched RADV of `build_capture_263.sh`. WSL2 is enough: the capture only compiles (AMD noop DRM shim), no GPU is
used. Done on 2026-12-19 with Ubuntu 26.04 under WSL2 on Windows 11: the 103 records of the 0.2.1 package came out
byte for byte the same, for both targets.

What produced the shipped records (their manifests say it, and the regeneration confirms it): Mesa 26.3.0 (release
tag commit 0a6fa60abb737d26ac8a316a4aad7c9ddf64f9e4), capture patch version 5 (`capture.patch` +
`global-address.patch` as committed; `prepare_capture.py` writes the same two files again from the 26.3.0 source),
the drirc option `radv_enable_custom_border_on_compute_queue=true`, and the options of `build_asi.sh`:
`--precision global --precision-split` with the `*_lt` / `*_lx` network and post kernels native,
`--matrix-loads vector8`, `--shared-cmat off`, the cmat address list, the sticky FP16_OVFL list and eight Wave64
kernels (`post_f`, `post_dlt_f` and `d3d_enc0_attr_f`, `d3d_enc0_attr_f_w`, each `_lt` and `_lx`). The shipped
manifests list only the four post kernels under `wave64_shaders`, but their `d3d_enc0_attr` records are Wave64 as
`build_asi.sh` asks; go by the records.

## Once

Packages (as root in the distro):

    apt-get install -y build-essential meson ninja-build pkg-config python3-mako python3-yaml python3-packaging \
        python3-ply bison flex glslang-tools libdrm-dev libelf-dev zlib1g-dev libzstd-dev libexpat1-dev \
        libudev-dev libvulkan-dev libx11-dev xz-utils curl git

Mesa and a copy of the repository inside the WSL filesystem (building on `/mnt/*` is slow), as the normal user:

    mkdir -p ~/src ~/work/openrr-mesa-263-comparison ~/orr/repo
    curl -fL -o ~/src/mesa-26.3.0.tar.xz https://archive.mesa3d.org/mesa-26.3.0.tar.xz
    sha256sum ~/src/mesa-26.3.0.tar.xz   # 91d729aa68bb89e4ec857841300bbe922bcb3e52b1f97566ca83930d3b28343a
    tar -xJf ~/src/mesa-26.3.0.tar.xz -C ~/work/openrr-mesa-263-comparison
    (cd /mnt/e/path/to/the/worktree && tar -c asi gpu tools) | tar -x -C ~/orr/repo

The capture toolchain (patched RADV, drm shim, `aco_capture`), about a quarter of an hour with 8 jobs:

    cd ~/orr/repo
    OPENRR_BUILD_JOBS=8 OPENRR_MESA_263_TARBALL=$HOME/src/mesa-26.3.0.tar.xz bash asi/build/mesa/build_capture_263.sh

It leaves `build/mesa-comparison/mesa-263-drirc-toolchain/` (`toolchain.json`, `aco_capture`) and the drirc folder
beside it. Nothing of LLVM is needed. `~/src/mesa-deps` and `asi/third_party/vulkan` of the scripts do not have to
exist; the distro's libdrm and Vulkan headers are used.

## Records

The kernels are compiled to SPIR-V first. The distro's glslang (16.2.0) gives the same bytes as the Windows build
with the Vulkan SDK 1.4.357 (109 of 109 files), so either side can do it:

    python3 asi/build/build_shaders.py "$(command -v glslangValidator)" gpu ~/orr/spv --aco --jobs 8

or take the `shaders` folder of a Windows `-DONR_ACO_SET=ON` build stage. Then, with a package that already has
records (its `opennr-rr` folder) as the reference:

    python3 asi/build/aco_regen.py /mnt/d/package/opennr-rr ~/orr/spv ~/orr/aco

`aco_regen.py` runs `build_aco_records.py` for gfx1201 and gfx1200 with, for every kernel, the options its record
(or the record of the kernel of the same name) has in the reference, and compares the records the two sets share
byte for byte; it exits 1 when one differs. An unchanged kernel must come out identical. A changed kernel gets a
new record under its new SPIR-V hash; `~/orr/aco` then replaces the package's `aco` folder and
`python tools/check_aco_set.py <opennr-rr folder>` confirms every kernel of `shaders-aco` has its record. A kernel
with a new name has no policy in the reference: capture it with `build_aco_records.py` directly, options as in
`build_asi.sh`. `build_asi.sh` itself no longer builds the
plugin (MinGW-w64 has no `d3dkmthk.h`): use CMake with `-DONR_ASI=ON`.

What does not reproduce is each manifest's `fingerprint`: it hashes the capture binaries and the toolchain file,
paths included. The records, their SHA-256 and every per-record field of the manifests do.

Copy the repository again (the `tar` line) after changing kernels or scripts on the Windows side. New records
must pass the GPU validation before they ship (`opennr_rr_validate`, D3D12, the log names `compiler=ACO` and the
record of every kernel).
