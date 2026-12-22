#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Compiles RUNTIME_SPVS and LITE_SPVS (reading gpu/shaders.list + gpu/CMakeLists.txt + gpu/fastmode.cmake) into the target directory.
import argparse
import concurrent.futures
import glob
import os
import re
import subprocess
import sys


def _resolve_jobs(cli_jobs):
    if cli_jobs is not None:
        return cli_jobs
    env_val = os.environ.get("OPENRR_BUILD_JOBS", "").strip()
    if env_val:
        try:
            n = int(env_val)
            if n >= 1:
                return n
        except ValueError:
            pass
    return os.cpu_count() or 1


def parse_fastmode(cmake_path):
    lt_defs = {}
    text = open(cmake_path, "r", encoding="utf-8").read()
    for m in re.finditer(r"set\(\s*((?:LT|LX)_DEFS_[A-Za-z0-9_]+)\s+([^)]+)\)", text):
        key = m.group(1)
        defs = m.group(2).split()
        lt_defs[key] = defs
    return lt_defs


def parse_shader_lists(gpu_dir, kset="shaders"):
    list_path = os.path.join(gpu_dir, kset + ".list")
    cmake_path = os.path.join(gpu_dir, "CMakeLists.txt")
    if not os.path.isfile(list_path):
        raise RuntimeError(f"missing shader list file: {list_path}")
    plain_from_list = []
    for line in open(list_path, "r", encoding="utf-8"):
        s = line.strip()
        if s and not s.startswith("#"):
            plain_from_list.append(s)
    if not plain_from_list:
        raise RuntimeError(f"empty shader list in {list_path}")

    cmake_text = open(cmake_path, "r", encoding="utf-8").read()
    m_flow = re.search(r"set\(\s*FLOW_KERNELS\s+([^)]+)\)", cmake_text, re.DOTALL)
    if not m_flow:
        raise RuntimeError(f"FLOW_KERNELS not found in {cmake_path}")
    flow_kernels = m_flow.group(1).split()

    # If CMakeLists.txt also lists explicit foreach(n ...) shaders instead of PLAIN_RUNTIME_SHADERS, enforce consistency.
    m_foreach = re.search(r"foreach\(\s*n\s+([^)]+)\)\s*list\(\s*APPEND\s+RUNTIME_SPVS", cmake_text, re.DOTALL)
    if m_foreach:
        tokens = m_foreach.group(1).split()
        if tokens != ["${PLAIN_RUNTIME_SHADERS}"]:
            if set(tokens) != set(plain_from_list):
                raise RuntimeError(f"shader list mismatch between {list_path} ({plain_from_list}) and {cmake_path} ({tokens})")

    for name in plain_from_list:
        comp_path = os.path.join(gpu_dir, kset, f"{name}.comp")
        if not os.path.isfile(comp_path):
            raise RuntimeError(f"shader listed in {list_path} does not exist: {comp_path}")

    return set(plain_from_list), flow_kernels


def main():
    ap = argparse.ArgumentParser(
        usage="build_shaders.py <glslangValidator> <gpu_dir> <out_shaders_dir> [--gfx11] [--aco] [--jobs N]"
    )
    ap.add_argument("glslang")
    ap.add_argument("gpu_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--gfx11", action="store_true")
    # the ACO set (gpu/shaders-aco, shaders-aco.list, fastmode-aco.cmake); without it the default set
    ap.add_argument("--aco", action="store_true")
    ap.add_argument("--jobs", "-j", type=int, default=None)
    ns = ap.parse_args()
    if ns.jobs is not None and ns.jobs < 1:
        ap.error("--jobs must be >= 1")
    job_limit = _resolve_jobs(ns.jobs)

    glslang, gpu_dir, out_dir = ns.glslang, ns.gpu_dir, ns.out_dir
    gfx11 = ns.gfx11
    os.makedirs(out_dir, exist_ok=True)

    kset = "shaders-aco" if ns.aco else "shaders"
    shaders_dir = os.path.join(gpu_dir, kset)
    inc_dir = os.path.join(shaders_dir, "include")
    fm_defs = parse_fastmode(os.path.join(gpu_dir, "fastmode-aco.cmake" if ns.aco else "fastmode.cmake"))
    lt_defs = {k[len("LT_DEFS_"):]: list(v) for k, v in fm_defs.items() if k.startswith("LT_DEFS_")}
    lx_defs = {k[len("LX_DEFS_"):]: list(v) for k, v in fm_defs.items() if k.startswith("LX_DEFS_")}
    glsl_extra = ["-DONR_RADV=1"] if ns.aco else []   # as gpu/CMakeLists.txt: the ACO set with its fixes
    if gfx11:
        glsl_extra = ["-DONR_GFX11=1", "-DFP8QV=0", "-DSPLIT_C=128"]
        strip_defs = {"LT_UP8=1", "LT_MI8=1", "LT_MLP8=1", "LT_MRG8=1", "LT_EMB8=1",
                      "LT_QV8=1", "LT_DFN8=1", "LT_E8RAW=1", "LT_VO8=1", "LT_W1A8=1", "LT_PV8=1", "FP8QV=1",
                      "LT_W2_QK8=1", "LT_W2_SYM=2", "LT_W2_WOUT8=1", "LT_W4_WOUT8=1",
                      "LT_XOUT_F32=1",
                      "W2_96UP=1", "LT_ATTR_RCP=1", "LT_POST_EXPO=1", "LT_ATTR_E8=1",
                      "LT_ATTR_K32=1", "LT_EMB_K32=1"}
        lt_defs = {k: [x for x in v if x not in strip_defs] for k, v in lt_defs.items()}
        lx_defs = {k: [x for x in v if x not in strip_defs] for k, v in lx_defs.items()}
    plain_runtime, flow_kernels = parse_shader_lists(gpu_dir, kset)

    comp_files = sorted(glob.glob(os.path.join(shaders_dir, "*.comp")))
    comp_sizes = {src: os.path.getsize(src) for src in comp_files}

    jobs = []

    def add_spv(out_name, src, extra_args):
        out_path = os.path.join(out_dir, f"{out_name}.spv")
        cmd = [glslang, "-V", "--target-env", "vulkan1.3"] + glsl_extra + extra_args + [f"-I{inc_dir}", "-o", out_path, src]
        jobs.append((out_name, comp_sizes.get(src, 0), cmd))

    def lite_spv(out_name, src, extra_args):
        add_spv(f"{out_name}_lt", src, extra_args)

    for src in comp_files:
        name = os.path.splitext(os.path.basename(src))[0]

        if name in lt_defs:
            ltd = [f"-D{x}" for x in lt_defs[name]]
            if name == "enc0_attr":
                lite_spv("enc0_attr_f", src, ["-DENC_F32=1"] + ltd)
                lite_spv("enc0_attr_f_w", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + ltd)
                lite_spv("d3d_enc0_attr_f", src, ["-DD3D_GUIDES=1", "-DENC_F32=1"] + ltd)
                lite_spv("d3d_enc0_attr_f_w", src, ["-DD3D_GUIDES=1", "-DENC_F32=1", "-DATTR_WIDE=1"] + ltd)
            elif name in ("dfn_export", "dfn_import", "pooled_history2"):
                lite_spv(name, src, ltd)
            elif name in ("downsample", "downsample_tl"):
                lite_spv(name, src, ltd)
                lite_spv(f"d3d_{name}", src, ["-DD3D_TEX=1", "-DD3D_UAV=1"] + ltd)
            else:
                lite_spv(f"{name}_f", src, ["-DENC_F32=1"] + ltd)
                if name == "enc0_stage_32_64":
                    lite_spv(f"{name}_f_w", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + ltd)
                    if ns.aco:  # the K = 32 reset path belongs to the ACO set
                        lite_spv(f"{name}_k32_f", src, ["-DENC_F32=1"] + ltd + ["-DLT_EMB_K32=1"])
                if name in flow_kernels:
                    slot = flow_kernels.index(name)
                    fw = 1 if slot > 0 else 0
                    lite_spv(f"{name}_fl", src, ["-DENC_F32=1", "-DFLOW=1", f"-DFLOW_SLOT={slot}", f"-DFLOW_WAIT={fw}"] + ltd)

        if name in lx_defs:  # the experimental level: the same kernels again as _lx (as gpu/CMakeLists.txt)
            lxd = [f"-D{x}" for x in lx_defs[name]]
            if name == "enc0_attr":
                add_spv("enc0_attr_f_lx", src, ["-DENC_F32=1"] + lxd)
                add_spv("enc0_attr_f_w_lx", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + lxd)
                add_spv("d3d_enc0_attr_f_lx", src, ["-DD3D_GUIDES=1", "-DENC_F32=1"] + lxd)
                add_spv("d3d_enc0_attr_f_w_lx", src, ["-DD3D_GUIDES=1", "-DENC_F32=1", "-DATTR_WIDE=1"] + lxd)
            else:
                add_spv(f"{name}_f_lx", src, ["-DENC_F32=1"] + lxd)
                if name == "enc0_stage_32_64":
                    add_spv(f"{name}_f_w_lx", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + lxd)
                    if ns.aco:
                        add_spv(f"{name}_k32_f_lx", src, ["-DENC_F32=1"] + lxd + ["-DLT_EMB_K32=1"])

        if name in plain_runtime:
            add_spv(name, src, [])

        if re.match(r"^(enc_block_.*_k8|enc_stage_|enc0_stage_|dec_)", name):
            if not name.startswith("enc_block_"):
                fsym = ["-DLT_SYM=1"] if name in ("enc0_stage_32_64", "dec_up_32_64_64", "dec_head_32_64") else []
                add_spv(f"{name}_f", src, ["-DENC_F32=1"] + fsym)
            if name in flow_kernels:
                slot = flow_kernels.index(name)
                fw = 1 if slot > 0 else 0
                add_spv(f"{name}_fl", src, ["-DENC_F32=1", "-DFLOW=1", f"-DFLOW_SLOT={slot}", f"-DFLOW_WAIT={fw}"])

        if name in ("ingest", "pack", "downsample", "downsample_tl"):
            add_spv(f"d3d_{name}", src, ["-DD3D_TEX=1", "-DD3D_UAV=1"])

        if name in ("ae", "enc0_attr"):
            out_n = "d3d_ae" if name == "ae" else "d3d_enc0_attr_f"
            add_spv(out_n, src, ["-DD3D_GUIDES=1", "-DENC_F32=1"])

        if name in ("enc0_attr", "post", "post_dlt"):
            add_spv(f"{name}_f", src, ["-DENC_F32=1"])

        if name in ("enc0_attr", "enc0_stage_32_64"):
            fsymw = ["-DLT_SYM=1"] if name == "enc0_stage_32_64" else []
            add_spv(f"{name}_f_w", src, ["-DENC_F32=1", "-DATTR_WIDE=1"] + fsymw)
            if name == "enc0_attr":
                add_spv("d3d_enc0_attr_f_w", src, ["-DD3D_GUIDES=1", "-DENC_F32=1", "-DATTR_WIDE=1"])

    # Longest-job-first: compile largest .comp sources first to prevent tail stalls.
    jobs.sort(key=lambda item: (-item[1], item[0]))

    def run_job(item):
        name, _, cmd = item
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"shader {name} failed:\n{res.stdout}")

    if jobs:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(job_limit, len(jobs))) as ex:
            futs = [ex.submit(run_job, item) for item in jobs]
            try:
                for fut in concurrent.futures.as_completed(futs):
                    fut.result()
            except BaseException:
                for f in futs:
                    f.cancel()
                concurrent.futures.wait(futs)
                raise

    expected = {f"{name}.spv" for name, _, _ in jobs}
    for spv in glob.glob(os.path.join(out_dir, "*.spv")):
        if os.path.basename(spv) not in expected:
            os.remove(spv)

    print(f"built {len(jobs)} runtime SPIR-V shaders in {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
