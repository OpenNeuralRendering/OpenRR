"""check_aco_set.py <opennr-rr folder> : every shaders-aco kernel has its ACO record for both RX 9000 targets, as the
runtime checks it (D3dDevice::load: the FNV hash of the SPIR-V names the record). A kernel without one does not run on
RX 9000 in D3D12. Files that are neither a record nor a manifest are refused. Run it on the folder that ships."""
import json, pathlib, sys


def fnv(data):
    h = 1469598103934665603
    for b in data:
        h = (h ^ b) * 1099511628211 & (1 << 64) - 1
    return f"{h:016x}"


root = pathlib.Path(sys.argv[1])
spvs = sorted((root / "shaders-aco").glob("*.spv"))
bad = [] if spvs else ["no shaders-aco kernels"]
for target in ("gfx1200", "gfx1201"):
    d = root / "aco" / target / "openrr-d3d12-v1"
    records = json.loads((d / "manifest.json").read_text())["records"]
    for spv in spvs:
        key = fnv(spv.read_bytes())
        r = records.get(key)
        layout = "views" if spv.stem.startswith("d3d_") else "sampled"
        if r is None or r["layout"] != layout or not (d / (key + ".nrp")).is_file():
            bad.append(f"{target}: {spv.name} ({key}) has no record")
    ship = {"manifest.json", "manifest.msgpack"} | {k + ".nrp" for k in records}
    extra = [p for p in d.rglob("*") if p.is_file() and p.relative_to(d).as_posix() not in ship]
    if extra:
        bad.append(f"{target}: {len(extra)} files that do not ship, as {extra[0].relative_to(root).as_posix()}")
print("\n".join(bad) or f"{len(spvs)} kernels, each with its record on gfx1200 and gfx1201")
sys.exit(bool(bad))
