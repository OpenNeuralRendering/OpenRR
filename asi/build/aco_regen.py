#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture ACO records for a folder of SPIR-V with the per-kernel policy of an existing package.

    aco_regen.py REF SPV_DIR OUT_ACO [build_aco_records.py options]

REF is a package's opennr-rr folder (shaders-aco and aco inside). Each kernel in SPV_DIR is captured the way its
own record in REF was, or, when the kernel changed, the record of the kernel of the same name (precision, cmat
address, sticky FP16_OVFL, wave size; read from the records, not from the manifest's option lists), for gfx1201
and gfx1200. Afterwards every record that exists in both sets is compared byte for byte. Run from the repository
root on Linux, after mesa/build_capture_263.sh.
"""
import json, os, subprocess, sys
from pathlib import Path
from build_aco_records import LAYOUT, fnv

TOOLS = Path('build/mesa-comparison/mesa-263-drirc-toolchain')

def main():
    ref, spv, out = map(Path, sys.argv[1:4])
    stems = {p.stem for p in spv.glob('*.spv')}
    worst = 0
    for target in ('gfx1201', 'gfx1200'):
        ref_dir = ref/'aco'/target/LAYOUT
        manifest = json.loads((ref_dir/'manifest.json').read_text())
        opt, records = manifest['compile_options'], manifest['records']
        key = lambda p: f'{fnv(p.read_bytes()):016x}'
        policy = {Path(r['spv']).stem: r for r in records.values()}   # one name per record: the folder has the rest
        policy.update((p.stem, records[key(p)]) for p in (ref/'shaders-aco').glob('*.spv'))
        policy.update((p.stem, records[key(p)]) for p in spv.glob('*.spv') if key(p) in records)
        unknown = stems - set(policy)
        if unknown:
            sys.exit('no kernel of that name in the reference: ' + ' '.join(sorted(unknown)))
        pick = lambda test: sorted(s for s in stems if test(policy[s]))
        native = pick(lambda r: r['precision'] == 'native')
        cmd = [sys.executable, 'asi/build/build_aco_records.py', '--target', target, '--out', str(out), str(spv),
               '--toolchain', str(TOOLS/'toolchain.json'), '--capture', str(TOOLS/'aco_capture'),
               '--capture-dir', str(out.with_name(out.name + '-capture')/target),   # OUT_ACO ships
               '--precision', opt['precision'], '--matrix-loads', opt['matrix_loads'],
               # without a native kernel the split would fall back to "every *_lt / *_lx is native"
               *(['--precision-split', '--precision-native-only', *native] if native else []),
               '--cmat-address-shaders', *pick(lambda r: r['cmat_address']),
               '--sticky-fp16-ovfl-shaders', *pick(lambda r: r['sticky_fp16_ovfl']),
               '--wave64-shaders', *pick(lambda r: r['wave_size'] == 64),
               *sys.argv[4:]]
        for r in records.values():
            if r['precision'] not in ('native', opt['precision']) or r['cu_mode'] or r['wgp_mode'] \
                    or r['sample_wait_zero'] or r['shared_cmat'] != 'off':
                sys.exit(f'{r["spv"]}: a policy this script does not pass on')
        env = dict(os.environ, DRIRC_CONFIGDIR=str(Path('build/mesa-comparison/mesa-263-drirc/drirc').resolve()))
        subprocess.run(cmd, env=env, check=True, stdout=subprocess.DEVNULL)
        new = {p.name: p.read_bytes() for p in (out/target/LAYOUT).glob('*.nrp')}
        same = [n for n, b in new.items() if (ref_dir/n).is_file() and (ref_dir/n).read_bytes() == b]
        differ = sorted(n for n in new if (ref_dir/n).is_file() and n not in same)
        print(f'{target}: {len(new)} records, {len(same)} byte-identical to the reference, {len(differ)} differ, '
              f'{len(new) - len(same) - len(differ)} not in the reference')
        for n in differ:
            print('  differs:', n)
        worst |= bool(differ)
    sys.exit(worst)

if __name__ == '__main__':
    main()
