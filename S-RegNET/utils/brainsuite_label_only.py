"""BrainSuite 23a topology repair driven by the label map only.

Same input map and hemisphere split as label_map_baselines.py / fs_label_only.py:
class 3 of scans/<s>/synthseg_white_onehot_v1.npy, lh / rh by pp_common.hemi_masks.
Per hemisphere (BrainSuite's cortical-surface settings):
    tca -i <hemi>.mask.nii.gz -o <hemi>.tca.nii.gz -m <max_fix>   (default 200 skips large fixes)
    [dewisp -i <hemi>.tca.nii.gz -o <hemi>.dewisp.nii.gz]          (--dewisp)
    dfs -i <last mask> -o <hemi>.dfs -n 10 -a 0.5 -w 5 -nz          (inner cortex smoothing)
.dfs vertices are voxel index x voxel size (mm, array order). BrainSuite reorients LIA input
to RAS on read, so each mask is written in RAS (nib.as_closest_canonical) and the vertices are
mapped to world with that RAS affine, then to surface RAS = world - volume centre.

Writes <out>/meshes/<tag>/<s>.surf (lh then rh, n_lh stamp; score with score_mesh.py
--coords surf), <out>/work/<s>/bs_label_only.log (every command and its output),
<out>/timing/<tag>_<s>_<hemi>.json. Numbers only.

    source ~/shared_scratch/tools/env_baselines.sh
    ~/venv/bin/python utils/brainsuite_label_only.py --subjects trio --out <dir> [--max_fix 100000]
"""
import argparse
import json
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine

import sys
sys.path.append(str(Path('~/shared_scratch/pp_campaign/code').expanduser()))   # pp_common
import score_mesh as sm                         # puts the repo on sys.path
from label_map_baselines import SYNTHSEG
from pp_common import hemi_masks


def read_dfs(path):
    """BrainSuite .dfs: 184-byte header (magic 'DFS_LE v2.0'), int32 triangles, float32 vertices."""
    b = Path(path).read_bytes()
    assert b[:6] == b'DFS_LE', b[:12]
    hdr = np.frombuffer(b[12:40], '<i4')        # hdrsize, mdoffset, pdoffset, nTriangles, nVertices, nStrips, stripSize
    hs, nt, nv = int(hdr[0]), int(hdr[3]), int(hdr[4])
    f = np.frombuffer(b[hs:hs + 12 * nt], '<i4').reshape(nt, 3).astype(np.int64)
    v = np.frombuffer(b[hs + 12 * nt:hs + 12 * nt + 12 * nv], '<f4').reshape(nv, 3).astype(np.float64)
    return v, f


def sh(cmd, log):
    t0 = time.perf_counter()
    with open(log, 'a') as fh:
        fh.write(f'\n$ {" ".join(cmd)}\n'); fh.flush()
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
    dt = time.perf_counter() - t0
    with open(log, 'a') as fh:
        fh.write(f'[exit {r.returncode}, {dt:.1f} s]\n')
    if r.returncode:
        raise RuntimeError(f'{cmd[0]} failed (exit {r.returncode}), see {log}')
    return dt


def run(s, out, tag, max_fix, dewisp):
    wd = out / 'work' / tag / s
    wd.mkdir(parents=True, exist_ok=True)
    log = wd / 'bs_label_only.log'
    log.write_text(f'# {s}\n')
    t0 = time.perf_counter()
    scan, ref = sm.subject_ref(s)
    mask = np.asarray(np.load(scan / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0.5
    labels = np.asanyarray(nib.load(str(SYNTHSEG).format(s=s)).dataobj).astype(np.int64)
    hemis = dict(zip(('lh', 'rh'), hemi_masks(mask, labels)))
    t_build = time.perf_counter() - t0
    vox = np.array(ref.header.get_zooms()[:3], float)
    cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
    vs, fs = [], []
    for hemi, m in hemis.items():
        t = {'build_mask': t_build / 2}
        src = wd / f'{hemi}.mask.nii.gz'
        img = nib.as_closest_canonical(nib.Nifti1Image(m.astype(np.uint8), ref.affine))
        nib.save(img, str(src))
        m = np.asanyarray(img.dataobj) > 0
        tca = wd / f'{hemi}.tca.nii.gz'
        t['tca'] = sh(['tca', '-i', str(src), '-o', str(tca), '-m', str(max_fix), '--timer'], log)
        last = tca
        if dewisp:
            last = wd / f'{hemi}.dewisp.nii.gz'
            t['dewisp'] = sh(['dewisp', '-i', str(tca), '-o', str(last)], log)
        dfs = wd / f'{hemi}.dfs'
        t['dfs'] = sh(['dfs', '-i', str(last), '-o', str(dfs), '-n', '10', '-a', '0.5', '-w', '5', '-nz'], log)
        t['total'] = sum(t.values())
        v, f = read_dfs(dfs)
        vs.append(apply_affine(img.affine, v / vox) - cras); fs.append(f)
        fixed = np.asanyarray(nib.load(str(last)).dataobj) > 0
        rec = {'subject': s, 'hemi': hemi, 'seconds': t, 'vox_in': int(m.sum()), 'vox_out': int(fixed.sum()),
               'vox_added': int((fixed & ~m).sum()), 'vox_removed': int((m & ~fixed).sum())}
        (out / 'timing' / f'{tag}_{s}_{hemi}.json').write_text(json.dumps(rec, indent=1))
        print(f'[bs] {s} {hemi}: {t["total"]:.1f} s, +{rec["vox_added"]} -{rec["vox_removed"]} vox', flush=True)
    path = out / 'meshes' / tag / f'{s}.surf'
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.freesurfer.write_geometry(str(path), np.concatenate(vs).astype(np.float32),
                                  np.concatenate([fs[0], fs[1] + len(vs[0])]).astype(np.int32),
                                  create_stamp=f'n_lh={len(vs[0])} subject={s}')


def main():
    ap = argparse.ArgumentParser(description='BrainSuite label-only topology repair (numbers only)')
    ap.add_argument('--subjects', required=True, help='trio | comma list')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max_fix', type=int, default=100000, help='tca -m (largest fix in voxels)')
    ap.add_argument('--dewisp', action='store_true')
    ap.add_argument('--tag', default=None, help='output subfolder (default bs_m<max_fix>[_dewisp])')
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out).expanduser().resolve()
    tag = a.tag or f'bs_m{a.max_fix}' + ('_dewisp' if a.dewisp else '')
    (out / 'timing').mkdir(parents=True, exist_ok=True)
    subs = sm.SETS.get(a.subjects) or a.subjects.split(',')
    with Pool(min(a.workers, len(subs))) as p:
        p.starmap(run, [(s, out, tag, a.max_fix, a.dewisp) for s in subs])


if __name__ == '__main__':
    main()
