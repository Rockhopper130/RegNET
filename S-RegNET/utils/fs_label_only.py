"""FreeSurfer 7.4.1 topology repair driven by the label map only (no MRI intensities).

Input: the map the other baselines read (label_map_baselines.py): class 3 of
scans/<s>/synthseg_white_onehot_v1.npy, split lh / rh by the nearest left vs right
SynthSeg label (pp_common.hemi_masks). OASIS volumes are already conformed
(256^3, 1 mm, LIA), so the volumes below share the label map's grid and affine.

Volumes built per subject in <out>/subjects/<s>/mri (all uint8, from the label map):
    filled.mgz  lh white interior 255, rh 127, else 0   (FreeSurfer's filled.mgz code)
    wm.mgz      white interior 110, else 0
    brain.mgz   white interior 110, other SynthSeg brain labels 80, background 0
    norm.mgz    copy of brain.mgz (mri_pretess wants an intensity volume)
mris_fix_topology always reads brain and wm; '-mri 0 -unmri 0' turns their terms off.

Per hemisphere, recon-all 7.4.1's -tessellate .. -fix commands (seed 1234), plus -mri 0 -unmri 0:
    mri_pretess filled.mgz H norm.mgz filled-pretessH.mgz
    mri_tessellate filled-pretessH.mgz H ?h.orig.nofix
    mris_extract_main_component ?h.orig.nofix ?h.orig.nofix
    mris_smooth -nw -seed 1234 ?h.orig.nofix ?h.smoothwm.nofix
    mris_inflate -no-save-sulc ?h.smoothwm.nofix ?h.inflated.nofix
    mris_sphere -q -p 6 -a 128 -seed 1234 ?h.inflated.nofix ?h.qsphere.nofix
    mris_fix_topology -mgz -sphere qsphere.nofix -inflated inflated.nofix -orig orig.nofix
                      -out orig.premesh -ga -seed 1234 -mri 0 -unmri 0 <s> <hemi>
    mris_euler_number ?h.orig.premesh
    mris_remesh --remesh --iters 3 --input ?h.orig.premesh --output ?h.orig
    mris_remove_intersection ?h.orig ?h.orig
    mris_euler_number ?h.orig
recon-all smooths nothing after this (its next step places the white surface with
intensities). Extra, labelled separately: mris_smooth -n 3 -nw (recon-all's Smooth2
settings) of ?h.orig -> ?h.orig.smooth3.

Writes <out>/meshes/fs_orig/<s>.surf and fs_orig_smooth3/<s>.surf (lh then rh, n_lh
stamp, surface RAS = world - volume centre; score with score_mesh.py --coords surf),
<out>/subjects/<s>/scripts/fs_label_only.log (every command and its output) and
<out>/timing/<s>_<hemi>.json (wall seconds per stage). Numbers only.

    source ~/shared_scratch/tools/env_baselines.sh
    ~/venv/bin/python utils/fs_label_only.py --subjects trio --out <dir> [--workers 6]
"""
import argparse
import json
import os
import re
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

HEMI_VAL = {'lh': 255, 'rh': 127}


def build_volumes(s, sd):
    t0 = time.perf_counter()
    scan, ref = sm.subject_ref(s)
    mask = np.asarray(np.load(scan / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0.5
    labels = np.asanyarray(nib.load(str(SYNTHSEG).format(s=s)).dataobj).astype(np.int64)
    lh, rh = hemi_masks(mask, labels)
    filled = np.where(lh, 255, np.where(rh, 127, 0)).astype(np.uint8)
    wm = np.where(mask, 110, 0).astype(np.uint8)
    brain = np.where(mask, 110, np.where(labels > 0, 80, 0)).astype(np.uint8)
    mri = sd / 'mri'
    for name, vol in (('filled', filled), ('wm', wm), ('brain', brain), ('norm', brain)):
        nib.save(nib.MGHImage(vol, ref.affine), str(mri / f'{name}.mgz'))
    return {'build_volumes': time.perf_counter() - t0,
            'vox_lh': int(lh.sum()), 'vox_rh': int(rh.sum())}


def sh(cmd, log, cwd):
    """Run one FreeSurfer command, echo it and its output into the log; wall seconds."""
    t0 = time.perf_counter()
    with open(log, 'a') as fh:
        fh.write(f'\n$ {" ".join(cmd)}\n'); fh.flush()
        r = subprocess.run(cmd, cwd=cwd, stdout=fh, stderr=subprocess.STDOUT)
    dt = time.perf_counter() - t0
    with open(log, 'a') as fh:
        fh.write(f'[exit {r.returncode}, {dt:.1f} s]\n')
    if r.returncode:
        raise RuntimeError(f'{cmd[0]} failed (exit {r.returncode}), see {log}')
    return dt


def euler(path, log, cwd):
    out = subprocess.run(['mris_euler_number', str(path)], cwd=cwd, capture_output=True, text=True)
    txt = out.stdout + out.stderr
    with open(log, 'a') as fh:
        fh.write(f'\n$ mris_euler_number {path}\n{txt}')
    m = re.search(r'= (-?\d+) --> (\d+) holes', txt)
    d = re.search(r'total defect index = (-?\d+)', txt)
    return {'chi': int(m.group(1)) if m else None, 'holes': int(m.group(2)) if m else None,
            'defect_index': int(d.group(1)) if d else None}


def run_hemi(s, hemi, out):
    sd = out / 'subjects' / s
    surf, mri, cwd = sd / 'surf', sd / 'mri', sd / 'scripts'
    log = cwd / f'fs_label_only_{hemi}.log'
    log.write_text(f'# {s} {hemi}  SUBJECTS_DIR={os.environ["SUBJECTS_DIR"]}\n')
    H = str(HEMI_VAL[hemi])
    p = lambda n: str(surf / f'{hemi}.{n}')
    pre = str(mri / f'filled-pretess{H}.mgz')
    t = {}
    t['pretess'] = sh(['mri_pretess', str(mri / 'filled.mgz'), H, str(mri / 'norm.mgz'), pre], log, cwd)
    t['tessellate'] = sh(['mri_tessellate', pre, H, p('orig.nofix')], log, cwd)
    t['main_component'] = sh(['mris_extract_main_component', p('orig.nofix'), p('orig.nofix')], log, cwd)
    t['smooth1'] = sh(['mris_smooth', '-nw', '-seed', '1234', p('orig.nofix'), p('smoothwm.nofix')], log, cwd)
    t['inflate1'] = sh(['mris_inflate', '-no-save-sulc', p('smoothwm.nofix'), p('inflated.nofix')], log, cwd)
    t['qsphere'] = sh(['mris_sphere', '-q', '-p', '6', '-a', '128', '-seed', '1234',
                       p('inflated.nofix'), p('qsphere.nofix')], log, cwd)
    t['fix_topology'] = sh(['mris_fix_topology', '-mgz', '-sphere', 'qsphere.nofix',
                            '-inflated', 'inflated.nofix', '-orig', 'orig.nofix', '-out', 'orig.premesh',
                            '-ga', '-seed', '1234', '-mri', '0', '-unmri', '0', s, hemi], log, cwd)
    info = {'euler_nofix': euler(p('orig.nofix'), log, cwd), 'euler_premesh': euler(p('orig.premesh'), log, cwd)}
    t['remesh'] = sh(['mris_remesh', '--remesh', '--iters', '3', '--input', p('orig.premesh'),
                      '--output', p('orig')], log, cwd)
    t['remove_intersection'] = sh(['mris_remove_intersection', p('orig'), p('orig')], log, cwd)
    info['euler_orig'] = euler(p('orig'), log, cwd)
    t['extra_smooth3'] = sh(['mris_smooth', '-n', '3', '-nw', '-seed', '1234', p('orig'), p('orig.smooth3')],
                            log, cwd)
    t['total_recon_all_stages'] = sum(v for k, v in t.items() if k != 'extra_smooth3')
    rec = {'subject': s, 'hemi': hemi, 'seconds': t, **info}
    (out / 'timing' / f'{s}_{hemi}.json').write_text(json.dumps(rec, indent=1))
    print(f'[fs] {s} {hemi}: {t["total_recon_all_stages"]:.0f} s, holes {info["euler_nofix"]["holes"]} -> {info["euler_orig"]["holes"]}', flush=True)
    return rec


def write_surf(out, s, name):
    sd = out / 'subjects' / s
    _, ref = sm.subject_ref(s)
    cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
    vs, fs = [], []
    for hemi in ('lh', 'rh'):
        v, f, vg = nib.freesurfer.read_geometry(str(sd / 'surf' / f'{hemi}.{name}'), read_metadata=True)
        c = np.asarray(vg.get('cras', np.zeros(3)), float)    # FreeSurfer tkr RAS = world - c_ras
        vs.append(v + c - cras); fs.append(f)
    path = out / 'meshes' / f'fs_{name.replace(".", "_")}' / f'{s}.surf'
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.freesurfer.write_geometry(str(path), np.concatenate(vs).astype(np.float32),
                                  np.concatenate([fs[0], fs[1] + len(vs[0])]).astype(np.int32),
                                  create_stamp=f'n_lh={len(vs[0])} subject={s}')


def main():
    ap = argparse.ArgumentParser(description='FreeSurfer label-only topology repair (numbers only)')
    ap.add_argument('--subjects', required=True, help='trio | comma list')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    out = Path(a.out).expanduser().resolve()
    os.environ['SUBJECTS_DIR'] = str(out / 'subjects')
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    subs = sm.SETS.get(a.subjects) or a.subjects.split(',')
    (out / 'timing').mkdir(parents=True, exist_ok=True)
    for s in subs:
        for d in ('mri', 'surf', 'scripts', 'label', 'tmp', 'touch'):
            (out / 'subjects' / s / d).mkdir(parents=True, exist_ok=True)
    with Pool(min(a.workers, len(subs))) as pool:
        vols = dict(zip(subs, pool.starmap(build_volumes, [(s, out / 'subjects' / s) for s in subs])))
    for s, v in vols.items():
        (out / 'timing' / f'{s}_volumes.json').write_text(json.dumps(v, indent=1))
    jobs = [(s, h, out) for s in subs for h in ('lh', 'rh')]
    with Pool(min(a.workers, len(jobs))) as pool:
        res = pool.starmap(run_hemi, jobs)
    for s in subs:
        for name in ('orig', 'orig.smooth3'):
            write_surf(out, s, name)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
