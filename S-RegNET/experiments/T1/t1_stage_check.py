"""Where do the CPU and GPU clean-ups part? (numbers only)

Runs each stage of utils/t1_cleanup_gpu.py on the CPU and on the GPU from the
SAME input (the GPU output of the stage before), and prints how far apart the
two outputs are. Stages: targets (g05, ivb25), demons, backtrack, repair1,
snap40, fair, snap20.

    python experiments/T1/t1_stage_check.py --subject OASIS_OAS1_0115_MR1 --device cuda:0 --threads 32 \
        --out <dir> [--stages targets,demons,...]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
from nibabel.affines import apply_affine

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import t1_cleanup_gpu as C                                               # noqa: E402

V = Path('~/shared_scratch/paper_20261016/val83_com').expanduser()
DATA = Path('/shared/scratch/0/home/v_nishchay_nilabh/oasis_data')
CORTEX = '/shared/scratch/0/home/v_nishchay_nilabh/bandlimit_opt/fsaverage_labels'


def cmp_arr(a, b):
    d = np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64))
    return {'max': float(d.max()), 'mean': float(d.mean()), 'n_diff': int((d > 0).sum()),
            'n': int(d.size)}


def cmp_v(a, b):
    d = np.linalg.norm(a - b, axis=1)
    return {'max_mm': float(d.max()), 'mean_mm': float(d.mean()), 'n_diff': int((d > 0).sum()),
            'n_gt_0.001': int((d > 1e-3).sum()), 'n_gt_0.01': int((d > 1e-2).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subject', default='OASIS_OAS1_0115_MR1')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--threads', type=int, default=32)
    ap.add_argument('--stages', default='targets,demons,backtrack,repair1,snap40,fair,snap20')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    C.NT = a.threads
    gpu, cpu = torch.device(a.device), torch.device('cpu')
    stages = a.stages.split(',')
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    s = a.subject
    img = nib.load(str(DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s / 'norm_synthseg.nii.gz'))
    aff, labels = img.affine, np.asanyarray(img.dataobj).astype(np.int16)
    mask = np.load(DATA / 'scans' / s / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[C.WM].astype(np.uint8) > 0
    cras = apply_affine(aff, np.array(img.shape[:3], float) / 2.0)
    coords, faces = nib.freesurfer.read_geometry(str(V / 'clean/before' / f'{s}.surf'))
    v_start = coords.astype(np.float64) + cras
    f = faces.astype(np.int64)
    cortex = C.load_cortex_mask(CORTEX)
    rep = {}

    def log(k, d):
        rep[k] = d
        print(k, d, flush=True)
        (out / f'{s}_stage_check.json').write_text(json.dumps(rep, indent=1))

    t = time.time()
    tg, aff05 = C.build_targets(mask, labels, aff, gpu)
    log('time_targets_gpu_s', time.time() - t)
    if 'targets' in stages:
        t = time.time()
        tc, _ = C.build_targets(mask, labels, aff, cpu)
        log('time_targets_cpu_s', time.time() - t)
        for k in ('g05', 'ivb25'):
            for h in (0, 1):
                log(f'targets_{k}_{"lr"[h]}h', cmp_arr(tg[k][h], tc[k][h]))
        # hemisphere split alone
        sl = C.bbox(mask, C.PAD)
        hg, hc = C.hemi_masks(mask[sl], labels[sl], gpu), C.hemi_masks(mask[sl], labels[sl], None)
        log('hemi_split_diff_voxels', int((hg[0] != hc[0]).sum()))

    v_dem = C.as_saved(C.demons_step(v_start, f, mask, aff, tg['g05'], aff05, gpu), cras)
    if 'demons' in stages:
        t = time.time()
        v_dem_c = C.as_saved(C.demons_step(v_start, f, mask, aff, tg['g05'], aff05, cpu), cras)
        log('time_demons_cpu_s', time.time() - t)
        log('demons', cmp_v(v_dem, v_dem_c))

    v_bt = C.backtrack(v_start, v_dem, f, gpu) if C.hits(v_dem, f, gpu).any() else v_dem
    if 'backtrack' in stages:
        v_bt_c = C.backtrack(v_start, v_dem, f, cpu) if C.hits(v_dem, f, cpu).any() else v_dem
        log('backtrack', cmp_v(v_bt, v_bt_c))

    v_r = C.as_saved(C.repair(v_bt, f, gpu) if C.hits(v_bt, f, gpu).any() else v_bt, cras)
    if 'repair1' in stages:
        v_r_c = C.as_saved(C.repair(v_bt, f, cpu) if C.hits(v_bt, f, cpu).any() else v_bt, cras)
        log('repair1', cmp_v(v_r, v_r_c))

    v = v_r
    for name, fn in (('snap40', lambda x, d: C.snap(x, f, C.HemiSDF(tg['ivb25'], aff05, C.N_LH, d), cortex, d,
                                                     n_iter=40, **C.SNAP)),
                     ('fair', lambda x, d: C.fair(x, f, d)),
                     ('snap20', lambda x, d: C.snap(x, f, C.HemiSDF(tg['ivb25'], aff05, C.N_LH, d), cortex, d,
                                                     n_iter=20, **C.SNAP))):
        vg = C.as_saved(fn(v, gpu), cras)
        if name in stages:
            vc = C.as_saved(fn(v, cpu), cras)
            log(name, cmp_v(vg, vc))
        v = vg
    print('done', flush=True)


if __name__ == '__main__':
    main()
