"""E6 follow-up: 8-corner fold count of a composed pull map sampled at the 1 mm voxel
centres moved by a constant shift (a translation has no folds). Shows how much of the
1 mm fold count depends on where the samples land in the 192^3 SVF grid.

    python experiments/E6/e6_phase.py --subjects trio --out <E6>/phase_check.json
"""
import argparse
import json
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np                                                         # noqa: E402
import nibabel as nib                                                      # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import e6_chain                                                            # noqa: E402
from e6_chain import (DATA, TRIO, V83, Ours, Space, chunked, health)       # noqa: E402

SHIFTS = [(0, 0, 0), (0.5, 0, 0), (0, 0.5, 0), (0, 0, 0.5), (0.5, 0.5, 0.5), (0.33, 0.67, 0.2)]
ap = argparse.ArgumentParser()
ap.add_argument('--subjects', default='trio')
ap.add_argument('--methods', default='ours_refined,ours_wayA_e1f')
ap.add_argument('--out', required=True)
ap.add_argument('--waya_on', default='',
                help='stages to which the E1f Way A field is added, e.g. ours_affine,ours_network')
ap.add_argument('--shifts', default='all', help="'all' or 'zero'")
a = ap.parse_args()
for st in filter(None, a.waya_on.split(',')):
    e6_chain.WAYA[st] = e6_chain.WAYA['ours_wayA_e1f']
if a.shifts == 'zero':
    SHIFTS = SHIFTS[:1]
subs = TRIO if a.subjects == 'trio' else (V83 / 'subjects.txt').read_text().split()
res = {}
for s in subs:
    simg = nib.load(str(DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s / 'norm_synthseg.nii.gz'))
    syn = np.asarray(simg.dataobj).astype(np.int16)
    sp = Space(simg)
    nz = np.argwhere(syn > 0)
    lo, hi = np.maximum(nz.min(0) - 10, 0), np.minimum(nz.max(0) + 11, syn.shape)
    shape = tuple(hi - lo)
    brain = syn[tuple(slice(p, q) for p, q in zip(lo, hi))] > 0
    ijk = np.stack(np.meshgrid(*[np.arange(p, q) for p, q in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 3)
    for m in a.methods.split(','):
        ch = Ours(s, m, sp)
        for sh in SHIFTS:
            xw = sp.to_world(ijk + np.array(sh, float))
            tv = sp.to_vox(chunked(ch.phi, xw)) - np.array(sh, float)
            h = health(tv.reshape(shape + (3,)), shape, brain, sp)[0]
            res.setdefault(s, {}).setdefault(m, {})[str(sh)] = h['fold_cell_brain_pct']
            print(s, m, sh, round(h['fold_cell_brain_pct'], 4), flush=True)
open(a.out, 'w').write(json.dumps(res, indent=1))
