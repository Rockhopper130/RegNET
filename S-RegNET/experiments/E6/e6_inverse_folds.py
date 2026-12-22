"""E6 follow-up: one-sided 8-corner fold check of a Way A field on its own grid, in both
directions. exp(+v) moves the mesh forward (template side -> subject side, what the
E1f fit checks); exp(-v) is the backward map used by the pull (mesh point -> template).

    python experiments/E6/e6_inverse_folds.py --method ours_wayA_e1f --out <E6>/inverse_folds_e1f.csv
"""
import argparse
import csv
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import numpy as np                                                         # noqa: E402
import torch                                                               # noqa: E402
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from e6_chain import WAYA, V83, waya_grid, expmap, cell_dets               # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--method', default='ours_wayA_e1f')
ap.add_argument('--out', required=True)
a = ap.parse_args()
subs = (V83 / 'subjects.txt').read_text().split()
rows = []
with torch.no_grad():
    for s in subs:
        g, v = waya_grid(np.load(WAYA[a.method] / f'{s}_field.npz'))
        r = {'subject': s}
        for name, sign in (('fwd', 1), ('bwd', -1)):
            c = torch.stack(cell_dets(expmap(sign * v, g, 7), g.h)).amin(0)
            r[f'{name}_cell_det_min'] = float(c.min())
            r[f'{name}_folded_cells'] = int((c <= 0).sum())
            r[f'{name}_folded_pct'] = float(100 * (c <= 0).float().mean())
        rows.append(r)
        print(r, flush=True)
with open(a.out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for k in rows[0]:
    if k != 'subject':
        x = np.array([r[k] for r in rows], float)
        print(f'{k}: mean {x.mean():.6g} min {x.min():.6g} max {x.max():.6g} '
              f'subjects>0 {int((x > 0).sum()) if "folded" in k else "-"}')
