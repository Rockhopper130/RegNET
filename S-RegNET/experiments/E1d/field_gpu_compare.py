"""Compare E1d GPU Way A outputs with the E1b CPU outputs (numbers only).

Per subject: vertex distance (mm) GPU vs CPU for the field-only mesh and the
field + repair mesh, both GPU runs; Dice and leftover from the JSONs.

    python experiments/E1d/field_gpu_compare.py --e1d ~/shared_scratch/exp_20261216/E1d \\
        --e1b ~/shared_scratch/exp_20261216/E1b --out <E1d>/compare.csv
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import nibabel as nib

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e1d', required=True)
    ap.add_argument('--e1b', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    d, b = Path(a.e1d).expanduser(), Path(a.e1b).expanduser()
    rows = []
    for s in TRIO:
        for rep in (1, 2):
            for kind, gdir, cdir in (('field', f'gpu/rep{rep}', 'fits/h1_s0.01'),
                                     ('field+repair', f'gpu/rep{rep}_repair', 'fits/h1_s0.01_repair')):
                g = d / gdir / f'{s}.surf'
                if not g.is_file():
                    continue
                vg = nib.freesurfer.read_geometry(str(g))[0]
                vc = nib.freesurfer.read_geometry(str(b / cdir / f'{s}.surf'))[0]
                dist = np.linalg.norm(vg.astype(np.float64) - vc, axis=1)
                row = {'subject': s, 'rep': rep, 'mesh': kind, 'max_mm': dist.max(),
                       'mean_mm': dist.mean(), 'p99_mm': np.percentile(dist, 99),
                       'share_gt_0.001mm': (dist > 1e-3).mean(), 'share_gt_0.01mm': (dist > 1e-2).mean()}
                if kind == 'field':
                    jg = json.loads((d / gdir / f'{s}_timing.json').read_text())
                    jc = json.loads((b / cdir / f'{s}.json').read_text())
                    row.update(res_mean_gpu=jg['res_mm']['mean'], res_mean_cpu=jc['res_mm']['mean'],
                               dice_after_gpu=jg['dice3_after_phi'], dice_after_cpu=jc['dice3_after_phi'],
                               dice_before_gpu=jg['dice3_before'], dice_before_cpu=jc['dice3_before'])
                rows.append(row)
                print({k: (round(x, 6) if isinstance(x, float) else x) for k, x in row.items()}, flush=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(a.out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
