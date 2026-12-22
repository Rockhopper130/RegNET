"""E0b: how far the clean-up moved each vertex (same faces before and after). Numbers only.

    python experiments/E0b/e0b_move.py --clean <E0b>/clean --arms ctrl,jac0,jac0_nrm0 --out <E0b>/move.csv
reads <clean>/<arm>/{before,after}/<s>.surf and <clean>/<arm>/walls.txt (wall seconds).
"""
import argparse
import csv
import re
from pathlib import Path

import nibabel as nib
import numpy as np

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']
THR = (0.01, 0.1, 0.5, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clean', required=True)
    ap.add_argument('--arms', default='ctrl,jac0,jac0_nrm0')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for arm in a.arms.split(','):
        d = Path(a.clean) / arm
        walls = {}
        if (d / 'walls.txt').is_file():
            for ln in (d / 'walls.txt').read_text().splitlines():
                m = re.match(r'(\S+) exit=(\d+) wall_s=(\d+)', ln)
                if m:
                    walls[m[1]] = (int(m[2]), int(m[3]))
        for s in TRIO:
            vb, fb = nib.freesurfer.read_geometry(str(d / 'before' / f'{s}.surf'))
            va, fa = nib.freesurfer.read_geometry(str(d / 'after' / f'{s}.surf'))
            assert np.array_equal(fb, fa), f'{arm} {s}: faces differ'
            mv = np.linalg.norm(va - vb, axis=1)
            row = {'arm': arm, 'subject': s, 'mean_mm': mv.mean(), 'p50_mm': np.median(mv),
                   'p95_mm': np.percentile(mv, 95), 'p99_mm': np.percentile(mv, 99),
                   'max_mm': mv.max(),
                   **{f'moved_gt{t}_pct': 100 * (mv > t).mean() for t in THR},
                   'exit': walls.get(s, ('', ''))[0], 'wall_s': walls.get(s, ('', ''))[1]}
            rows.append(row)
            print(' '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}'
                           for k, v in row.items()), flush=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
