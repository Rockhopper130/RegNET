"""E1c: how fragile is the clean-up mesh? (numbers only)

Adds random vertex errors to the clean-up mesh (or, as a control, the fast mesh) (independent Gaussian per vertex,
scaled so the mean error length equals --levels mm) and counts crossing faces with
the scorer's exact test. Compares with the field fits' mean leftover (0.012 mm on
the 0.5 mm grid, about 0.06 mm on the 1 mm grid).

    python experiments/E1c/field_si_noise.py --subjects trio --levels 0.003,0.006,0.012,0.03,0.06 \\
        --out ~/shared_scratch/exp_20261216/E1c/noise.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from score_si_exact import exact_pairs                                      # noqa: E402

V83 = Path('~/shared_scratch/paper_20261016/val83_com').expanduser()
TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--levels', default='0.003,0.006,0.012,0.03,0.06')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--which', default='after', choices=('after', 'before'),
                    help='after = clean-up mesh, before = fast mesh (control)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for s in (TRIO if a.subjects == 'trio' else a.subjects.split(',')):
        v, f = nib.freesurfer.read_geometry(str(V83 / 'clean' / a.which / f'{s}.surf'))
        v, f = v.astype(np.float64), f.astype(np.int64)
        rng = np.random.default_rng(a.seed)
        e = rng.standard_normal(v.shape)
        e /= np.linalg.norm(e, axis=1).mean()
        for lv in [float(x) for x in a.levels.split(',')]:
            P = exact_pairs(v + lv * e, f)
            row = {'subject': s, 'mesh': a.which, 'mean_error_mm': lv, 'pairs': int(len(P)),
                   'faces_pct': float(100 * len(np.unique(P)) / len(f))}
            rows.append(row)
            print(row, flush=True)
            Path(a.out).expanduser().write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
