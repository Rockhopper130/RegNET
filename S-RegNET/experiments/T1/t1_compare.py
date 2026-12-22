"""Vertex distance of clean-up meshes to the CPU reference (val83_com/clean/after). Numbers only.

    python experiments/T1/t1_compare.py --dirs <dirA>,<dirB> --out <csv>
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np

REF = Path('~/shared_scratch/paper_20261016/val83_com/clean/after').expanduser()
TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dirs', required=True)
    ap.add_argument('--ref', default=str(REF))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = ['dir,subject,mean_mm,max_mm,n_diff,n_gt_0.001,n_gt_0.01,n_gt_0.1,bit_identical']
    for d in a.dirs.split(','):
        for s in TRIO:
            p = Path(d).expanduser() / f'{s}.surf'
            if not p.is_file():
                continue
            x, fx = nib.freesurfer.read_geometry(str(p))
            y, fy = nib.freesurfer.read_geometry(str(Path(a.ref).expanduser() / f'{s}.surf'))
            assert (fx == fy).all()
            e = np.linalg.norm(x.astype(np.float64) - y, axis=1)
            rows.append(f'{d},{s},{e.mean():.7f},{e.max():.5f},{(e > 0).sum()},{(e > 1e-3).sum()},'
                        f'{(e > 1e-2).sum()},{(e > 0.1).sum()},{bool((x == y).all())}')
            print(rows[-1], flush=True)
    Path(a.out).expanduser().write_text('\n'.join(rows) + '\n')


if __name__ == '__main__':
    main()
