"""E1g: 8-corner fold check of the reverse field exp(-v) for saved fields (numbers only).

For each <dir>/<s>_field.npz (v float32, lo, h), computes the smallest 8-corner det J per cell
of exp(-v) (and of exp(+v) again, as a control), on the field as saved and after rounding v
to float16, over the whole box and over cells within 3 mm of the fast mesh.
Writes <dir>/<s>_folds_inv.json. Skips subjects that already have it.

    python experiments/E1g/e1g_inverse_folds.py --dir <fits/tag> --subjects <file or comma list> --device cuda:0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import field_gpu_fit as fgf                                              # noqa: E402
from field_gpu_fit import Grid, V83                                      # noqa: E402
from e1f_fit import fold_row                                             # noqa: E402
from e1g_fit import cell_min_dir                                         # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--subjects', required=True)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--steps', type=int, default=7)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    fgf.DEV = torch.device(a.device)
    d = Path(a.dir).expanduser()
    p = Path(a.subjects).expanduser()
    subs = p.read_text().split() if p.is_file() else a.subjects.split(',')
    for s in subs:
        f = d / f'{s}_field.npz'
        o = d / f'{s}_folds_inv.json'
        if o.is_file() or not (d / f'{s}_timing.json').is_file():
            continue
        t0 = time.perf_counter()
        z = np.load(f)
        v = torch.from_numpy(z['v']).unsqueeze(0).to(fgf.DEV)
        h, lo = float(z['h']), z['lo']
        n = np.array(z['v'].shape[1:][::-1])
        grid = Grid(lo, lo + (n - 1.5) * h, h)
        assert tuple(grid.shape) == tuple(z['v'].shape[1:]), (grid.shape, z['v'].shape)
        b, _ = nib.freesurfer.read_geometry(str(V83 / 'clean/before' / f'{s}.surf'))
        nodes = grid.centres().reshape(grid.shape + (3,))[:-1, :-1, :-1].reshape(-1, 3)
        row = {'subject': s, 'cells': int(np.prod(n - 1))}
        near = None
        for name, x in (('inv_', -v), ('inv_f16_', -v.half().float()), ('fwd_', v)):
            cd = cell_min_dir(x, grid, a.steps).cpu().numpy()
            if near is None:
                near = (cKDTree(b).query(nodes, distance_upper_bound=3.0, workers=a.threads)[0] <= 3.0
                        ).reshape(cd.shape)
                row['cells_band3mm'] = int(near.sum())
            row.update(fold_row(cd, near, name))
        row['seconds'] = time.perf_counter() - t0
        o.write_text(json.dumps(row, indent=1))
        print(f"[{s}] inv min {row['inv_cell_det_min']:.4f} folded {row['inv_cell_det_le0_count_box']} "
              f"({row['inv_cell_det_le0_pct_box']:.3f} %), f16 {row['inv_f16_cell_det_le0_count_box']} | "
              f"fwd min {row['fwd_cell_det_min']:.4f} folded {row['fwd_cell_det_le0_count_box']} | "
              f"{row['seconds']:.1f}s", flush=True)
        del v
        if fgf.DEV.type == 'cuda':
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
