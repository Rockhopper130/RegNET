"""E1e: Way A fit on the GPU for a list of subjects, plus the one-sided fold check (numbers only).

Runs utils/field_gpu_fit.run_subject (E1d, not edited) once per subject (rep 1),
skips subjects whose <out>/rep1/<s>_timing.json exists, and then checks the fitted
field (full precision, before the float16 save) cell by cell with E1c's one-sided
det J (utils/field_si_fit.cell_dets: det J at the 8 corners of every grid cell).
Writes <out>/rep1/<s>_folds.json:
    cell_det_min, cell_det_le0_count_box, cell_det_le0_pct_box,
    cell_det_le0_count_band3mm, cell_det_le0_pct_band3mm   (cells whose lower corner
    node is within 3 mm of the fast mesh), fold_s (seconds for this check)

    python experiments/E1e/e1e_fit.py --subjects <file or comma list> --spacing 0.5 --smooth 0.01 \\
        --device cuda:0 --out ~/shared_scratch/exp_20261216/E1e/gpu
"""
import argparse
import faulthandler
import json
import signal
import sys
import time
from pathlib import Path

import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import field_gpu_fit as fgf                                              # noqa: E402
from field_si_fit import cell_dets                                       # noqa: E402

CAP = {}
_fit = fgf.fit


def _fit_capture(b, a, grid, args, smooth):
    v, curve = _fit(b, a, grid, args, smooth)
    CAP.update(v=v, grid=grid)
    return v, curve


fgf.fit = _fit_capture


class _Tree(cKDTree):
    """E1d's diagnostic 3 mm band query on all grid nodes, multi-threaded; keeps the result."""
    workers = 1

    def query(self, x, *a, **k):
        k.setdefault('workers', _Tree.workers)
        res = super().query(x, *a, **k)
        CAP['near'] = res[0] <= 3.0
        return res


fgf.cKDTree = _Tree


def fold_check(steps):
    v, grid = CAP['v'], CAP['grid']
    t0 = time.perf_counter()
    with torch.no_grad():
        u = fgf.expmap(v, grid, steps).cpu()
    cd = None
    for d in cell_dets(u, grid.h):
        cd = d if cd is None else torch.minimum(cd, d)
    cd = cd.numpy()
    near = CAP['near'].reshape(grid.shape)[:-1, :-1, :-1]           # E1d diag band, same grid
    bad = cd <= 0
    return {'cell_det_min': float(cd.min()), 'cell_det_le0_count_box': int(bad.sum()),
            'cell_det_le0_pct_box': float(100 * bad.mean()),
            'cell_det_le0_count_band3mm': int((bad & near).sum()),
            'cell_det_le0_pct_band3mm': float(100 * (bad & near).sum() / max(near.sum(), 1)),
            'cell_det_min_band3mm': float(cd[near].min()), 'cells': int(cd.size),
            'cells_band3mm': int(near.sum()), 'fold_s': time.perf_counter() - t0}


def main():
    ap = argparse.ArgumentParser(description='E1e: Way A GPU fit + one-sided fold check')
    ap.add_argument('--subjects', required=True, help='file with one per line, or comma list')
    ap.add_argument('--spacing', type=float, default=0.5)
    ap.add_argument('--smooth', type=float, default=0.01)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--steps', type=int, default=7)
    ap.add_argument('--jac_w', type=float, default=10.0)
    ap.add_argument('--jac_eps', type=float, default=0.1)
    ap.add_argument('--margin', type=float, default=8.0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True)
    ap.add_argument('--claim', default='', help='dir for per-subject claim folders (several workers, one list)')
    args = ap.parse_args()
    faulthandler.register(signal.SIGUSR1)                    # kill -USR1 <pid> prints the stack
    args.reps = 1
    torch.set_num_threads(args.threads)
    _Tree.workers = args.threads
    fgf.DEV = torch.device(args.device)
    out = Path(args.out).expanduser()
    (out / 'rep1').mkdir(parents=True, exist_ok=True)
    p = Path(args.subjects).expanduser()
    subs = p.read_text().split() if p.is_file() else args.subjects.split(',')
    torch.zeros(1, device=fgf.DEV)
    for s in subs:
        if (out / 'rep1' / f'{s}_folds.json').is_file():
            continue
        if args.claim:
            try:
                (Path(args.claim).expanduser() / s).mkdir(parents=True)
            except FileExistsError:
                continue
        try:
            fgf.run_subject(s, 1, args, out)
        except torch.cuda.OutOfMemoryError:
            if args.claim:
                (Path(args.claim).expanduser() / s).rmdir()
            print(f'[{s}] out of GPU memory, claim released, stopping this worker', flush=True)
            raise SystemExit(3)
        row = fold_check(args.steps)
        (out / 'rep1' / f'{s}_folds.json').write_text(json.dumps({'subject': s, **row}, indent=1))
        print(f'[{s}] folds {row}', flush=True)
        CAP.clear()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
