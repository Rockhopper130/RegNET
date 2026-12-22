"""E7: are the folded 1 mm cells of the composed back-map real, or an artefact of checking a
curved map with straight edges? (numbers only)

The E6 check samples the back-map phi (utils/e6_chain.Ours: exp(-v_A), then the refined
field, then the affine) at the 1 mm voxel corners and calls a cell folded if any of its 8
corner det J (one-sided differences) is <= 0. phi is a composition of two maps that are each
piecewise trilinear on their own grids, so it is not trilinear on the 1 mm cells.
Here every 1 mm brain cell that the E6 check flags is cut into k^3 sub-cells (k = 2, 4, 8,
spacing 1/k mm); phi is evaluated at the (k+1)^3 sub-corners and the same 8-corner test is
run on every sub-cell. A cell stays "folded at k" if any of its sub-cells is folded; the
folded volume is the share of sub-cells that are folded. Control: --control random unflagged
brain cells, same test.

Per subject into <out>/<s>.json:
    n_brain_cells, n_flagged (E6 check at 1 mm, brain cells as E6: SynthSeg > 0 at the
    cell's first corner), for each k: cells still folded, folded sub-cells, folded volume
    (mm^3), smallest sub-cell det J; same for the control cells.

    python experiments/E7/e7_finecheck.py --run R --tag both --subjects <list> --out R/finecheck --workers 12
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')
import argparse          # noqa: E402
import json              # noqa: E402
import time              # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np       # noqa: E402
import nibabel as nib    # noqa: E402
import torch             # noqa: E402

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import e6_chain as E     # noqa: E402

KS = (2, 4, 8)


def corner_dets(T, k):
    """T (n, Ni, Nj, Nl, 3) mapped corner positions (voxel units, axes i, j, l), corner
    spacing 1/k. Returns the smallest 8-corner det J per cell, (n, Ni-1, Nj-1, Nl-1)."""
    di = (T[:, 1:] - T[:, :-1]) * k
    dj = (T[:, :, 1:] - T[:, :, :-1]) * k
    dl = (T[:, :, :, 1:] - T[:, :, :, :-1]) * k
    ni, nj, nl = (n - 1 for n in T.shape[1:4])
    m = None
    for c in range(8):
        oi, oj, ol = c & 1, (c >> 1) & 1, (c >> 2) & 1
        a = di[:, :, oj:oj + nj, ol:ol + nl]
        b = dj[:, oi:oi + ni, :, ol:ol + nl]
        d = dl[:, oi:oi + ni, oj:oj + nj, :]
        det = (a * np.cross(b, d)).sum(-1)
        m = det if m is None else np.minimum(m, det)
    return m


def subcheck(ch, sp, cells, k, chunk_pts=2_000_000):
    """cells (n, 3) voxel index of each cell's first corner -> (still folded per cell,
    folded sub-cells per cell, smallest det)."""
    g = np.arange(k + 1) / k
    off = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)      # (K^3, 3)
    per = max(1, chunk_pts // len(off))
    still, nsub, dmin = [], [], np.inf
    for a in range(0, len(cells), per):
        c = cells[a:a + per].astype(np.float64)
        p = (c[:, None, :] + off[None]).reshape(-1, 3)
        t = sp.to_vox(ch.phi(sp.to_world(p))).reshape(len(c), k + 1, k + 1, k + 1, 3)
        m = corner_dets(t, k)
        bad = (m <= 0).reshape(len(c), -1)
        still.append(bad.any(1))
        nsub.append(bad.sum(1))
        dmin = min(dmin, float(m.min()))
    return np.concatenate(still), np.concatenate(nsub), dmin


def job(task):
    s, method, out, threads, n_ctrl = task
    torch.set_num_threads(threads)
    o = Path(out) / f'{s}.json'
    if o.is_file():
        return
    t0 = time.time()
    tref = nib.load(str(E.DATA / 'scans' / E.TEMPLATE / 'seg35.nii.gz'))
    syn = np.asarray(nib.load(str(E.DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s /
                                  'norm_synthseg.nii.gz')).dataobj) > 0
    sp = E.Space(tref)
    nz = np.argwhere(syn)
    lo = np.maximum(nz.min(0) - E.MARGIN, 0)
    hi = np.minimum(nz.max(0) + E.MARGIN + 1, syn.shape)
    shape = tuple(hi - lo)
    ijk = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 3)
    if method == 'wayA_only':                       # Way A exp(-v) alone (no SVF, no affine)
        ch = E.Ours(s, 'ours_wayA_e7', sp)
        ch.ufw, ch.A = None, np.eye(4)
    else:
        ch = E.Ours(s, method, sp)
    tv = sp.to_vox(E.chunked(ch.phi, sp.to_world(ijk.astype(np.float64)))).reshape(shape + (3,))
    m1 = corner_dets(tv[None], 1)[0]                                     # same test at 1 mm
    brain = syn[tuple(slice(a, b - 1) for a, b in zip(lo, hi))]
    flag = (m1 <= 0) & brain
    cells = np.argwhere(flag) + lo
    row = {'subject': s, 'method': method, 'n_brain_cells': int(brain.sum()), 'n_flagged': int(len(cells)),
           'flagged_pct': float(100 * len(cells) / brain.sum()), 'det_min_1mm': float(m1[brain].min())}
    rng = np.random.default_rng(0)
    ok = np.argwhere(brain & ~flag)
    ctrl = ok[rng.choice(len(ok), min(n_ctrl, len(ok)), replace=False)] + lo
    for k in KS:
        for name, cc in (('', cells), ('ctrl_', ctrl)):
            if len(cc) == 0:
                row.update({f'{name}k{k}_still': 0, f'{name}k{k}_subcells': 0, f'{name}k{k}_vol_mm3': 0.0})
                continue
            st, ns, dm = subcheck(ch, sp, cc, k)
            row.update({f'{name}k{k}_still': int(st.sum()), f'{name}k{k}_subcells': int(ns.sum()),
                        f'{name}k{k}_vol_mm3': float(ns.sum() / k ** 3), f'{name}k{k}_det_min': dm})
    row['n_ctrl'] = int(len(ctrl))
    row['seconds'] = time.time() - t0
    o.write_text(json.dumps(row, indent=1))
    print(json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--tag', default='both')
    ap.add_argument('--method', default='ours_wayA_e7', help='ours_wayA_e7, ours_refined or wayA_only')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--control', type=int, default=20000)
    a = ap.parse_args()
    R = Path(a.run).expanduser()
    E.V83 = R
    E.WAYA['ours_wayA_e7'] = R / 'fits' / a.tag
    p = Path(a.subjects).expanduser()
    subs = E.TRIO if a.subjects == 'trio' else p.read_text().split() if p.is_file() else a.subjects.split(',')
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(job, [(s, a.method, str(out), a.threads, a.control) for s in subs]):
            pass
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
