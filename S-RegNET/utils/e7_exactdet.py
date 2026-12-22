"""E7: exact pointwise det J of the composed back-map (numbers only).

The back-map phi (utils/e6_chain.Ours: Way A exp(-v_A), then the refined field exp(v), then
the COM affine) is a composition of trilinear interpolations, so its Jacobian exists
everywhere except on grid faces. Here phi is rebuilt with the same torch ops (grid_sample,
same padding and corner conventions as e6_chain) in float64, and its exact Jacobian
(subject voxel -> template voxel) is taken by autograd at --per_cell random points inside
every 1 mm brain cell (cell = unit cube at a voxel whose SynthSeg label > 0, as E6).
A point is folded if det J <= 0. Also reported: cells with at least one folded point.
It checks the map itself, not a straight-edge (finite-difference) copy of it.

Per subject into <out>/<s>.json. Methods: ours_wayA_e7 (full chain), ours_refined, and
any E6 method (with --v83 / --waya pointing at the E6 inputs).

    python utils/e7_exactdet.py --v83 R --waya R/fits/both --method ours_wayA_e7 \\
        --subjects <list> --out R/exactdet --workers 12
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
import torch.nn.functional as F  # noqa: E402

import e6_chain as E     # noqa: E402


def make_phi(ch, sp):
    M, Mi = (torch.tensor(m, dtype=torch.float64) for m in (sp.M, sp.Mi))
    N = torch.tensor(sp.N[::-1].copy(), dtype=torch.float64)               # (K, J, I) sizes
    cras = torch.tensor(sp.cras, dtype=torch.float64)
    A = torch.tensor(ch.A, dtype=torch.float64)
    ufw = None if ch.ufw is None else ch.ufw.double()
    wa = None
    if ch.wa is not None:
        g = ch.wa[0]
        wa = (ch.wa[2].double(), torch.tensor(g.lo, dtype=torch.float64), g.scale.double())

    def phi(ijk):
        """subject voxel coords (n,3) -> template voxel coords (n,3), differentiable."""
        x = ijk @ M[:3, :3].T + M[:3, 3]
        if wa is not None:
            u, lo, sc = wa
            gpt = ((x - cras - lo) * sc - 1).view(1, -1, 1, 1, 3)
            x = x + F.grid_sample(u, gpt, mode='bilinear', padding_mode='zeros',
                                  align_corners=True).view(3, -1).T
        v = x @ Mi[:3, :3].T + Mi[:3, 3]
        n = (2 * v.flip(1) + 1) / N - 1
        if ufw is not None:
            n = n + F.grid_sample(ufw, n.view(1, -1, 1, 1, 3), mode='bilinear', padding_mode='border',
                                  align_corners=False).view(3, -1).T
        p = n @ A[:3, :3].T + A[:3, 3]
        return (((p + 1) * N - 1) / 2).flip(1)

    return phi


def job(task):
    s, a = task
    torch.set_num_threads(a['threads'])
    o = Path(a['out']) / f'{s}.json'
    if o.is_file():
        return
    t0 = time.time()
    tref = nib.load(str(E.DATA / 'scans' / E.TEMPLATE / 'seg35.nii.gz'))
    syn = np.asarray(nib.load(str(E.DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s /
                                  'norm_synthseg.nii.gz')).dataobj) > 0
    sp = E.Space(tref)
    ch = E.Ours(s, a['method'], sp)
    phi = make_phi(ch, sp)
    with torch.no_grad():                                                 # check: same map as e6_chain
        c = np.argwhere(syn)[:1000].astype(np.float64) + 0.37
        d = np.abs(phi(torch.from_numpy(c)).numpy() - sp.to_vox(ch.phi(sp.to_world(c)))).max()
    cells = np.argwhere(syn[:-1, :-1, :-1])
    rng = np.random.default_rng(0)
    k = a['per_cell']
    n_bad, dmin, cell_bad, dets_lo = 0, np.inf, np.zeros(len(cells), bool), []
    per = max(1, a['chunk'] // k)
    for i in range(0, len(cells), per):
        cc = cells[i:i + per]
        x = torch.from_numpy((np.repeat(cc, k, 0) + rng.random((len(cc) * k, 3))).astype(np.float64))
        x.requires_grad_(True)
        t = phi(x)
        J = torch.stack([torch.autograd.grad(t[:, r].sum(), x, retain_graph=r < 2)[0] for r in range(3)], 1)
        det = torch.linalg.det(J).numpy()
        bad = det <= 0
        n_bad += int(bad.sum())
        dmin = min(dmin, float(det.min()))
        cell_bad[i:i + len(cc)] = bad.reshape(len(cc), k).any(1)
        dets_lo.append(np.sort(det)[:100])
    row = {'subject': s, 'method': a['method'], 'n_cells': int(len(cells)), 'per_cell': k,
           'n_points': int(len(cells) * k), 'points_folded': n_bad,
           'points_folded_pct': float(100 * n_bad / (len(cells) * k)),
           'cells_with_folded_point': int(cell_bad.sum()),
           'cells_with_folded_point_pct': float(100 * cell_bad.mean()),
           'det_min': dmin, 'det_p_lowest100': [float(v) for v in np.sort(np.concatenate(dets_lo))[:5]],
           'max_diff_vs_e6_phi_vox': float(d), 'seconds': time.time() - t0}
    o.write_text(json.dumps(row, indent=1))
    print(json.dumps(row), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--v83', required=True, help='dir with eval/flows/<s>_{symM50,baseline}.npz')
    ap.add_argument('--waya', default='', help='Way A field dir for --method')
    ap.add_argument('--method', default='ours_wayA_e7')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--out', required=True)
    ap.add_argument('--per_cell', type=int, default=8)
    ap.add_argument('--chunk', type=int, default=400_000)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args()
    E.V83 = Path(a.v83).expanduser()
    if a.waya:
        E.WAYA[a.method] = Path(a.waya).expanduser()
    p = Path(a.subjects).expanduser()
    subs = E.TRIO if a.subjects == 'trio' else p.read_text().split() if p.is_file() else a.subjects.split(',')
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    opts = {k: getattr(a, k) for k in ('method', 'out', 'per_cell', 'chunk', 'threads')}
    with Pool(a.workers) as pool:
        for _ in pool.imap_unordered(job, [(s, opts) for s in subs]):
            pass
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
