"""E1c step 2: refit the clean-up field with terms aimed at the face crossings (numbers only).

Same field, grid and data term as utils/cleanup_field_fit.py (imported). Extra knobs:
  --jac onesided   fold penalty on the 8 one-sided-difference det J of every grid
                   cell (what trilinear sampling between nodes sees) instead of the
                   central-difference det J, which misses odd-even folds
  --bar_w, --bar_r, --bar_k   contact term: every vertex i of the clean-up mesh with
                   a face (not holding i) closer than --bar_r mm gets the pair
                   (i, face, closest point q with fixed barycentrics). Unit
                   direction d = (a_i - q)/|a_i - q| on the clean-up mesh. Term =
                   bar_w * sum relu(bar_k * |a_i - q| - (phi(b_i) - phi(q_b)).d)^2 / n_verts
                   (mm^2): keeps each near vertex on its own side of the near face
  --vw             data weight 1 + vw on the vertices that are in a contact pair
  --init <dir>     start v from <dir>/<s>_field.npz (same grid) instead of the splat
  --pairs_from <dir>  add contacts built from the crossing face pairs (scorer si/<s>.npy)
                   of an earlier fit: each vertex of one face against the other face
Writes <out>/<tag>/<s>.surf, <s>_field.npz, <s>.json like cleanup_field_fit.py.

    python utils/field_si_fit.py --subjects trio --spacing 1 --smooth 0.01 --jac onesided \\
        --tag h1_s0.01_os --out ~/shared_scratch/exp_20261216/E1c/fits
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cleanup_field_fit import V83, TRIO, Grid, expmap, jac_det, grad_sq, splat_init, evaluate   # noqa: E402


def cell_dets(u, h):
    """det J at the 8 corners of every cell from one-sided edge differences -> list of 8."""
    U = u[0]                                                     # (3, Nz, Ny, Nx), xyz comps
    dx = (U[:, :, :, 1:] - U[:, :, :, :-1]) / h                  # (3, Nz, Ny, Nx-1)
    dy = (U[:, :, 1:, :] - U[:, :, :-1, :]) / h
    dz = (U[:, 1:, :, :] - U[:, :-1, :, :]) / h
    I = torch.eye(3).view(3, 3, 1, 1, 1)
    out = []
    for c in range(8):
        ox, oy, oz = c & 1, (c >> 1) & 1, (c >> 2) & 1
        gx = dx[:, oz:dz.shape[1] + oz, oy:dy.shape[2] + oy, :]
        gy = dy[:, oz:dz.shape[1] + oz, :, ox:dx.shape[3] + ox]
        gz = dz[:, :, oy:dy.shape[2] + oy, ox:dx.shape[3] + ox]
        J = torch.stack([gx, gy, gz], 1) + I                     # J[row comp, col axis]
        out.append(J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
                   - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
                   + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]))
    return out


def closest_bary(p, tri):
    """Closest point on triangle tri[i] to p[i] as barycentrics (projection, clamped by
    trying the 3 edges when the projection falls outside)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    best_d = np.full(len(p), np.inf)
    best = np.zeros((len(p), 3))
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01 + 1e-18
    w1, w2 = (d11 * d20 - d01 * d21) / den, (d00 * d21 - d01 * d20) / den
    B = np.c_[1 - w1 - w2, w1, w2]
    ins = (B >= 0).all(1)
    q = (B[:, :, None] * tri).sum(1)
    d = np.linalg.norm(p - q, axis=1)
    best_d[ins], best[ins] = d[ins], B[ins]
    for i, j in ((0, 1), (1, 2), (2, 0)):
        e = tri[:, j] - tri[:, i]
        t = np.clip(((p - tri[:, i]) * e).sum(1) / ((e * e).sum(1) + 1e-18), 0, 1)
        q = tri[:, i] + e * t[:, None]
        d = np.linalg.norm(p - q, axis=1)
        Bt = np.zeros((len(p), 3))
        Bt[np.arange(len(p)), i] = 1 - t
        Bt[np.arange(len(p)), j] += t
        m = (~ins) & (d < best_d)
        best_d[m], best[m] = d[m], Bt[m]
    return best, best_d


def contact_pairs(a, f, r):
    """(vertex, face, barycentrics, distance) for faces closer than r to a vertex, face not holding it."""
    cen = a[f].mean(1)
    rad = np.linalg.norm(a[f] - cen[:, None], axis=2).max(1)
    lists = cKDTree(a).query_ball_point(cen, r + rad)
    fi = np.repeat(np.arange(len(f)), [len(x) for x in lists])
    vi = np.concatenate([np.asarray(x, np.int64) for x in lists])
    keep = ~(f[fi] == vi[:, None]).any(1)
    vi, fi = vi[keep], fi[keep]
    B, d = closest_bary(a[vi], a[f[fi]])
    m = (d < r) & (d > 1e-9)
    return vi[m], fi[m], B[m], d[m]


def crossing_contacts(a, f, P):
    """Contacts from crossing face pairs P (k,2) of an earlier fit: each vertex of one
    face against the other face, on the clean-up mesh, shared vertices skipped."""
    vi = np.r_[f[P[:, 0]].ravel(), f[P[:, 1]].ravel()]
    fi = np.r_[np.repeat(P[:, 1], 3), np.repeat(P[:, 0], 3)]
    keep = ~(f[fi] == vi[:, None]).any(1)
    vi, fi = vi[keep], fi[keep]
    B, d = closest_bary(a[vi], a[f[fi]])
    m = d > 1e-9
    return vi[m], fi[m], B[m], d[m]


def fit(b, a, f, grid, args):
    bt, at = torch.from_numpy(b).float(), torch.from_numpy(a).float()
    mask = grid.interior()
    if args.init:
        z = np.load(Path(args.init).expanduser() / f'{args.cur}_field.npz')
        assert np.allclose(z['lo'], grid.lo) and float(z['h']) == grid.h
        v0 = torch.from_numpy(z['v'].astype(np.float32)).unsqueeze(0)
    else:
        v0 = splat_init(grid, b, a - b)
    v = (v0 * mask).requires_grad_(True)
    w = torch.ones(len(b))
    bar = None
    if args.bar_w > 0 or args.vw > 0:
        vi, fi, B, d = contact_pairs(a, f, args.bar_r)
        if args.pairs_from:
            P = np.concatenate([np.load(Path(x).expanduser() / f'{args.cur}.npy').reshape(-1, 2)
                                for x in args.pairs_from.split(',')])
            ev, ef, eB, ed = crossing_contacts(a, f, np.unique(np.sort(P, 1), axis=0))
            print(f'    extra contacts from crossing pairs: {len(ev)}', flush=True)
            vi, fi, B, d = np.r_[vi, ev], np.r_[fi, ef], np.r_[B, eB], np.r_[d, ed]
        q = (B[:, :, None] * a[f[fi]]).sum(1)
        dirn = (a[vi] - q) / d[:, None]
        bar = (torch.from_numpy(vi), torch.from_numpy(f[fi]), torch.from_numpy(B).float(),
               torch.from_numpy(dirn).float(), torch.from_numpy(args.bar_k * d).float())
        w[torch.unique(bar[0])] += args.vw
        print(f'    contact pairs {len(vi)} on {len(np.unique(vi))} vertices', flush=True)
    opt = torch.optim.Adam([v], lr=args.lr)
    curve = []
    for it in range(args.iters):
        opt.zero_grad()
        vm = v * mask
        u = expmap(vm, grid, args.steps)
        pb = bt + grid.sample(u, bt)
        r2 = ((pb - at) ** 2).sum(1)
        data = (w * r2).sum() / w.sum()
        reg = grad_sq(vm, grid.h)
        if args.jac == 'onesided':
            jac = sum(F.relu(args.jac_eps - d).mean() for d in cell_dets(u, grid.h)) / 8
        else:
            jac = F.relu(args.jac_eps - jac_det(u, grid.h)).mean()
        loss = data + args.smooth * reg + args.jac_w * jac
        cterm = torch.zeros(())
        if bar is not None and args.bar_w > 0:
            vi, fv, B, dirn, m = bar
            sep = ((pb[vi] - (B[:, :, None] * pb[fv]).sum(1)) * dirn).sum(1)
            cterm = (F.relu(m - sep) ** 2).sum() / len(b)
            loss = loss + args.bar_w * cterm
        loss.backward()
        opt.step()
        if it % 25 == 0 or it == args.iters - 1:
            curve.append([it, float(data), float(reg), float(jac), float(cterm)])
            print(f'    it {it:4d} data {float(data):.5f} reg {float(reg):.5f} jac {float(jac):.6f} '
                  f'contact {float(cterm):.3e}', flush=True)
    return (v * mask).detach(), curve


def main():
    ap = argparse.ArgumentParser(description='Refit the clean-up field with crossing-aimed terms (numbers only)')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--spacing', type=float, default=1.0)
    ap.add_argument('--smooth', type=float, default=0.01)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--steps', type=int, default=7)
    ap.add_argument('--jac', default='central', choices=('central', 'onesided'))
    ap.add_argument('--jac_w', type=float, default=10.0)
    ap.add_argument('--jac_eps', type=float, default=0.1)
    ap.add_argument('--bar_w', type=float, default=0.0)
    ap.add_argument('--bar_r', type=float, default=0.3)
    ap.add_argument('--bar_k', type=float, default=0.5)
    ap.add_argument('--vw', type=float, default=0.0)
    ap.add_argument('--margin', type=float, default=8.0)
    ap.add_argument('--init', default='')
    ap.add_argument('--pairs_from', default='', help='scorer si/ dirs (comma list) of earlier fits: add their crossing pairs as contacts')
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    d = Path(args.out).expanduser() / args.tag
    d.mkdir(parents=True, exist_ok=True)
    for s in (TRIO if args.subjects == 'trio' else args.subjects.split(',')):
        if (d / f'{s}.json').is_file():
            continue
        args.cur = s
        b, f = nib.freesurfer.read_geometry(str(V83 / 'clean/before' / f'{s}.surf'))
        a, _ = nib.freesurfer.read_geometry(str(V83 / 'clean/after' / f'{s}.surf'))
        b, a, f = b.astype(np.float64), a.astype(np.float64), f.astype(np.int64)
        lo = np.minimum(b.min(0), a.min(0)) - args.margin
        hi = np.maximum(b.max(0), a.max(0)) + args.margin
        grid = Grid(lo, hi, args.spacing)
        print(f'[{s}] {args.tag} grid {grid.shape}', flush=True)
        t0 = time.time()
        v, curve = fit(b, a, f, grid, args)
        t_fit = time.time() - t0
        pb, det, row = evaluate(v, b, a, grid, args, None, None)
        with torch.no_grad():
            cd = torch.stack(cell_dets(expmap(v, grid, args.steps), grid.h)).amin(0).numpy()
        row.update(cell_det_min=float(cd.min()), cell_det_le0_pct_box=float(100 * (cd <= 0).mean()))
        nib.freesurfer.write_geometry(str(d / f'{s}.surf'), pb.astype(np.float32), f.astype(np.int32))
        np.savez(d / f'{s}_field.npz', v=v[0].numpy().astype(np.float16),
                 detJ=det.numpy().astype(np.float16), lo=grid.lo, h=grid.h)
        row.update(subject=s, tag=args.tag, spacing=args.spacing, smooth=args.smooth,
                   grid=list(grid.shape), fit_seconds=t_fit, curve=curve,
                   args={k: v for k, v in vars(args).items()})
        (d / f'{s}.json').write_text(json.dumps(row, indent=1))
        print(f'[{s}] {args.tag} res {row["res_mm"]} cell det min {row["cell_det_min"]:.3f} '
              f'le0 {row["cell_det_le0_pct_box"]:.4f}% t {t_fit:.0f}s', flush=True)


if __name__ == '__main__':
    main()
