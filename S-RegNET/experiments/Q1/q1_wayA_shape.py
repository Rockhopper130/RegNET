"""Q1 Part B, extra: the Way A field fit (utils/cleanup_field_fit.py, imported, not edited)
with a triangle-shape term, then the same vertex repair.

loss = Way A loss + shape_w * mean relu(K - free) ** 2, K = conformal distortion of the
2-D map from each fast-mesh (before) triangle to its phi(before) triangle, so only the
distortion the field ADDS costs. Same grid / smoothness / iterations as E1b (h1_s0.01).

    python experiments/Q1/q1_wayA_shape.py --subjects trio --shape_w 1 --out <Q1>/wayA_shape
Writes <out>/w<shape_w>/<s>.surf (phi(before)), <out>/w<shape_w>_repair/<s>.surf, json rows.
"""
import argparse
import json
import time
from pathlib import Path
import sys

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / 'utils')]
from cleanup_field_fit import V83, TRIO, Grid, expmap, jac_det, grad_sq, splat_init   # noqa: E402
from repair_template_mesh import repair                                             # noqa: E402


def ref_frames(b, f):
    t0 = torch.from_numpy(b).float()[torch.from_numpy(f)]
    ea, eb = t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0]
    n = torch.cross(ea, eb, dim=1)
    n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)
    u = ea / ea.norm(dim=1, keepdim=True).clamp_min(1e-12)
    w = torch.cross(n, u, dim=1)
    p, q, r = (ea * u).sum(1).clamp_min(1e-9), (eb * u).sum(1), (eb * w).sum(1).clamp_min(1e-9)
    return 1 / p, -q / (p * r), 1 / r


def shape_K(pb, ft, inv):
    i11, i12, i22 = inv
    t1 = pb[ft]
    A, B = t1[:, 1] - t1[:, 0], t1[:, 2] - t1[:, 0]
    c1, c2 = A * i11[:, None], A * i12[:, None] + B * i22[:, None]
    g11, g22, g12 = (c1 * c1).sum(1), (c2 * c2).sum(1), (c1 * c2).sum(1)
    return (g11 + g22) / (2 * (g11 * g22 - g12 * g12).clamp_min(1e-20).sqrt())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--shape_w', type=float, default=1.0)
    ap.add_argument('--shape_free', type=float, default=1.0833)
    ap.add_argument('--spacing', type=float, default=1.0)
    ap.add_argument('--smooth', type=float, default=0.01)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--steps', type=int, default=7)
    ap.add_argument('--jac_w', type=float, default=10.0)
    ap.add_argument('--jac_eps', type=float, default=0.1)
    ap.add_argument('--margin', type=float, default=8.0)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    tag = f'w{a.shape_w:g}'
    out = Path(a.out).expanduser() / tag
    outr = out.parent / f'{tag}_repair'
    out.mkdir(parents=True, exist_ok=True); outr.mkdir(exist_ok=True)
    for s in (TRIO if a.subjects == 'trio' else a.subjects.split(',')):
        b, f = nib.freesurfer.read_geometry(str(V83 / 'clean/before' / f'{s}.surf'))
        aa, _ = nib.freesurfer.read_geometry(str(V83 / 'clean/after' / f'{s}.surf'))
        b, aa, f = b.astype(np.float64), aa.astype(np.float64), f.astype(np.int64)
        grid = Grid(np.minimum(b.min(0), aa.min(0)) - a.margin, np.maximum(b.max(0), aa.max(0)) + a.margin, a.spacing)
        bt, at, ft = torch.from_numpy(b).float(), torch.from_numpy(aa).float(), torch.from_numpy(f)
        inv = ref_frames(b, f)
        mask = grid.interior()
        v = (splat_init(grid, b, aa - b) * mask).requires_grad_(True)
        opt = torch.optim.Adam([v], lr=a.lr)
        t0 = time.time()
        for it in range(a.iters):
            opt.zero_grad()
            vm = v * mask
            u = expmap(vm, grid, a.steps)
            pb = bt + grid.sample(u, bt)
            data = ((pb - at) ** 2).sum(1).mean()
            shp = torch.relu(shape_K(pb, ft, inv) - a.shape_free).pow(2).mean()
            loss = data + a.smooth * grad_sq(vm, grid.h) + a.jac_w * F.relu(a.jac_eps - jac_det(u, grid.h)).mean() \
                + a.shape_w * shp
            loss.backward()
            opt.step()
            if it % 25 == 0 or it == a.iters - 1:
                print(f'[{s}] it {it} data {float(data):.5f} shape {float(shp):.5f}', flush=True)
        with torch.no_grad():
            pb = (bt + grid.sample(expmap(v * mask, grid, a.steps), bt)).numpy().astype(np.float64)
        t_fit = time.time() - t0
        nib.freesurfer.write_geometry(str(out / f'{s}.surf'), pb.astype(np.float32), f)
        t1 = time.time()
        w, hist = repair(pb, f)
        nib.freesurfer.write_geometry(str(outr / f'{s}.surf'), w.astype(np.float32), f)
        row = {'subject': s, 'tag': tag, 'fit_seconds': t_fit, 'repair_seconds': time.time() - t1,
               'res_mean_mm': float(np.linalg.norm(pb - aa, axis=1).mean()),
               'repair_rounds': sum(h['si_pairs'] > 0 for h in hist), 'args': vars(a)}
        (out / f'{s}.json').write_text(json.dumps(row, indent=1))
        print(row, flush=True)


if __name__ == '__main__':
    main()
