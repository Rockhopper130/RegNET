"""E1f: Way A GPU fit with the one-sided (8-corner) fold term, plus the 8-corner fold check
on the field as saved (numbers only).

Same field, grid, data term and start as utils/field_gpu_fit.py (E1d, imported, not
edited). The fold term is E1c's `--jac onesided` (utils/field_si_fit.py): det J at the
8 corners of every grid cell from one-sided edge differences, loss term
jac_w * mean_corners mean_cells relu(jac_eps - det).
If the saved field still has a cell with det J <= 0, Adam goes on (same optimizer) in
chunks of --extra_iters, up to --extra_rounds chunks; extra steps are recorded.

The field is saved as float32 (v, lo, h; detJ = smallest of the 8 corner det J per cell).
The fold check reloads that file, so it checks the field exactly as saved, and also
reports the same check after rounding v to float16.
Per subject into <out>/<tag>/: <s>.surf (field-moved fast mesh, from the saved field),
<s>_field.npz, <s>_class3_warped.nii.gz, <s>_timing.json (stages, Dice, leftover,
round trip) and <s>_folds.json (8-corner check: count, % of cells, smallest det J,
whole box and cells within 3 mm of the fast mesh; float16 copy too).

    python utils/e1f_fit.py --subjects <file or comma list> --device cuda:0 \\
        --out ~/shared_scratch/exp_20261216/E1f/fits --claim ~/shared_scratch/exp_20261216/E1f/claims/fit
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import field_gpu_fit as fgf                                              # noqa: E402
from field_gpu_fit import Grid, Timer, expmap, grad_sq, jac_det, splat_init, stats, V83, DATA, TRIO  # noqa: E402


def cell_dets(u, h):
    """E1c's field_si_fit.cell_dets on u's device: det J at the 8 corners of every cell."""
    U = u[0]
    dx = (U[:, :, :, 1:] - U[:, :, :, :-1]) / h
    dy = (U[:, :, 1:, :] - U[:, :, :-1, :]) / h
    dz = (U[:, 1:, :, :] - U[:, :-1, :, :]) / h
    I = torch.eye(3, device=u.device, dtype=u.dtype).view(3, 3, 1, 1, 1)
    out = []
    for c in range(8):
        ox, oy, oz = c & 1, (c >> 1) & 1, (c >> 2) & 1
        gx = dx[:, oz:dz.shape[1] + oz, oy:dy.shape[2] + oy, :]
        gy = dy[:, oz:dz.shape[1] + oz, :, ox:dx.shape[3] + ox]
        gz = dz[:, :, oy:dy.shape[2] + oy, ox:dx.shape[3] + ox]
        J = torch.stack([gx, gy, gz], 1) + I
        out.append(J[0, 0] * (J[1, 1] * J[2, 2] - J[1, 2] * J[2, 1])
                   - J[0, 1] * (J[1, 0] * J[2, 2] - J[1, 2] * J[2, 0])
                   + J[0, 2] * (J[1, 0] * J[2, 1] - J[1, 1] * J[2, 0]))
    return out


@torch.no_grad()
def cell_min(v, grid, steps):
    return torch.stack(cell_dets(expmap(v, grid, steps), grid.h)).amin(0)


def fit(b, a, grid, args):
    bt = torch.from_numpy(b).float().to(fgf.DEV)
    at = torch.from_numpy(a).float().to(fgf.DEV)
    mask = grid.interior()
    v = (splat_init(grid, b, a - b) * mask).requires_grad_(True)
    opt = torch.optim.Adam([v], lr=args.lr)
    curve, it, extra = [], 0, 0

    def run(n):
        nonlocal it
        for _ in range(n):
            opt.zero_grad()
            vm = v * mask
            u = expmap(vm, grid, args.steps)
            data = ((bt + grid.sample(u, bt) - at) ** 2).sum(1).mean()
            reg = grad_sq(vm, grid.h)
            jac = sum(F.relu(args.jac_eps - d).mean() for d in cell_dets(u, grid.h)) / 8
            (data + args.smooth * reg + args.jac_w * jac).backward()
            opt.step()
            if it % 25 == 0 or it == args.iters - 1:
                curve.append([it, float(data), float(reg), float(jac)])
            it += 1

    run(args.iters)
    for _ in range(args.extra_rounds):
        if float(cell_min((v * mask).detach(), grid, args.steps).min()) > 0:
            break
        run(args.extra_iters)
        extra += args.extra_iters
    return (v * mask).detach(), curve, extra


def fold_row(cd, near, prefix=''):
    bad = cd <= 0
    return {f'{prefix}cell_det_min': float(cd.min()), f'{prefix}cell_det_le0_count_box': int(bad.sum()),
            f'{prefix}cell_det_le0_pct_box': float(100 * bad.mean()),
            f'{prefix}cell_det_min_band3mm': float(cd[near].min()),
            f'{prefix}cell_det_le0_count_band3mm': int((bad & near).sum()),
            f'{prefix}cell_det_le0_pct_band3mm': float(100 * (bad & near).sum() / max(near.sum(), 1))}


def run_subject(s, args, d):
    T = Timer()
    dev = fgf.DEV
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    with T('load'):
        b, fb = nib.freesurfer.read_geometry(str(V83 / 'clean/before' / f'{s}.surf'))
        a, fa = nib.freesurfer.read_geometry(str(V83 / 'clean/after' / f'{s}.surf'))
        if not np.array_equal(fb, fa):
            raise SystemExit(f'{s}: before/after faces differ')
        ref = nib.load(str(DATA / 'scans' / s / 'seg4_white.nii.gz'))
        lm = fgf.LabelMap(s, ref)
    with T('lm_prep'):
        lm.prep()
    lo = np.minimum(b.min(0), a.min(0)) - args.margin
    hi = np.maximum(b.max(0), a.max(0)) + args.margin
    grid = Grid(lo, hi, args.spacing)
    with T('fit'):
        v, curve, extra = fit(b, a, grid, args)
    with T('save_field'):
        np.savez(d / f'{s}_field.npz', v=v[0].cpu().numpy().astype(np.float32),
                 detJ=cell_min(v, grid, args.steps).cpu().numpy(), lo=grid.lo, h=grid.h)
    with T('fold_check'):                                          # on the field as saved
        z = np.load(d / f'{s}_field.npz')
        vs = torch.from_numpy(z['v']).unsqueeze(0).to(dev)
        cd = cell_min(vs, grid, args.steps).cpu().numpy()
        cd16 = cell_min(vs.half().float(), grid, args.steps).cpu().numpy()
        nodes = grid.centres().reshape(grid.shape + (3,))[:-1, :-1, :-1].reshape(-1, 3)
        near = (cKDTree(b).query(nodes, distance_upper_bound=3.0, workers=args.threads)[0] <= 3.0
                ).reshape(cd.shape)
    with torch.no_grad():
        bt = torch.from_numpy(b).float().to(dev)
        with T('push'):
            u = expmap(vs, grid, args.steps)
            pb_t = bt + grid.sample(u, bt)
            pb = pb_t.cpu().numpy()
        with T('labelmap'):
            ui = expmap(-vs, grid, args.steps)
            m_after = lm.class3(lambda p: grid.sample(ui, p))
            m_np = m_after.cpu().numpy()
        peak = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == 'cuda' else 0
        with T('diag'):
            back = (pb_t + grid.sample(ui, pb_t)).cpu().numpy()
            cmin = float(jac_det(u, grid.h).min())
            dice0, dice1 = lm.dice(lm.class3()), lm.dice(m_after)
    with T('write'):
        nib.freesurfer.write_geometry(str(d / f'{s}.surf'), pb.astype(np.float32), fb)
        nib.save(nib.Nifti1Image(m_np.astype(np.uint8), ref.affine), str(d / f'{s}_class3_warped.nii.gz'))
    t = T.t
    folds = {'subject': s, 'cells': int(cd.size), 'cells_band3mm': int(near.sum()),
             **fold_row(cd, near), **fold_row(cd16, near, 'f16_')}
    (d / f'{s}_folds.json').write_text(json.dumps(folds, indent=1))
    row = {'subject': s, 'device': str(dev), 'gpu': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
           'grid': list(grid.shape), 'iters': args.iters + extra, 'extra_iters': extra, 'seconds': t,
           'way_a_gpu_total_s': sum(t[k] for k in ('load', 'lm_prep', 'fit', 'save_field', 'push', 'labelmap', 'write')),
           'peak_alloc_GB': peak, 'res_mm': stats(np.linalg.norm(pb - a, axis=1)),
           'detJ_min': cmin, 'inv_consistency_mm': stats(np.linalg.norm(back - b, axis=1)),
           'dice3_before': dice0, 'dice3_after_phi': dice1, 'curve': curve,
           'args': {k: x for k, x in vars(args).items()}}
    (d / f'{s}_timing.json').write_text(json.dumps(row, indent=1))
    print(f'[{s}] fit {t["fit"]:.1f}s extra {extra} | cell det min {folds["cell_det_min"]:.4f} '
          f'folded {folds["cell_det_le0_count_box"]} (f16 {folds["f16_cell_det_le0_count_box"]}) | '
          f'res {row["res_mm"]["mean"]:.4f} dice {dice0:.4f}->{dice1:.4f} peak {peak:.2f} GB', flush=True)


def main():
    ap = argparse.ArgumentParser(description='E1f: Way A GPU fit, one-sided fold term, 8-corner check')
    ap.add_argument('--subjects', default='trio', help='trio, file with one per line, or comma list')
    ap.add_argument('--spacing', type=float, default=1.0)
    ap.add_argument('--smooth', type=float, default=0.01)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--extra_iters', type=int, default=50)
    ap.add_argument('--extra_rounds', type=int, default=4)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--steps', type=int, default=7)
    ap.add_argument('--jac_w', type=float, default=1000.0)
    ap.add_argument('--jac_eps', type=float, default=0.1)
    ap.add_argument('--margin', type=float, default=8.0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--tag', default='h1_s0.01_os_j1000')
    ap.add_argument('--out', required=True)
    ap.add_argument('--claim', default='', help='dir for per-subject claim folders (several workers, one list)')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    fgf.DEV = torch.device(args.device)
    torch.zeros(1, device=fgf.DEV)
    d = Path(args.out).expanduser() / args.tag
    d.mkdir(parents=True, exist_ok=True)
    p = Path(args.subjects).expanduser()
    subs = TRIO if args.subjects == 'trio' else p.read_text().split() if p.is_file() else args.subjects.split(',')
    for s in subs:
        if (d / f'{s}_timing.json').is_file():
            continue
        if args.claim:
            try:
                (Path(args.claim).expanduser() / s).mkdir(parents=True)
            except FileExistsError:
                continue
        try:
            run_subject(s, args, d)
        except torch.cuda.OutOfMemoryError:
            if args.claim:
                (Path(args.claim).expanduser() / s).rmdir()
            print(f'[{s}] out of GPU memory, claim released, stopping this worker', flush=True)
            raise SystemExit(3)


if __name__ == '__main__':
    main()
