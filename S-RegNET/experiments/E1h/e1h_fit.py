"""E1h: fold-only polish of a saved Way A field, local and exact (numbers only).

Input: a saved field <src>/<s>_field.npz (v float32, lo, h) from utils/e1f_fit.py or
utils/e1g_fit.py. Loop (up to --rounds):
  1. 8-corner det J of every cell of exp(v), on v as saved and on v rounded to float16
     (e1g_fit.cell_min_dir, whole box).
  2. Stop if the smallest of both is > --stop.
  3. Cells with det J <= --stop are grouped into clusters (linked if closer than twice the
     free pad plus the reach, so no bad cell sits in another patch's penalised cells). For each
     cluster, only v at the nodes within --pad nodes of one of its bad cells may change (dv).
     The loss on that patch is
         sum over cells near the patch of mean_8corners relu(--eps - det J) ** --power
         + --smooth * sum |grad dv|^2
     (no data term), minimised with Adam (--lr) until every cell near the patch has
     det J > --stop (float32 and float16), or --iters steps, or --stall steps without gain.
     exp(v) is computed on a crop around the patch that is larger by the largest
     displacement |u| (+2 nodes) on each side, twice: so u on the penalised cells is
     exactly the whole-box u, and no cell outside the penalised cells can change.
     If Adam ends with a cell still <= --stop, a fallback blends v near the bad cells towards a
     Gaussian-blurred copy (sigma 1, 2, 4 nodes; weight 0.25 to 1; soft window = the free nodes
     blurred by 2 nodes) and keeps the first blend that clears --stop (else the best one).
Writes into <dst>: <s>_field.npz (polished v float32, detJ, lo, h), <s>.surf (fast mesh moved
by the polished field), <s>_folds.json (8-corner check, forward exp(+v) and reverse exp(-v),
float32 and float16, whole box and 3 mm band), <s>_polish.json (rounds, clusters, steps,
mesh move vs the unpolished field, leftover to the clean-up mesh before/after, time, memory).
--with_reverse: the check and the patch loss use exp(+v) and exp(-v) (the reverse field moves the label map).

    python experiments/E1h/e1h_fit.py --src <fits/tag> --dst <E1h/polish/tag> --subjects <file or comma list> --device cuda:0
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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import field_gpu_fit as fgf                                              # noqa: E402
from field_gpu_fit import Grid, V83, stats                               # noqa: E402
from e1f_fit import fold_row                                             # noqa: E402
from e1g_fit import cell_min_dir, corner_det                             # noqa: E402


def sub_grid(grid, z0, y0, x0, shape):
    """Grid object for the node crop starting at (z0, y0, x0) with `shape` (z, y, x)."""
    g = Grid.__new__(Grid)
    g.h = grid.h
    g.n = np.array(shape[::-1])
    g.lo = grid.lo + grid.h * np.array([x0, y0, z0])
    g.scale = torch.tensor(2.0 / ((g.n - 1) * g.h), dtype=torch.float32, device=fgf.DEV)
    g.lo_t = torch.as_tensor(g.lo, dtype=torch.float32, device=fgf.DEV)
    return g


def corner_min(u, h):
    m = corner_det(u, h, 0)
    for c in range(1, 8):
        m = torch.minimum(m, corner_det(u, h, c))
    return m


def clusters(bad_idx, link):
    """Group bad cell indices (N, 3) whose distance is <= link cells; returns list of index arrays."""
    if len(bad_idx) == 1:
        return [bad_idx]
    pairs = cKDTree(bad_idx).query_pairs(link, output_type='ndarray')
    n = len(bad_idx)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    k, lab = connected_components(g, directed=False)
    return [bad_idx[lab == i] for i in range(k)]


def polish_patch(v, mask, grid, idx, reach, a):
    """Polish v in place around the bad cells idx (N, 3, cell z y x). Returns patch info."""
    S = np.array(v.shape[2:])
    lo_c, hi_c = idx.min(0), idx.max(0) + 2                          # node box of the bad cells
    f0, f1 = np.maximum(lo_c - a.pad, 0), np.minimum(hi_c + a.pad, S)          # free nodes
    p0, p1 = np.maximum(f0 - reach, 0), np.minimum(f1 + reach, S)              # penalised nodes
    c0, c1 = np.maximum(p0 - reach, 0), np.minimum(p1 + reach, S)              # crop for exp
    sl = tuple(slice(i, j) for i, j in zip(c0, c1))
    g = sub_grid(grid, *c0, tuple(c1 - c0))
    vc = v[(slice(None), slice(None)) + sl].clone()
    free = torch.zeros((1, 1) + tuple(c1 - c0), device=fgf.DEV)
    for k in idx:                                 # union of small boxes, one per bad cell
        free[(0, 0) + tuple(slice(max(i - a.pad, 0) - c, min(i + 2 + a.pad, n) - c)
                            for i, c, n in zip(k, c0, S))] = 1
    free = free * mask[(slice(None), slice(None)) + sl]
    ps = tuple(slice(i - c, j - c - 1) for i, j, c in zip(p0, p1, c0))      # penalised cells
    dv = torch.zeros_like(vc, requires_grad=True)
    signs = (1, -1) if a.with_reverse else (1,)
    opt = torch.optim.Adam([dv], lr=a.lr)
    hist, best, best_it = [], -np.inf, 0
    for it in range(a.iters + 1):
        with torch.no_grad():
            w = vc + dv * free
            worst = min(float(corner_min(fgf.expmap(sg * x, g, a.steps), g.h)[ps].min())
                        for x in (w, w.half().float()) for sg in signs)
        if it % 25 == 0:
            hist.append([it, worst])
        if worst > best + 1e-6:
            best, best_it = worst, it
        if worst > a.stop or it == a.iters or it - best_it >= a.stall:
            break
        opt.zero_grad()
        w = vc + dv * free
        pen = 0
        for sg in signs:
            u = fgf.expmap(sg * w, g, a.steps)
            pen = pen + sum(F.relu(a.eps - corner_det(u, g.h, c)[ps]).pow(a.power).sum() for c in range(8)) / 8
        dd = dv * free
        reg = sum((torch.diff(dd, dim=k) / g.h).pow(2).sum() for k in (2, 3, 4))
        (pen + a.smooth * reg).backward()
        opt.step()
    with torch.no_grad():
        w = vc + dv * free
        adam_worst, smooth_used = worst, None
        if worst <= a.stop:                  # fallback: blend v towards a blurred copy near the bad cells
            win = fgf.gauss_blur(free, 2.0).clamp(max=1.0) * mask[(slice(None), slice(None)) + sl]
            for sigma in (1.0, 2.0, 4.0):
                vb = fgf.gauss_blur(w, sigma)
                for alpha in (0.25, 0.5, 0.75, 1.0):
                    x = w + alpha * (vb - w) * win
                    wx = min(float(corner_min(fgf.expmap(sg * y, g, a.steps), g.h)[ps].min())
                             for y in (x, x.half().float()) for sg in signs)
                    if wx > worst:
                        worst, smooth_used, best_x = wx, [sigma, alpha], x
                    if wx > a.stop:
                        break
                if worst > a.stop:
                    break
            if smooth_used is not None:
                w = best_x
        v[(slice(None), slice(None)) + sl] = w
        dvn = (w - vc).norm(dim=1)
    return {'cells': len(idx), 'free_box': [f0.tolist(), f1.tolist()], 'crop': list(map(int, c1 - c0)),
            'steps': it, 'worst_adam': adam_worst, 'smooth_fallback': smooth_used, 'worst_end': worst,
            'dv_max': float(dvn.max()), 'hist': hist}


def check(v, grid, a):
    cd = cell_min_dir(v, grid, a.steps)
    cd16 = cell_min_dir(v.half().float(), grid, a.steps)
    if a.with_reverse:                       # smaller det J of exp(+v) and exp(-v)
        cd = torch.minimum(cd, cell_min_dir(-v, grid, a.steps))
        cd16 = torch.minimum(cd16, cell_min_dir(-v.half().float(), grid, a.steps))
    return cd, cd16


def run_subject(s, a, src, dst):
    dev = fgf.DEV
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    z = np.load(src / f'{s}_field.npz')
    v0 = torch.from_numpy(z['v'].astype(np.float32)).unsqueeze(0).to(dev)
    h, lo = float(z['h']), z['lo']
    n = np.array(z['v'].shape[1:][::-1])
    grid = Grid(lo, lo + (n - 1.5) * h, h)
    assert tuple(grid.shape) == tuple(z['v'].shape[1:]), (grid.shape, z['v'].shape)
    b, fb = nib.freesurfer.read_geometry(str(V83 / 'clean/before' / f'{s}.surf'))
    ca, _ = nib.freesurfer.read_geometry(str(V83 / 'clean/after' / f'{s}.surf'))
    t_load = time.perf_counter() - t0
    mask = grid.interior()
    v = v0.clone()
    t1 = time.perf_counter()
    rounds = []
    for r in range(a.rounds + 1):
        cd, cd16 = check(v, grid, a)
        worst = float(torch.minimum(cd.min(), cd16.min()))
        bad = ((cd <= a.stop) | (cd16 <= a.stop)).nonzero().cpu().numpy()
        info = {'round': r, 'worst': worst, 'bad_cells': len(bad),
                'folded_f32': int((cd <= 0).sum()), 'folded_f16': int((cd16 <= 0).sum())}
        rounds.append(info)
        print(f'[{s}] round {r}: smallest det {worst:.4f}, cells <= {a.stop}: {len(bad)}, '
              f'folded f32 {info["folded_f32"]} f16 {info["folded_f16"]}', flush=True)
        if worst > a.stop or r == a.rounds:
            break
        with torch.no_grad():
            reach = int(np.ceil(float(fgf.expmap(v, grid, a.steps).norm(dim=1).max()) / h)) + 2
        info['reach_nodes'] = reach
        info['patches'] = [polish_patch(v, mask, grid, idx, reach, a)
                           for idx in clusters(bad, 2 * (a.pad + reach) + 2)]
        del cd, cd16
    t_pol = time.perf_counter() - t1
    with torch.no_grad():
        bt = torch.from_numpy(b).float().to(dev)
        p0 = (bt + grid.sample(fgf.expmap(v0, grid, a.steps), bt)).cpu().numpy()
        p1 = (bt + grid.sample(fgf.expmap(v, grid, a.steps), bt)).cpu().numpy()
    np.savez(dst / f'{s}_field.npz', v=v[0].cpu().numpy().astype(np.float32),
             detJ=cell_min_dir(v, grid, a.steps).cpu().numpy(), lo=grid.lo, h=grid.h)
    nib.freesurfer.write_geometry(str(dst / f'{s}.surf'), p1.astype(np.float32), fb)
    # fold check on the field as saved, forward and reverse
    zs = np.load(dst / f'{s}_field.npz')
    vs = torch.from_numpy(zs['v']).unsqueeze(0).to(dev)
    nodes = grid.centres().reshape(grid.shape + (3,))[:-1, :-1, :-1].reshape(-1, 3)
    near = None
    folds = {'subject': s, 'cells': int(np.prod(n - 1))}
    for name, x in (('', vs), ('f16_', vs.half().float()), ('inv_', -vs), ('inv_f16_', -vs.half().float())):
        cdx = cell_min_dir(x, grid, a.steps).cpu().numpy()
        if near is None:
            near = (cKDTree(b).query(nodes, distance_upper_bound=3.0, workers=a.threads)[0] <= 3.0
                    ).reshape(cdx.shape)
            folds['cells_band3mm'] = int(near.sum())
        folds.update(fold_row(cdx, near, name))
    (dst / f'{s}_folds.json').write_text(json.dumps(folds, indent=1))
    mv = np.linalg.norm(p1 - p0, axis=1)
    row = {'subject': s, 'src': str(src), 'device': str(dev),
           'gpu': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu',
           'grid': list(grid.shape), 'seconds_load': t_load, 'seconds_polish': t_pol,
           'seconds_total': time.perf_counter() - t0,
           'peak_alloc_GB': torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == 'cuda' else 0,
           'rounds': rounds, 'mesh_move_mm': {**stats(mv), 'moved_verts_gt_1um': int((mv > 1e-3).sum())},
           'res_mm_before': stats(np.linalg.norm(p0 - ca, axis=1)),
           'res_mm_after': stats(np.linalg.norm(p1 - ca, axis=1)),
           'v_change_max': float((v - v0).norm(dim=1).max()), 'args': vars(a)}
    (dst / f'{s}_polish.json').write_text(json.dumps(row, indent=1))
    print(f'[{s}] done: fwd min {folds["cell_det_min"]:.4f} folded {folds["cell_det_le0_count_box"]} '
          f'(f16 {folds["f16_cell_det_le0_count_box"]}) | inv min {folds["inv_cell_det_min"]:.4f} folded '
          f'{folds["inv_cell_det_le0_count_box"]} | mesh move max {mv.max():.4f} mean {mv.mean():.6f} | '
          f'res mean {row["res_mm_before"]["mean"]:.5f} -> {row["res_mm_after"]["mean"]:.5f} | '
          f'polish {t_pol:.1f}s peak {row["peak_alloc_GB"]:.2f} GB', flush=True)


def main():
    ap = argparse.ArgumentParser(description='E1h: local fold-only polish of saved Way A fields')
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--subjects', required=True, help='file with one per line, or comma list')
    ap.add_argument('--eps', type=float, default=0.05, help='margin of the fold term')
    ap.add_argument('--stop', type=float, default=0.01, help='done when every cell det J > stop (f32 and f16)')
    ap.add_argument('--lr', type=float, default=0.005)
    ap.add_argument('--smooth', type=float, default=0.01)
    ap.add_argument('--pad', type=int, default=4, help='free nodes around the bad cells')
    ap.add_argument('--power', type=float, default=1.0, help='power of the fold term (2 pushes the worst cell most)')
    ap.add_argument('--iters', type=int, default=2000, help='max Adam steps per patch')
    ap.add_argument('--stall', type=int, default=100, help='end a patch after this many steps without gain')
    ap.add_argument('--rounds', type=int, default=5)
    ap.add_argument('--steps', type=int, default=7)
    ap.add_argument('--with_reverse', action='store_true', help='polish the reverse field exp(-v) too (not --both: e1g_fit takes that flag on import)')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    fgf.DEV = torch.device(a.device)
    torch.zeros(1, device=fgf.DEV)
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    p = Path(a.subjects).expanduser()
    for s in (p.read_text().split() if p.is_file() else a.subjects.split(',')):
        if (dst / f'{s}_polish.json').is_file() or not (src / f'{s}_field.npz').is_file():
            continue
        run_subject(s, a, src, dst)


if __name__ == '__main__':
    main()
