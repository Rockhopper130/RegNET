"""E7: the fold-free GT-free pipeline in one process (numbers only).

T1b's pipeline (utils/t1_pipeline.py, imported, not edited) with two changes:
  1. refine  the symM@50 refinement gets E0c's 8-corner fold term (experiments/E0c/e0c_refine.py's
             term, same maths): losses.jacobian_det_loss becomes
             original(flow) + (w8 / cfg jacobian) * mean_corners mean_cells relu(0.1 - det J)
             on both exp(+v) and exp(-v) (the refinement calls it on both)
  2. waya    utils/e1g_fit.fit at 1 mm (E1f's settings, weight --waya_w), with the 8-corner
             term on exp(+v) and exp(-v) (--both, default) or exp(+v) only (--no_both)
Per subject, under --out:
  eval/flows/<s>_symM50.npz   refined velocity (vel_fw, vel_rv = -vel_fw, affine_matrix),
                              the format utils/e6_chain.py reads
  fast/<s>.surf               pushed mesh (before clean-up)
  clean/<s>.surf              after the GPU clean-up
  fits/<tag>/<s>_field.npz    Way A field (v, lo, h; utils/e1f_fit.py format)
  fits/<tag>/<s>.surf         field-only mesh;  final/<s>.surf  after the vertex repair
  timing/<s>.json             step times, peak GPU memory, 8-corner fold checks of the
                              refined field (192^3 grid, both directions, all and brain
                              cells) and of the Way A field (both directions)
--compare_fwd also fits the forward-only field from the same clean mesh (fits/fwd/,
final_fwd/), outside the method time.

    python utils/e7_pipeline.py --subjects trio --out /var/tmp/v_nishchay_nilabh-e7/run \\
        --claim /var/tmp/v_nishchay_nilabh-e7/claims --device cuda:0 [--compare_fwd]
"""
import argparse
import inspect
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--subjects', default='trio', help='trio, file with one per line, or comma list')
ap.add_argument('--w8', type=float, default=10000.0, help='8-corner weight in the refinement')
ap.add_argument('--waya_w', type=float, default=1000.0, help='8-corner weight in Way A')
ap.add_argument('--no_both', action='store_true', help='Way A fold term on exp(+v) only (E1f)')
ap.add_argument('--compare_fwd', action='store_true', help='also fit the forward-only Way A field')
ap.add_argument('--refine_extra', type=int, default=0,
                help='save-and-check rule: while the refined field folds in a brain cell (8-corner, '
                     'either direction), 10 more refinement steps, up to this many times (0 = recipe)')
ap.add_argument('--repair_rounds', type=int, default=300)
ap.add_argument('--exact_fix', action='store_true',
                help='after the repair, re-test the float32 mesh with the exact scorer test and smooth until clean')
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--out', required=True)
ap.add_argument('--claim', default='', help='dir for per-subject claim folders (several workers, one list)')
A = ap.parse_args()
sys.argv = [sys.argv[0], '--out', A.out, '--device', A.device, '--threads', str(A.threads),
            '--repair_rounds', str(A.repair_rounds)]

import numpy as np                                                       # noqa: E402
import nibabel as nib                                                    # noqa: E402
import torch                                                             # noqa: E402
import torch.nn.functional as F                                          # noqa: E402
from nibabel.affines import apply_affine                                 # noqa: E402
from torch.utils.checkpoint import checkpoint                            # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t1_pipeline as T                                                  # noqa: E402  (frozen code first)
import losses                                                            # noqa: E402  (frozen copy)
from instance_opt_bandlimited import integrate                           # noqa: E402
import e1g_fit                                                           # noqa: E402
from e0c_field import corner_det, edge_diffs, to_vox                     # noqa: E402
from e7_exactfix import exact_fix                                        # noqa: E402
C, fgf, Clock, tf32 = T.C, T.fgf, T.Clock, T.tf32
assert Path(losses.__file__).resolve().is_relative_to(T.code.resolve()), losses.__file__

_orig_jac = losses.jacobian_det_loss
JAC_W = float(T.load_config(str(T.code / T.args.config))['loss']['jacobian'])


def _corner(c, u):
    dx, dy, dz = edge_diffs(u)
    return F.relu(0.1 - corner_det(dx, dy, dz, c)).mean()


def jacobian_det_loss(flow):
    """E0c's wrapper: original + (w8 / jac_w) * 8-corner term, corners checkpointed."""
    u = to_vox(flow)
    corner = sum(checkpoint(_corner, c, u, use_reentrant=False) for c in range(8)) / 8
    return _orig_jac(flow) + (A.w8 / JAC_W) * corner


losses.jacobian_det_loss = jacobian_det_loss


def _brain_folded(vf, input_seg, stn):
    brain = (input_seg.argmax(1)[0] > 0)[:-1, :-1, :-1]
    f = svf_folds(vf, stn, brain)
    return f['fw_cell_fold_brain_n'] + f['rv_cell_fold_brain_n'] > 0


# --refine_extra: T.refine with E1f's save-and-check rule after the 50 steps (same objective,
# surface weights at full strength), made from T.refine's own source so the 50 steps are unchanged
_RULE = '''    extra = 0
    for _ in range(EXTRA_ROUNDS):
        if not FOLDED(build_velocities(delta.detach(), s)[0], input_seg, stn):
            break
        s['w_sdf'] = w_full
        for it in range(10):
            opt.zero_grad()
            total, _ = ios.dicesdf_objective(*build_velocities(delta, s), s, s['w_sdf'], keys)
            total.backward()
            opt.step()
        extra += 10
    REFINE_INFO['extra_steps'] = extra
    vf, _ = build_velocities(delta.detach(), s)
'''
_src = inspect.getsource(T.refine).replace('def refine(', 'def refine_rule(')
assert _src.count('    vf, _ = build_velocities(delta.detach(), s)\n') == 1
exec(_src.replace('    vf, _ = build_velocities(delta.detach(), s)\n', _RULE), T.__dict__)
T.EXTRA_ROUNDS, T.REFINE_INFO, T.FOLDED = A.refine_extra, {'extra_steps': 0}, _brain_folded


@torch.no_grad()
def svf_folds(vel, stn, brain):
    """E0c's check (utils/e0c_field.py) on exp(+v) and exp(-v): cells of the 192^3 grid with
    det J <= 0 at any of the 8 corners, all cells and brain cells."""
    out = {}
    for tag, sign in (('fw', 1), ('rv', -1)):
        u = to_vox(integrate(sign * vel, stn))
        dx, dy, dz = edge_diffs(u)
        m = corner_det(dx, dy, dz, 0)
        for c in range(1, 8):
            m = torch.minimum(m, corner_det(dx, dy, dz, c))
        bad = m <= 0
        out.update({f'{tag}_cell_fold_pct': float(bad.float().mean() * 100),
                    f'{tag}_cell_fold_brain_pct': float(bad[brain].float().mean() * 100),
                    f'{tag}_cell_fold_brain_n': int(bad[brain].sum()),
                    f'{tag}_cell_det_min': float(m.min())})
    return out


@torch.no_grad()
def waya_folds(v, grid):
    out = {}
    for tag, sign in (('fwd', 1), ('bwd', -1)):
        m = e1g_fit.cell_min_dir(sign * v, grid, 7)
        out.update({f'{tag}_cell_det_min': float(m.min()), f'{tag}_folded_cells': int((m <= 0).sum()),
                    f'{tag}_folded_pct': float(100 * (m <= 0).float().mean())})
    out['cells'] = int(m.numel())
    return out


def write_surf(path, v, f):
    nib.freesurfer.write_geometry(str(path), np.asarray(v, np.float32), f.astype(np.int32))


def waya(b, a, f, dev, both, clk, key):
    """Fit, move, field folds, repair. Returns (field-only mesh, final mesh, v, grid, info)."""
    lo, hi = np.minimum(b.min(0), a.min(0)) - 8.0, np.maximum(b.max(0), a.max(0)) + 8.0
    e1g_fit.BOTH = both
    with tf32(None):
        grid = fgf.Grid(lo, hi, 1.0)
        fa = SimpleNamespace(lr=0.02, iters=200, steps=7, smooth=0.01, jac_eps=0.1, jac_w=A.waya_w,
                             extra_iters=50, extra_rounds=4)
        v, curve, extra = e1g_fit.fit(b, a, grid, fa)
        clk(f'{key}_fit', f'(both={both}, grid {grid.shape}, extra steps {extra})')
        with torch.no_grad():
            bt = torch.from_numpy(b).float().to(dev)
            pb = (bt + grid.sample(fgf.expmap(v, grid, fa.steps), bt)).cpu().numpy().astype(np.float32)
        clk(f'{key}_push')
    w = C.repair(pb.astype(np.float64), f, dev, max_iter=A.repair_rounds)
    clk(f'{key}_repair')
    xinfo = None
    if A.exact_fix:
        w, xinfo = exact_fix(w, f)
        clk(f'{key}_exactfix', f"(exact pairs per round {xinfo['exact_pairs_per_round']})")
    info = {'extra_steps': extra, 'curve': curve, 'grid': list(grid.shape),
            'res_mean_mm': float(np.linalg.norm(pb - a, axis=1).mean()),
            'repair_move_max_mm': float(np.linalg.norm(w - pb, axis=1).max()),
            'repair_moved_verts': int((np.linalg.norm(w - pb, axis=1) > 0).sum()), 'exact_fix': xinfo}
    return pb, w, v, grid, info


def run_subject(s, st, dev, R):
    cfg, ctx, loss_fn, mesh = st
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    clk = Clock(dev, s[11:15])
    onehot = np.load(T.DATA / 'scans' / s / cfg['data']['input_seg_filename'])
    img = nib.load(str(T.SYNTHSEG / s / 'norm_synthseg.nii.gz'))
    labels = np.asanyarray(img.dataobj).astype(np.int16)
    clk('read')
    aff = img.affine
    cras = apply_affine(aff, np.array(img.shape[:3], float) / 2.0)
    f = mesh['faces'].astype(np.int64)
    peak = {}
    with tf32(None):
        vel_fw, affine = T.refine_rule(s, onehot, ctx, mesh, loss_fn, dev, clk)
        peak['refine_GB'] = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == 'cuda' else 0
        v_push = C.as_saved(T.push(vel_fw, affine, mesh, img, ctx), cras)
        clk('push')
        inp = F.interpolate(torch.tensor(onehot, dtype=torch.float32).unsqueeze(0),
                            size=ctx['target_size'], mode='nearest').to(dev)
        brain = (inp.argmax(1)[0] > 0)[:-1, :-1, :-1]
        refined = svf_folds(vel_fw, ctx['stn'], brain)
        del inp, brain
        clk('check_refined', f"(brain cells folded fw {refined['fw_cell_fold_brain_pct']:.4f} % "
                             f"rv {refined['rv_cell_fold_brain_pct']:.4f} %)")
        vf = vel_fw[0].cpu().numpy().astype(np.float32)
        assert tuple(affine.shape[-2:]) == (3, 4), affine.shape
        np.savez(R / 'eval/flows' / f'{s}_symM50.npz', vel_fw=vf, vel_rv=-vf,
                 affine_matrix=affine.reshape(-1, 3, 4)[0].cpu().numpy().astype(np.float32))
        write_surf(R / 'fast' / f'{s}.surf', v_push - cras, f)
        clk('write_fast')
    del vel_fw, affine
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    with tf32(False):
        mask = onehot[T.WM].astype(np.uint8) > 0
        v_clean, n_si_clean = C.clean(v_push, f, mask, labels, aff, cras, mesh['cortex'], dev,
                                      lambda k, m='': clk('clean_' + k, m))
    write_surf(R / 'clean' / f'{s}.surf', v_clean - cras, f)
    clk('write_clean')
    b = (v_push - cras).astype(np.float32)                               # the .surf values
    a = (v_clean - cras).astype(np.float32)
    both = not A.no_both
    tag = 'both' if both else 'fwd'
    pb, w, v, grid, info = waya(b, a, f, dev, both, clk, 'waya')
    folds = waya_folds(v, grid)
    n_si = int(C.hits(w, f, dev).sum())
    clk('check_waya', f"(fwd min {folds['fwd_cell_det_min']:.4f} folded {folds['fwd_folded_cells']}, "
                      f"bwd min {folds['bwd_cell_det_min']:.4f} folded {folds['bwd_folded_cells']} | "
                      f"final crossing faces {n_si})")
    np.savez(R / 'fits' / tag / f'{s}_field.npz', v=v[0].cpu().numpy().astype(np.float32), lo=grid.lo, h=grid.h)
    write_surf(R / 'fits' / tag / f'{s}.surf', pb, f)
    write_surf(R / 'final' / f'{s}.surf', w, f)
    clk('write_final')
    peak['total_GB'] = torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == 'cuda' else 0
    t = dict(clk.t)
    extra_keys = ('read', 'check_refined', 'write_fast', 'write_clean', 'check_waya', 'write_final')
    row = {'subject': s, 'w8': A.w8, 'waya_w': A.waya_w, 'waya_both': both, 'seconds': t,
           'method_s': sum(x for k, x in t.items() if k not in extra_keys),
           'total_s': sum(t.values()), 'si_faces_clean': n_si_clean, 'si_faces_final': n_si,
           'refined_folds': refined, 'refine_extra_steps': T.REFINE_INFO['extra_steps'], 'waya_folds': folds, 'waya': info, 'peak_alloc_GB': peak,
           'loadavg': open('/proc/loadavg').read().split()[:3],
           'gpu': torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}
    if A.compare_fwd and both:
        del v
        pb2, w2, v2, grid2, info2 = waya(b, a, f, dev, False, clk, 'cmp_fwd')
        folds2 = waya_folds(v2, grid2)
        np.savez(R / 'fits/fwd' / f'{s}_field.npz', v=v2[0].cpu().numpy().astype(np.float32),
                 lo=grid2.lo, h=grid2.h)
        write_surf(R / 'fits/fwd' / f'{s}.surf', pb2, f)
        write_surf(R / 'final_fwd' / f'{s}.surf', w2, f)
        clk('cmp_fwd_write', f"(bwd folded {folds2['bwd_folded_cells']})")
        row['cmp_fwd'] = {'waya_folds': folds2, 'waya': info2, 'si_faces_final': int(C.hits(w2, f, dev).sum()),
                          'seconds': {k: x for k, x in clk.t.items() if k.startswith('cmp_fwd')}}
    (R / 'timing' / f'{s}.json').write_text(json.dumps(row, indent=1))
    print(f"[{s[11:15]}] method {row['method_s']:.1f} s | total {row['total_s']:.1f} s | peak "
          f"{peak['total_GB']:.2f} GB", flush=True)


def main():
    torch.set_num_threads(A.threads)
    C.NT = A.threads
    dev = torch.device(A.device)
    fgf.DEV = dev
    R = Path(A.out).expanduser()
    for d in ('eval/flows', 'fast', 'clean', 'fits/both', 'fits/fwd', 'final', 'final_fwd', 'timing'):
        (R / d).mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    torch.zeros(1, device=dev)
    st = T.setup(dev)
    print(f'[setup] {time.perf_counter() - t0:.1f} s | w8 {A.w8} (config jacobian {JAC_W}) | '
          f'Way A weight {A.waya_w} both={not A.no_both}', flush=True)
    p = Path(A.subjects).expanduser()
    subs = T.TRIO if A.subjects == 'trio' else p.read_text().split() if p.is_file() else A.subjects.split(',')
    for s in subs:
        if (R / 'timing' / f'{s}.json').is_file():
            continue
        if A.claim:
            try:
                (Path(A.claim).expanduser() / s).mkdir(parents=True)
            except FileExistsError:
                continue
        try:
            run_subject(s, st, dev, R)
        except torch.cuda.OutOfMemoryError:
            if A.claim:
                (Path(A.claim).expanduser() / s).rmdir()
            print(f'[{s}] out of GPU memory, claim released, stopping this worker', flush=True)
            raise SystemExit(3)


if __name__ == '__main__':
    main()
