"""E1g: E1f's fit (8-corner fold term, save-and-check rule) on a 0.5 mm grid, memory-lean (numbers only).

Same loss, start, optimizer and outputs as utils/e1f_fit.py (imported, not edited).
Only the memory use changes, the maths does not:
  - each of the 8 corner det J terms runs under torch.utils.checkpoint, so only one
    corner's intermediate arrays live at a time (they are recomputed in backward);
  - with --ckpt_exp (default on) each squaring step of exp(v) is checkpointed too;
  - the no-grad 8-corner check keeps a running minimum instead of stacking 8 maps.
Gradients are the same as without checkpointing (same ops, recomputed).
Trio variant --both: the 8-corner fold term is added for exp(-v) as well (same weight and
margin), and the save-and-check rule then uses the smaller det J of the two directions
(so <s>_folds.json and detJ hold that combined minimum).

    python utils/e1g_fit.py --subjects <file or comma list> --device cuda:0 \\
        --out ~/shared_scratch/exp_20261216/E1g/fits --claim ~/shared_scratch/exp_20261216/E1g/claims/fit
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1f_fit                                                           # noqa: E402
import field_gpu_fit as fgf                                              # noqa: E402
from field_gpu_fit import grad_sq, splat_init                            # noqa: E402

CKPT_EXP = '--no_ckpt_exp' not in sys.argv
if not CKPT_EXP:
    sys.argv.remove('--no_ckpt_exp')
BOTH = '--both' in sys.argv          # fold term (and extra-step rule) on exp(+v) and exp(-v)
if BOTH:
    sys.argv.remove('--both')


def corner_det(u, h, c):
    """det J at corner c of every cell (one of e1f_fit.cell_dets' 8 outputs)."""
    U = u[0]
    ox, oy, oz = c & 1, (c >> 1) & 1, (c >> 2) & 1
    nz, ny, nx = U.shape[1] - 1, U.shape[2] - 1, U.shape[3] - 1
    gx = (U[:, oz:oz + nz, oy:oy + ny, 1:] - U[:, oz:oz + nz, oy:oy + ny, :-1]) / h
    gy = (U[:, oz:oz + nz, 1:, ox:ox + nx] - U[:, oz:oz + nz, :-1, ox:ox + nx]) / h
    gz = (U[:, 1:, oy:oy + ny, ox:ox + nx] - U[:, :-1, oy:oy + ny, ox:ox + nx]) / h
    a, b, cc = gx[0] + 1, gy[0], gz[0]
    d, e, f = gx[1], gy[1] + 1, gz[1]
    g, hh, i = gx[2], gy[2], gz[2] + 1
    return a * (e * i - f * hh) - b * (d * i - f * g) + cc * (d * hh - e * g)


def _corner_pen(u, h, c, eps):
    return F.relu(eps - corner_det(u, h, c)).mean()


def jac_term(u, h, eps):
    return sum(checkpoint(_corner_pen, u, h, c, eps, use_reentrant=False) for c in range(8)) / 8


def _square(f, base):
    return f + F.grid_sample(f, base + f.permute(0, 2, 3, 4, 1), mode='bilinear',
                             padding_mode='zeros', align_corners=True)


def expmap_ckpt(v, grid, steps):
    s = grid.scale.view(1, 3, 1, 1, 1)
    f = v * s / 2 ** steps
    base = F.affine_grid(torch.eye(3, 4, device=fgf.DEV).unsqueeze(0), (1, 3) + grid.shape,
                         align_corners=True)
    for _ in range(steps):
        f = checkpoint(_square, f, base, use_reentrant=False)
    return f / s


@torch.no_grad()
def cell_min_dir(v, grid, steps):
    u = fgf.expmap(v, grid, steps)
    m = corner_det(u, grid.h, 0)
    for c in range(1, 8):
        m = torch.minimum(m, corner_det(u, grid.h, c))
    return m


def cell_min(v, grid, steps):
    """Smallest 8-corner det J per cell of exp(v); with --both, the smaller of exp(v) and exp(-v)."""
    m = cell_min_dir(v, grid, steps)
    return torch.minimum(m, cell_min_dir(-v, grid, steps)) if BOTH else m


def fit(b, a, grid, args):
    bt = torch.from_numpy(b).float().to(fgf.DEV)
    at = torch.from_numpy(a).float().to(fgf.DEV)
    mask = grid.interior()
    v = (splat_init(grid, b, a - b) * mask).requires_grad_(True)
    opt = torch.optim.Adam([v], lr=args.lr)
    curve, it, extra = [], 0, 0
    exp = expmap_ckpt if CKPT_EXP else fgf.expmap

    def run(n):
        nonlocal it
        for _ in range(n):
            opt.zero_grad()
            vm = v * mask
            u = exp(vm, grid, args.steps)
            data = ((bt + grid.sample(u, bt) - at) ** 2).sum(1).mean()
            reg = grad_sq(vm, grid.h)
            jac = jac_term(u, grid.h, args.jac_eps)
            if BOTH:
                jac = jac + jac_term(exp(-vm, grid, args.steps), grid.h, args.jac_eps)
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


e1f_fit.fit = fit
e1f_fit.cell_min = cell_min

if __name__ == '__main__':
    if '--spacing' not in sys.argv:
        sys.argv += ['--spacing', '0.5']
    if '--tag' not in sys.argv:
        sys.argv += ['--tag', 'h0.5_s0.01_os_j1000' + ('_both' if BOTH else '')]
    if '--threads' not in sys.argv:
        sys.argv += ['--threads', '8']
    e1f_fit.main()
