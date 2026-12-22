"""Way A on one GPU, timed per stage (numbers only).

GPU copy of utils/cleanup_field_fit.py (E1, not edited). The maths is the same:
stationary velocity v on a regular grid in surface RAS mm, scaling-and-squaring,
trilinear sampling, loss = mean |phi(b) - a|^2 + smooth * mean |grad v|^2
+ jac_w * mean relu(jac_eps - det J) (central differences), Gaussian-splat start,
Adam. Changes: every tensor lives on --device, and stages are timed with
torch.cuda.synchronize() around each timer. The splat's index_add stays on CPU
(same as E1), its blur runs on the device.

Stages per subject (seconds, written to <out>/rep<k>/<s>_timing.json):
    load        read before/after .surf, seg4_white.nii.gz header, symM50 npz,
                template one-hot, input SynthSeg one-hot (files only)
    lm_prep     rebuild the symM50 forward map on the device (exp of vel_fw)
    fit         splat start + `iters` Adam steps
    push        u = exp(v), phi(before) = before + u(before)
    labelmap    ui = exp(-v), class 3 of the warped template pulled through phi^-1
                at native 256^3 (Dice vs input is computed outside this timer)
    write       .surf + field npz (v, det J as float16) + warped class-3 map .nii.gz
    diag        E1's diagnostics (det J, round trip, 3 mm band, Dice before phi);
                not part of the Way A output
Peak GPU memory: torch.cuda.max_memory_allocated / reserved per subject run.

    python utils/field_gpu_fit.py --subjects trio --reps 2 --device cuda:0 \\
        --out ~/shared_scratch/exp_20261216/E1d/gpu
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from nibabel.affines import apply_affine
from scipy.spatial import cKDTree

V83 = Path('~/shared_scratch/paper_20261016/val83_com').expanduser()
DATA = Path('/shared/scratch/0/home/v_nishchay_nilabh/oasis_data')
TEMPLATE_SEG = DATA / 'scans/OASIS_OAS1_0406_MR1/seg4_white_onehot.npy'
TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']
WM = 3
DEV = torch.device('cpu')


def sync():
    if DEV.type == 'cuda':
        torch.cuda.synchronize(DEV)


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        timer = self

        class _T:
            def __enter__(self):
                sync()
                self.t0 = time.perf_counter()

            def __exit__(self, *exc):
                sync()
                timer.t[name] = timer.t.get(name, 0.0) + time.perf_counter() - self.t0
        return _T()


# ----------------------------------------------------------------- grid ----

class Grid:
    """As cleanup_field_fit.Grid, tensors on DEV."""

    def __init__(self, lo, hi, h):
        self.h = float(h)
        self.n = np.ceil((hi - lo) / h).astype(int) + 1
        self.lo = lo
        self.scale = torch.tensor(2.0 / ((self.n - 1) * self.h), dtype=torch.float32, device=DEV)
        self.lo_t = torch.as_tensor(lo, dtype=torch.float32, device=DEV)

    @property
    def shape(self):
        return tuple(int(k) for k in self.n[::-1])

    def norm(self, p):
        return (p - self.lo_t.to(p.dtype)) * self.scale.to(p.dtype) - 1

    def sample(self, field, p):
        g = self.norm(p).view(1, -1, 1, 1, 3)
        s = F.grid_sample(field, g, mode='bilinear', padding_mode='zeros', align_corners=True)
        return s.view(field.shape[1], -1).T

    def interior(self, layers=2):
        m = torch.zeros((1, 1) + self.shape, device=DEV)
        m[..., layers:-layers, layers:-layers, layers:-layers] = 1
        return m

    def centres(self):
        axes = [self.lo[a] + self.h * np.arange(self.n[a]) for a in range(3)]
        z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing='ij')
        return np.stack([x, y, z], -1).reshape(-1, 3)


def expmap(v, grid, steps):
    s = grid.scale.view(1, 3, 1, 1, 1)
    f = v * s / 2 ** steps
    base = F.affine_grid(torch.eye(3, 4, device=DEV).unsqueeze(0), (1, 3) + grid.shape,
                         align_corners=True)
    for _ in range(steps):
        f = f + F.grid_sample(f, base + f.permute(0, 2, 3, 4, 1), mode='bilinear',
                              padding_mode='zeros', align_corners=True)
    return f / s


def jac_det(u, h):
    g = [torch.gradient(u[0, c], spacing=h, dim=(2, 1, 0)) for c in range(3)]
    J = [[g[c][r] + (1.0 if c == r else 0.0) for r in range(3)] for c in range(3)]
    return (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
            - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
            + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))


def grad_sq(v, h):
    d = [torch.diff(v, dim=k) / h for k in (2, 3, 4)]
    return sum((x ** 2).sum(1).mean() for x in d)


def gauss_blur(x, sigma):
    r = int(np.ceil(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32, device=x.device) / sigma) ** 2)
    k = k / k.sum()
    C = x.shape[1]
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = len(k)
        w = k.view(shape).repeat(C, 1, 1, 1, 1)
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = r
        x = F.conv3d(F.pad(x, pad), w, groups=C)
    return x


def splat_init(grid, b, d, sigma_vox=1.0):
    idx = (b - grid.lo) / grid.h
    i0 = np.floor(idx).astype(int)
    fr = idx - i0
    acc = torch.zeros(4, int(np.prod(grid.shape)))
    nx, ny = grid.n[0], grid.n[1]
    for c in range(8):
        o = np.array([(c >> k) & 1 for k in range(3)])
        w = np.prod(np.where(o, fr, 1 - fr), axis=1)
        ii = i0 + o
        lin = torch.from_numpy((ii[:, 2] * ny + ii[:, 1]) * nx + ii[:, 0])
        acc.index_add_(1, lin, torch.from_numpy(np.c_[d * w[:, None], w].T).float())
    acc = gauss_blur(acc.view((1, 4) + grid.shape).to(DEV), sigma_vox)
    return acc[:, :3] / acc[:, 3:].clamp_min(1e-3) * (acc[:, 3:] > 1e-3)


# ---------------------------------------------------------------- label map ----

class LabelMap:
    """As cleanup_field_fit.LabelMap, on DEV. Split into load (files) and prep."""

    def __init__(self, s, ref):
        z = np.load(V83 / 'eval/flows' / f'{s}_symM50.npz')
        self.vel_np, self.A_np = z['vel_fw'], z['affine_matrix']
        self.tpl_np = np.load(TEMPLATE_SEG).astype(np.float32)
        inp = np.load(DATA / 'scans' / s / 'synthseg_white_onehot_v1.npy', mmap_mode='r')
        self.inp = np.asarray(inp[WM]) > 0.5
        self.ref, self.N = ref, ref.shape[0]
        self.cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
        self.inv_aff = np.linalg.inv(ref.affine)

    @torch.no_grad()
    def prep(self):
        vel = torch.from_numpy(self.vel_np).float().unsqueeze(0).to(DEV)
        self.A = torch.from_numpy(self.A_np).float().to(DEV)
        self.tpl = torch.from_numpy(self.tpl_np).unsqueeze(0).to(DEV)
        f = vel / 2 ** 7
        base = F.affine_grid(torch.eye(3, 4, device=DEV).unsqueeze(0), (1, 3) + f.shape[2:],
                             align_corners=False)
        for _ in range(7):
            f = f + F.grid_sample(f, base + f.permute(0, 2, 3, 4, 1), mode='bilinear',
                                  padding_mode='zeros', align_corners=False)
        self.ufw = f
        shp = self.ref.shape[:3]
        ijk = torch.stack(torch.meshgrid(*[torch.arange(n, dtype=torch.float64, device=DEV)
                                           for n in shp], indexing='ij'), -1).reshape(-1, 3)
        aff = torch.from_numpy(self.ref.affine).to(DEV)
        self.world = ijk @ aff[:3, :3].T + aff[:3, 3]                     # float64, as E1
        self.inv_aff_t = torch.from_numpy(self.inv_aff).to(DEV)
        self.cras_t = torch.from_numpy(self.cras).to(DEV)
        self.Nijk = torch.tensor(shp[::-1], dtype=torch.float64, device=DEV)

    @torch.no_grad()
    def class3(self, disp_surf=None):
        """disp_surf: callable p_surf (N,3) float32 tensor -> pull displacement (N,3)."""
        out = torch.empty(len(self.world), dtype=torch.bool, device=DEV)
        for a in range(0, len(self.world), 2_000_000):
            w = self.world[a:a + 2_000_000]
            if disp_surf is not None:
                w = w + disp_surf((w - self.cras_t).float()).double()
            ijk = w @ self.inv_aff_t[:3, :3].T + self.inv_aff_t[:3, 3]
            n = ((2 * ijk.flip(1) + 1) / self.Nijk - 1).float()
            q = n + F.grid_sample(self.ufw, n.view(1, -1, 1, 1, 3), mode='bilinear',
                                  padding_mode='border', align_corners=False).view(3, -1).T
            p = q @ self.A[:, :3].T + self.A[:, 3]
            t = F.grid_sample(self.tpl, p.view(1, -1, 1, 1, 3), mode='bilinear',
                              padding_mode='zeros', align_corners=False).view(5, -1)
            out[a:a + 2_000_000] = t.argmax(0) == WM
        return out.view(self.ref.shape[:3])

    def dice(self, m):
        m = m.cpu().numpy()
        return float(2 * (m & self.inp).sum() / (m.sum() + self.inp.sum()))


# ---------------------------------------------------------------- fit ----

def stats(x):
    return {'mean': float(x.mean()), 'p95': float(np.percentile(x, 95)), 'max': float(x.max())}


def fit(b, a, grid, args, smooth):
    bt = torch.from_numpy(b).float().to(DEV)
    at = torch.from_numpy(a).float().to(DEV)
    mask = grid.interior()
    v = (splat_init(grid, b, a - b) * mask).requires_grad_(True)
    opt = torch.optim.Adam([v], lr=args.lr)
    curve = []
    for it in range(args.iters):
        opt.zero_grad()
        vm = v * mask
        u = expmap(vm, grid, args.steps)
        r2 = ((bt + grid.sample(u, bt) - at) ** 2).sum(1)
        data = r2.mean()
        reg = grad_sq(vm, grid.h)
        jac = F.relu(args.jac_eps - jac_det(u, grid.h)).mean()
        loss = data + smooth * reg + args.jac_w * jac
        loss.backward()
        opt.step()
        if it % 25 == 0 or it == args.iters - 1:        # same logging (and syncs) as E1
            curve.append([it, float(data), float(reg), float(jac)])
    return (v * mask).detach(), curve


def run_subject(s, rep, args, out):
    T = Timer()
    if DEV.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(DEV)
    with T('load'):
        b, fb = nib.freesurfer.read_geometry(str(V83 / 'clean/before' / f'{s}.surf'))
        a, fa = nib.freesurfer.read_geometry(str(V83 / 'clean/after' / f'{s}.surf'))
        if fb.shape != fa.shape or not np.array_equal(fb, fa):
            raise SystemExit(f'{s}: before/after faces differ')
        ref = nib.load(str(DATA / 'scans' / s / 'seg4_white.nii.gz'))
        lm = LabelMap(s, ref)
    with T('lm_prep'):
        lm.prep()
    lo = np.minimum(b.min(0), a.min(0)) - args.margin
    hi = np.maximum(b.max(0), a.max(0)) + args.margin
    grid = Grid(lo, hi, args.spacing)
    with T('fit'):
        v, curve = fit(b, a, grid, args, args.smooth)
    with torch.no_grad():
        bt = torch.from_numpy(b).float().to(DEV)
        with T('push'):
            u = expmap(v, grid, args.steps)
            pb_t = bt + grid.sample(u, bt)
            pb = pb_t.cpu().numpy()
        with T('labelmap'):
            ui = expmap(-v, grid, args.steps)
            m_after = lm.class3(lambda p: grid.sample(ui, p))
            m_np = m_after.cpu().numpy()
        peak_alloc = torch.cuda.max_memory_allocated(DEV) if DEV.type == 'cuda' else 0
        peak_res = torch.cuda.max_memory_reserved(DEV) if DEV.type == 'cuda' else 0
        with T('diag'):
            back = pb_t + grid.sample(ui, pb_t)
            det = jac_det(u, grid.h)
            dn = det.cpu().numpy().ravel()
            near = cKDTree(b).query(grid.centres(), distance_upper_bound=3.0)[0] <= 3.0
            res = np.linalg.norm(pb - a, axis=1)
            dice0 = lm.dice(lm.class3())
            dice1 = lm.dice(m_after)
    d = out / f'rep{rep}'
    d.mkdir(parents=True, exist_ok=True)
    with T('write'):
        nib.freesurfer.write_geometry(str(d / f'{s}.surf'), pb.astype(np.float32), fb)
        np.savez(d / f'{s}_field.npz', v=v[0].cpu().numpy().astype(np.float16),
                 detJ=det.cpu().numpy().astype(np.float16), lo=grid.lo, h=grid.h)
        nib.save(nib.Nifti1Image(m_np.astype(np.uint8), ref.affine), str(d / f'{s}_class3_warped.nii.gz'))
    t = T.t
    way_a = sum(t[k] for k in ('load', 'lm_prep', 'fit', 'push', 'labelmap', 'write'))
    row = {'subject': s, 'rep': rep, 'device': str(DEV), 'grid': list(grid.shape),
           'seconds': t, 'way_a_gpu_total_s': way_a,
           'peak_alloc_GB': peak_alloc / 2 ** 30, 'peak_reserved_GB': peak_res / 2 ** 30,
           'res_mm': stats(res), 'fold_pct_band3mm': float(100 * (dn[near] <= 0).mean()),
           'detJ_min': float(dn.min()),
           'inv_consistency_mm': stats(np.linalg.norm(back.cpu().numpy() - b, axis=1)),
           'dice3_before': dice0, 'dice3_after_phi': dice1, 'curve': curve, 'args': vars(args)}
    (d / f'{s}_timing.json').write_text(json.dumps(row, indent=1))
    print(f'[{s}] rep {rep} ' + ' '.join(f'{k} {x:.2f}' for k, x in t.items())
          + f' | way_a {way_a:.1f}s peak {row["peak_alloc_GB"]:.2f} GB | res {row["res_mm"]} '
          f'dice {dice0:.4f}->{dice1:.4f}', flush=True)


def main():
    global DEV
    ap = argparse.ArgumentParser(description='Way A fit on GPU, per-stage timing (numbers only)')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--spacing', type=float, default=1.0)
    ap.add_argument('--smooth', type=float, default=0.01)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--steps', type=int, default=7)
    ap.add_argument('--jac_w', type=float, default=10.0)
    ap.add_argument('--jac_eps', type=float, default=0.1)
    ap.add_argument('--margin', type=float, default=8.0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    DEV = torch.device(args.device)
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    if DEV.type == 'cuda':
        torch.zeros(1, device=DEV)
        sync()
        print(f'gpu {torch.cuda.get_device_name(DEV)} | cuda init {time.perf_counter() - t0:.2f}s',
              flush=True)
    (out / 'cuda_init.json').write_text(json.dumps(
        {'device': str(DEV), 'name': torch.cuda.get_device_name(DEV) if DEV.type == 'cuda' else 'cpu',
         'init_s': time.perf_counter() - t0, 'torch': torch.__version__}))
    for s in (TRIO if args.subjects == 'trio' else args.subjects.split(',')):
        for rep in range(1, args.reps + 1):
            run_subject(s, rep, args, out)


if __name__ == '__main__':
    main()
