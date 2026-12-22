"""Way A probe: fit ONE smooth invertible field to the mesh clean-up's vertex moves.

The clean-up (utils/mesh_cleanup.py) moves every vertex of the fast-mode mesh
`before` to `after` outside any field. Here a stationary velocity field v on a
regular grid in subject space (FreeSurfer surface RAS mm, the frame the .surf
files hold) is fitted so that phi = exp(v) maps before_i close to after_i:

    phi(p) = p + u(p),  u = exp(v) by scaling-and-squaring (2**-steps, then
    `steps` squarings, the loop of model.forward), trilinear sampling.
    loss = data + smooth * mean |grad v|^2 + jac_w * mean relu(jac_eps - det J)
    data = mean |phi(b_i) - a_i|^2 (mm^2), or Charbonnier sqrt(r^2 + c^2) - c

The grid covers the box around both meshes plus --margin mm at --spacing mm
(2, 1.333, 1 mm = the 128^3, 192^3, 256^3 grids over the 256 mm volume, cropped
to the brain; v is held at 0 on the two outer voxel layers). v starts from a
normalised Gaussian splat of the moves (exp(v) ~ id + v for small v), then Adam.

Per subject x setting, into --out/<tag>/:
    <s>.surf        phi(before), same faces, surface RAS (score with score_mesh.py)
    <s>_field.npz   v (float16), det J (float16), grid origin/spacing
    <s>.json        residual, folding, det J, inverse consistency, Dice rows
Dice (sanity only): class 3 of the symM50 warped template label map vs the input
SynthSeg class 3 at the native 256^3 grid, without and with phi applied by
pulling through phi^-1 = exp(-v).

Run from the cluster S-RegNET dir (CPU torch is enough for the trio):
    python utils/cleanup_field_fit.py --subjects trio --spacings 2,1.333,1 \\
        --smooths 0.1,1,10 --out ~/shared_scratch/exp_20261216/E1/fits --threads 4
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
TEMPLATE_SEG = Path('/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/scans/'
                    'OASIS_OAS1_0406_MR1/seg4_white_onehot.npy')
TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']
WM = 3


# ----------------------------------------------------------------- grid ----

class Grid:
    """Regular grid in surface RAS mm. Tensors are (1, 3, Nz, Ny, Nx), channel
    order (x, y, z), so grid_sample's (x, y, z) point order is the RAS order."""

    def __init__(self, lo, hi, h):
        self.h = float(h)
        self.n = np.ceil((hi - lo) / h).astype(int) + 1          # (Nx, Ny, Nz)
        self.lo = lo
        self.scale = torch.tensor(2.0 / ((self.n - 1) * self.h), dtype=torch.float32)

    @property
    def shape(self):
        return tuple(int(k) for k in self.n[::-1])                # (Nz, Ny, Nx)

    def norm(self, p):
        return (p - torch.as_tensor(self.lo, dtype=p.dtype)) * self.scale.to(p.dtype) - 1

    def sample(self, field, p):
        """field (1,C,Nz,Ny,Nx) at points p (N,3) mm -> (N,C); 0 outside."""
        g = self.norm(p).view(1, -1, 1, 1, 3)
        s = F.grid_sample(field, g, mode='bilinear', padding_mode='zeros', align_corners=True)
        return s.view(field.shape[1], -1).T

    def interior(self, layers=2):
        m = torch.zeros((1, 1) + self.shape)
        m[..., layers:-layers, layers:-layers, layers:-layers] = 1
        return m

    def centres(self):
        axes = [self.lo[a] + self.h * np.arange(self.n[a]) for a in range(3)]
        z, y, x = np.meshgrid(axes[2], axes[1], axes[0], indexing='ij')
        return np.stack([x, y, z], -1).reshape(-1, 3)


def expmap(v, grid, steps):
    """Scaling-and-squaring of v (mm) on the grid; returns u (mm)."""
    s = grid.scale.view(1, 3, 1, 1, 1)
    f = v * s / 2 ** steps                                        # normalised units
    base = F.affine_grid(torch.eye(3, 4).unsqueeze(0), (1, 3) + grid.shape, align_corners=True)
    for _ in range(steps):
        f = f + F.grid_sample(f, base + f.permute(0, 2, 3, 4, 1), mode='bilinear',
                              padding_mode='zeros', align_corners=True)
    return f / s


def jac_det(u, h):
    """det(I + du/dx) on the grid, central differences (one-sided at the edge)."""
    g = [torch.gradient(u[0, c], spacing=h, dim=(2, 1, 0)) for c in range(3)]   # d/dx,d/dy,d/dz
    J = [[g[c][r] + (1.0 if c == r else 0.0) for r in range(3)] for c in range(3)]
    return (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
            - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
            + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))


def grad_sq(v, h):
    d = [torch.diff(v, dim=k) / h for k in (2, 3, 4)]
    return sum((x ** 2).sum(1).mean() for x in d)


def gauss_blur(x, sigma):
    r = int(np.ceil(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32) / sigma) ** 2)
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
    """Normalised-convolution splat of the moves d at points b onto the grid."""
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
    acc = gauss_blur(acc.view((1, 4) + grid.shape), sigma_vox)
    return acc[:, :3] / acc[:, 3:].clamp_min(1e-3) * (acc[:, 3:] > 1e-3)


# ---------------------------------------------------------------- label map ----

class LabelMap:
    """Class 3 of the symM50 warped template at native 256^3 voxel centres x:
    W(x) = T(A [n(x) + u_fw(n(x)); 1]), n = normalised [-1,1] coords of the
    volume (align_corners=False, x<->k, z<->i), as train._warp_template."""

    def __init__(self, s, ref):
        z = np.load(V83 / 'eval/flows' / f'{s}_symM50.npz')
        self.vel = torch.from_numpy(z['vel_fw']).float().unsqueeze(0)
        self.A = torch.from_numpy(z['affine_matrix']).float()
        self.tpl = torch.from_numpy(np.load(TEMPLATE_SEG).astype(np.float32)).unsqueeze(0)
        self.ref, self.N = ref, ref.shape[0]
        self.cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
        with torch.no_grad():
            f = self.vel / 2 ** 7
            base = F.affine_grid(torch.eye(3, 4).unsqueeze(0), (1, 3) + f.shape[2:], align_corners=False)
            for _ in range(7):
                f = f + F.grid_sample(f, base + f.permute(0, 2, 3, 4, 1), mode='bilinear',
                                      padding_mode='zeros', align_corners=False)
        self.ufw = f
        inp = np.load(DATA / 'scans' / s / 'synthseg_white_onehot_v1.npy', mmap_mode='r')
        self.inp = np.asarray(inp[WM]) > 0.5
        ijk = np.stack(np.meshgrid(*[np.arange(n) for n in ref.shape[:3]], indexing='ij'), -1)
        self.world = apply_affine(ref.affine, ijk.reshape(-1, 3))
        self.inv_aff = np.linalg.inv(ref.affine)

    @torch.no_grad()
    def class3(self, disp_surf=None):
        """disp_surf: callable p_surf (N,3) -> pull displacement (N,3) mm or None."""
        out = np.empty(len(self.world), bool)
        Nijk = np.array(self.ref.shape[:3], float)
        for a in range(0, len(self.world), 2_000_000):
            w = self.world[a:a + 2_000_000]
            if disp_surf is not None:
                w = w + disp_surf(w - self.cras)
            ijk = apply_affine(self.inv_aff, w)
            n = torch.from_numpy(((2 * ijk[:, ::-1] + 1) / Nijk[::-1] - 1).copy()).float()
            q = n + F.grid_sample(self.ufw, n.view(1, -1, 1, 1, 3), mode='bilinear',
                                  padding_mode='border', align_corners=False).view(3, -1).T
            p = q @ self.A[:, :3].T + self.A[:, 3]
            t = F.grid_sample(self.tpl, p.view(1, -1, 1, 1, 3), mode='bilinear',
                              padding_mode='zeros', align_corners=False).view(5, -1)
            out[a:a + 2_000_000] = (t.argmax(0) == WM).numpy()
        return out.reshape(self.ref.shape[:3])

    def dice(self, m):
        return float(2 * (m & self.inp).sum() / (m.sum() + self.inp.sum()))


# ---------------------------------------------------------------- fit ----

def stats(x):
    return {'mean': float(x.mean()), 'p95': float(np.percentile(x, 95)), 'max': float(x.max())}


def fit(b, a, grid, args, smooth):
    bt, at = torch.from_numpy(b).float(), torch.from_numpy(a).float()
    mask = grid.interior()
    v = (splat_init(grid, b, a - b) * mask).requires_grad_(True)
    opt = torch.optim.Adam([v], lr=args.lr)
    curve = []
    for it in range(args.iters):
        opt.zero_grad()
        vm = v * mask
        u = expmap(vm, grid, args.steps)
        r2 = ((bt + grid.sample(u, bt) - at) ** 2).sum(1)
        data = (torch.sqrt(r2 + args.charb ** 2) - args.charb).mean() if args.charb else r2.mean()
        reg = grad_sq(vm, grid.h)
        jac = F.relu(args.jac_eps - jac_det(u, grid.h)).mean()
        loss = data + smooth * reg + args.jac_w * jac
        loss.backward()
        opt.step()
        if it % 25 == 0 or it == args.iters - 1:
            curve.append([it, float(data), float(reg), float(jac)])
            print(f'    it {it:4d} data {float(data):.5f} reg {float(reg):.5f} jac {float(jac):.6f}',
                  flush=True)
    return (v * mask).detach(), curve


@torch.no_grad()
def evaluate(v, b, a, grid, args, lm, dice0):
    bt = torch.from_numpy(b).float()
    u = expmap(v, grid, args.steps)
    ui = expmap(-v, grid, args.steps)
    pb = bt + grid.sample(u, bt)
    back = pb + grid.sample(ui, pb)
    det = jac_det(u, grid.h)
    near = cKDTree(b).query(grid.centres(), distance_upper_bound=3.0)[0] <= 3.0
    dn = det.numpy().ravel()
    res = np.linalg.norm(pb.numpy() - a, axis=1)
    row = {'res_mm': stats(res), 'res_frac_gt_0.1': float((res > 0.1).mean()),
           'fold_pct_band3mm': float(100 * (dn[near] <= 0).mean()),
           'fold_pct_box': float(100 * (dn <= 0).mean()),
           'detJ_min': float(dn.min()), 'detJ_p001_band': float(np.percentile(dn[near], 0.1)),
           'inv_consistency_mm': stats(np.linalg.norm(back.numpy() - b, axis=1)),
           'dice3_before': dice0}
    if lm is not None:
        pull = lambda p: grid.sample(ui, torch.from_numpy(p).float()).numpy()   # noqa: E731
        row['dice3_after_phi'] = lm.dice(lm.class3(pull))
    return pb.numpy(), det, row


def main():
    ap = argparse.ArgumentParser(description='Fit one SVF to the clean-up moves (numbers only)')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--spacings', default='2,1.333,1')
    ap.add_argument('--smooths', default='0.1,1,10')
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--lr', type=float, default=0.02)
    ap.add_argument('--steps', type=int, default=7)
    ap.add_argument('--jac_w', type=float, default=10.0)
    ap.add_argument('--jac_eps', type=float, default=0.1)
    ap.add_argument('--charb', type=float, default=0.0, help='Charbonnier c (mm); 0 = MSE')
    ap.add_argument('--margin', type=float, default=8.0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--no_dice', action='store_true')
    ap.add_argument('--tag_suffix', default='')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    subs = TRIO if args.subjects == 'trio' else args.subjects.split(',')
    out = Path(args.out).expanduser()

    for s in subs:
        b, fb = nib.freesurfer.read_geometry(str(V83 / 'clean/before' / f'{s}.surf'))
        a, fa = nib.freesurfer.read_geometry(str(V83 / 'clean/after' / f'{s}.surf'))
        if fb.shape != fa.shape or not np.array_equal(fb, fa):
            raise SystemExit(f'{s}: before/after faces differ')
        ref = nib.load(str(DATA / 'scans' / s / 'seg4_white.nii.gz'))
        lm, dice0 = None, None
        if not args.no_dice:
            lm = LabelMap(s, ref)
            dice0 = lm.dice(lm.class3())
            print(f'[{s}] dice3 before phi {dice0:.4f}', flush=True)
        lo = np.minimum(b.min(0), a.min(0)) - args.margin
        hi = np.maximum(b.max(0), a.max(0)) + args.margin
        for h in [float(x) for x in args.spacings.split(',')]:
            grid = Grid(lo, hi, h)
            for sm in [float(x) for x in args.smooths.split(',')]:
                tag = f'h{h:g}_s{sm:g}' + args.tag_suffix
                d = out / tag
                if (d / f'{s}.json').is_file():
                    continue
                d.mkdir(parents=True, exist_ok=True)
                print(f'[{s}] {tag} grid {grid.shape}', flush=True)
                t0 = time.time()
                v, curve = fit(b, a, grid, args, sm)
                t_fit = time.time() - t0
                pb, det, row = evaluate(v, b, a, grid, args, lm, dice0)
                nib.freesurfer.write_geometry(str(d / f'{s}.surf'), pb.astype(np.float32), fb)
                np.savez(d / f'{s}_field.npz', v=v[0].numpy().astype(np.float16),
                         detJ=det.numpy().astype(np.float16), lo=grid.lo, h=grid.h)
                row.update(subject=s, tag=tag, spacing=h, smooth=sm, grid=list(grid.shape),
                           fit_seconds=t_fit, curve=curve, args=vars(args))
                (d / f'{s}.json').write_text(json.dumps(row, indent=1))
                print(f'[{s}] {tag} res {row["res_mm"]} fold band {row["fold_pct_band3mm"]:.4f}% '
                      f'detmin {row["detJ_min"]:.3f} ic {row["inv_consistency_mm"]["mean"]:.4f} '
                      f'dice {row.get("dice3_after_phi")} t {t_fit:.0f}s', flush=True)


if __name__ == '__main__':
    main()
