"""E6: warp the template's full label map through a registration and measure the map.

For one registration ("method") per subject it builds two maps on mm points:
    phi(x): subject world mm -> template world mm   (pull; warps the template label map)
    psi(t): template world mm -> subject world mm   (push; moves the template mesh)
and measures
    Dice per structure: template seg35 (as FreeSurfer labels) sampled nearest-neighbour
        at phi(x) for every subject voxel x, against the subject's SynthSeg labels
        (main) and its FreeSurfer seg35 (extra). Label-map Dice only, never a mesh.
    field health of phi on the 1 mm voxel grid of a box around the brain:
        det J by central differences, and the 8 one-sided corner dets of every cell
        (what trilinear sampling between nodes sees; E1c); share <= 0; p1, p99 and std
        of log det J over brain voxels (SynthSeg > 0)
    inverse consistency: |psi(phi(x)) - x| mm over brain voxels (mean, p99, max)

Methods
    ours_affine   COM affine only (val83_com/eval/flows/<s>_symM50.npz affine_matrix)
    ours_network  affine + network SVF (<s>_baseline.npz)
    ours_refined  affine + refined SVF (<s>_symM50.npz, network + 50 symM steps)
    ours_wayA     ours_refined + the Way A field (E1b fits/h1_s0.01/<s>_field.npz):
                  phi = refined_pull o exp(-v_A), psi = exp(v_A) o refined_push.
                  The vertex repair after Way A moves mesh vertices only, so the
                  label map of "field + repair" is this one.
    ours_wayA_e1f same, with the fold-free E1f field (E1f fits/h1_s0.01_os_j1000).
    ants, synthmorph  displacement volumes written by experiments/E6/e6_baselines.py:
                  <base>/<method>/<s>/phi_ras.nii.gz (on the subject grid) and
                  psi_ras.nii.gz (on the template grid; ants only). Without psi the
                  push is a fixed-point inverse of phi and no inverse error is given.

Our push matches utils/push_optimized_mesh.py: undo the affine, then exp(-v).

    python utils/e6_chain.py --methods ours_affine,ours_network,ours_refined,ours_wayA \\
        --subjects trio --out ~/shared_scratch/exp_20261216/E6/chain --workers 3 --threads 4
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')   # without it numpy allocs crawl on this box
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse          # noqa: E402
import json              # noqa: E402
import sys               # noqa: E402
import time              # noqa: E402
from multiprocessing import Pool   # noqa: E402
from pathlib import Path           # noqa: E402

import numpy as np                 # noqa: E402
import nibabel as nib              # noqa: E402
import torch                       # noqa: E402
import torch.nn.functional as F    # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from label_mapping import SEG35_TO_FS, LABEL_MAPPING                      # noqa: E402
from cleanup_field_fit import Grid, expmap, jac_det                       # noqa: E402
from field_si_fit import cell_dets                                        # noqa: E402

SS = Path('~/shared_scratch').expanduser()
DATA = Path('/shared/scratch/0/home/v_nishchay_nilabh/oasis_data')
V83 = SS / 'paper_20261016/val83_com'
WAYA = {'ours_wayA': SS / 'exp_20261216/E1b/fits/h1_s0.01',
        'ours_wayA_e1f': SS / 'exp_20261216/E1f/fits/h1_s0.01_os_j1000'}
BASE = SS / 'exp_20261216/E6/baselines'
TEMPLATE = 'OASIS_OAS1_0406_MR1'
TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']
# SynthSeg 2.0 structures (no CSF 24 in these maps); template-only labels 30/31/62/63
# (vessel, choroid plexus) count as background
STRUCT = [2, 3, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 26, 28,
          41, 42, 43, 44, 46, 47, 49, 50, 51, 52, 53, 54, 58, 60]
NAMES = {2: 'L-WM', 3: 'L-cortex', 4: 'L-lat-vent', 5: 'L-inf-lat-vent', 7: 'L-cereb-WM',
         8: 'L-cereb-cortex', 10: 'L-thalamus', 11: 'L-caudate', 12: 'L-putamen',
         13: 'L-pallidum', 14: '3rd-vent', 15: '4th-vent', 16: 'brainstem',
         17: 'L-hippocampus', 18: 'L-amygdala', 26: 'L-accumbens', 28: 'L-ventral-DC',
         41: 'R-WM', 42: 'R-cortex', 43: 'R-lat-vent', 44: 'R-inf-lat-vent', 46: 'R-cereb-WM',
         47: 'R-cereb-cortex', 49: 'R-thalamus', 50: 'R-caudate', 51: 'R-putamen',
         52: 'R-pallidum', 53: 'R-hippocampus', 54: 'R-amygdala', 58: 'R-accumbens',
         60: 'R-ventral-DC'}
MARGIN = 10


def seg35_fs(path):
    lut = np.zeros(256, np.int16)
    for k, v in SEG35_TO_FS.items():
        lut[k] = v
    img = nib.load(str(path))
    return lut[np.asarray(img.dataobj).astype(np.int64)], img


class Space:
    """All OASIS volumes here share one 256^3 LIA 1 mm affine M (checked per subject)."""

    def __init__(self, ref):
        self.M = ref.affine.astype(np.float64)
        self.Mi = np.linalg.inv(self.M)
        self.N = np.array(ref.shape[:3], float)
        self.cras = self.M[:3, :3] @ (self.N / 2) + self.M[:3, 3]

    def to_vox(self, w):
        return w @ self.Mi[:3, :3].T + self.Mi[:3, 3]

    def to_world(self, ijk):
        return ijk @ self.M[:3, :3].T + self.M[:3, 3]

    def to_norm(self, w):
        """world -> grid_sample (x,y,z) for align_corners=False, x<->k, z<->i"""
        ijk = self.to_vox(w)
        return (2 * ijk[:, ::-1] + 1) / self.N[::-1] - 1

    def from_norm(self, n):
        ijk = ((n[:, ::-1] + 1) * self.N - 1) / 2
        return self.to_world(ijk)


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))


def sample_ac_false(field, n, pad='border'):
    """(1,C,D,H,W) at normalised points n (N,3) -> (N,C) numpy, align_corners=False."""
    out = F.grid_sample(field, _t(n).view(1, -1, 1, 1, 3), mode='bilinear',
                        padding_mode=pad, align_corners=False)
    return out.view(field.shape[1], -1).T.numpy().astype(np.float64)


def integrate(vel, steps=7):
    """model.forward scaling-and-squaring in normalised units (as LabelMap in
    cleanup_field_fit.py and integrate_svf in visualize_mesh.py)."""
    with torch.no_grad():
        f = vel / 2 ** steps
        base = F.affine_grid(torch.eye(3, 4).unsqueeze(0), (1, 3) + tuple(f.shape[2:]),
                             align_corners=False)
        for _ in range(steps):
            f = f + F.grid_sample(f, base + f.permute(0, 2, 3, 4, 1), mode='bilinear',
                                  padding_mode='zeros', align_corners=False)
    return f


def waya_grid(z):
    v = torch.from_numpy(z['v'].astype(np.float32)).unsqueeze(0)
    g = Grid.__new__(Grid)
    g.h, g.lo = float(z['h']), np.asarray(z['lo'], float)
    g.n = np.array(v.shape[2:][::-1])
    g.scale = torch.tensor(2.0 / ((g.n - 1) * g.h), dtype=torch.float32)
    return g, v


class Ours:
    def __init__(self, s, stage, sp):
        self.sp = sp
        arm = 'baseline' if stage == 'ours_network' else 'symM50'
        z = np.load(V83 / 'eval/flows' / f'{s}_{arm}.npz')
        A = np.eye(4)
        A[:3] = z['affine_matrix']
        self.A, self.Ai = A, np.linalg.inv(A)
        self.ufw = self.uinv = None
        if stage != 'ours_affine':
            vel = torch.from_numpy(z['vel_fw']).float().unsqueeze(0)
            self.ufw, self.uinv = integrate(vel), integrate(-vel)
        self.wa = None
        if stage in WAYA:
            g, v = waya_grid(np.load(WAYA[stage] / f'{s}_field.npz'))
            with torch.no_grad():
                self.wa = (g, expmap(v, g, 7), expmap(-v, g, 7))

    def native(self, brain_full):
        """det J of exp(v) on its own 192^3 nodes (no resampling), and of the Way A
        field on its own 1 mm grid: central and one-sided cell checks."""
        out = {}
        if self.ufw is not None:
            n = self.ufw.shape[2]
            u = self.ufw * (n / 2.0)                              # normalised -> node units
            idx = (2 * np.arange(n) + 1) / n - 1
            zz, yy, xx = np.meshgrid(idx, idx, idx, indexing='ij')
            w = self.sp.from_norm(np.stack([xx, yy, zz], -1).reshape(-1, 3))
            r = np.clip(np.rint(self.sp.to_vox(w)).astype(int), 0, brain_full.shape[0] - 1)
            m = brain_full[r[:, 0], r[:, 1], r[:, 2]].reshape(n, n, n)
            out['svf'] = self._dets(u, 1.0, m)
        if self.wa is not None:
            g, u, _ = self.wa
            c = g.centres() + self.sp.cras
            r = np.clip(np.rint(self.sp.to_vox(c)).astype(int), 0, brain_full.shape[0] - 1)
            m = brain_full[r[:, 0], r[:, 1], r[:, 2]].reshape(g.shape)
            out['wayA'] = self._dets(u, g.h, m)
        return out

    @staticmethod
    def _dets(u, h, m):
        with torch.no_grad():
            dc = jac_det(u, h).numpy()
            cmin = torch.stack(cell_dets(u, h)).min(0).values.numpy()
        mc = m[:-1, :-1, :-1]
        return {'fold_central_brain_pct': float(100 * (dc[m] <= 0).mean()),
                'fold_central_all_pct': float(100 * (dc <= 0).mean()),
                'fold_cell_brain_pct': float(100 * (cmin[mc] <= 0).mean()),
                'fold_cell_all_pct': float(100 * (cmin <= 0).mean()),
                'detJ_min_central': float(dc.min()), 'detJ_min_cell': float(cmin.min()),
                'grid': list(u.shape[2:]), 'spacing': h}

    def _wa(self, field, w):
        g = self.wa[0]
        with torch.no_grad():
            d = g.sample(field, _t(w - self.sp.cras)).numpy().astype(np.float64)
        return w + d

    def phi(self, x):
        if self.wa is not None:
            x = self._wa(self.wa[2], x)
        n = self.sp.to_norm(x)
        q = n if self.ufw is None else n + sample_ac_false(self.ufw, n)
        p = q @ self.A[:3, :3].T + self.A[:3, 3]
        return self.sp.from_norm(p)

    def psi(self, t):
        p = self.sp.to_norm(t)
        q = p @ self.Ai[:3, :3].T + self.Ai[:3, 3]
        n = q if self.uinv is None else q + sample_ac_false(self.uinv, q)
        y = self.sp.from_norm(n)
        return y if self.wa is None else self._wa(self.wa[1], y)


class Disp:
    """phi / psi from RAS displacement volumes (mm) on the 256^3 voxel grids."""

    def __init__(self, s, method, sp):
        self.sp = sp
        d = BASE / method / s
        self.phi_d = self._load(d / 'phi_ras.nii.gz')
        self.psi_d = self._load(d / 'psi_ras.nii.gz') if (d / 'psi_ras.nii.gz').is_file() else None

    def _load(self, p):
        img = nib.load(str(p))
        assert np.allclose(img.affine, self.sp.M, atol=1e-3), p
        a = np.asarray(img.dataobj, np.float32).reshape(img.shape[:3] + (3,))
        return _t(np.moveaxis(a, -1, 0)).unsqueeze(0)          # (1,3,I,J,K), RAS comps

    def _samp(self, field, w):
        return w + sample_ac_false(field, self.sp.to_norm(w), pad='border')

    def phi(self, x):
        return self._samp(self.phi_d, x)

    def psi(self, t, iters=60):
        if self.psi_d is not None:
            return self._samp(self.psi_d, t)
        x = t.copy()                                            # x + d(x) = t, fixed point
        for _ in range(iters):
            x = t - (self._samp(self.phi_d, x) - x)
        return x


def chunked(fn, pts, n=1_000_000):
    return np.concatenate([fn(pts[a:a + n]) for a in range(0, len(pts), n)])


def stats(x):
    x = np.asarray(x, float)
    return {'mean': float(x.mean()), 'p99': float(np.percentile(x, 99)), 'max': float(x.max())}


def class5(lab):
    lut = np.zeros(64, np.int8)
    for k, v in LABEL_MAPPING.items():
        if k < 64:
            lut[k] = v
    return lut[lab]


def health(tv, box_shape, brain, sp, c5=None):
    """tv: phi at the box voxels as template voxel coords (I,J,K,3) -> det J stats."""
    ijk = np.stack(np.meshgrid(*[np.arange(n) for n in box_shape], indexing='ij'), -1)
    u = np.moveaxis(tv - ijk, -1, 0)[[2, 1, 0]]                    # comps match (x=K, y=J, z=I)
    u = _t(u).unsqueeze(0)
    with torch.no_grad():
        dc = jac_det(u, 1.0).numpy()
        cd = torch.stack(cell_dets(u, 1.0)).numpy()                # (8, I-1, J-1, K-1)
    cmin = cd.min(0)
    bc = brain[:-1, :-1, :-1]
    db = dc[brain]
    pos = db[db > 0]
    ld = np.log(pos)
    return {'fold_central_brain_pct': float(100 * (db <= 0).mean()),
            'fold_central_box_pct': float(100 * (dc <= 0).mean()),
            'fold_cell_brain_pct': float(100 * (cmin[bc] <= 0).mean()),
            'fold_cell_box_pct': float(100 * (cmin <= 0).mean()),
            'fold_cell_brain_n': int((cmin[bc] <= 0).sum()),
            'fold_cornerdet_box_pct': float(100 * (cd <= 0).mean()),
            'detJ_min_central': float(dc.min()), 'detJ_min_cell': float(cmin.min()),
            'detJ_p1': float(np.percentile(db, 1)), 'detJ_p99': float(np.percentile(db, 99)),
            'logdetJ_std': float(ld.std()), 'logdetJ_mean': float(ld.mean()),
            'n_brain_vox': int(brain.sum()),
            'fold_cell_pct_by_class': None if c5 is None else {
                name: float(100 * (cmin[c5[:-1, :-1, :-1] == k] <= 0).mean())
                for k, name in ((1, 'cortex'), (2, 'other_brain'), (3, 'white_interior'), (4, 'csf'))}}, dc, cmin


def dice_rows(w, ref, labels):
    out = {}
    for L in labels:
        a, b = w == L, ref == L
        n = int(a.sum()) + int(b.sum())
        out[str(L)] = 2.0 * int((a & b).sum()) / n if n else float('nan')
    return out


def class3(lab):
    lut = np.zeros(64, bool)
    for k, v in LABEL_MAPPING.items():
        if k < 64 and v == 3:
            lut[k] = True
    return lut[lab]


def job(task):
    s, methods, out, threads, save = task
    torch.set_num_threads(threads)
    t0 = time.time()
    tpl, tref = seg35_fs(DATA / 'scans' / TEMPLATE / 'seg35.nii.gz')
    simg = nib.load(str(DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s / 'norm_synthseg.nii.gz'))
    syn = np.asarray(simg.dataobj).astype(np.int16)
    gt, gref = seg35_fs(DATA / 'scans' / s / 'seg35.nii.gz')
    for r in (simg, gref):
        assert np.allclose(r.affine, tref.affine) and r.shape == tref.shape, s
    sp = Space(tref)
    nz = np.argwhere(syn > 0)
    lo = np.maximum(nz.min(0) - MARGIN, 0)
    hi = np.minimum(nz.max(0) + MARGIN + 1, syn.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    shape = tuple(hi - lo)
    ijk = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 3)
    xw = sp.to_world(ijk.astype(np.float64))
    synb, gtb = syn[box], gt[box]
    brain = synb > 0
    rows = []
    for m in methods:
        od = Path(out) / m
        od.mkdir(parents=True, exist_ok=True)
        if (od / f'{s}.json').is_file() or (
                not m.startswith('ours') and not (BASE / m / s / 'phi_ras.nii.gz').is_file()):
            continue
        t1 = time.time()
        ch = Ours(s, m, sp) if m.startswith('ours') else Disp(s, m, sp)
        t = chunked(ch.phi, xw)
        tv = sp.to_vox(t)
        r = np.rint(tv).astype(np.int64)
        inb = np.all((r >= 0) & (r < np.array(tpl.shape)), 1)
        w = np.zeros(len(r), np.int16)
        w[inb] = tpl[r[inb, 0], r[inb, 1], r[inb, 2]]
        w = w.reshape(shape)
        row = {'subject': s, 'method': m,
               'dice_synthseg': dice_rows(w, synb, STRUCT), 'dice_gt': dice_rows(w, gtb, STRUCT)}
        for k in ('dice_synthseg', 'dice_gt'):
            row[k + '_mean'] = float(np.nanmean(list(row[k].values())))
        a, b = class3(w), class3(synb)
        row['dice_class3_synthseg'] = float(2 * (a & b).sum() / (a.sum() + b.sum()))
        h, dc, cmin = health(tv.reshape(shape + (3,)), shape, brain, sp, class5(synb))
        row.update(h)
        if isinstance(ch, Ours):
            row['native'] = ch.native(syn > 0)
        bx = xw[brain.ravel()]
        try:
            back = chunked(ch.psi, t[brain.ravel()])
            ic = np.linalg.norm(back - bx, axis=1)
            row['ic_mm'] = stats(ic) if getattr(ch, 'psi_d', 0) is not None else None
        except Exception as e:                                   # noqa: BLE001
            row['ic_mm'] = None
            row['ic_error'] = repr(e)
        row['seconds'] = time.time() - t1
        (od / f'{s}.json').write_text(json.dumps(row, indent=1))
        if save:
            full = np.zeros(syn.shape, np.int16)
            full[box] = w
            nib.save(nib.Nifti1Image(full, tref.affine), str(od / f'{s}_warped_fs.nii.gz'))
            dfull = np.full(syn.shape, np.nan, np.float32)
            dfull[box] = dc
            np.save(od / f'{s}_detJ.npy', dfull)
            dfull[:] = np.nan
            dfull[tuple(slice(a, b - 1) for a, b in zip(lo, hi))] = cmin
            np.save(od / f'{s}_detJ_cellmin.npy', dfull)
        print(f'[{s}] {m} dice_syn {row["dice_synthseg_mean"]:.4f} c3 {row["dice_class3_synthseg"]:.4f} '
              f'fold_cell_brain {row["fold_cell_brain_pct"]:.4f}% ic {row["ic_mm"]} '
              f'{row["seconds"]:.0f}s', flush=True)
        rows.append(row)
    print(f'[{s}] done {time.time() - t0:.0f}s', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', default='ours_affine,ours_network,ours_refined,ours_wayA')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--save', default='trio', help="'trio', 'all' or 'none': write warped maps + det J")
    a = ap.parse_args()
    subs = TRIO if a.subjects == 'trio' else (
        (V83 / 'subjects.txt').read_text().split() if a.subjects == 'all' else a.subjects.split(','))
    methods = a.methods.split(',')
    tasks = [(s, methods, a.out, a.threads, a.save == 'all' or (a.save == 'trio' and s in TRIO))
             for s in subs]
    with Pool(a.workers) as p:
        for _ in p.imap_unordered(job, tasks):
            pass
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
