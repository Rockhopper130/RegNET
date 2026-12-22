"""Q1: triangle shape at every stage of our pipeline (numbers and per-face arrays only).

Stages per subject (all share the template's faces, so face k is the same triangle
everywhere):
    template      repaired OASIS 0406 white (score_mesh.TEMPLATE), template world mm
    affine        template after the COM affine only (no dense field)
    net           + network field (val83_com 'baseline' flows)
    symM50        + 50 refinement steps (val83_com 'symM50' flows) = fast mesh
    wayA          + Way A field (E1b fits/h1_s0.01)
    wayA_repair   + vertex-only repair (E1b fits/h1_s0.01_repair)
    cleanup       val83_com clean/after (the paper's final mesh)
Pushes replay utils/push_optimized_mesh.py (svf_inv: undo affine, then exp(-v_fw)).

Per face and stage: aspect (score_mesh formula), smallest angle, and the 2-D map
from the TEMPLATE triangle to this triangle: stretch = s1/s2 (its singular values),
area = s1*s2 normalised by the median. Also stretch of each step from its parent stage (PARENT). Per template
vertex: medial wall (fsaverage cortex labels by index), and a depth proxy (signed
normal offset from a Laplacian-smoothed template; > 0 = deep, fundus side).

    python experiments/Q1/q1_stages.py --subjects trio --out ~/shared_scratch/exp_20261216/Q1/stages
Writes <out>/<s>_faces.npz, <out>/<s>_vertex.npz, <out>/stages.csv, <out>/attrib.csv.
--template_npz / --tag push an alternative template (same normalised frame) through
the same symM50 (and optional Way A) fields instead: see q1_remesh.py.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
from nibabel.affines import apply_affine
from scipy.sparse import coo_matrix, diags

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from model import SpatialTransformer                                     # noqa: E402
from visualize_mesh import integrate_svf, undo_affine, sample_field, norm_to_world  # noqa: E402
from score_mesh import quality, read_mesh, DATA, TEMPLATE, SETS          # noqa: E402

V83 = Path('~/shared_scratch/paper_20261016/val83_com').expanduser()
E1B = Path('~/shared_scratch/exp_20261216/E1b').expanduser()
CORTEX_DIR = Path('/shared/scratch/0/home/v_nishchay_nilabh/bandlimit_opt/fsaverage_labels')
TPL_REF = DATA / 'scans/OASIS_OAS1_0406_MR1/seg4_white.nii.gz'
STAGES = ('template', 'affine', 'net', 'symM50', 'wayA', 'wayA_repair', 'cleanup')
PARENT = {'affine': 'template', 'net': 'affine', 'symM50': 'net', 'wayA': 'symM50',
          'wayA_repair': 'wayA', 'cleanup': 'symM50'}        # clean-up and Way A both start from symM50


def chain(st):
    c = []
    while st in PARENT:
        c.append(st)
        st = PARENT[st]
    return c[::-1]


def cras(ref):
    return apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)


def face_shape(w, f):
    """Per-face aspect (score_mesh.quality formula) and smallest angle (deg)."""
    t = w[f]
    e = np.stack([t[:, 1] - t[:, 2], t[:, 2] - t[:, 0], t[:, 0] - t[:, 1]], 1)
    L = np.linalg.norm(e, axis=2)
    area2 = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    cosang = np.stack([-(e[:, (k + 1) % 3] * e[:, (k + 2) % 3]).sum(1)
                       / np.maximum(L[:, (k + 1) % 3] * L[:, (k + 2) % 3], 1e-30) for k in range(3)], 1)
    minang = np.degrees(np.arccos(np.clip(cosang, -1, 1))).min(1)
    aspect = L.max(1) * L.sum(1) / np.maximum(2 * np.sqrt(3) * area2, 1e-30)
    return aspect, minang, area2 / 2


def face_map(w0, w1, f):
    """Singular values (s1 >= s2) of the linear map taking each triangle of w0 to w1."""
    t0, t1 = w0[f], w1[f]
    a, b = t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0]
    n = np.cross(a, b)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    u = a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-30)
    v = np.cross(n, u)
    E = np.stack([np.stack([(a * u).sum(1), (b * u).sum(1)], 1),
                  np.stack([(a * v).sum(1), (b * v).sum(1)], 1)], 1)          # (F,2,2) rows u,v
    E1 = np.stack([t1[:, 1] - t1[:, 0], t1[:, 2] - t1[:, 0]], 2)              # (F,3,2)
    M = E1 @ np.linalg.inv(E)
    lam = np.linalg.eigvalsh(np.transpose(M, (0, 2, 1)) @ M)                  # ascending
    s = np.sqrt(np.clip(lam, 0, None))
    return s[:, 1], s[:, 0]


def depth_proxy(w, f, n_lh, iters=200, lam=0.5):
    """Signed offset of each vertex from a smoothed copy along the smoothed normal,
    per hemisphere; > 0 = vertex lies inside the smooth hull (sulcal fundus side)."""
    out = np.zeros(len(w))
    for sl in (slice(0, n_lh), slice(n_lh, len(w))):
        lo = sl.start
        ff = f[(f[:, 0] >= lo) & (f[:, 0] < sl.stop)] - lo
        v0 = w[sl].astype(np.float64)
        n = len(v0)
        i = np.concatenate([ff[:, 0], ff[:, 1], ff[:, 2], ff[:, 1], ff[:, 2], ff[:, 0]])
        j = np.concatenate([ff[:, 1], ff[:, 2], ff[:, 0], ff[:, 0], ff[:, 1], ff[:, 2]])
        A = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
        A.data[:] = 1.0
        P = diags(1.0 / np.asarray(A.sum(1)).ravel()) @ A
        vs = v0.copy()
        for _ in range(iters):
            vs = (1 - lam) * vs + lam * (P @ vs)
        fn = np.cross(vs[ff[:, 1]] - vs[ff[:, 0]], vs[ff[:, 2]] - vs[ff[:, 0]])
        vn = np.zeros_like(vs)
        for k in range(3):
            np.add.at(vn, ff[:, k], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-30)
        if ((vs - vs.mean(0)) * vn).sum(1).mean() < 0:                      # outward
            vn = -vn
        out[sl] = -((v0 - vs) * vn).sum(1)
    return out


def cortex_mask(n):
    from push_optimized_mesh import load_cortex_mask
    c = load_cortex_mask(str(CORTEX_DIR))
    return c if c is not None and len(c) == n else None


class Pusher:
    def __init__(self):
        self.stn = {}

    def __call__(self, verts_norm, npz):
        z = np.load(npz)
        vel = torch.from_numpy(z['vel_fw']).float()[None]
        size = tuple(vel.shape[2:])
        if size not in self.stn:
            self.stn[size] = SpatialTransformer(size=size, device='cpu')
        A = torch.from_numpy(z['affine_matrix']).float()[None] if 'affine_matrix' in z else None
        with torch.no_grad():
            v_a = undo_affine(torch.from_numpy(verts_norm).float(), A)
            flow_inv = integrate_svf(-vel, self.stn[size])
            pushed = v_a + sample_field(flow_inv, v_a)
        return v_a.numpy(), pushed.numpy()


def apply_wayA(w_surf, field_npz, steps=7):
    """Apply a stored Way A field (cleanup_field_fit format) to surface-RAS points."""
    from cleanup_field_fit import Grid, expmap
    z = np.load(field_npz)
    v = torch.from_numpy(z['v'].astype(np.float32))[None]
    lo, h = np.asarray(z['lo'], float), float(z['h'])
    grid = Grid.__new__(Grid)
    grid.h, grid.lo = h, lo
    grid.n = np.array(v.shape[2:][::-1])                    # (Nx, Ny, Nz)
    grid.scale = torch.tensor(2.0 / ((grid.n - 1) * grid.h), dtype=torch.float32)
    with torch.no_grad():
        u = expmap(v, grid, steps)
        p = torch.from_numpy(w_surf).float()
        return (p + grid.sample(u, p)).numpy().astype(np.float64)


def summarise(aspect, minang, stretch, mask=None):
    m = slice(None) if mask is None else mask
    a, g, s = aspect[m], minang[m], stretch[m]
    return {'aspect_p50': np.percentile(a, 50), 'aspect_p99': np.percentile(a, 99),
            'minang_p1': np.percentile(g, 1), 'bad3_pct': 100 * (a > 3).mean(),
            'bad5_pct': 100 * (a > 5).mean(), 'stretch_p50': np.percentile(s, 50),
            'stretch_p99': np.percentile(s, 99), 'stretch_gt2_pct': 100 * (s > 2).mean()}


def main():
    ap = argparse.ArgumentParser(description='Q1 per-stage triangle quality (numbers only)')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--out', required=True)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    subs = SETS.get(a.subjects) or a.subjects.split(',')
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    tz = np.load(TEMPLATE)
    vn, f, n_lh = tz['verts_norm'].astype(np.float32), tz['faces'].astype(np.int64), int(tz['n_lh'])
    tpl_w = norm_to_world(vn, nib.load(str(TPL_REF))).astype(np.float64)
    ctx = cortex_mask(len(vn))
    depth = depth_proxy(tpl_w, f, n_lh)
    np.savez_compressed(out / 'template_vertex.npz', depth=depth.astype(np.float32),
                        cortex=ctx if ctx is not None else np.ones(len(vn), bool))
    fdepth = depth[f].mean(1)
    fmed = (~ctx[f]).sum(1) >= 2 if ctx is not None else np.zeros(len(f), bool)
    q33, q67 = np.percentile(fdepth[~fmed], [33.3, 66.7])
    region = np.where(fmed, 'medial', np.where(fdepth < q33, 'crown', np.where(fdepth > q67, 'fundus', 'wall')))
    np.save(out / 'face_region.npy', region)
    push = Pusher()
    rows, attrib = [], []

    for s in subs:
        ref = nib.load(str(DATA / 'scans' / s / 'seg4_white.nii.gz'))
        off = cras(ref)
        W = {'template': tpl_w}
        v_a, p_net = push(vn, V83 / 'eval/flows' / f'{s}_baseline.npz')
        W['affine'] = norm_to_world(v_a, ref)
        W['net'] = norm_to_world(p_net, ref)
        _, p_sym = push(vn, V83 / 'eval/flows' / f'{s}_symM50.npz')
        W['symM50'] = norm_to_world(p_sym, ref)
        saved = read_mesh(V83 / 'eval/mesh_eval' / f'{s}_symM50_deformed.white.surf')[0] + off
        print(f'[{s}] symM50 replay vs saved: max {np.abs(saved - W["symM50"]).max():.2e} mm', flush=True)
        W['wayA'] = read_mesh(E1B / 'fits/h1_s0.01' / f'{s}.surf')[0] + off
        W['wayA_repair'] = read_mesh(E1B / 'fits/h1_s0.01_repair' / f'{s}.surf')[0] + off
        W['cleanup'] = read_mesh(V83 / 'clean/after' / f'{s}.surf')[0] + off

        per = {}
        for st in STAGES:
            asp, mang, area = face_shape(W[st], f)
            s1, s2 = face_map(tpl_w, W[st], f)
            stretch = s1 / np.maximum(s2, 1e-12)
            arel = s1 * s2 / np.median(s1 * s2)
            step = np.ones(len(f))
            if st in PARENT:
                p1, p2 = face_map(W[PARENT[st]], W[st], f)
                step = p1 / np.maximum(p2, 1e-12)
            per[st] = dict(aspect=asp.astype(np.float32), minang=mang.astype(np.float32),
                           stretch=stretch.astype(np.float32), area_rel=arel.astype(np.float32),
                           step_stretch=step.astype(np.float32))
            q = quality(W[st], f)
            assert abs(q['q_aspect_p99'] - np.percentile(asp, 99)) < 1e-6
            row = {'subject': s, 'stage': st, **q,
                   **{k: float(v) for k, v in summarise(asp, mang, stretch).items()},
                   'step_stretch_p99': float(np.percentile(step, 99)),
                   'step_stretch_gt1.5_pct': float(100 * (step > 1.5).mean())}
            for reg in ('crown', 'wall', 'fundus', 'medial'):
                m = region == reg
                row[f'{reg}_bad3_pct'] = float(100 * (asp[m] > 3).mean())
            rows.append(row)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        np.savez_compressed(out / f'{s}_faces.npz', **{f'{st}__{k}': v for st, d in per.items() for k, v in d.items()})
        np.savez_compressed(out / f'{s}_verts.npz', **{st: W[st].astype(np.float32) for st in STAGES})

        # attribution of bad faces (aspect > 3) at the fast and final stages
        ta = per['template']['aspect']
        for st in ('symM50', 'wayA_repair', 'cleanup'):
            asp, strt = per[st]['aspect'], per[st]['stretch']
            bad = asp > 3
            nb = max(int(bad.sum()), 1)
            r = {'subject': s, 'stage': st, 'n_bad3': int(bad.sum()),
                 'bad_pct_of_faces': 100 * bad.mean(),
                 'tpl_bad3_pct_of_bad': 100 * (bad & (ta > 3)).sum() / nb,
                 'tpl_ok_field_stretch2_pct_of_bad': 100 * (bad & (ta <= 2) & (strt > 2)).sum() / nb,
                 'tpl_mid_pct_of_bad': 100 * (bad & (ta > 2) & (ta <= 3)).sum() / nb,
                 'tpl_ok_low_stretch_pct_of_bad': 100 * (bad & (ta <= 2) & (strt <= 2)).sum() / nb,
                 'corr_log_aspect_vs_log_stretch': float(np.corrcoef(np.log(asp), np.log(strt))[0, 1]),
                 'corr_log_aspect_vs_log_tpl_aspect': float(np.corrcoef(np.log(asp), np.log(ta))[0, 1])}
            for reg in ('crown', 'wall', 'fundus', 'medial'):
                m = region == reg
                r[f'{reg}_share_of_faces_pct'] = 100 * m.mean()
                r[f'{reg}_share_of_bad_pct'] = 100 * (bad & m).sum() / nb
            # which step made the stretch: product of per-step stretches is >= total;
            # report each step's share of the summed log step-stretch on bad faces
            logs = {k: np.log(per[k]['step_stretch'][bad]).sum() for k in chain(st)}
            tot = sum(logs.values()) or 1.0
            r.update({f'logstep_share_{k}_pct': 100 * v / tot for k, v in logs.items()})
            attrib.append(r)
            print('[attrib]', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

    for name, rr in (('stages.csv', rows), ('attrib.csv', attrib)):
        keys = list(dict.fromkeys(k for r in rr for k in r))
        with open(out / name, 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rr)
    print('[done]', out, flush=True)


if __name__ == '__main__':
    main()
