"""E1c step 1: describe the face pairs that cross on the field-only mesh (numbers only).

For each subject and E1 fit tag, reads the fast mesh (before), the clean-up mesh
(after), the field-moved mesh phi(before), the fitted field, the exact crossing
pairs the scorer saved, and the scorer's medial mask. Per crossing pair:
    shared         vertices the two faces share (0, 1, 2)
    hemi           0 lh, 1 rh, 2 one face in each
    geo_mm         shortest path along the clean-up mesh edges between the faces
                   (inf if over --geo_limit mm or other hemisphere)
    gap_before/after/field_mm  smallest distance between the two triangles
                   (0 if they share a vertex)
    cross_before   the pair also crosses in the fast mesh (scorer's before pairs)
    left_max_mm    largest leftover |phi(b) - a| over the 6 vertices
    move_A/B_mm    mean clean-up move |a - b| of each face; dmove_mm = |mean move A - mean move B|
    dihed_after    angle between the face normals in the clean-up mesh (deg)
    medial         any vertex in the scorer's medial-wall mask
    region         rough region from the position inside the hemisphere box
                   (frontal / parietal / temporal / occipital); not an atlas
    detJ_min       smallest grid det J (saved, central differences) in the cells
                   the 6 vertices sit in; cdet_min: same with one-sided differences
                   (min over the 8 forward/backward choices per node)
    inv_err_max    round trip |phi^-1(phi(b)) - b| over the 6 vertices
    sub_cross_L    the two faces, each split into 4**L pieces and every new point
                   moved by the field itself, still cross (exact test), L = 0..--sub
Also per subject: leftover / inverse error at crossing vertices vs all vertices.

    python experiments/E1c/field_si_diagnose.py --tags h1_s0.01,h0.5_s0.01 --out ~/shared_scratch/exp_20261216/E1c/diag
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
import torch
from nibabel.affines import apply_affine
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from cleanup_field_fit import V83, DATA, TRIO, Grid, expmap                # noqa: E402
from score_si_exact import exact_pairs                                      # noqa: E402

E1 = Path('~/shared_scratch/exp_20261216/E1').expanduser()
N_LH = 163842


def closest_on_triangles(p, tri):
    """Distance from p[i] to triangle tri[i] (copy of evaluate_all's, Ericson 5.1.5)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, bc = b - a, c - a, c - b
    d1, d2 = (ab * (p - a)).sum(1), (ac * (p - a)).sum(1)
    d3, d4 = (ab * (p - b)).sum(1), (ac * (p - b)).sum(1)
    d5, d6 = (ab * (p - c)).sum(1), (ac * (p - c)).sum(1)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide='ignore', invalid='ignore'):
        v, w = vb / (va + vb + vc), vc / (va + vb + vc)
        inside = a + ab * v[:, None] + ac * w[:, None]
        t1 = np.nan_to_num(np.clip(d1 / (d1 - d3), 0, 1))
        t2 = np.nan_to_num(np.clip(d2 / (d2 - d6), 0, 1))
        t3 = np.nan_to_num(np.clip((d4 - d3) / ((d4 - d3) + (d5 - d6)), 0, 1))
    q = np.where(np.isfinite(inside).all(1)[:, None], inside, a)
    for m, pt in ((((vc <= 0) & (d1 >= 0) & (d3 <= 0)), a + ab * t1[:, None]),
                  (((vb <= 0) & (d2 >= 0) & (d6 <= 0)), a + ac * t2[:, None]),
                  (((va <= 0) & (d4 >= d3) & (d5 >= d6)), b + bc * t3[:, None]),
                  (((d1 <= 0) & (d2 <= 0)), a),
                  (((d3 >= 0) & (d4 <= d3)), b),
                  (((d6 >= 0) & (d5 <= d6)), c)):
        q = np.where(m[:, None], pt, q)
    return np.linalg.norm(p - q, axis=1)


def seg_seg(p1, q1, p2, q2):
    """Smallest distance between segments p1q1 and p2q2 (rows), Ericson 5.1.9."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = (d1 * d1).sum(1), (d2 * d2).sum(1), (d2 * r).sum(1)
    c, b = (d1 * r).sum(1), (d1 * d2).sum(1)
    den = a * e - b * b
    with np.errstate(divide='ignore', invalid='ignore'):
        s = np.where(den > 1e-12, np.clip((b * f - c * e) / den, 0, 1), 0.0)
        t = (b * s + f) / e
        s = np.where(t < 0, np.clip(-c / a, 0, 1), np.where(t > 1, np.clip((b - c) / a, 0, 1), s))
        t = np.clip(t, 0, 1)
    return np.linalg.norm(p1 + d1 * s[:, None] - p2 - d2 * t[:, None], axis=1)


def tri_gap(TA, TB):
    """Smallest distance between triangles TA[i] and TB[i] (0 if they cross)."""
    d = [closest_on_triangles(TA[:, k], TB) for k in range(3)]
    d += [closest_on_triangles(TB[:, k], TA) for k in range(3)]
    for i in range(3):
        for j in range(3):
            d.append(seg_seg(TA[:, i], TA[:, (i + 1) % 3], TB[:, j], TB[:, (j + 1) % 3]))
    return np.min(d, axis=0)


def geodesic(v, f, fa, fb, limit, chunk=64):
    """Edge-path length (mm) between face fa[i] and fb[i]."""
    e = np.r_[f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]
    w = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    G = coo_matrix((w, (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr()
    G = G.maximum(G.T)
    src = f[fa, 0]
    out = np.full(len(fa), np.inf)
    us = np.unique(src)
    for k in range(0, len(us), chunk):
        part = us[k:k + chunk]
        D = dijkstra(G, indices=part, limit=limit)
        pos = {u: i for i, u in enumerate(part)}
        for i in np.where(np.isin(src, part))[0]:
            out[i] = D[pos[src[i]], f[fb[i]]].min()
    return out


def subdivide(T, L):
    """Split triangles (n,3,3) L times into 4 -> barycentric points and sub-faces."""
    bary = np.eye(3)
    faces = np.array([[0, 1, 2]])
    for _ in range(L):
        key, nb, nf = {}, list(bary), []

        def mid(i, j):
            k = (min(i, j), max(i, j))
            if k not in key:
                key[k] = len(nb)
                nb.append((nb[i] + nb[j]) / 2)
            return key[k]
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            nf += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        bary, faces = np.array(nb), np.array(nf)
    return np.einsum('pk,nkd->npd', bary, T), faces


def cell_min(grid, field3d, p):
    """Smallest value of field3d over the 8 grid nodes of the cell around each p."""
    idx = np.floor((p - grid.lo) / grid.h).astype(int)
    out = np.full(len(p), np.inf)
    nz, ny, nx = field3d.shape
    for c in range(8):
        o = np.array([(c >> k) & 1 for k in range(3)])
        ii = np.clip(idx + o, 0, np.array([nx, ny, nz]) - 1)
        out = np.minimum(out, field3d[ii[:, 2], ii[:, 1], ii[:, 0]])
    return out


def onesided_det(u, h):
    """Min over the 8 forward/backward difference choices of det(I + du/dx) per node."""
    U = u[0].numpy()                                               # (3, Nz, Ny, Nx), xyz channels
    D = {}
    for ax, dim in ((0, 3), (1, 2), (2, 1)):                       # x->Nx(dim3), y->Ny, z->Nz
        fw = np.zeros_like(U)
        bw = np.zeros_like(U)
        sl = [slice(None)] * 4
        a, b = list(sl), list(sl)
        a[dim], b[dim] = slice(1, None), slice(None, -1)
        diff = (U[tuple(a)] - U[tuple(b)]) / h
        A, B = list(sl), list(sl)
        A[dim], B[dim] = slice(None, -1), slice(1, None)
        fw[tuple(A)] = diff
        bw[tuple(B)] = diff
        D[ax] = (fw, bw)
    out = np.full(U.shape[1:], np.inf, np.float32)
    for c in range(8):
        g = [D[ax][(c >> ax) & 1] for ax in range(3)]              # g[ax][comp] = d u_comp / d x_ax
        J = [[g[col][row] + (1.0 if row == col else 0.0) for col in range(3)] for row in range(3)]
        det = (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
               - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
               + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))
        out = np.minimum(out, det)
    return out


def region(v, n_lh):
    lab = np.empty(len(v), '<U9')
    for sl in (slice(0, n_lh), slice(n_lh, None)):
        p = v[sl]
        lo, hi = p.min(0), p.max(0)
        yn, zn = ((p - lo) / (hi - lo))[:, 1], ((p - lo) / (hi - lo))[:, 2]
        r = np.where(yn > 0.62, 'frontal', np.where(yn < 0.22, 'occipital',
                     np.where(zn < 0.42, 'temporal', 'parietal')))
        lab[sl] = r
    return lab


def stat(x):
    x = np.asarray(x, float)
    return {'n': int(len(x)), 'mean': float(x.mean()), 'p50': float(np.median(x)),
            'p95': float(np.percentile(x, 95)), 'max': float(x.max()),
            'frac_gt_0.25': float((x > 0.25).mean()), 'frac_gt_0.5': float((x > 0.5).mean()),
            'frac_gt_1': float((x > 1).mean())}


def run(s, tag, args, out):
    b, f = nib.freesurfer.read_geometry(str(V83 / 'clean/before' / f'{s}.surf'))
    a, _ = nib.freesurfer.read_geometry(str(V83 / 'clean/after' / f'{s}.surf'))
    p, _ = nib.freesurfer.read_geometry(str(args.fits / tag / f'{s}.surf'))
    f = f.astype(np.int64)
    P = np.load(args.scores / f'{tag}_files/si/{s}.npy')
    Pb = np.load(E1 / 'scores/before_files/si' / f'{s}.npy')
    z = np.load(args.fits / tag / f'{s}_field.npz')
    m = np.load(args.scores / f'{tag}_files/mask/{s}.npz')
    ref = nib.load(str(DATA / 'scans' / s / 'seg4_white.nii.gz'))
    cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)

    # medial: mesh vertex masked if its nearest GT vertex (same hemisphere) is masked
    gw, gm, gn = m['gt_verts_world'], m['mask'].astype(bool), int(m['n_lh'])
    med = np.zeros(len(a), bool)
    aw = a + cras
    for vs, gs in ((slice(0, N_LH), slice(0, gn)), (slice(N_LH, None), slice(gn, None))):
        med[vs] = gm[gs][cKDTree(gw[gs]).query(aw[vs])[1]]

    # field
    v = torch.from_numpy(z['v'].astype(np.float32)).unsqueeze(0)
    h = float(z['h'])
    nzyx = v.shape[2:]
    grid = Grid(z['lo'], z['lo'] + h * (np.array(nzyx[::-1]) - 1), h)
    assert tuple(grid.shape) == tuple(nzyx), (grid.shape, nzyx)
    with torch.no_grad():
        u = expmap(v, grid, 7)
        ui = expmap(-v, grid, 7)
        bt = torch.from_numpy(b).float()
        pb = bt + grid.sample(u, bt)
        back = (pb + grid.sample(ui, pb)).numpy()
    inv_err = np.linalg.norm(back - b, axis=1)
    detc = z['detJ'].astype(np.float32)
    cdet = onesided_det(u, h)
    move = np.linalg.norm(a - b, axis=1)
    left = np.linalg.norm(p - a, axis=1)
    fa, fb = P[:, 0], P[:, 1]
    vA, vB = f[fa], f[fb]
    v6 = np.c_[vA, vB]
    shared = (vA[:, :, None] == vB[:, None, :]).any(2).sum(1)
    hemi = np.where((vA < N_LH).all(1) & (vB < N_LH).all(1), 0,
                    np.where((vA >= N_LH).all(1) & (vB >= N_LH).all(1), 1, 2))
    geo = np.full(len(P), np.inf)
    same = hemi < 2
    geo[same] = geodesic(a, f, fa[same], fb[same], args.geo_limit)
    gaps = {}
    for name, X in (('before', b), ('after', a), ('field', p)):
        g = tri_gap(X[vA], X[vB])
        g[shared > 0] = 0.0
        gaps[name] = g
    pb_set = {tuple(sorted(x)) for x in Pb.tolist()}
    cross_before = np.array([tuple(sorted(x)) in pb_set for x in P.tolist()])
    # pairs of the fast mesh near (within 1 ring) a field pair
    nA = lambda X, F: np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])    # noqa: E731
    nAa, nBa = nA(a, vA), nA(a, vB)
    cosd = (nAa * nBa).sum(1) / (np.linalg.norm(nAa, axis=1) * np.linalg.norm(nBa, axis=1) + 1e-12)
    dihed = np.degrees(np.arccos(np.clip(cosd, -1, 1)))
    mA, mB = (a - b)[vA].mean(1), (a - b)[vB].mean(1)
    reg = region(a, N_LH)
    pts = b[v6.ravel()]
    row = dict(face_a=fa, face_b=fb, shared=shared, hemi=hemi, geo_mm=geo,
               gap_before_mm=gaps['before'], gap_after_mm=gaps['after'], gap_field_mm=gaps['field'],
               cross_before=cross_before, left_max_mm=left[v6].max(1), left_mean_mm=left[v6].mean(1),
               move_A_mm=move[vA].mean(1), move_B_mm=move[vB].mean(1),
               dmove_mm=np.linalg.norm(mA - mB, axis=1), dihed_after_deg=dihed,
               medial=med[v6].any(1), region=reg[vA[:, 0]],
               detJ_min=cell_min(grid, detc, pts).reshape(-1, 6).min(1),
               cdet_min=cell_min(grid, cdet, pts).reshape(-1, 6).min(1),
               inv_err_max=inv_err[v6].max(1),
               edge_after_mm=np.linalg.norm(a[v6[:, [0, 1, 2, 3, 4, 5]]] - a[v6[:, [1, 2, 0, 4, 5, 3]]],
                                            axis=2).mean(1))
    # sub-division test: move refined points of the fast faces with the field itself
    for L in range(args.sub + 1):
        TA, sf = subdivide(b[vA], L)
        TB, _ = subdivide(b[vB], L)
        k = TA.shape[1]
        with torch.no_grad():
            mv = lambda T: (T.reshape(-1, 3) + grid.sample(u, torch.from_numpy(T.reshape(-1, 3)).float()).numpy()  # noqa: E731
                            ).reshape(T.shape)
            QA, QB = mv(TA), mv(TB)
        n = len(P)
        V = np.concatenate([QA.reshape(-1, 3), QB.reshape(-1, 3)])
        F_A = (np.arange(n)[:, None, None] * k + sf[None]).reshape(-1, 3)
        F_B = F_A + n * k
        FF = np.concatenate([F_A, F_B])
        owner = np.r_[np.repeat(np.arange(n), len(sf)), np.repeat(np.arange(n), len(sf))]
        side = np.r_[np.zeros(n * len(sf), int), np.ones(n * len(sf), int)]
        X = exact_pairs(V, FF)
        hit = np.zeros(n, bool)
        ok = (owner[X[:, 0]] == owner[X[:, 1]]) & (side[X[:, 0]] != side[X[:, 1]])
        hit[owner[X[ok, 0]]] = True
        row[f'sub_cross_L{L}'] = hit
        print(f'[{s}] {tag} L{L}: {hit.sum()}/{n} pairs still cross', flush=True)

    cv = np.unique(v6)
    summ = {'subject': s, 'tag': tag, 'pairs': int(len(P)), 'faces': int(len(np.unique(P))),
            'left_all': stat(left), 'left_cross': stat(left[cv]),
            'inv_all': stat(inv_err), 'inv_cross': stat(inv_err[cv]),
            'move_all': stat(move), 'move_cross': stat(move[cv]),
            'cdet_all_verts': stat(cell_min(grid, cdet, b)), 'cdet_cross_verts': stat(cell_min(grid, cdet, b[cv])),
            'detJ_all_verts': stat(cell_min(grid, detc, b)),
            'grid_cdet_le0_pct_box': float(100 * (cdet <= 0).mean()),
            'medial_all_verts_pct': float(100 * med.mean()),
            'region_all_verts': {r: float((reg == r).mean()) for r in np.unique(reg)},
            'before_pairs': int(len(Pb))}
    np.savez(out / f'{s}_{tag}_pairs.npz', **row)
    (out / f'{s}_{tag}_summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ('pairs', 'faces')}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tags', default='h1_s0.01,h0.5_s0.01')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--geo_limit', type=float, default=30.0)
    ap.add_argument('--sub', type=int, default=3)
    ap.add_argument('--threads', type=int, default=3)
    ap.add_argument('--fits', default=str(E1 / 'fits'))
    ap.add_argument('--scores', default=str(E1 / 'scores'))
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = Path(args.out).expanduser()
    args.fits, args.scores = Path(args.fits).expanduser(), Path(args.scores).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for tag in args.tags.split(','):
        for s in (TRIO if args.subjects == 'trio' else args.subjects.split(',')):
            run(s, tag, args, out)


if __name__ == '__main__':
    main()
