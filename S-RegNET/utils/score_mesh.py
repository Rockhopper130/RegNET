"""Score white-surface meshes of OASIS subjects with the paper's main-table metrics.

Same code path as the paper scorer (paper_20261016/metrics/main_metrics.py,
score_mesh): everything vs the subject's TopoFit ?h.white, lh vs lh and rh vs rh,
pooled over both hemispheres and both directions, medial wall included.
    p2s_mean_mm (ASSD), p2s_hd{90,95,99}_mm
                                     point-to-triangle (evaluate_all.p2s_dist), the four
                                     directed arrays pooled, then mean / percentile
    m_p2s_*                          same, medial wall masked (see medial_mask): a GT
                                     vertex is dropped if masked, a mesh vertex if its
                                     nearest GT vertex (same hemisphere) is masked
    medial_masked_pct                share of GT vertices masked; mask saved per subject
    v2v_mean_mm, v2v_hd95_mm         vertex-to-vertex (evaluate_all.sym_dist), not paper metrics
    chi/comp/handles per hemisphere  V-E+F, connected pieces, sum of genus (mesh_stats);
                                     valid only when nonmanifold_edges = pinch_verts = 0.
                                     Marching cubes of 0/1 data at exactly 0.5 can pass
                                     both and still hold tie-made tunnels; compare 0.49
    si_faces_pct                     self-intersecting faces (mesh_flip_probe); whole mesh
                                     when it has the template's faces (the paper's rows),
                                     else per hemisphere then pooled (the paper's MC rows)
    si_exact_faces_pct               same split, exact test (score_si_exact: CGAL exact
                                     kernel via libigl); faces sharing a vertex or edge
                                     count if they meet anywhere beyond what they share
    q_minang_mean_deg, q_minang_p1_deg   smallest corner angle per triangle: mean, 1st pct
    q_aspect_mean, q_aspect_p99      aspect ratio l_max*(a+b+c)/(4*sqrt(3)*area), 1 = equilateral
    q_dihedral_mean_deg, _p95_deg    angle between the normals of the 2 faces of each edge
                                     (0 = flat): roughness
No Dice here: a filled mesh is never compared by Dice.

Meshes: --mesh pattern with {s} (subject) and optionally {hemi} (lh/rh).
FreeSurfer surf, .gii, or anything pyvista reads (.ply/.obj/.stl/.vtk).
--coords surf: FreeSurfer surface RAS = world - centre of the 256^3 volume (what the
repo's .surf files hold); --coords world: scanner RAS mm. One file per subject must
hold lh then rh: n_lh from an 'n_lh=<int>' create stamp, 2*163842 vertices, or else
each connected piece goes to the hemisphere of its nearest GT vertices.

Run from the cluster S-RegNET dir (CPU only):
    python utils/score_mesh.py --mesh '<dir>/{s}.surf' --subjects trio --out <dir>/scores.csv
--mesh gt scores the TopoFit reference itself (crossings, topology, quality);
--no_ref scores meshes that have no reference (no distances, no mask).
Writes the CSV, and in <out stem>_files/: mask/<s>.npz (medial mask on the GT
vertices, lh then rh, with the GT mesh in world mm) and si/<s>.npy (exact
crossing face pairs, face ids of the scored mesh).
"""
import argparse
import csv
import os
import re
import sys
from multiprocessing import Pool
from pathlib import Path

for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from evaluate_all import sym_dist, p2s_dist, hemi_scores            # noqa: E402
from visualize_mesh import load_subject_white, norm_to_world        # noqa: E402
from synthseg_topology_baseline import mesh_stats                   # noqa: E402
from mesh_flip_probe import self_intersections                      # noqa: E402
from score_si_exact import exact_pairs, adjacency                   # noqa: E402
from label_mapping import SEG35_TO_FS                               # noqa: E402

# the paper runs' data (config_white_r192_ft.yaml at c2d51f3 / 135b845)
DATA = Path('/shared/scratch/0/home/v_nishchay_nilabh/oasis_data')
TEMPLATE = DATA / 'meshes/OASIS_OAS1_0406_MR1/repaired/template_wm_mesh_repaired.npz'
SETS = {'trio': ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']}
N_LH_TPL = 163842
PCTS = (90, 95, 99)
SUMMARY = ('p2s_mean_mm', 'p2s_hd90_mm', 'p2s_hd95_mm', 'p2s_hd99_mm',
           'm_p2s_mean_mm', 'm_p2s_hd90_mm', 'm_p2s_hd95_mm', 'm_p2s_hd99_mm', 'medial_masked_pct',
           'si_faces_pct', 'si_exact_faces_pct', 'comp_lh', 'comp_rh', 'handles_lh', 'handles_rh',
           'nonmanifold_edges_lh', 'nonmanifold_edges_rh', 'pinch_verts_lh', 'pinch_verts_rh',
           'q_minang_mean_deg', 'q_minang_p1_deg', 'q_aspect_mean', 'q_aspect_p99',
           'q_dihedral_mean_deg', 'q_dihedral_p95_deg')
# medial wall: FreeSurfer codes (seg35.nii.gz decoded by label_mapping.SEG35_TO_FS)
CORTEX = (3, 42)
MEDIAL = (4, 5, 43, 44, 14, 15,       # lateral, inferior-lateral, 3rd, 4th ventricle
          10, 49, 11, 50, 12, 51, 13, 52, 26, 58,   # thalamus, caudate, putamen, pallidum, accumbens
          17, 53, 18, 54, 16, 28, 60,  # hippocampus, amygdala, brainstem, ventral DC
          30, 62, 31, 63)             # vessel, choroid plexus
OWN_WM, OTHER_WM = {'lh': 2, 'rh': 41}, {'lh': 41, 'rh': 2}   # other-side WM = corpus callosum cut
MASK_RADIUS_MM = 2.0


def subject_ref(s):
    sd = DATA / 'scans' / s
    return sd, nib.load(str(sd / 'seg4_white.nii.gz'))


def read_mesh(path):
    """(verts, faces int64, create stamp or '')."""
    p = str(path)
    if p.endswith('.gii'):
        g = nib.load(p)
        return (g.agg_data('pointset').astype(np.float64),
                g.agg_data('triangle').astype(np.int64), '')
    if p.endswith(('.ply', '.obj', '.stl', '.vtk', '.vtp')):
        import pyvista as pv
        m = pv.read(p).triangulate()
        return np.asarray(m.points, np.float64), m.faces.reshape(-1, 4)[:, 1:].astype(np.int64), ''
    v, f, stamp = nib.freesurfer.read_geometry(p, read_stamp=True)
    return v.astype(np.float64), f.astype(np.int64), stamp or ''


def split_by_gt(w, f, gt_w, g_nlh):
    """Reorder a whole mesh to lh then rh: each connected piece goes to the
    hemisphere that most of its vertices' nearest GT vertices belong to."""
    n_c, lab = connected_components(coo_matrix((np.ones(2 * len(f)), (f[:, :2].ravel(), f[:, 1:].ravel())),
                                               shape=(len(w),) * 2), directed=False)
    rh_vote = np.bincount(lab, cKDTree(gt_w).query(w)[1] >= g_nlh, n_c) * 2 > np.bincount(lab, None, n_c)
    order = np.argsort(rh_vote[lab], kind='stable')
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    return w[order], inv[f], int((~rh_vote[lab]).sum())


def load_world(pattern, s, ref, coords, gt_w, g_nlh):
    """(world verts lh then rh, faces, n_lh)."""
    off = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0) if coords == 'surf' else 0.0
    if '{hemi}' in pattern:
        (lv, lf, _), (rv, rf, _) = (read_mesh(pattern.format(s=s, hemi=h)) for h in ('lh', 'rh'))
        return np.concatenate([lv, rv]) + off, np.concatenate([lf, rf + len(lv)]), len(lv)
    v, f, stamp = read_mesh(pattern.format(s=s))
    m = re.search(r'n_lh=(\d+)', stamp)
    if m or len(v) == 2 * N_LH_TPL:
        n_lh = int(m.group(1)) if m else N_LH_TPL
        if ((f < n_lh).any(1) != (f < n_lh).all(1)).any():
            raise ValueError(f'{s}: a face joins lh and rh at n_lh={n_lh}')
        return v + off, f, n_lh
    return split_by_gt(v + off, f, gt_w, g_nlh)


def medial_mask(gt_w, g_nlh, sd):
    """GT vertex masked if, among the seg35 voxels whose centres lie within 2 mm of it,
    medial voxels (MEDIAL + the other hemisphere's WM, i.e. where the surface cuts the
    corpus callosum) outnumber cortex voxels. Own-side WM, background and cerebellum
    are not counted. Returns (mask, n_unlabelled = GT vertices with no counted voxel)."""
    seg = nib.load(str(sd / 'seg35.nii.gz'))
    lab = np.asarray(seg.dataobj).astype(np.int16)
    lut = np.zeros(max(SEG35_TO_FS) + 1, np.int16)
    lut[list(SEG35_TO_FS)] = list(SEG35_TO_FS.values())
    fs = lut[lab]
    vox = apply_affine(np.linalg.inv(seg.affine), gt_w)
    r = int(np.ceil(MASK_RADIUS_MM)) + 1
    off = np.stack(np.meshgrid(*[np.arange(-r + 1, r + 1)] * 3, indexing='ij'), -1).reshape(-1, 3)
    mask, empty = np.zeros(len(gt_w), bool), 0
    for h, sl in (('lh', slice(0, g_nlh)), ('rh', slice(g_nlh, None))):
        is_med = np.isin(np.arange(64), MEDIAL + (OTHER_WM[h],))
        is_ctx = np.isin(np.arange(64), CORTEX)
        for lo in range(sl.start, sl.stop or len(gt_w), 20000):
            hi = min(lo + 20000, sl.stop or len(gt_w))
            p = vox[lo:hi]
            idx = np.floor(p).astype(int)[:, None, :] + off[None]          # (n, k, 3)
            near = np.linalg.norm(idx - p[:, None, :], axis=2) <= MASK_RADIUS_MM
            idx = np.clip(idx, 0, np.array(fs.shape) - 1)
            v = fs[idx[..., 0], idx[..., 1], idx[..., 2]]
            n_med = (is_med[v] & near).sum(1); n_ctx = (is_ctx[v] & near).sum(1)
            mask[lo:hi] = n_med > n_ctx
            empty += int(((n_med + n_ctx) == 0).sum())
    return mask, empty


def pooled(arrs, prefix):
    a = np.concatenate(arrs)
    return {f'{prefix}mean_mm': float(a.mean()),
            **{f'{prefix}hd{q}_mm': float(np.percentile(a, q)) for q in PCTS}}


def quality(w, faces):
    """Triangle shape and roughness (see docstring)."""
    t = w[faces]
    e = np.stack([t[:, 1] - t[:, 2], t[:, 2] - t[:, 0], t[:, 0] - t[:, 1]], 1)   # opposite corner k
    L = np.linalg.norm(e, axis=2)
    cr = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    area2 = np.linalg.norm(cr, axis=1)
    cosang = np.stack([-(e[:, (k + 1) % 3] * e[:, (k + 2) % 3]).sum(1)
                       / np.maximum(L[:, (k + 1) % 3] * L[:, (k + 2) % 3], 1e-30) for k in range(3)], 1)
    minang = np.degrees(np.arccos(np.clip(cosang, -1, 1))).min(1)
    aspect = L.max(1) * L.sum(1) / np.maximum(2 * np.sqrt(3) * area2, 1e-30)
    n = cr / np.maximum(area2, 1e-30)[:, None]
    ed = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, inv, cnt = np.unique(ed, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    o = np.argsort(inv, kind='stable'); o = o[cnt[inv[o]] == 2]
    dih = np.degrees(np.arccos(np.clip((n[o[0::2] // 3] * n[o[1::2] // 3]).sum(1), -1, 1)))
    return {'q_minang_mean_deg': float(minang.mean()), 'q_minang_p1_deg': float(np.percentile(minang, 1)),
            'q_aspect_mean': float(aspect.mean()), 'q_aspect_p99': float(np.percentile(aspect, 99)),
            'q_dihedral_mean_deg': float(dih.mean()), 'q_dihedral_p95_deg': float(np.percentile(dih, 95))}


def nonmanifold(w, faces, n_lh):
    """Per hemisphere: edges not shared by exactly 2 faces, and pinch vertices (their
    faces form more than one fan). Either nonzero means the handles formula
    (2C - chi)/2 does not hold."""
    lhf = faces[:, 0] < n_lh
    out = {}
    for h, f in (('lh', faces[lhf]), ('rh', faces[~lhf])):
        e = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)   # row k: face k // 3
        _, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        o = np.argsort(inv, kind='stable')
        o = o[cnt[inv[o]] == 2]
        i, j = o[0::2], o[1::2]                     # the two faces of each 2-face edge
        corner = lambda k, v: (k // 3) * 3 + (f[k // 3] == v[:, None]).argmax(1)
        src = np.concatenate([corner(i, e[i, 0]), corner(i, e[i, 1])])
        dst = np.concatenate([corner(j, e[i, 0]), corner(j, e[i, 1])])
        n_c, lab = connected_components(coo_matrix((np.ones(len(src)), (src, dst)),
                                                   shape=(3 * len(f),) * 2), directed=False)
        fan_vert = np.zeros(n_c, np.int64)
        fan_vert[lab] = f.ravel()                   # each fan = corners of one vertex
        out[f'nonmanifold_edges_{h}'] = int((cnt != 2).sum())
        out[f'pinch_verts_{h}'] = int((np.bincount(fan_vert) > 1).sum())
    return out


# ---- main_metrics.py's topo / si_split / score_mesh, unchanged ----
def topo(w, faces, n_lh):
    lhf = faces[:, 0] < n_lh
    s = [mesh_stats(w[:n_lh], faces[lhf]), mesh_stats(w[n_lh:], faces[~lhf] - n_lh)]
    return {'chi_lh': s[0]['euler_chi'], 'chi_rh': s[1]['euler_chi'],
            'comp_lh': s[0]['surf_components'], 'comp_rh': s[1]['surf_components'],
            'handles_lh': s[0]['handles'], 'handles_rh': s[1]['handles'],
            'components': s[0]['surf_components'] + s[1]['surf_components'],
            'handles': s[0]['handles'] + s[1]['handles'],
            'n_verts': len(w), 'n_faces': len(faces)}


def si_split(w, faces, n_lh, joined):
    """Old test (Moller, skips faces that share a vertex) and the exact test, on the
    whole mesh if joined else per hemisphere. Returns (row, exact crossing pairs)."""
    lhf = faces[:, 0] < n_lh
    parts = ([(w, faces, 0, 'joined')] if joined else
             [(w[:n_lh], faces[lhf], 0, 'lh'), (w[n_lh:], faces[~lhf] - n_lh, n_lh, 'rh')])
    n_old, pairs = 0, []
    for v, f, base, tag in parts:
        n_old += self_intersections(v, f, tag)[0]['si_faces']
        pairs.append(exact_pairs(v, f))              # face ids local to this part
    fid = [np.arange(len(faces))] if joined else [np.flatnonzero(lhf), np.flatnonzero(~lhf)]
    allp = np.concatenate([g[p] for g, p in zip(fid, pairs)]).reshape(-1, 2)
    nadj = adjacency(faces, allp)
    n_ex = len(np.unique(allp))
    return {'si_faces': n_old, 'si_faces_pct': 100.0 * n_old / len(faces),
            'si_mode': 'joined' if joined else 'per_hemi',
            'si_exact_faces': n_ex, 'si_exact_faces_pct': 100.0 * n_ex / len(faces),
            'si_exact_pairs': len(allp), 'si_exact_pairs_shared_vertex': int((nadj == 1).sum()),
            'si_exact_pairs_shared_edge': int((nadj == 2).sum())}, allp


def score_mesh(w, faces, n_lh, gt, mask, joined_si, do_si):
    """gt = (gt_w, gt_f, g_nlh) or None (no reference: topology, crossings, quality)."""
    row, pairs = {}, np.zeros((0, 2), np.int64)
    if gt is not None:
        gt_w, gt_f, g_nlh = gt
        v2v = sym_dist(w, gt_w, n_lh, g_nlh)
        p2s = p2s_dist(w, faces, gt_w, gt_f, n_lh, g_nlh)
        sv, sp = hemi_scores(v2v, 'v2v_'), hemi_scores(p2s, 'p2s_')
        for k in ('mean_mm', 'hd95_mm', 'mean_lh_mm', 'mean_rh_mm'):
            row[f'v2v_{k}'] = sv[f'v2v_{k}']
            row[f'p2s_{k}'] = sp[f'p2s_{k}']
        row.update(pooled([d for h in p2s for d in h], 'p2s_'))
        row['p2s_max_mm'] = sp['p2s_max_mm']
        m2g = np.concatenate([h[0] for h in p2s]); g2m = np.concatenate([h[1] for h in p2s])
        row.update(p2s_m2g_mean_mm=float(m2g.mean()), p2s_g2m_mean_mm=float(g2m.mean()))
        # medial wall masked: GT side by the mask, mesh side by its nearest GT vertex
        kept = []
        for (m2g_h, g2m_h), (m, g) in zip(p2s, ((slice(0, n_lh), slice(0, g_nlh)),
                                               (slice(n_lh, None), slice(g_nlh, None)))):
            near = cKDTree(gt_w[g]).query(w[m])[1]
            kept += [m2g_h[~mask[g][near]], g2m_h[~mask[g]]]
        row.update(pooled(kept, 'm_p2s_'))
        row['medial_masked_pct'] = 100.0 * float(mask.mean())
    row.update(topo(w, faces, n_lh))
    row.update(quality(w, faces))
    if do_si:
        r, pairs = si_split(w, faces, n_lh, joined_si)
        row.update(r)
    return row, pairs


def job(a):
    s, pattern, coords, do_si, tpl_faces, outdir, no_ref = a
    if no_ref:
        w, f, stamp = read_mesh(pattern.format(s=s))
        m = re.search(r'n_lh=(\d+)', stamp)
        n_lh = int(m.group(1)) if m else N_LH_TPL
        gt = mask = None
    else:
        sd, ref = subject_ref(s)
        gv, gf, g_nlh = load_subject_white(sd, ref)
        gt_w = norm_to_world(gv, ref)
        mpath = outdir / 'mask' / f'{s}.npz'
        if mpath.is_file():
            mask = np.load(mpath)['mask']
        else:
            mask, n_empty = medial_mask(gt_w, g_nlh, sd)
            np.savez_compressed(mpath, mask=mask, n_lh=g_nlh, n_unlabelled=n_empty,
                                gt_verts_world=gt_w.astype(np.float32), gt_faces=gf.astype(np.int32))
        if pattern == 'gt':
            w, f, n_lh = gt_w, gf, g_nlh
        else:
            w, f, n_lh = load_world(pattern, s, ref, coords, gt_w, g_nlh)
        gt = (gt_w, gf, g_nlh)
    same = f.shape == tpl_faces.shape and np.array_equal(f, tpl_faces)
    row = {'subject': s, 'faces_match_template': same}
    r, pairs = score_mesh(w, f, n_lh, gt, mask, same, do_si)
    row.update(r)
    row.update(nonmanifold(w, f, n_lh))
    if do_si:
        np.save(outdir / 'si' / f'{s}.npy', pairs)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


def main():
    ap = argparse.ArgumentParser(description='Paper main-table metrics for white meshes (numbers only)')
    ap.add_argument('--mesh', required=True, help="path pattern with {s} [and {hemi}]")
    ap.add_argument('--subjects', required=True, help='trio | comma list | file with one per line')
    ap.add_argument('--coords', default='surf', choices=('surf', 'world'))
    ap.add_argument('--out', required=True, help='per-subject CSV; summary printed')
    ap.add_argument('--no_si', action='store_true')
    ap.add_argument('--no_ref', action='store_true',
                    help='no reference surface: topology, crossings and quality only')
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    subs = (SETS.get(a.subjects) or (Path(a.subjects).read_text().split()
            if Path(a.subjects).is_file() else a.subjects.split(',')))
    tpl_faces = np.load(TEMPLATE)['faces'].astype(np.int64)
    out = Path(a.out).expanduser()
    outdir = out.parent / f'{out.stem}_files'
    for d in ('mask', 'si'):
        (outdir / d).mkdir(parents=True, exist_ok=True)
    mesh = a.mesh if a.mesh == 'gt' else str(Path(a.mesh).expanduser())
    jobs = [(s, mesh, a.coords, not a.no_si, tpl_faces, outdir, a.no_ref) for s in subs]
    with Pool(min(a.workers, len(jobs))) as p:
        rows = p.map(job, jobs)
    with open(out, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    cols = [k for k in SUMMARY if k in rows[0]]
    print(f"{'subject':22s} " + ' '.join(f'{k:>12s}' for k in cols))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in cols}
    std = {k: float(np.std([r[k] for r in rows], ddof=min(1, len(rows) - 1))) for k in cols}
    for r in rows + [{'subject': f'mean{len(rows)}', **mean}, {'subject': 'std', **std}]:
        print(f"{r['subject']:22s} " + ' '.join(f'{r[k]:12.4f}' for k in cols))
    print('[done]', out, flush=True)


if __name__ == '__main__':
    main()
