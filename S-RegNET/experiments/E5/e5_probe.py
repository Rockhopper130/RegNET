"""E5 probe on HCP (numbers only): signed offset to the reference, and inward spur patches.

Per subject and per --mesh (label=pattern, .surf in surface RAS as score_mesh_hcp --coords surf):
  signed   reference SDF (E5a refs white_sdf_v1.npy, mm, negative inside white) sampled
           trilinearly at the mesh vertices: mean, median, p5, p95 of the signed value, and
           mean |value|. Check row 'reference itself' samples it at the .gii vertices.
  spurs    vertices with SDF < --depth mm (more than --depth mm inside the reference white
           surface), grouped into patches by mesh edges; patches with >= --min_verts vertices
           are counted. Reports count, total vertices, largest patch, deepest point.
  hd95     point-to-triangle distances as the scorer (evaluate_all.p2s_dist, both directions,
           lh vs lh, rh vs rh, pooled): ASSD and HD95 as is, and with the mesh-to-reference
           distances of the vertices in spur patches left out (the reference-to-mesh side
           unchanged).
Writes <out>.csv (one row per subject x mesh).

    python experiments/E5/e5_probe.py --subjects 101107,102614,103212 --out <csv> \
        --mesh 'final=<R>/final/{s}.surf' --mesh 'fs=<F>/meshes/fs_orig/{s}.surf'
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from nibabel.affines import apply_affine
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import score_mesh_hcp as H                                               # noqa: E402
from score_mesh import load_world                                        # noqa: E402
from evaluate_all import p2s_dist                                        # noqa: E402

REFS = Path('~/shared_scratch/exp_20261216/E5a/refs').expanduser()


def sample(sdf, inv, w):
    return map_coordinates(sdf, apply_affine(inv, w).T, order=1, mode='nearest')


def patches(f, sel, min_verts):
    """Connected groups (by mesh edges) of selected vertices with >= min_verts members."""
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = e[sel[e[:, 0]] & sel[e[:, 1]]]
    n = len(sel)
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    lab = np.where(sel, lab, -1)
    ids, cnt = np.unique(lab[sel], return_counts=True)
    keep = ids[cnt >= min_verts]
    return lab, keep, cnt[cnt >= min_verts]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--subjects', required=True)
    ap.add_argument('--mesh', action='append', required=True)
    ap.add_argument('--depth', type=float, default=1.0)
    ap.add_argument('--min_verts', type=int, default=10)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    rows = []
    for s in a.subjects.split(','):
        ref = H.hcp_ref(s)
        inv = np.linalg.inv(ref.affine)
        sdf = np.load(REFS / s / 'white_sdf_v1.npy').astype(np.float32)
        gw, gf, gn = H.hcp_white(s)
        g = sample(sdf, inv, gw)
        rows.append({'subject': s, 'mesh': 'reference itself', 'signed_mean': g.mean(), 'signed_median': np.median(g),
                     'abs_mean': np.abs(g).mean()})
        for lab, pat in (x.split('=', 1) for x in a.mesh):
            w, f, n = load_world(str(Path(pat).expanduser()), s, ref, 'surf', gw, gn)
            d = sample(sdf, inv, w)
            sel = d < -a.depth
            plab, keep, cnt = patches(f, sel, a.min_verts)
            inspur = np.isin(plab, keep)
            per = p2s_dist(w, f, gw, gf, n, gn)
            m2g = np.concatenate([per[0][0], per[1][0]])
            g2m = np.concatenate([per[0][1], per[1][1]])
            both = np.concatenate([m2g, g2m])
            cut = np.concatenate([m2g[~inspur], g2m])
            rows.append({'subject': s, 'mesh': lab, 'signed_mean': d.mean(), 'signed_median': np.median(d),
                         'signed_p5': np.percentile(d, 5), 'signed_p95': np.percentile(d, 95), 'abs_mean': np.abs(d).mean(),
                         'm2g_mean': m2g.mean(), 'g2m_mean': g2m.mean(),
                         'verts_deeper': int(sel.sum()), 'spur_patches': len(keep), 'spur_verts': int(inspur.sum()),
                         'spur_verts_pct': 100 * inspur.mean(), 'spur_largest': int(cnt.max()) if len(cnt) else 0,
                         'spur_deepest_mm': float(-d[inspur].min()) if inspur.any() else 0.0,
                         'assd': both.mean(), 'hd95': np.percentile(both, 95),
                         'assd_no_spurs': cut.mean(), 'hd95_no_spurs': np.percentile(cut, 95)})
            print(f'[probe] {s} {lab}: signed mean {d.mean():+.3f} | spurs {len(keep)} ({inspur.sum()} verts) | '
                  f'HD95 {rows[-1]["hd95"]:.3f} -> {rows[-1]["hd95_no_spurs"]:.3f}', flush=True)
    df = pd.DataFrame(rows)
    Path(a.out).expanduser().parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(a.out).expanduser(), index=False)
    print(df.groupby('mesh', sort=False).mean(numeric_only=True).round(4).to_string())


if __name__ == '__main__':
    main()
