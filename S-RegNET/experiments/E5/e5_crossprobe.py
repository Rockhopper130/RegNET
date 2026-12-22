"""E5 follow-up probe (numbers only): where a mesh's exact crossing faces sit, and how its
field-only mesh differs.

For one subject: reads <final> (.surf, crossing pairs from the scorer's <scores>_files/si/<s>.npy),
<field> (the Way A field-only mesh, same faces) and <clean> (clean-up mesh, same faces).
Prints: crossing pairs, faces, how many spatial clusters (faces within --radius mm joined),
cluster centres (world mm), hemisphere, reference SDF at the cluster (mm, negative inside
white), input class-3 label at the cluster, and how far the repair (field -> final) and Way A
(clean -> field) moved the vertices of the crossing faces and of all vertices.

    python experiments/E5/e5_crossprobe.py --subject 177140 --run <R> --si <scores>_files/si
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine
from scipy.ndimage import map_coordinates
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import score_mesh_hcp as H                                               # noqa: E402

REFS = Path('~/shared_scratch/exp_20261216/E5a/refs').expanduser()
LAYOUT = Path('~/shared_scratch/exp_20261216/E5a/layout/synthseg').expanduser()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--subject', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--si', required=True)
    ap.add_argument('--radius', type=float, default=5.0)
    a = ap.parse_args()
    s, R = a.subject, Path(a.run).expanduser()
    ref = H.hcp_ref(s)
    inv = np.linalg.inv(ref.affine)
    cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
    M = {}
    for k, sub in (('clean', 'clean'), ('field', 'fits/both'), ('final', 'final')):
        v, f = nib.freesurfer.read_geometry(str(R / sub / f'{s}.surf'))
        M[k] = (v.astype(np.float64) + cras, f.astype(np.int64))
    w, f = M['final']
    n_lh = len(w) // 2
    pairs = np.load(Path(a.si).expanduser() / f'{s}.npy')
    faces = np.unique(pairs)
    c = w[f[faces]].mean(1)
    tree = cKDTree(c)
    e = np.array(list(tree.query_pairs(a.radius)))
    n = len(faces)
    if len(e):
        from scipy.sparse import coo_matrix
        g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
    else:
        lab = np.arange(n)
    sdf = np.load(REFS / s / 'white_sdf_v1.npy').astype(np.float32)
    inp = np.asarray(np.load(LAYOUT / 'scans' / s / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3])
    vv = np.unique(f[faces])
    d_rep = np.linalg.norm(M['final'][0] - M['field'][0], axis=1)
    d_wa = np.linalg.norm(M['field'][0] - M['clean'][0], axis=1)
    out = {'subject': s, 'pairs': int(len(pairs)), 'faces': int(n), 'clusters': []}
    for k in np.unique(lab):
        sel = lab == k
        cc = c[sel].mean(0)
        ijk = apply_affine(inv, cc)
        out['clusters'].append({
            'faces': int(sel.sum()), 'centre_world_mm': np.round(cc, 1).tolist(),
            'voxel': np.round(ijk).astype(int).tolist(),
            'hemi': 'lh' if f[faces[sel][0], 0] < n_lh else 'rh',
            'ref_sdf_mm': float(map_coordinates(sdf, ijk[:, None], order=1)[0]),
            'input_class3': float(map_coordinates(inp, ijk[:, None], order=1)[0]),
            'extent_mm': float(np.ptp(c[sel], axis=0).max())})
    out['repair_move_on_crossing_verts_mm'] = {'median': float(np.median(d_rep[vv])), 'max': float(d_rep[vv].max())}
    out['waya_move_on_crossing_verts_mm'] = {'median': float(np.median(d_wa[vv])), 'max': float(d_wa[vv].max())}
    out['repair_move_all_mm'] = {'moved_verts': int((d_rep > 1e-6).sum()), 'p99': float(np.percentile(d_rep, 99)),
                                 'max': float(d_rep.max())}
    out['waya_move_all_mm'] = {'p99': float(np.percentile(d_wa, 99)), 'max': float(d_wa.max())}
    hot = np.argsort(-d_rep)[:5]
    out['largest_repair_moves'] = [{'vert': int(i), 'mm': float(d_rep[i]),
                                    'dist_to_nearest_crossing_face_mm': float(tree.query(w[i])[0])} for i in hot]
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
