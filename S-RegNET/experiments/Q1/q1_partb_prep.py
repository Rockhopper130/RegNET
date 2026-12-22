"""Q1 Part B: collect the arms' meshes into q1_render.py's input layout (numbers and files only).

Two groups, one per face set (q1_render draws one face set per call):
    orig     template, control symM50 (val83), shape x1 / x4 fast, and their clean-up finals
    remesh   remeshed template, remeshed fast (val83 fields), remeshed + refine + shape x1 fast
Writes <out>/<group>/<s>_verts.npz, <s>_faces.npz (aspect, stretch vs that group's template),
<out>/remesh/faces.npy.

    python experiments/Q1/q1_partb_prep.py --out ~/shared_scratch/exp_20261216/Q1/render_in
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / 'utils')]
from q1_stages import V83, TPL_REF, cras, face_shape, face_map           # noqa: E402
from score_mesh import DATA, TEMPLATE, SETS, read_mesh                   # noqa: E402
from visualize_mesh import norm_to_world                                 # noqa: E402

Q1 = Path('~/shared_scratch/exp_20261216/Q1').expanduser()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', default='trio')
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    tz = np.load(TEMPLATE)
    tpl = {'orig': (norm_to_world(tz['verts_norm'].astype(np.float32), nib.load(str(TPL_REF))).astype(np.float64),
                    tz['faces'].astype(np.int64))}
    rz = np.load(Q1 / 'remesh/template_remesh.npz')
    tpl['remesh'] = (rz['verts'].astype(np.float64), rz['faces'].astype(np.int64))
    (out / 'remesh').mkdir(parents=True, exist_ok=True)
    np.save(out / 'remesh/faces.npy', tpl['remesh'][1])
    groups = {'orig': {'symM50': V83 / 'eval/mesh_eval/{s}_symM50_deformed.white.surf',
                       'cleanup': V83 / 'clean/after/{s}.surf',
                       'shape1': Q1 / 'clean/shape_w1/before/{s}.surf',
                       'shape4': Q1 / 'clean/shape_w4/before/{s}.surf',
                       'shape1_final': Q1 / 'clean/shape_w1/after/{s}.surf',
                       'shape4_final': Q1 / 'clean/shape_w4/after/{s}.surf'},
              'remesh': {'remesh_fast': Q1 / 'remesh/meshes/fast/{s}.surf',
                         'remesh_shape1': Q1 / 'remesh/meshes_remesh_sw1/fast/{s}.surf',
                         'remesh_refine': Q1 / 'remesh/meshes_remesh_sw0/fast/{s}.surf'}}
    for s in SETS.get(a.subjects) or a.subjects.split(','):
        off = cras(nib.load(str(DATA / 'scans' / s / 'seg4_white.nii.gz')))
        for g, arms in groups.items():
            tw, f = tpl[g]
            V, Fz = {'template': tw}, {}
            for name, pat in arms.items():
                p = Path(str(pat).format(s=s))
                if p.is_file():
                    V[name] = read_mesh(p)[0] + off
            for name, w in V.items():
                asp = face_shape(w, f)[0]
                s1, s2 = face_map(tw, w, f)
                Fz[f'{name}__aspect'] = asp.astype(np.float32)
                Fz[f'{name}__stretch'] = (s1 / np.maximum(s2, 1e-12)).astype(np.float32)
            (out / g).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out / g / f'{s}_verts.npz', **{k: v.astype(np.float32) for k, v in V.items()})
            np.savez_compressed(out / g / f'{s}_faces.npz', **Fz)
            print(s, g, sorted(V), flush=True)


if __name__ == '__main__':
    main()
