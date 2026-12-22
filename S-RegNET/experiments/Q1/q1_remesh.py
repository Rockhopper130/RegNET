"""Q1 Part B, fix 1: a better TEMPLATE mesh, pushed through the SAME fields.

Three steps (different Python envs, so three subcommands):
    export  (~/venv)            template (score_mesh.TEMPLATE) -> world mm npz
    remesh  (venv_baselines,    isotropic explicit remeshing per hemisphere (pymeshlab,
             numpy + pymeshlab)  reprojected onto the original surface), then genus /
                                 pieces / non-manifold check; writes <out>/template_remesh.npz
    push    (~/venv)            remeshed template -> crossings repaired on the template
                                 (repair_template_mesh.repair, vertices only) -> symM50
                                 field of val83_com -> (a) fast mesh; -> Way A field of E1b
                                 (h1_s0.01) -> (b); -> vertex repair -> (c). Each a .surf in
                                 surface RAS with an 'n_lh=<int>' stamp for score_mesh.py.

    python experiments/Q1/q1_remesh.py export --out <Q1>/remesh
    <venv_baselines>/python experiments/Q1/q1_remesh.py remesh --out <Q1>/remesh --target_verts 163842
    python experiments/Q1/q1_remesh.py push --out <Q1>/remesh --subjects trio
Numbers and files only.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def topo_check(v, f):
    """chi, pieces, non-manifold edges of one closed surface (numpy only)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    e = np.sort(f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    ue, cnt = np.unique(e, axis=0, return_counts=True)
    used = np.unique(f)
    n_c = connected_components(coo_matrix((np.ones(len(ue)), (ue[:, 0], ue[:, 1])),
                                          shape=(len(v),) * 2), directed=False)[0] - (len(v) - len(used))
    return {'V': int(len(used)), 'F': int(len(f)), 'chi': int(len(used) - len(ue) + len(f)),
            'pieces': int(n_c), 'nonmanifold_edges': int((cnt != 2).sum())}


def cmd_export(a):
    sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
    import nibabel as nib
    from visualize_mesh import norm_to_world
    from score_mesh import TEMPLATE
    from q1_stages import TPL_REF
    z = np.load(TEMPLATE)
    w = norm_to_world(z['verts_norm'].astype(np.float32), nib.load(str(TPL_REF)))
    np.savez(a.out / 'template_world.npz', verts=w.astype(np.float64), faces=z['faces'].astype(np.int64),
             n_lh=int(z['n_lh']))
    print('[export]', w.shape, flush=True)


def cmd_remesh(a):
    import pymeshlab
    z = np.load(a.out / 'template_world.npz')
    v, f, n_lh = z['verts'], z['faces'], int(z['n_lh'])
    parts, rows = [], []
    for h, sl in (('lh', slice(0, n_lh)), ('rh', slice(n_lh, len(v)))):
        ff = f[(f[:, 0] >= sl.start) & (f[:, 0] < (sl.stop or len(v)))] - sl.start
        vv = v[sl]
        t = vv[ff]
        area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
        L = np.sqrt(4 * area / (np.sqrt(3) * 2 * a.target_verts)) if a.target_len <= 0 else a.target_len
        ms = pymeshlab.MeshSet()
        ms.add_mesh(pymeshlab.Mesh(vertex_matrix=vv, face_matrix=ff.astype(np.int32)))
        t0 = time.time()
        kw = dict(iterations=a.iters, adaptive=False, reprojectflag=True, checksurfdist=True,
                  splitflag=True, collapseflag=True, swapflag=True, smoothflag=True)
        try:
            ms.meshing_isotropic_explicit_remeshing(targetlen=pymeshlab.PureValue(L),
                                                    maxsurfdist=pymeshlab.PureValue(a.max_dist), **kw)
        except AttributeError:
            ms.meshing_isotropic_explicit_remeshing(targetlen=pymeshlab.AbsoluteValue(L),
                                                    maxsurfdist=pymeshlab.AbsoluteValue(a.max_dist), **kw)
        ms.meshing_remove_unreferenced_vertices()
        m = ms.current_mesh()
        nv, nf = m.vertex_matrix().astype(np.float64), m.face_matrix().astype(np.int64)
        r = {'hemi': h, 'target_len_mm': float(L), 'seconds': time.time() - t0, **topo_check(nv, nf)}
        rows.append(r)
        print('[remesh]', r, flush=True)
        parts.append((nv, nf))
    (lv, lf), (rv, rf) = parts
    np.savez(a.out / 'template_remesh_raw.npz', verts=np.concatenate([lv, rv]),
             faces=np.concatenate([lf, rf + len(lv)]), n_lh=len(lv))
    (a.out / 'remesh.json').write_text(json.dumps({'args': {k: str(x) for k, x in vars(a).items()},
                                                   'hemis': rows}, indent=1))


def cmd_push(a):
    sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
    import nibabel as nib
    import torch
    from visualize_mesh import world_to_norm, norm_to_world
    from repair_template_mesh import repair
    from q1_stages import TPL_REF, V83, E1B, Pusher, apply_wayA, cras
    from score_mesh import DATA, quality
    torch.set_num_threads(a.threads)
    z = np.load(a.out / 'template_remesh_raw.npz')
    v, f, n_lh = z['verts'], z['faces'], int(z['n_lh'])
    tp = a.out / 'template_remesh.npz'
    if not tp.is_file():
        t0 = time.time()
        w, hist = repair(v, f)
        info = {'repair_rounds': sum(h['si_pairs'] > 0 for h in hist), 'crossing_faces_start': hist[0]['si_faces'],
                'move_max_mm': float(np.linalg.norm(w - v, axis=1).max()), 'seconds': time.time() - t0,
                **{f'tpl_{k}': x for k, x in quality(w, f).items()}}
        np.savez(tp, verts=w, faces=f, n_lh=n_lh)
        (a.out / 'template_repair.json').write_text(json.dumps(info, indent=1))
        print('[template repair]', info, flush=True)
    w_t = np.load(tp)['verts']
    stamp = f'created by q1_remesh n_lh={n_lh}'
    tref = nib.load(str(TPL_REF))
    off_t = cras(tref)
    (a.out / 'meshes/template').mkdir(parents=True, exist_ok=True)
    nib.freesurfer.write_geometry(str(a.out / 'meshes/template/template.surf'), (w_t - off_t).astype(np.float32),
                                  f, create_stamp=stamp)
    vn = world_to_norm(w_t, tref).astype(np.float32)
    np.savez(a.out / 'template_remesh_norm.npz', verts_norm=vn, faces=f, n_lh=n_lh)   # q1_refine --template_npz
    flows = Path(a.flows_dir).expanduser() if a.flows_dir else V83 / 'eval/flows'
    mdir = a.out / ('meshes' + a.out_suffix)
    push = Pusher()
    subs = TRIO if a.subjects == 'trio' else a.subjects.split(',')
    for s in subs:
        ref = nib.load(str(DATA / 'scans' / s / 'seg4_white.nii.gz'))
        off = cras(ref)
        _, p = push(vn, flows / f'{s}_symM50.npz')
        fast = norm_to_world(p, ref) - off
        wa = apply_wayA(fast, E1B / 'fits/h1_s0.01' / f'{s}_field.npz')
        t0 = time.time()
        wr, hist = repair(wa, f)
        info = {'subject': s, 'repair_rounds': sum(h['si_pairs'] > 0 for h in hist),
                'crossing_faces_start': hist[0]['si_faces'], 'repair_seconds': time.time() - t0,
                'move_max_mm': float(np.linalg.norm(wr - wa, axis=1).max())}
        for tag, w in (('fast', fast), ('wayA', wa), ('wayA_repair', wr)):
            (mdir / tag).mkdir(parents=True, exist_ok=True)
            nib.freesurfer.write_geometry(str(mdir / tag / f'{s}.surf'), w.astype(np.float32), f,
                                          create_stamp=stamp)
        (mdir / f'{s}_repair.json').write_text(json.dumps(info, indent=1))
        print('[push]', info, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('export', 'remesh', 'push'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--target_verts', type=int, default=163842, help='per hemisphere, sets the edge length')
    ap.add_argument('--target_len', type=float, default=0.0, help='mm; overrides --target_verts')
    ap.add_argument('--iters', type=int, default=10)
    ap.add_argument('--max_dist', type=float, default=0.1, help='mm, reprojection check')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--flows_dir', default=None, help='push: flows/ dir (default val83_com eval/flows)')
    ap.add_argument('--out_suffix', default='', help='push: meshes<suffix>/ output dir')
    a = ap.parse_args()
    a.out = Path(a.out).expanduser()
    a.out.mkdir(parents=True, exist_ok=True)
    {'export': cmd_export, 'remesh': cmd_remesh, 'push': cmd_push}[a.cmd](a)


if __name__ == '__main__':
    main()
