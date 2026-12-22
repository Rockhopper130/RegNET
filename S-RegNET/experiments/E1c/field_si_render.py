"""E1c renders: close-ups of field-only crossing pairs (figures only).

For each kind of crossing pair (column 'kind' made here from the diagnose output:
'share_vertex' = the two faces share a vertex, 'near' = no shared vertex and
<= 3 mm apart along the surface, 'far' = farther), picks the pair in the densest
crossing spot of that kind (more than 5 mm from the spots already drawn, if any) and draws two separate figures:
  <s>_<tag>_<kind>_3d.png      rows fast / clean-up / field mesh(es), faces with a
                               centroid within --r mm of the pair; red = faces that
                               cross in that mesh, the picked pair dark red / blue.
                               Column 1 looks along the crease (normal A x normal B),
                               column 2 along the mean normal.
  <s>_<tag>_<kind>_slices.png  3 orthogonal slices through the pair (array axes,
                               OASIS LIA: 0 sagittal, 1 axial, 2 coronal), +-6 mm,
                               over SynthSeg class 3: reference green, fast yellow,
                               clean-up blue, field pink (extra meshes orange).

    python experiments/E1c/field_si_render.py --tag h1_s0.01 --diag <E1c>/diag --out <E1c>/render/diag \\
        [--extra name=<dir with {s}.surf>:<si dir>]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.collections import LineCollection                         # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection                   # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[2] / 'utils')]
from cleanup_field_fit import V83, DATA, TRIO                            # noqa: E402
from visualize_mesh import load_subject_white, norm_to_world, slice_segments  # noqa: E402

E1 = Path('~/shared_scratch/exp_20261216/E1').expanduser()
COL = {'reference': '#16a34a', 'fast': '#ca8a04', 'clean-up': '#2563eb', 'field': '#db2777'}
XCOL = ['#ea580c', '#7c3aed', '#0891b2']


def kinds(z):
    k = np.where(z['shared'] > 0, 'share_vertex', np.where(z['geo_mm'] <= 3.0, 'near', 'far'))
    return k


def unit(x):
    return x / max(np.linalg.norm(x), 1e-12)


def draw3d(ax, v, f, sel, red, pa, pb, view, up):
    T = v[f[sel]]
    col = np.where(np.isin(sel, red)[:, None], [[0.95, 0.35, 0.35]], [[0.82, 0.82, 0.82]])
    col[sel == pa] = [0.55, 0.0, 0.0]
    col[sel == pb] = [0.1, 0.25, 0.85]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.45 + 0.55 * np.abs(n @ view)
    pc = Poly3DCollection(T, facecolors=col * shade[:, None], edgecolors=(0, 0, 0, 0.25), linewidths=0.3)
    ax.add_collection3d(pc)
    c, r = T.reshape(-1, 3).mean(0), np.abs(T.reshape(-1, 3) - T.reshape(-1, 3).mean(0)).max()
    ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(c[2] - r, c[2] + r)
    el = np.degrees(np.arcsin(np.clip(view[2], -1, 1)))
    az = np.degrees(np.arctan2(view[1], view[0]))
    ax.view_init(elev=el, azim=az)
    ax.set_proj_type('ortho')
    ax.set_axis_off()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--diag', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--r', type=float, default=2.0)
    ap.add_argument('--fits', default=str(E1 / 'fits'))
    ap.add_argument('--scores', default=str(E1 / 'scores'))
    ap.add_argument('--extra', action='append', default=[],
                    help='name=<mesh dir>:<scorer si dir>; drawn as extra rows / contours')
    a = ap.parse_args()
    diag, out = Path(a.diag).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for s in (TRIO if a.subjects == 'trio' else a.subjects.split(',')):
        z = dict(np.load(diag / f'{s}_{a.tag}_pairs.npz'))
        sd = DATA / 'scans' / s
        ref = nib.load(str(sd / 'seg4_white.nii.gz'))
        cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
        inv = np.linalg.inv(ref.affine)
        gv, gf, _ = load_subject_white(sd, ref)
        gw = norm_to_world(gv, ref)
        mesh = {}
        for name, p, si in (('fast', V83 / 'clean/before' / f'{s}.surf', E1 / 'scores/before_files/si'),
                            ('clean-up', V83 / 'clean/after' / f'{s}.surf', E1 / 'scores/after_files/si'),
                            ('field', Path(a.fits).expanduser() / a.tag / f'{s}.surf',
                             Path(a.scores).expanduser() / f'{a.tag}_files/si')):
            v, f = nib.freesurfer.read_geometry(str(p))
            mesh[name] = (v.astype(np.float64), f.astype(np.int64), np.unique(np.load(si / f'{s}.npy')))
        for e in a.extra:
            name, rest = e.split('=', 1)
            md, sid = rest.split(':', 1)
            v, f = nib.freesurfer.read_geometry(str(Path(md).expanduser() / f'{s}.surf'))
            mesh[name] = (v.astype(np.float64), f.astype(np.int64),
                          np.unique(np.load(Path(sid).expanduser() / f'{s}.npy')))
        va, f, _ = mesh['clean-up']
        cen = va[f].mean(1)
        fa, fb = z['face_a'], z['face_b']
        pc = (cen[fa] + cen[fb]) / 2
        dens = np.array([len(x) for x in cKDTree(pc).query_ball_point(pc, r=a.r)])
        inp = np.asarray(np.load(sd / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0.5
        K = kinds(z)
        used = []
        for kind in ('share_vertex', 'near', 'far'):
            idx = np.where(K == kind)[0]
            for u in used:                                   # a new spot for each kind if possible
                far_ = idx[np.linalg.norm(pc[idx] - u, axis=1) > 5.0]
                idx = far_ if len(far_) else idx
            if not len(idx):
                continue
            i = idx[np.argmax(dens[idx])]
            A, B, c = fa[i], fb[i], pc[i]
            used.append(c)
            sel = np.where(np.linalg.norm(cen - c, axis=1) < a.r)[0]
            nA = np.cross(*(va[f[A, 1:]] - va[f[A, 0]]))
            nB = np.cross(*(va[f[B, 1:]] - va[f[B, 0]]))
            crease = np.cross(nA, nB)
            v1 = unit(crease) if np.linalg.norm(crease) > 1e-3 * np.linalg.norm(nA) * np.linalg.norm(nB) else unit(nA)
            v2 = unit(unit(nA) + (unit(nB) if nA @ nB > 0 else -unit(nB)))
            names = list(mesh)
            fig = plt.figure(figsize=(10, 4.2 * len(names)), layout='constrained')
            for r, name in enumerate(names):
                v, ff, red = mesh[name]
                for cidx, view in enumerate((v1, v2)):
                    ax = fig.add_subplot(len(names), 2, 2 * r + cidx + 1, projection='3d')
                    draw3d(ax, v, ff, sel, red, A, B, view, None)
                    ax.set_title(f'{name} | {"along crease" if cidx == 0 else "along normal"} | '
                                 f'{np.isin(sel, red).sum()} crossing faces here', fontsize=9)
            fig.suptitle(f'{s} | {a.tag} | kind {kind} | pair {A}-{B} (dark red / blue), other crossing faces red\ngap clean-up '
                         f'{z["gap_after_mm"][i]:.3f} mm, geo {z["geo_mm"][i]:.2f} mm, '
                         f'leftover max {z["left_max_mm"][i]:.2f} mm, crossing pairs within {a.r:g} mm: {dens[i]}',
                         fontsize=9)
            fig.savefig(out / f'{s}_{a.tag}_{kind}_3d.png', dpi=110)
            plt.close(fig)

            cv = np.round(apply_affine(inv, c + cras)).astype(int)
            fig, axes = plt.subplots(1, 3, figsize=(18, 6.4), layout='constrained')
            curves = [('reference', apply_affine(inv, gw), gf, COL['reference'], 1.0)]
            for j, (name, (v, ff, red)) in enumerate(mesh.items()):
                curves.append((name, apply_affine(inv, v + cras), ff, COL.get(name, XCOL[j % 3]), 1.2))
            for ax, axis, pname in zip(axes, (0, 1, 2), ('sagittal', 'axial', 'coronal')):
                cs = apply_affine(inv, c + cras)[axis]
                img = np.take(inp, cv[axis], axis=axis).T
                ax.imshow(img, cmap='gray', vmin=0, vmax=2.5, interpolation='nearest', origin='lower')
                for name, vox, ff, colr, lw in curves:
                    seg = slice_segments(vox, ff, axis, cs)
                    if len(seg):
                        ax.add_collection(LineCollection(seg, colors=colr, linewidths=lw, label=name))
                v, ff, red = mesh['field']
                seg = slice_segments(apply_affine(inv, v + cras), ff[red], axis, cs)
                if len(seg):
                    ax.add_collection(LineCollection(seg, colors='red', linewidths=3.0, alpha=0.6,
                                                     label='field crossing faces'))
                p = [k for k in range(3) if k != axis]
                ax.set_xlim(cv[p[0]] - 6, cv[p[0]] + 6)
                ax.set_ylim(cv[p[1]] - 6, cv[p[1]] + 6)
                ax.set_title(f'{pname} (array axis {axis}) through the pair, 12 mm wide', fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
            axes[0].legend(loc='lower right', fontsize=8)
            fig.suptitle(f'{s} | {a.tag} | kind {kind} | grey = input SynthSeg class 3', fontsize=11)
            fig.savefig(out / f'{s}_{a.tag}_{kind}_slices.png', dpi=100)
            plt.close(fig)
            print(f'[render] {s} {kind} pair {A}-{B}', flush=True)


if __name__ == '__main__':
    main()
