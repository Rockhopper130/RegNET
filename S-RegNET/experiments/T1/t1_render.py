"""T1 figures: CPU clean-up vs GPU clean-up (utils/t1_cleanup_gpu.py). Numbers in titles only.

Per subject, into --out:
    <s>_3d.png      rows: CPU clean-up and GPU clean-up coloured by distance to the
                    TopoFit reference (magma 0-3 mm), then the GPU mesh coloured by
                    its vertex distance to the CPU mesh (viridis 0-0.1 mm); columns
                    lh lateral, lh medial, rh lateral, rh medial
    <s>_slices.png  coronal (array axis 2) and axial (axis 1) slices of the input
                    SynthSeg class 3, with reference (green), CPU (blue) and GPU
                    (orange, dashed) contours; full slice + 40 mm zoom on the vertex
                    where GPU and CPU differ most

    python experiments/T1/t1_render.py --gpu <dir> --out <dir> [--cpu <dir>]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection        # noqa: E402
from matplotlib.cm import ScalarMappable                                 # noqa: E402
from matplotlib.colors import Normalize                                  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from evaluate_all import p2s_dist                                        # noqa: E402
from visualize_mesh import load_subject_white, norm_to_world, slice_segments  # noqa: E402
from cleanup_field_render import VIEWS, N_LH, ZOOM                      # noqa: E402
from cleanup_field_fit import V83, DATA, TRIO                           # noqa: E402

COL = {'reference': '#4ade80', 'CPU clean-up': '#38bdf8', 'GPU clean-up': '#fb923c'}


def surf_render(ax, v, f, val, d, right, vmax, cmap):
    d, right = np.array(d, float), np.array(right, float)
    up = np.cross(right, d)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.35 + 0.65 * np.abs(n @ d)
    order = np.argsort(-(t.mean(1) @ d))
    col = plt.get_cmap(cmap)(np.clip(val[f].max(1) / vmax, 0, 1))[:, :3] * shade[:, None]
    xy = np.stack([t @ right, t @ up], axis=-1)[order]
    ax.add_collection(PolyCollection(xy, facecolors=col[order], edgecolors='none', antialiased=False))
    ax.set_xlim(xy[..., 0].min(), xy[..., 0].max())
    ax.set_ylim(xy[..., 1].min(), xy[..., 1].max())
    ax.set_aspect('equal')
    ax.set_axis_off()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu', required=True)
    ap.add_argument('--cpu', default=str(V83 / 'clean/after'))
    ap.add_argument('--out', required=True)
    ap.add_argument('--names', default='CPU clean-up,GPU clean-up', help='labels for --cpu, --gpu')
    ap.add_argument('--vmax', type=float, default=0.1, help='colour range of the vertex distance row (mm)')
    ap.add_argument('--title', default='CPU clean-up (val83) vs GPU clean-up (T1)')
    a = ap.parse_args()
    NA, NB = a.names.split(',')
    col = {'reference': COL['reference'], NA: COL['CPU clean-up'], NB: COL['GPU clean-up']}
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for s in TRIO:
        sd = DATA / 'scans' / s
        ref = nib.load(str(sd / 'seg4_white.nii.gz'))
        cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
        gv, gf, gn = load_subject_white(sd, ref)
        gw = norm_to_world(gv, ref)
        meshes = {}
        for name, d in ((NA, a.cpu), (NB, a.gpu)):
            v, f = nib.freesurfer.read_geometry(str(Path(d).expanduser() / f'{s}.surf'))
            w = v.astype(np.float64) + cras
            per = p2s_dist(w, f.astype(np.int64), gw, gf, N_LH, gn)
            meshes[name] = (w, f.astype(np.int64), np.concatenate([h[0] for h in per]),
                            np.concatenate([x for h in per for x in h]))
        wc, wg = meshes[NA][0], meshes[NB][0]
        dv = np.linalg.norm(wg - wc, axis=1)

        fig, axes = plt.subplots(3, 4, figsize=(18, 12), layout='constrained')
        rows = [(k, m[0], m[1], m[2], 3.0, 'magma', f'ASSD {m[3].mean():.4f}\nHD95 {np.percentile(m[3], 95):.4f}')
                for k, m in meshes.items()]
        rows.append((f'{NB} vs {NA} vertex distance', wg, meshes[NB][1], dv, a.vmax, 'viridis',
                     f'mean {dv.mean():.6f}\nmax {dv.max():.3f}\n>0.01 mm: {(dv > 0.01).sum()}'))
        for r, (name, w, f, val, vmax, cmap, txt) in enumerate(rows):
            for c, (hemi, (vname, dvw, right)) in enumerate([(h, vw) for h in ('lh', 'rh') for vw in VIEWS[h]]):
                sel = f[:, 0] < N_LH if hemi == 'lh' else f[:, 0] >= N_LH
                surf_render(axes[r, c], w, f[sel], val, dvw, right, vmax, cmap)
                axes[r, c].set_title(f'{name} | {hemi} {vname}', fontsize=10)
            axes[r, 0].text(0, 0.5, txt, transform=axes[r, 0].transAxes, fontsize=10, va='center')
        fig.colorbar(ScalarMappable(Normalize(0, 3.0), 'magma'), ax=axes[:2], fraction=0.02,
                     label='distance to reference white (mm)')
        fig.colorbar(ScalarMappable(Normalize(0, a.vmax), 'viridis'), ax=axes[2], fraction=0.02,
                     label=f'{NB} vs {NA} vertex distance (mm, face max)')
        fig.suptitle(f'{s} | {a.title}', fontsize=12)
        fig.savefig(out / f'{s}_3d.png', dpi=100)
        plt.close(fig)

        inv = np.linalg.inv(ref.affine)
        fv = np.round(apply_affine(inv, wc[int(np.argmax(dv))])).astype(int)
        mask = np.asarray(np.load(sd / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0.5
        cen = np.round(np.argwhere(mask).mean(0)).astype(int)
        curves = [('reference', apply_affine(inv, gw), gf, '-')] + \
                 [(k, apply_affine(inv, m[0]), m[1], '--' if k == NB else '-') for k, m in meshes.items()]
        fig, axes = plt.subplots(2, 2, figsize=(16, 16), layout='constrained')
        for r, (axis, pname) in enumerate(((2, 'coronal'), (1, 'axial'))):
            for c, (sl, zoom) in enumerate(((cen[axis], False), (fv[axis], True))):
                ax = axes[r, c]
                ax.imshow(np.take(mask, sl, axis=axis).T, cmap='gray', vmin=0, vmax=2.5,
                          interpolation='nearest', origin='upper' if axis == 2 else 'lower')
                for name, vox, f, ls in curves:
                    seg = slice_segments(vox, f, axis, sl)
                    if len(seg):
                        ax.add_collection(LineCollection(seg, colors=col[name], linewidths=1.0,
                                                         linestyles=ls, label=name))
                if zoom:
                    p = [k for k in range(3) if k != axis]
                    x, y = fv[p[0]], fv[p[1]]
                    ax.set_xlim(x - ZOOM, x + ZOOM)
                    ax.set_ylim((y + ZOOM, y - ZOOM) if axis == 2 else (y - ZOOM, y + ZOOM))
                ax.set_title(f'{pname} (array axis {axis}) slice {sl}'
                             + (f' | 40 mm zoom on largest difference ({dv.max():.2f} mm)' if zoom else ''),
                             fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
        axes[0, 0].legend(loc='lower right', fontsize=9)
        fig.suptitle(f'{s} | input SynthSeg class 3 (grey) | {a.title}', fontsize=12)
        fig.savefig(out / f'{s}_slices.png', dpi=90)
        plt.close(fig)
        print(f'[render] {s} done', flush=True)


if __name__ == '__main__':
    main()
