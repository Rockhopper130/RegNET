"""Figures for the Way A probe (utils/cleanup_field_fit.py). Numbers in titles only.

Per subject, into --out:
    <s>_3d.png      rows before | after (clean-up) | phi(before); columns lh lateral,
                    lh medial, rh lateral, rh medial; colour = vertex distance to the
                    TopoFit reference white surface (point to triangle), magma 0-3 mm
    <s>_slices.png  coronal (array axis 2) and axial (axis 1) slices of the input
                    SynthSeg class 3, with reference (green), before (yellow), after
                    (blue), phi(before) (magenta) contours; full slice + 40 mm zoom on
                    the region where the clean-up moved vertices most
    <s>_detJ.png    det J of the fitted field on the same coronal and axial planes
                    (RAS crop grid), det <= 0 in black

    python utils/cleanup_field_render.py --tag h1_s1 --fits <E1>/fits --out <E1>/render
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
from matplotlib.collections import LineCollection, PolyCollection        # noqa: E402
from matplotlib.cm import ScalarMappable                                 # noqa: E402
from matplotlib.colors import Normalize                                  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from evaluate_all import p2s_dist                                        # noqa: E402
from visualize_mesh import load_subject_white, norm_to_world, slice_segments  # noqa: E402
from cleanup_field_fit import V83, DATA, TRIO                           # noqa: E402

VMAX, ZOOM = 3.0, 20
N_LH = 163842
COL = {'reference': '#4ade80', 'before': '#facc15', 'after': '#38bdf8', 'phi(before)': '#f472b6'}
VIEWS = {'lh': [('lateral', (1, 0, 0), (0, -1, 0)), ('medial', (-1, 0, 0), (0, 1, 0))],
         'rh': [('lateral', (-1, 0, 0), (0, 1, 0)), ('medial', (1, 0, 0), (0, -1, 0))]}


def surf_render(ax, v, f, val, d, right):
    """Orthographic painter's-algorithm render, magma colour x Lambert shade."""
    d, right = np.array(d, float), np.array(right, float)
    up = np.cross(right, d)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.35 + 0.65 * np.abs(n @ d)
    order = np.argsort(-(t.mean(1) @ d))
    col = plt.get_cmap('magma')(np.clip(val[f].mean(1) / VMAX, 0, 1))[:, :3] * shade[:, None]
    xy = np.stack([t @ right, t @ up], axis=-1)[order]
    ax.add_collection(PolyCollection(xy, facecolors=col[order], edgecolors='none', antialiased=False))
    ax.set_xlim(xy[..., 0].min(), xy[..., 0].max())
    ax.set_ylim(xy[..., 1].min(), xy[..., 1].max())
    ax.set_aspect('equal')
    ax.set_axis_off()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--fits', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', default='trio')
    a = ap.parse_args()
    fits, out = Path(a.fits).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for s in (TRIO if a.subjects == 'trio' else a.subjects.split(',')):
        sd = DATA / 'scans' / s
        ref = nib.load(str(sd / 'seg4_white.nii.gz'))
        cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
        gv, gf, gn = load_subject_white(sd, ref)
        gw = norm_to_world(gv, ref)
        meshes = {}
        for name, p in (('before', V83 / 'clean/before' / f'{s}.surf'),
                        ('after', V83 / 'clean/after' / f'{s}.surf'),
                        ('phi(before)', fits / a.tag / f'{s}.surf')):
            v, f = nib.freesurfer.read_geometry(str(p))
            w = v.astype(np.float64) + cras
            per = p2s_dist(w, f.astype(np.int64), gw, gf, N_LH, gn)
            m2g = np.concatenate([h[0] for h in per])
            both = np.concatenate([x for h in per for x in h])
            meshes[name] = (w, f.astype(np.int64), m2g, both)

        # (a) 3-D renders
        fig, axes = plt.subplots(3, 4, figsize=(18, 12), layout='constrained')
        for r, (name, (w, f, m2g, both)) in enumerate(meshes.items()):
            for c, (hemi, (vname, dv, right)) in enumerate(
                    [(h, vw) for h in ('lh', 'rh') for vw in VIEWS[h]]):
                sel = f[:, 0] < N_LH if hemi == 'lh' else f[:, 0] >= N_LH
                surf_render(axes[r, c], w, f[sel], m2g, dv, right)
                axes[r, c].set_title(f'{name} | {hemi} {vname}', fontsize=10)
            axes[r, 0].text(0, 0.5, f'ASSD {both.mean():.3f}\nHD95 {np.percentile(both, 95):.3f}',
                            transform=axes[r, 0].transAxes, fontsize=10, color='k', va='center')
        fig.colorbar(ScalarMappable(Normalize(0, VMAX), 'magma'), ax=axes, fraction=0.02,
                     label='distance to reference white (mm)')
        fig.suptitle(f'{s} | field {a.tag}', fontsize=12)
        fig.savefig(out / f'{s}_3d.png', dpi=100)
        plt.close(fig)

        # (b) slice overlays. Focus = before vertex with the largest mean clean-up move
        # in its 4 mm neighbourhood.
        wb, wa = meshes['before'][0], meshes['after'][0]
        mv = np.linalg.norm(wa - wb, axis=1)
        cand = np.argsort(mv)[-3000:]
        nb = cKDTree(wb).query_ball_point(wb[cand], r=4.0)
        focus_w = wb[cand[int(np.argmax([mv[i].mean() for i in nb]))]]
        inv = np.linalg.inv(ref.affine)
        fv = np.round(apply_affine(inv, focus_w)).astype(int)
        inp = np.load(sd / 'synthseg_white_onehot_v1.npy', mmap_mode='r')
        mask = np.asarray(inp[3]) > 0.5
        cen = np.round(np.argwhere(mask).mean(0)).astype(int)
        curves = [('reference', apply_affine(inv, gw), gf)] + \
                 [(k, apply_affine(inv, m[0]), m[1]) for k, m in meshes.items()]
        fig, axes = plt.subplots(2, 2, figsize=(16, 16), layout='constrained')
        for r, (axis, pname) in enumerate(((2, 'coronal'), (1, 'axial'))):
            for c, (sl, zoom) in enumerate(((cen[axis], False), (fv[axis], True))):
                ax = axes[r, c]
                img = np.take(mask, sl, axis=axis).T
                ax.imshow(img, cmap='gray', vmin=0, vmax=2.5, interpolation='nearest',
                          origin='upper' if axis == 2 else 'lower')
                for name, vox, f in curves:
                    seg = slice_segments(vox, f, axis, sl)
                    if len(seg):
                        ax.add_collection(LineCollection(seg, colors=COL[name], linewidths=1.0,
                                                         label=name))
                if zoom:
                    p = [k for k in range(3) if k != axis]
                    x, y = fv[p[0]], fv[p[1]]
                    ax.set_xlim(x - ZOOM, x + ZOOM)
                    ax.set_ylim((y + ZOOM, y - ZOOM) if axis == 2 else (y - ZOOM, y + ZOOM))
                ax.set_title(f'{pname} (array axis {axis}) slice {sl}'
                             + (' | 40 mm zoom on largest clean-up move' if zoom else ''), fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
        axes[0, 0].legend(loc='lower right', fontsize=9)
        fig.suptitle(f'{s} | input SynthSeg class 3 (grey) | field {a.tag}', fontsize=12)
        fig.savefig(out / f'{s}_slices.png', dpi=90)
        plt.close(fig)

        # (c) det J of the fitted field, planes through the focus point (RAS crop grid)
        z = np.load(fits / a.tag.removesuffix('_repair') / f'{s}_field.npz')   # a _repair tag reuses its field
        det, lo, h = z['detJ'].astype(np.float32), z['lo'], float(z['h'])
        fs = focus_w - cras
        ix = np.clip(np.round((fs - lo) / h).astype(int), 0, np.array(det.shape[::-1]) - 1)
        fig, axes = plt.subplots(1, 2, figsize=(16, 7), layout='constrained')
        for ax, (img, pname, ext) in zip(axes, (
                (det[:, ix[1], :], 'coronal (RAS y fixed)', 'x-z'),
                (det[ix[2], :, :], 'axial (RAS z fixed)', 'x-y'))):
            cm = plt.get_cmap('RdBu_r').copy()
            cm.set_under('black')
            im = ax.imshow(img, cmap=cm, vmin=1e-6, vmax=2.0, origin='lower', interpolation='nearest')
            ax.set_title(f'{pname}, axes {ext}, {h:g} mm grid | min det {img.min():.3f}', fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=axes, fraction=0.02, label='det J (black = det <= 0)')
        fig.suptitle(f'{s} | det J of field {a.tag} | whole-grid min {det.min():.3f}', fontsize=12)
        fig.savefig(out / f'{s}_detJ.png', dpi=90)
        plt.close(fig)
        print(f'[render] {s} done', flush=True)


if __name__ == '__main__':
    main()
