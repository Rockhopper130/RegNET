"""E0b figures, per arm and subject. Numbers in titles only.

Into <E0b>/render/<arm>/:
    <s>_3d.png      row 1: raw mesh (before clean-up), crossing faces red (exact test,
                    scores/<arm>_raw_files/si) plus red dots on top at their centres; row 2: final mesh, colour = distance to the
                    TopoFit reference 0-3 mm; columns lh lateral/medial, rh lateral/medial.
                    row 3: raw mesh close-ups (12 mm) of the 4 densest crossing spots,
                    seen along the local normal, crossing faces red
    <s>_slices.png  coronal (array axis 2), axial (axis 1), sagittal (axis 0) slices of the
                    input SynthSeg class 3, reference green, raw yellow, final blue, raw
                    crossing faces thick red; full slice + 40 mm zoom on the densest spot
    <s>_detJ.png    careful det J (min over 8 difference choices, 192^3 model grid) of the
                    mesh-moving field (rv) and the map field (fw): three planes through the
                    densest fold spot away from the border (det <= 0 green), and per-axis
                    counts of folded points

    python utils/e0b_render.py --e0b ~/shared_scratch/exp_20261216/E0b --arms ctrl,jac0,jac0_nrm0
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine
from scipy.ndimage import uniform_filter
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
from cleanup_field_fit import DATA, TRIO                                 # noqa: E402
from cleanup_field_render import VIEWS, N_LH, surf_render                # noqa: E402

COL = {'reference': '#4ade80', 'raw': '#facc15', 'final': '#38bdf8'}
ZOOM, CLOSE = 20, 6.0


def shaded(ax, v, f, red, d, right, lim=None, on_top=False):
    """Grey Lambert-shaded painter's render; faces in `red` drawn red (with on_top,
    after all others, so hidden ones show too)."""
    d, right = np.asarray(d, float), np.asarray(right, float)
    up = np.cross(right, d)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.3 + 0.7 * np.abs(n @ d)
    col = np.where(red[:, None], np.array([[0.9, 0.05, 0.05]]), np.full((len(f), 3), 0.8))
    col = col * shade[:, None]
    order = np.argsort(-(t.mean(1) @ d))
    if on_top:
        order = np.concatenate([order[~red[order]], order[red[order]]])
    xy = np.stack([t @ right, t @ up], axis=-1)[order]
    ax.add_collection(PolyCollection(xy, facecolors=col[order], edgecolors='none',
                                     antialiased=False))
    if lim is None:
        ax.set_xlim(xy[..., 0].min(), xy[..., 0].max())
        ax.set_ylim(xy[..., 1].min(), xy[..., 1].max())
    else:
        c = np.array([lim @ right, lim @ up])
        ax.set_xlim(c[0] - CLOSE, c[0] + CLOSE)
        ax.set_ylim(c[1] - CLOSE, c[1] + CLOSE)
    ax.set_aspect('equal')
    ax.set_axis_off()


def spots(pts, r, k, sep):
    """Up to k densest points (neighbours within r), at least sep apart."""
    if len(pts) == 0:
        return []
    cnt = np.array([len(x) for x in cKDTree(pts).query_ball_point(pts, r)])
    out = []
    for i in np.argsort(-cnt):
        if all(np.linalg.norm(pts[i] - pts[j]) > sep for j, _ in out):
            out.append((i, cnt[i]))
        if len(out) == k:
            break
    return [(pts[i], c) for i, c in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e0b', required=True)
    ap.add_argument('--arms', default='ctrl,jac0,jac0_nrm0')
    ap.add_argument('--subjects', default='trio')
    a = ap.parse_args()
    E = Path(a.e0b).expanduser()
    for arm in a.arms.split(','):
        out = E / 'render' / arm
        out.mkdir(parents=True, exist_ok=True)
        for s in (TRIO if a.subjects == 'trio' else a.subjects.split(',')):
            sd = DATA / 'scans' / s
            ref = nib.load(str(sd / 'seg4_white.nii.gz'))
            cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
            gv, gf, gn = load_subject_white(sd, ref)
            gw = norm_to_world(gv, ref)
            M = {}
            for name in ('raw', 'final'):
                v, f = nib.freesurfer.read_geometry(
                    str(E / 'clean' / arm / ('before' if name == 'raw' else 'after') / f'{s}.surf'))
                M[name] = (v.astype(np.float64) + cras, f.astype(np.int64))
            wr, f = M['raw']
            pairs = np.load(E / 'scores' / f'{arm}_raw_files' / 'si' / f'{s}.npy')
            red = np.zeros(len(f), bool)
            if pairs.size:
                red[np.unique(pairs)] = True
            cen = wr[f[red]].mean(1)
            sp = spots(cen, 3.0, 4, 10.0)
            pct = 100 * red.mean()

            # (a) 3-D
            per = p2s_dist(M['final'][0], M['final'][1], gw, gf, N_LH, gn)
            m2g = np.concatenate([h[0] for h in per])
            both = np.concatenate([x for h in per for x in h])
            fig, axes = plt.subplots(3, 4, figsize=(18, 13), layout='constrained')
            for c, (hemi, (vname, dv, right)) in enumerate(
                    [(h, vw) for h in ('lh', 'rh') for vw in VIEWS[h]]):
                sel = f[:, 0] < N_LH if hemi == 'lh' else f[:, 0] >= N_LH
                shaded(axes[0, c], wr, f[sel], red[sel], dv, right)
                rc = wr[f[sel & red]].mean(1)
                if len(rc):
                    up = np.cross(right, dv)
                    axes[0, c].scatter(rc @ np.array(right, float), rc @ up, s=6, c='red', lw=0)
                axes[0, c].set_title(f'raw | {hemi} {vname} | red dots = crossing faces, drawn on top',
                                     fontsize=9)
                surf_render(axes[1, c], M['final'][0], M['final'][1][sel], m2g, dv, right)
                axes[1, c].set_title(f'final | {hemi} {vname}', fontsize=10)
            axes[0, 0].set_title(axes[0, 0].get_title() + f'\ncrossing faces {red.sum()} ({pct:.4f} %)',
                                 fontsize=9)
            axes[1, 0].set_title(axes[1, 0].get_title() + f'\nASSD {both.mean():.3f} | HD95 '
                                 f'{np.percentile(both, 95):.3f} mm', fontsize=9)
            for c in range(4):
                ax = axes[2, c]
                if c >= len(sp):
                    ax.set_axis_off()
                    continue
                p, cnt = sp[c]
                near = np.linalg.norm(wr[f].mean(1) - p, axis=1) < 2 * CLOSE
                t = wr[f[near]]
                nrm = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]).sum(0)
                dv = nrm / max(np.linalg.norm(nrm), 1e-12)
                right = np.cross(dv, [0, 0, 1.0] if abs(dv[2]) < 0.9 else [1.0, 0, 0])
                right /= np.linalg.norm(right)
                shaded(ax, wr, f[near], red[near], dv, right, lim=p, on_top=True)
                ax.set_title(f'raw close-up {c + 1}: {cnt} crossing faces within 3 mm\n'
                             '(red drawn on top, 12 mm wide)', fontsize=9)
            fig.colorbar(ScalarMappable(Normalize(0, 3), 'magma'), ax=axes[1], fraction=0.02,
                         label='final: distance to reference white (mm)')
            fig.suptitle(f'{s} | arm {arm} | raw mesh crossing faces red', fontsize=12)
            fig.savefig(out / f'{s}_3d.png', dpi=90)
            plt.close(fig)

            # (b) slices
            inv = np.linalg.inv(ref.affine)
            mask = np.asarray(np.load(sd / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0.5
            mc = np.round(np.argwhere(mask).mean(0)).astype(int)
            fv = np.round(apply_affine(inv, sp[0][0])).astype(int) if sp else mc
            curves = [('reference', apply_affine(inv, gw), gf)] + \
                     [(k, apply_affine(inv, m[0]), m[1]) for k, m in M.items()]
            vraw = apply_affine(inv, wr)
            fig, axes = plt.subplots(3, 2, figsize=(14, 21), layout='constrained')
            for r, (axis, pname) in enumerate(((2, 'coronal'), (1, 'axial'), (0, 'sagittal'))):
                for c, (sl, zoom) in enumerate(((mc[axis], False), (fv[axis], True))):
                    ax = axes[r, c]
                    ax.imshow(np.take(mask, sl, axis=axis).T, cmap='gray', vmin=0, vmax=2.5,
                              interpolation='nearest', origin='upper' if axis == 2 else 'lower')
                    for name, vox, ff in curves:
                        seg = slice_segments(vox, ff, axis, sl)
                        if len(seg):
                            ax.add_collection(LineCollection(seg, colors=COL[name], linewidths=1.0,
                                                             label=name))
                    if red.any():
                        seg = slice_segments(vraw, f[red], axis, sl)
                        if len(seg):
                            ax.add_collection(LineCollection(seg, colors='red', linewidths=3.0,
                                                             label='raw crossing faces'))
                    if zoom:
                        p = [k for k in range(3) if k != axis]
                        x, y = fv[p[0]], fv[p[1]]
                        ax.set_xlim(x - ZOOM, x + ZOOM)
                        ax.set_ylim((y + ZOOM, y - ZOOM) if axis == 2 else (y - ZOOM, y + ZOOM))
                    ax.set_title(f'{pname} (array axis {axis}) slice {sl}'
                                 + (' | 40 mm zoom, densest crossing spot' if zoom else ''), fontsize=10)
                    ax.set_xticks([]); ax.set_yticks([])
            axes[0, 1].legend(loc='lower right', fontsize=9)
            fig.suptitle(f'{s} | arm {arm} | input SynthSeg class 3 (grey)', fontsize=12)
            fig.savefig(out / f'{s}_slices.png', dpi=80)
            plt.close(fig)

            # (c) det J
            z = np.load(E / 'field' / arm / f'{s}_detJ.npz')
            fig, axes = plt.subplots(3, 3, figsize=(16, 16), layout='constrained')
            cm = plt.get_cmap('RdBu_r').copy()
            cm.set_under('lime')
            inner = np.zeros(z['rv'].shape, bool)
            inner[2:-2, 2:-2, 2:-2] = True
            for r, tag in enumerate(('rv', 'fw')):
                det = z[tag].astype(np.float32)
                fold = (det <= 0) & inner
                dens = uniform_filter(fold.astype(np.float32), 9)
                hp = np.unravel_index(np.argmax(dens), det.shape) if fold.any() else \
                    tuple(np.array(det.shape) // 2)
                for c, (axis, pname) in enumerate(((0, 'sagittal'), (1, 'axial'), (2, 'coronal'))):
                    img = np.take(det, hp[axis], axis=axis).T
                    im = axes[r, c].imshow(img, cmap=cm, vmin=1e-6, vmax=2.0, origin='lower',
                                           interpolation='nearest')
                    axes[r, c].set_title(f'{tag} | {pname} (array axis {axis}) slice {hp[axis]} | '
                                         f'folded here {int((img <= 0).sum())}', fontsize=9)
                    axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            fold = (z['rv'].astype(np.float32) <= 0) & inner
            for c, (axis, pname) in enumerate(((0, 'sagittal'), (1, 'axial'), (2, 'coronal'))):
                proj = fold.sum(axis).T
                im2 = axes[2, c].imshow(proj, cmap='inferno', origin='lower', interpolation='nearest',
                                        vmin=0, vmax=max(1, np.percentile(proj[proj > 0], 99)
                                                         if proj.any() else 1))
                axes[2, c].set_title(f'rv folded points summed along array axis {axis} ({pname} view)\n'
                                     'border 2 points left out, colour capped at the 99th pct',
                                     fontsize=9)
                axes[2, c].set_xticks([]); axes[2, c].set_yticks([])
                fig.colorbar(im2, ax=axes[2, c], fraction=0.04)
            fig.colorbar(im, ax=axes[:2], fraction=0.02, label='det J (green = det <= 0)')
            fig.suptitle(f'{s} | arm {arm} | careful det J, 192^3 grid | rv folded '
                         f'{int(fold.sum())} ({100 * fold.mean():.4f} %), min '
                         f'{float(z["rv"].min()):.3f}', fontsize=12)
            fig.savefig(out / f'{s}_detJ.png', dpi=80)
            plt.close(fig)
            print(f'[render] {arm} {s} done', flush=True)


if __name__ == '__main__':
    main()
