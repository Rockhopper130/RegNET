"""Figures for the scorer's medial-wall mask and a slice overlay (numbers in titles only).

Per subject, into --out:
    <s>_medial_mask_3d.png  TopoFit reference white surface, lh/rh lateral and medial
                            views; masked vertices (medial wall, see score_mesh.medial_mask)
                            in red, the rest grey
    <s>_slices.png          coronal (array axis 2) and axial (axis 1) slices of the
                            subject's norm.nii.gz with contours of the reference (green)
                            and each --mesh (label=pattern), masked reference part in red

    python utils/score_render.py --mask_dir <scores>_files/mask --subjects trio --out <dir> \
        --mesh 'ours final=<V>/clean/after/{s}.surf' --mesh 'marching cubes=<B>/mc_raw_l049/{s}.surf'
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

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from visualize_mesh import slice_segments                                # noqa: E402
from score_mesh import SETS, DATA, read_mesh                             # noqa: E402

VIEWS = {'lh': [('lateral', (1, 0, 0), (0, -1, 0)), ('medial', (-1, 0, 0), (0, 1, 0))],
         'rh': [('lateral', (-1, 0, 0), (0, 1, 0)), ('medial', (1, 0, 0), (0, -1, 0))]}
COLS = ['#38bdf8', '#fb923c', '#f472b6', '#facc15']


def surf_render(ax, v, f, col, d, right):
    """Orthographic painter's-algorithm render, flat colour x Lambert shade."""
    d, right = np.array(d, float), np.array(right, float)
    up = np.cross(right, d)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.35 + 0.65 * np.abs(n @ d)
    order = np.argsort(-(t.mean(1) @ d))
    xy = np.stack([t @ right, t @ up], axis=-1)[order]
    ax.add_collection(PolyCollection(xy, facecolors=(col * shade[:, None])[order],
                                     edgecolors='none', antialiased=False))
    ax.set_xlim(xy[..., 0].min(), xy[..., 0].max())
    ax.set_ylim(xy[..., 1].min(), xy[..., 1].max())
    ax.set_aspect('equal')
    ax.set_axis_off()


def mask_figure(s, m, out):
    v, f, n_lh, mask = m['gt_verts_world'].astype(float), m['gt_faces'], int(m['n_lh']), m['mask']
    fig, axs = plt.subplots(1, 4, figsize=(20, 5.2))
    lhf = f[:, 0] < n_lh
    k = 0
    for h, sel in (('lh', lhf), ('rh', ~lhf)):
        ff = f[sel]
        fm = mask[ff].mean(1) > 0.5
        col = np.where(fm[:, None], [[0.85, 0.15, 0.15]], [[0.78, 0.78, 0.78]])
        for name, d, r in VIEWS[h]:
            surf_render(axs[k], v, ff, col, d, r)
            hm = mask[:n_lh] if h == 'lh' else mask[n_lh:]
            axs[k].set_title(f'{h} {name} | masked {100 * hm.mean():.1f} % of {h} vertices')
            k += 1
    fig.suptitle(f'{s}: medial-wall mask on the TopoFit reference (red = masked, '
                 f'{100 * mask.mean():.1f} % of all vertices)')
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def slice_figure(s, m, meshes, out):
    sd = DATA / 'scans' / s
    img = nib.load(str(sd / 'norm.nii.gz'))
    vol = np.asarray(img.dataobj, np.float32)
    inv = np.linalg.inv(img.affine)
    off = apply_affine(img.affine, np.array(img.shape[:3], float) / 2.0)
    gt_vox = apply_affine(inv, m['gt_verts_world'].astype(float))
    gf, mask = m['gt_faces'], m['mask']
    gt_med = gf[mask[gf].mean(1) > 0.5]
    curves = []
    for label, pat in meshes:
        w, f, _ = read_mesh(pat.format(s=s))
        curves.append((label, apply_affine(inv, w + off), f))
    c = np.round(gt_vox.mean(0)).astype(int)
    fig, axs = plt.subplots(1, 2, figsize=(16, 8.4))
    for ax, axis, name in ((axs[0], 2, 'coronal (axis 2)'), (axs[1], 1, 'axial (axis 1)')):
        sl = c[axis]
        im = np.take(vol, sl, axis=axis)
        ax.imshow(im.T, cmap='gray', origin='upper')
        layers = [('reference (TopoFit)', gt_vox, gf, '#4ade80', 1.6),
                  ('reference, masked part', gt_vox, gt_med, '#ef4444', 2.4)]
        layers += [(lab, v, f, COLS[i % len(COLS)], 1.0) for i, (lab, v, f) in enumerate(curves)]
        for lab, v, f, col, lw in layers:
            seg = slice_segments(v, f, axis, sl + 0.0)
            ax.add_collection(LineCollection(seg, colors=col, linewidths=lw, label=lab))
        ax.set_title(f'{name}, slice {sl}')
        ax.set_axis_off()
    axs[0].legend(loc='lower left', fontsize=9, framealpha=0.8)
    fig.suptitle(f'{s}: contours on norm.nii.gz')
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--mask_dir', required=True)
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--mesh', action='append', default=[], help="'label=pattern with {s}'")
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    subs = SETS.get(a.subjects) or a.subjects.split(',')
    meshes = [tuple(x.split('=', 1)) for x in a.mesh]
    meshes = [(lab, str(Path(p).expanduser())) for lab, p in meshes]
    for s in subs:
        m = np.load(Path(a.mask_dir).expanduser() / f'{s}.npz')
        mask_figure(s, m, out / f'{s}_medial_mask_3d.png')
        slice_figure(s, m, meshes, out / f'{s}_slices.png')
        print('[render]', s, flush=True)


if __name__ == '__main__':
    main()
