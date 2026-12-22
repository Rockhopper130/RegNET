"""E3 damage pilot figures (numbers and pictures only). One subject per damage:

    <D>_<s>_damage.png   the damage on the label map: class 3 of the clean map (top row) and
                         of the damaged map (bottom row, changed voxels red = added to class 3,
                         blue = removed), coronal / axial / sagittal slices through damage
                         sites (or the brain centre when the damage is everywhere)
    <D>_<s>_slices.png   damaged class-3 map (grey) with contours of the reference (green),
                         ours final (blue), FreeSurfer label-only (yellow) and marching cubes
                         (red): coronal and axial, brain centre and a 40 mm zoom on a damage site
    <D>_<s>_3d.png       rows = ours final, ours fast, FreeSurfer label-only, marching cubes;
                         columns lh lateral / medial, rh lateral / medial; colour = vertex
                         distance to the TopoFit reference white, magma 0-3 mm (fixed scale)

    python experiments/E3/damage_render.py --damage L1_bridges --subject OASIS_OAS1_0115_MR1 --out <E3>/render
Arrays are LIA: axis 0 sagittal, 1 axial, 2 coronal.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from nibabel.affines import apply_affine

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection        # noqa: E402
from matplotlib.cm import ScalarMappable                                 # noqa: E402
from matplotlib.colors import Normalize, ListedColormap                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import score_mesh as sm                                                  # noqa: E402  repo on sys.path
from evaluate_all import p2s_dist                                        # noqa: E402
from visualize_mesh import load_subject_white, norm_to_world, slice_segments  # noqa: E402

E = Path('~/shared_scratch/exp_20261216/E3').expanduser()
METHODS = {'ours final': 'ours/{D}/clean/after/{s}.surf',
           'ours fast': 'ours/{D}/clean/before/{s}.surf',
           'FreeSurfer label-only': 'base/{D}/fs/meshes/fs_orig/{s}.surf',
           'marching cubes': 'base/{D}/mc_raw_l049/{s}.surf'}
SLICE_METHODS = ('ours final', 'FreeSurfer label-only', 'marching cubes')
COL = {'reference': '#4ade80', 'ours final': '#38bdf8', 'FreeSurfer label-only': '#facc15',
       'marching cubes': '#f87171'}
VMAX, ZOOM = 3.0, 20
VIEWS = {'lh': [('lateral', (1, 0, 0), (0, -1, 0)), ('medial', (-1, 0, 0), (0, 1, 0))],
         'rh': [('lateral', (-1, 0, 0), (0, 1, 0)), ('medial', (1, 0, 0), (0, -1, 0))]}
AXES = ((2, 'coronal'), (1, 'axial'), (0, 'sagittal'))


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


def load(path, cras):
    v, f, stamp = sm.read_mesh(str(path))
    n_lh = int(re.search(r'n_lh=(\d+)', stamp).group(1)) if 'n_lh=' in stamp else len(v) // 2
    return v + cras, f, n_lh


def show(ax, img, axis, sl, centre=None, cmap='gray', vmin=0, vmax=2.5):
    ax.imshow(np.take(img, sl, axis=axis).T, cmap=cmap, vmin=vmin, vmax=vmax,
              interpolation='nearest', origin='upper' if axis != 1 else 'lower')
    if centre is not None:
        p = [k for k in range(3) if k != axis]
        x, y = centre[p[0]], centre[p[1]]
        ax.set_xlim(x - ZOOM, x + ZOOM)
        ax.set_ylim((y - ZOOM, y + ZOOM) if axis == 1 else (y + ZOOM, y - ZOOM))
    ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--damage', required=True)
    ap.add_argument('--subject', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    D, s = a.damage, a.subject
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    sd, ref = sm.subject_ref(s)
    inv = np.linalg.inv(ref.affine)
    cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
    dsd = E / 'data' / D / 'scans' / s
    clean = np.asarray(np.load(sd / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0
    dmg = np.asarray(np.load(dsd / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0
    info = json.loads((dsd / 'damage.json').read_text())
    cen = np.round(np.argwhere(clean).mean(0)).astype(int)
    sites = [np.round(c[:3]).astype(int) for c in info.get('centres', [])]
    site = sites[0] if sites else cen

    # (1) the damage itself
    diff = np.zeros(clean.shape, np.uint8)
    diff[dmg & ~clean] = 1
    diff[clean & ~dmg] = 2
    dcm = ListedColormap([(0, 0, 0, 0), (1, 0.2, 0.2, 1), (0.2, 0.5, 1, 1)])
    picks = sites[:3] if len(sites) >= 3 else [cen, cen, cen]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), layout='constrained')
    for c, ((axis, name), p) in enumerate(zip(AXES, picks)):
        zoom = p if sites else None
        show(axes[0, c], clean, axis, p[axis], zoom)
        show(axes[1, c], dmg, axis, p[axis], zoom)
        axes[1, c].imshow(np.take(diff, p[axis], axis=axis).T, cmap=dcm, vmin=0, vmax=2,
                          interpolation='nearest', origin='upper' if axis != 1 else 'lower')
        axes[0, c].set_title(f'clean | {name} (axis {axis}) slice {p[axis]}', fontsize=10)
        axes[1, c].set_title(f'{D} | red added, blue removed', fontsize=10)
    fig.suptitle(f'{s} | class 3 (white-surface interior) of the input map, clean vs {D} | '
                 f'class-3 voxels +{info["class3_added_vox"]} / -{info["class3_removed_vox"]}', fontsize=11)
    fig.savefig(out / f'{D}_{s}_damage.png', dpi=90)
    plt.close(fig)

    # distances
    gv, gf, gn = load_subject_white(sd, ref)
    gw = norm_to_world(gv, ref)
    meshes = {}
    for name, p in METHODS.items():
        path = E / p.format(D=D, s=s)
        if not path.is_file():
            print(f'[render] missing {path}', flush=True)
            continue
        w, f, n_lh = load(path, cras)
        per = p2s_dist(w, f, gw, gf, n_lh, gn)
        m2g = np.concatenate([h[0] for h in per]); g2m = np.concatenate([h[1] for h in per])
        meshes[name] = (w, f, n_lh, m2g, g2m)

    # (2) slices
    curves = [('reference', apply_affine(inv, gw), gf)] + \
             [(k, apply_affine(inv, meshes[k][0]), meshes[k][1]) for k in SLICE_METHODS if k in meshes]
    fig, axes = plt.subplots(2, 2, figsize=(16, 16), layout='constrained')
    for r, (axis, pname) in enumerate(AXES[:2]):
        for c, (p, zoom) in enumerate(((cen, False), (site, True))):
            ax = axes[r, c]
            show(ax, dmg, axis, p[axis], p if zoom else None)
            for name, vox, f in curves:
                seg = slice_segments(vox, f, axis, p[axis])
                if len(seg):
                    ax.add_collection(LineCollection(seg, colors=COL[name], linewidths=1.0, label=name))
            ax.set_title(f'{pname} (axis {axis}) slice {p[axis]}'
                         + (f' | 40 mm zoom at {tuple(int(x) for x in p)}' if zoom else ''), fontsize=10)
    axes[0, 0].legend(loc='lower right', fontsize=9)
    fig.suptitle(f'{s} | {D} input class 3 (grey); reference green, ours final blue, '
                 f'FreeSurfer label-only yellow, marching cubes red', fontsize=12)
    fig.savefig(out / f'{D}_{s}_slices.png', dpi=90)
    plt.close(fig)

    # (3) 3-D
    names = [n for n in METHODS if n in meshes]
    fig, axes = plt.subplots(len(names), 4, figsize=(18, 4 * len(names)), layout='constrained', squeeze=False)
    for r, name in enumerate(names):
        w, f, n_lh, m2g, g2m = meshes[name]
        both = np.concatenate([m2g, g2m])
        for c, (hemi, (vname, dv, right)) in enumerate([(h, vw) for h in ('lh', 'rh') for vw in VIEWS[h]]):
            sel = f[:, 0] < n_lh if hemi == 'lh' else f[:, 0] >= n_lh
            surf_render(axes[r, c], w, f[sel], m2g, dv, right)
            axes[r, c].set_title(f'{name} | {hemi} {vname}', fontsize=10)
        axes[r, 0].text(-0.05, 0.5, f'ASSD {both.mean():.3f}\nHD95 {np.percentile(both, 95):.2f}',
                        transform=axes[r, 0].transAxes, fontsize=10, va='center', ha='right')
    fig.colorbar(ScalarMappable(Normalize(0, VMAX), 'magma'), ax=axes, fraction=0.02,
                 label='mesh vertex distance to reference white (mm)')
    fig.suptitle(f'{s} | {D} | colour = distance to TopoFit reference (0-3 mm)', fontsize=12)
    fig.savefig(out / f'{D}_{s}_3d.png', dpi=90)
    plt.close(fig)
    print('[render] done', D, s, flush=True)


if __name__ == '__main__':
    main()
