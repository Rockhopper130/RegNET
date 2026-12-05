"""
QC of the conformed HCP pial data (convert_hcp_pial.py outputs). Numbers and
figures only.

Per subject (<hcp_dir>/<id>/seg_pial.nii.gz + Native_surf gii):
  <id>_slices.png    3 orthogonal slices (full + zoom) of the 5-class map with the
                     lh/rh pial and white surface intersections drawn on top
  <id>_disagree.png  class 3 vs the ray-parity pial fill on the same grid
  qc.json            Dice of class 3 and ribbon_conf>0 vs the fill, per-label
                     make-up of the disagreement, one-hot checks
--template_npz adds template_pial_mesh.png (3 views; red = moved by the repair).

In LIA arrays axis 0 = sagittal, axis 1 = axial, axis 2 = coronal.

    python utils/hcp_pial_qc.py --hcp_dir ~/shared_scratch/hcp_data \
        --subjects 100206,100307 --output_dir ~/shared_scratch/hcp_data/_qc \
        --template_npz ~/shared_scratch/hcp_data/template_100206/template_pial_mesh_repaired.npz
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_white_sdf import inside_mask
from visualize_mesh import slice_segments

CLASS_CMAP = ListedColormap(['black', 'magenta', '#4d7f4d', '#e0c060', '#3070d0'])
SURF_COLORS = {'L.pial': 'red', 'R.pial': 'orange', 'L.white': 'cyan', 'R.white': 'lime'}
# (title, slicing axis, transpose for display, origin, offset from the brain centre)
VIEWS = [('sagittal (axis 0) midline', 0, False, 'upper', 0),
         ('sagittal (axis 0) left hemi', 0, False, 'upper', 30),
         ('axial (axis 1)', 1, True, 'lower', 0),
         ('coronal (axis 2)', 2, True, 'upper', 0)]


def dice(a, b):
    s = a.sum() + b.sum()
    return 0.0 if s == 0 else float(2.0 * (a & b).sum() / s)


def take(vol, axis, s, transpose):
    sl = np.take(vol, s, axis=axis)
    return sl.T if transpose else sl


def draw_surfaces(ax, surfs, axis, s, transpose):
    for name, (vox, faces) in surfs.items():
        seg = slice_segments(vox, faces, axis, s)          # (K,2,2) in (p,q) order
        if not transpose:
            seg = seg[..., ::-1]                           # x = q (cols), y = p (rows)
        ax.add_collection(LineCollection(seg, colors=SURF_COLORS[name], linewidths=0.6))


def slices_figure(seg5, surfs, centre, title, path):
    fig, axes = plt.subplots(2, len(VIEWS), figsize=(5 * len(VIEWS), 10))
    for col, (name, axis, tr, origin, off) in enumerate(VIEWS):
        s = int(centre[axis]) + off
        img = take(seg5, axis, s, tr)
        for row in range(2):
            ax = axes[row, col]
            ax.imshow(img, cmap=CLASS_CMAP, vmin=0, vmax=4, origin=origin,
                      interpolation='nearest', alpha=0.75)
            draw_surfaces(ax, surfs, axis, s, tr)
            ax.set_title(f'{name} slice {s}' + (' (zoom)' if row else ''), fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
            if row:                                         # 64-vox window at the brain top edge
                rows, cols = np.nonzero(img)
                c0 = int(np.median(cols)) + 10
                r0 = rows.max() - 64 if origin == 'lower' else rows.min()
                ax.set_xlim(c0, c0 + 64)
                ax.set_ylim((r0, r0 + 64) if origin == 'lower' else (r0 + 64, r0))
    handles = [Line2D([], [], color=c, label=n) for n, c in SURF_COLORS.items()]
    handles += [plt.Rectangle((0, 0), 1, 1, color=CLASS_CMAP(i / 4), label=f'class {i}') for i in range(5)]
    fig.legend(handles=handles, loc='lower center', ncol=9, fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def disagree_figure(c3, fill, surfs, centre, title, path):
    code = np.zeros(c3.shape, np.uint8)
    code[c3 & fill] = 1
    code[c3 & ~fill] = 2
    code[~c3 & fill] = 3
    cmap = ListedColormap(['black', '#808080', 'red', 'deepskyblue'])
    fig, axes = plt.subplots(2, len(VIEWS), figsize=(5 * len(VIEWS), 10))
    pial = {k: v for k, v in surfs.items() if 'pial' in k}
    for col, (name, axis, tr, origin, off) in enumerate(VIEWS):
        s = int(centre[axis]) + off
        img = take(code, axis, s, tr)
        for row in range(2):
            ax = axes[row, col]
            ax.imshow(img, cmap=cmap, vmin=0, vmax=3, origin=origin, interpolation='nearest')
            draw_surfaces(ax, pial, axis, s, tr)
            ax.set_title(f'{name} slice {s}' + (' (zoom)' if row else ''), fontsize=10)
            ax.set_xticks([]), ax.set_yticks([])
            if row:
                rows, cols = np.nonzero(img)
                c0 = int(np.median(cols)) + 10
                r0 = rows.max() - 64 if origin == 'lower' else rows.min()
                ax.set_xlim(c0, c0 + 64)
                ax.set_ylim((r0, r0 + 64) if origin == 'lower' else (r0 + 64, r0))
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=l) for c, l in
               [('#808080', 'both'), ('red', 'class 3 only'), ('deepskyblue', 'pial fill only')]]
    handles += [Line2D([], [], color=SURF_COLORS[k], label=k) for k in pial]
    fig.legend(handles=handles, loc='lower center', ncol=5, fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def label_breakdown(aparc, mask, top=8):
    u, c = np.unique(aparc[mask], return_counts=True)
    o = np.argsort(-c)[:top]
    return {int(k): int(n) for k, n in zip(u[o], c[o])}


def qc_subject(subj_dir, od):
    sid = subj_dir.name
    img = nib.load(str(subj_dir / 'seg_pial.nii.gz'))
    seg5 = np.asarray(img.dataobj).astype(np.uint8)
    aparc = np.asarray(nib.load(str(subj_dir / 'aparc+aseg_conf.nii.gz')).dataobj)
    ribbon = np.asarray(nib.load(str(subj_dir / 'ribbon_conf.nii.gz')).dataobj)
    oh = np.load(subj_dir / 'seg_pial_onehot.npy', mmap_mode='r')
    inv = np.linalg.inv(img.affine)

    surfs = {}
    for name in SURF_COLORS:
        h, s = name.split('.')
        g = nib.load(str(subj_dir / 'Native_surf' / f'{sid}.{h}.{s}.native.surf.gii'))
        surfs[name] = (apply_affine(inv, g.darrays[0].data.astype(np.float64)),
                       np.asarray(g.darrays[1].data, dtype=np.int64))
    fill = inside_mask(*surfs['L.pial'], seg5.shape) | inside_mask(*surfs['R.pial'], seg5.shape)
    c3 = seg5 == 3

    vcheck = {}
    for name, (vox, _) in surfs.items():
        i = np.clip(np.rint(vox).astype(int), 0, 255)
        lab = seg5[i[:, 0], i[:, 1], i[:, 2]]
        vcheck[name] = {f'class{c}': round(float((lab == c).mean()), 4) for c in range(5)}

    out = {
        'subject': sid, 'shape': list(seg5.shape), 'axcodes': ''.join(nib.aff2axcodes(img.affine)),
        'zooms': [float(z) for z in img.header.get_zooms()[:3]],
        'onehot_shape': list(oh.shape), 'onehot_dtype': str(oh.dtype),
        'argmax_equals_nii': bool((np.asarray(oh).argmax(0) == seg5).all()),
        'onehot_sum_is_1': bool((np.asarray(oh).sum(0) == 1).all()),
        'class_voxels': {c: int((seg5 == c).sum()) for c in range(5)},
        'pial_fill_voxels': int(fill.sum()),
        'dice_class3_vs_fill': dice(c3, fill),
        'dice_ribbon_vs_fill': dice(ribbon > 0, fill),
        'dice_class3_vs_ribbon': dice(c3, ribbon > 0),
        'class3_only_voxels': int((c3 & ~fill).sum()),
        'fill_only_voxels': int((~c3 & fill).sum()),
        'class3_only_by_label': label_breakdown(aparc, c3 & ~fill),
        'fill_only_by_label': label_breakdown(aparc, ~c3 & fill),
        'vertex_class_fraction': vcheck,
    }
    centre = np.argwhere(seg5 > 0).mean(0).round().astype(int)
    slices_figure(seg5, surfs, centre, f'HCP {sid} conformed 256^3 1 mm LIA: class map + surfaces',
                  od / f'{sid}_slices.png')
    disagree_figure(c3, fill, surfs, centre,
                    f'HCP {sid}: class 3 (a) vs pial fill, Dice {out["dice_class3_vs_fill"]:.4f}',
                    od / f'{sid}_disagree.png')
    return out


def render_template(npz_path, raw_dir, path):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    d = np.load(npz_path)
    v, f = d['verts_world'].astype(np.float64), d['faces']
    sid = Path(npz_path).parent.name.replace('template_', '')
    raw = np.concatenate([nib.load(str(Path(raw_dir) / sid / 'Native_surf' / f'{sid}.{h}.pial.native.surf.gii'))
                          .darrays[0].data for h in 'LR']).astype(np.float64)
    moved = np.linalg.norm(v - raw, axis=1) > 1e-4
    tri = v[f]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    fmoved = moved[f].any(1)
    views = [('left lateral', 0, 180), ('superior', 90, -90), ('right lateral', 0, 0)]
    fig = plt.figure(figsize=(18, 6))
    for k, (name, elev, azim) in enumerate(views):
        ax = fig.add_subplot(1, 3, k + 1, projection='3d')
        e, a = np.radians(elev), np.radians(azim)
        light = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        shade = 0.25 + 0.75 * np.abs(n @ light)
        col = np.stack([shade] * 3 + [np.ones_like(shade)], 1)
        col[fmoved, :3] = np.stack([shade[fmoved], 0.1 * shade[fmoved], 0.1 * shade[fmoved]], 1)
        ax.add_collection3d(Poly3DCollection(tri, facecolors=col, edgecolor='none'))
        lo, hi = v.min(0), v.max(0)
        ax.set_xlim(lo[0], hi[0]), ax.set_ylim(lo[1], hi[1]), ax.set_zlim(lo[2], hi[2])
        ax.set_box_aspect(hi - lo)
        ax.view_init(elev=elev, azim=azim)
        ax.set_axis_off()
        ax.set_title(name)
    fig.suptitle(f'template {sid} pial (repaired): {len(v)} verts, {len(f)} faces; '
                 f'red = faces touching the {int(moved.sum())} vertices moved by the repair')
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hcp_dir', required=True)
    ap.add_argument('--subjects', required=True)
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--template_npz', default='')
    args = ap.parse_args()
    hcp = Path(args.hcp_dir).expanduser()
    od = Path(args.output_dir).expanduser()
    od.mkdir(parents=True, exist_ok=True)
    res = []
    for sid in args.subjects.split(','):
        res.append(qc_subject(hcp / sid, od))
        print(json.dumps(res[-1]), flush=True)
    (od / 'qc.json').write_text(json.dumps(res, indent=1))
    if args.template_npz:
        render_template(args.template_npz, hcp, od / 'template_pial_mesh.png')


if __name__ == '__main__':
    main()
