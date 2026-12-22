"""E5 figures on HCP: ours vs FreeSurfer label-only vs the HCP reference white surface.
Numbers in titles only.

Per subject, into --out:
    <s>_3d.png      one row per --mesh (lh/rh lateral and medial views), colour = point-to-
                    triangle distance to the reference white surface (0-3 mm); last row the
                    reference itself, grey. Titles: ASSD / HD95 of the shown distances
    <s>_slices.png  T1 (layout norm.nii.gz) on coronal (array axis 2), axial (axis 1) and
                    sagittal (axis 0) slices through the input class 3 centre (sagittal 25 voxels off the midline), full slice and a
                    40 mm zoom on the densest spot of the first mesh's distance to the reference; contours of the
                    reference (green) and every --mesh; input class 3 edge thin grey

    python experiments/E5/e5_render.py --layout <E5a>/layout/synthseg --subjects 101107,102614 --out <dir> \
        --mesh 'ours final=<R>/final/{s}.surf' --mesh 'FreeSurfer label-only=<F>/meshes/fs_orig/{s}.surf'
.surf files are surface RAS (world - grid centre), as score_mesh_hcp.py --coords surf reads them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine
from scipy.ndimage import uniform_filter

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
from matplotlib.collections import LineCollection                        # noqa: E402
from matplotlib.lines import Line2D                                      # noqa: E402
from matplotlib.cm import ScalarMappable                                 # noqa: E402
from matplotlib.colors import Normalize                                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import score_mesh_hcp as H                                               # noqa: E402
from score_mesh import load_world                                        # noqa: E402
from evaluate_all import p2s_dist                                        # noqa: E402
from cleanup_field_render import VIEWS, surf_render                      # noqa: E402
from score_render import surf_render as flat_render                      # noqa: E402
from visualize_mesh import slice_segments                                # noqa: E402

COLS = ['#38bdf8', '#fb923c', '#f472b6', '#facc15']
ZOOM = 20


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--layout', required=True)
    ap.add_argument('--subjects', required=True, help='comma list or trio')
    ap.add_argument('--mesh', action='append', required=True, help="'label=pattern with {s}'")
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    lay, out = Path(a.layout).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    meshes = [(lab, str(Path(p).expanduser())) for lab, p in (x.split('=', 1) for x in a.mesh)]
    for s in (H.TRIO if a.subjects == 'trio' else a.subjects.split(',')):
        ref = H.hcp_ref(s)
        gw, gf, gn = H.hcp_white(s)
        M = []
        for lab, pat in meshes:
            w, f, n = load_world(pat, s, ref, 'surf', gw, gn)
            per = p2s_dist(w, f, gw, gf, n, gn)
            M.append((lab, w, f, n, np.concatenate([h[0] for h in per]),
                      np.concatenate([x for h in per for x in h])))

        # 3-D
        fig, axes = plt.subplots(len(M) + 1, 4, figsize=(18, 4.3 * (len(M) + 1)), layout='constrained')
        for r, (lab, w, f, n, m2g, both) in enumerate(M + [('reference (HCP FreeSurfer white)', gw, gf, gn, None, None)]):
            for c, (hemi, (vname, dv, right)) in enumerate([(h, vw) for h in ('lh', 'rh') for vw in VIEWS[h]]):
                sel = f[:, 0] < n if hemi == 'lh' else f[:, 0] >= n
                if m2g is None:
                    flat_render(axes[r, c], w, f[sel], np.array([0.78, 0.78, 0.78]), dv, right)
                else:
                    surf_render(axes[r, c], w, f[sel], m2g, dv, right)
                t = f'{lab} | {hemi} {vname}'
                if c == 0 and both is not None:
                    t += f'\nASSD {both.mean():.3f} | HD95 {np.percentile(both, 95):.3f} mm'
                axes[r, c].set_title(t, fontsize=9)
        fig.colorbar(ScalarMappable(Normalize(0, 3), 'magma'), ax=axes[:len(M)], fraction=0.02,
                     label='distance to reference white (mm)')
        fig.suptitle(f'HCP {s} | white surface | distance to the HCP reference', fontsize=12)
        fig.savefig(out / f'{s}_3d.png', dpi=80)
        plt.close(fig)

        # slices
        inv = np.linalg.inv(ref.affine)
        t1 = np.asarray(nib.load(str(lay / 'scans' / s / 'norm.nii.gz')).dataobj, np.float32)
        mask = np.asarray(np.load(lay / 'scans' / s / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0.5
        mc = np.round(np.argwhere(mask).mean(0)).astype(int)
        mc[0] += 25          # sagittal full slice through one hemisphere, not the midline
        hot = mc
        if M:                # densest spot of mesh-1 distance to the reference
            d = M[0][4]
            vox = np.clip(np.round(apply_affine(inv, M[0][1])).astype(int), 0, 255)
            g = np.zeros(t1.shape, np.float32)
            np.add.at(g, tuple(vox.T), d)
            hot = np.array(np.unravel_index(np.argmax(uniform_filter(g, 9)), g.shape))
        curves = [('reference', apply_affine(inv, gw), gf, '#4ade80', 1.6)] + \
                 [(lab, apply_affine(inv, w), f, COLS[i % 4], 1.0) for i, (lab, w, f, *_) in enumerate(M)]
        fig, axes = plt.subplots(3, 2, figsize=(14, 21), layout='constrained')
        for r, (axis, pname) in enumerate(((2, 'coronal'), (1, 'axial'), (0, 'sagittal'))):
            for c, (sl, zoom) in enumerate(((mc[axis], False), (hot[axis], True))):
                ax = axes[r, c]
                ax.imshow(np.take(t1, sl, axis=axis).T, cmap='gray', origin='upper' if axis == 2 else 'lower',
                          interpolation='nearest')
                ax.contour(np.take(mask, sl, axis=axis).T.astype(float), levels=[0.5], colors='0.6',
                           linewidths=0.5, origin='upper' if axis == 2 else 'lower')
                for lab, vox, ff, col, lw in curves:
                    seg = slice_segments(vox, ff, axis, sl + 0.0)
                    if len(seg):
                        ax.add_collection(LineCollection(seg, colors=col, linewidths=lw, label=lab))
                if zoom:
                    p = [k for k in range(3) if k != axis]
                    x, y = hot[p[0]], hot[p[1]]
                    ax.set_xlim(x - ZOOM, x + ZOOM)
                    ax.set_ylim((y + ZOOM, y - ZOOM) if axis == 2 else (y - ZOOM, y + ZOOM))
                ax.set_title(f'{pname} (array axis {axis}) slice {sl}'
                             + (f' | 40 mm zoom, largest {M[0][0]} error spot' if zoom else ''), fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
        axes[0, 0].legend(handles=[Line2D([], [], color=col, lw=2, label=lab) for lab, _, _, col, _ in curves],
                          loc='lower left', fontsize=9, framealpha=0.8)
        fig.suptitle(f'HCP {s} | contours on the T1 (grey line = input SynthSeg class 3 edge)', fontsize=12)
        fig.savefig(out / f'{s}_slices.png', dpi=80)
        plt.close(fig)
        print(f'[render] {s} done', flush=True)


if __name__ == '__main__':
    main()
