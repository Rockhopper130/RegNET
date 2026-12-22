"""Q1 figures: where the badly shaped triangles are and where they come from.
Numbers in titles only. Reads experiments/Q1/q1_stages.py outputs (--stages); per subject into --out:
    <s>_3d_aspect.png   rows = stages, cols lh lateral/medial, rh lateral/medial;
                        colour = triangle aspect ratio (1 = equilateral), clipped at 6
    <s>_3d_source.png   final mesh and template, faces coloured by source of the bad
                        (aspect > 3) triangles: template already bad / made by the
                        field stretch / other; good faces grey
    <s>_closeup.png     25 mm patch around the densest bad cluster, triangle edges
                        drawn, colour = aspect, for template / net / symM50 / final
    <s>_slices.png      coronal (array axis 2) and axial (axis 1) slices of the input
                        SynthSeg class 3 with the final mesh cut coloured by aspect

    python experiments/Q1/q1_render.py --stages <Q1>/stages --out <Q1>/render --subjects trio
Other stage sets (--stage_list) and an alternative face file (--faces_npz with
verts_npz) render the Part B arms the same way.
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

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from score_mesh import DATA, TEMPLATE, SETS                              # noqa: E402

AMAX = 6.0
VIEWS = {'lh': [('lateral', (1, 0, 0), (0, -1, 0)), ('medial', (-1, 0, 0), (0, 1, 0))],
         'rh': [('lateral', (-1, 0, 0), (0, 1, 0)), ('medial', (1, 0, 0), (0, -1, 0))]}
SRC_COL = np.array([[0.78, 0.78, 0.78], [0.20, 0.45, 0.95], [0.90, 0.15, 0.15], [0.98, 0.65, 0.10]])
SRC_NAMES = ['aspect <= 3', 'bad, template already bad', 'bad, made by field stretch', 'bad, other']


def project(t, d, right):
    d, right = np.array(d, float), np.array(right, float)
    up = np.cross(right, d)
    return np.stack([t @ right, t @ up], axis=-1), d


def surf_render(ax, v, f, fcol, d, right):
    """Orthographic painter's-algorithm render: per-face RGB x Lambert shade."""
    t = v[f]
    xy, d = project(t, d, right)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.35 + 0.65 * np.abs(n @ d)
    order = np.argsort(-(t.mean(1) @ d))
    ax.add_collection(PolyCollection(xy[order], facecolors=(fcol * shade[:, None])[order],
                                     edgecolors='none', antialiased=False))
    ax.set_xlim(xy[..., 0].min(), xy[..., 0].max())
    ax.set_ylim(xy[..., 1].min(), xy[..., 1].max())
    ax.set_aspect('equal')
    ax.set_axis_off()


def aspect_rgb(a):
    return plt.get_cmap('viridis')(np.clip((a - 1) / (AMAX - 1), 0, 1))[:, :3]


def slice_segments_ids(vox, faces, axis, s):
    """visualize_mesh.slice_segments plus the face id of each segment."""
    p, q = [ax for ax in range(3) if ax != axis]
    d = vox[:, axis] - s
    xy = vox[:, [p, q]]
    df, pf = d[faces], xy[faces]
    pts, masks = [], []
    for i, j in [(0, 1), (1, 2), (2, 0)]:
        di, dj = df[:, i], df[:, j]
        masks.append((di > 0) != (dj > 0))
        denom = di - dj
        safe = np.abs(denom) > 1e-12
        t = np.where(safe, di / np.where(safe, denom, 1.0), 0.5)
        pts.append(pf[:, i, :] + t[:, None] * (pf[:, j, :] - pf[:, i, :]))
    P, Mk = np.stack(pts, axis=1), np.stack(masks, axis=1)
    sel = Mk.sum(1) == 2
    return P[sel][Mk[sel]].reshape(-1, 2, 2), np.flatnonzero(sel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--stage_list', default='template,net,symM50,cleanup')
    ap.add_argument('--final', default='cleanup')
    ap.add_argument('--faces_file', default=None, help='faces .npy (default: template faces)')
    ap.add_argument('--tag', default='')
    ap.add_argument('--n_lh', type=int, default=163842)
    a = ap.parse_args()
    sd_, out = Path(a.stages).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    f = np.load(a.faces_file) if a.faces_file else np.load(TEMPLATE)['faces'].astype(np.int64)
    stages = a.stage_list.split(',')
    for s in SETS.get(a.subjects) or a.subjects.split(','):
        V = np.load(sd_ / f'{s}_verts.npz')
        Fz = np.load(sd_ / f'{s}_faces.npz')
        asp = {st: Fz[f'{st}__aspect'] for st in stages}
        lhf = f[:, 0] < a.n_lh
        tag = f'{s}{a.tag}'

        # (a) aspect on every stage
        fig, axes = plt.subplots(len(stages), 4, figsize=(18, 3.6 * len(stages)), layout='constrained')
        for r, st in enumerate(stages):
            col = aspect_rgb(asp[st])
            for c, (hemi, (vn, dv, right)) in enumerate([(h, vw) for h in ('lh', 'rh') for vw in VIEWS[h]]):
                sel = lhf if hemi == 'lh' else ~lhf
                surf_render(axes[r, c], V[st].astype(np.float64), f[sel], col[sel], dv, right)
                axes[r, c].set_title(f'{st} | {hemi} {vn} | aspect p99 {np.percentile(asp[st], 99):.2f}, '
                                     f'>3: {100 * (asp[st] > 3).mean():.2f} %', fontsize=9)
        fig.colorbar(ScalarMappable(Normalize(1, AMAX), 'viridis'), ax=axes, fraction=0.015,
                     label='triangle aspect ratio (1 = equilateral)')
        fig.suptitle(f'{s} | triangle shape by stage', fontsize=12)
        fig.savefig(out / f'{tag}_3d_aspect.png', dpi=90)
        plt.close(fig)

        # (b) source of the bad faces
        fin = a.final
        ta, fa, st_ = Fz['template__aspect'], Fz[f'{fin}__aspect'], Fz[f'{fin}__stretch']
        src = np.zeros(len(f), int)
        bad = fa > 3
        src[bad & (ta > 3)] = 1
        src[bad & (ta <= 2) & (st_ > 2)] = 2
        src[bad & (src == 0)] = 3
        fig, axes = plt.subplots(2, 4, figsize=(18, 8), layout='constrained')
        for r, st in enumerate((fin, 'template')):
            for c, (hemi, (vn, dv, right)) in enumerate([(h, vw) for h in ('lh', 'rh') for vw in VIEWS[h]]):
                sel = lhf if hemi == 'lh' else ~lhf
                surf_render(axes[r, c], V[st].astype(np.float64), f[sel], SRC_COL[src[sel]], dv, right)
                axes[r, c].set_title(f'drawn on {st} | {hemi} {vn}', fontsize=9)
        shares = [100 * (src == k).sum() / max(bad.sum(), 1) for k in (1, 2, 3)]
        handles = [plt.Line2D([], [], marker='s', ls='', color=SRC_COL[k], ms=10,
                              label=SRC_NAMES[k] + (f' ({shares[k - 1]:.0f} % of bad)' if k else ''))
                   for k in range(4)]
        fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=10)
        fig.suptitle(f'{s} | {fin}: {bad.sum():,} faces with aspect > 3 ({100 * bad.mean():.2f} %)', fontsize=12)
        fig.savefig(out / f'{tag}_3d_source.png', dpi=90)
        plt.close(fig)

        # (c) close-up on the densest bad cluster of the final mesh
        wf = V[fin].astype(np.float64)
        cen_f = wf[f].mean(1)
        bi = np.flatnonzero(bad)
        if len(bi):
            cnt = np.array([len(x) for x in cKDTree(cen_f[bi]).query_ball_point(cen_f[bi], r=4.0)])
            k0 = bi[int(np.argmax(cnt))]
            patch = np.flatnonzero(np.linalg.norm(cen_f - cen_f[k0], axis=1) < 12.5)
            fig, axes = plt.subplots(1, len(stages), figsize=(5.2 * len(stages), 5.4), layout='constrained')
            for ax, st in zip(axes, stages):
                t = V[st].astype(np.float64)[f[patch]]
                c0 = t.reshape(-1, 3).mean(0)
                _, _, vt = np.linalg.svd(t.reshape(-1, 3) - c0, full_matrices=False)
                xy = np.stack([(t - c0) @ vt[0], (t - c0) @ vt[1]], -1)
                ax.add_collection(PolyCollection(xy, facecolors=aspect_rgb(asp[st][patch]),
                                                 edgecolors='k', linewidths=0.25))
                ax.set_xlim(xy[..., 0].min(), xy[..., 0].max()); ax.set_ylim(xy[..., 1].min(), xy[..., 1].max())
                ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f'{st} | patch aspect p99 {np.percentile(asp[st][patch], 99):.2f}', fontsize=10)
            fig.colorbar(ScalarMappable(Normalize(1, AMAX), 'viridis'), ax=axes, fraction=0.02, label='aspect')
            fig.suptitle(f'{s} | same {len(patch):,} triangles at every stage (25 mm patch, densest '
                         f'bad cluster of {fin}; flattened by PCA, so curved parts look squeezed)', fontsize=11)
            fig.savefig(out / f'{tag}_closeup.png', dpi=110)
            plt.close(fig)

        # (d) slice overlays: final mesh cut coloured by aspect, on the input class 3
        sdir = DATA / 'scans' / s
        ref = nib.load(str(sdir / 'seg4_white.nii.gz'))
        inv = np.linalg.inv(ref.affine)
        mask = np.asarray(np.load(sdir / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0.5
        cen = np.round(np.argwhere(mask).mean(0)).astype(int)
        fv = np.round(apply_affine(inv, cen_f[k0])).astype(int) if len(bi) else cen
        vox = apply_affine(inv, wf)
        fig, axes = plt.subplots(2, 2, figsize=(16, 16), layout='constrained')
        for r, axis in enumerate((2, 1)):
            for c, (sl, zoom) in enumerate(((cen[axis], False), (fv[axis], True))):
                ax = axes[r, c]
                ax.imshow(np.take(mask, sl, axis=axis).T, cmap='gray', vmin=0, vmax=2.5,
                          interpolation='nearest', origin='upper' if axis == 2 else 'lower')
                seg, fid = slice_segments_ids(vox, f, axis, sl)
                ax.add_collection(LineCollection(seg, colors=aspect_rgb(fa[fid]), linewidths=1.6 if zoom else 0.9))
                if zoom:
                    p = [k for k in range(3) if k != axis]
                    x, y = fv[p[0]], fv[p[1]]
                    ax.set_xlim(x - 20, x + 20)
                    ax.set_ylim((y + 20, y - 20) if axis == 2 else (y - 20, y + 20))
                ax.set_title(f"{'coronal' if axis == 2 else 'axial'} (array axis {axis}) slice {sl}"
                             + (' | 40 mm zoom on densest bad cluster' if zoom else ''), fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(ScalarMappable(Normalize(1, AMAX), 'viridis'), ax=axes, fraction=0.02,
                     label=f'{fin} triangle aspect where the mesh cuts the slice')
        fig.suptitle(f'{s} | input SynthSeg class 3 (grey) | {fin} mesh cut', fontsize=12)
        fig.savefig(out / f'{tag}_slices.png', dpi=80)
        plt.close(fig)
        print('[render]', tag, flush=True)


if __name__ == '__main__':
    main()
