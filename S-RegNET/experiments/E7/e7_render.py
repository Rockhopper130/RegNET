"""E7 figures for the trio. Numbers in titles only.

Into <out>/:
    <s>_3d.png      row 1: E7 fast mesh (before clean-up), crossing faces red (exact test,
                    <scores>/fast_files/si) with red dots on top; row 2: E7 final mesh
                    (field + repair), colour = distance to the TopoFit reference 0-3 mm;
                    row 3: fast-mesh close-ups of the 4 densest crossing spots
    <s>_slices.png  coronal (array axis 2), axial (axis 1), sagittal (axis 0) slices of the
                    input class 3: reference green, fast yellow, final blue, fast crossing
                    faces thick red; full slice + 40 mm zoom on the densest crossing spot
    <s>_detJ.png    det J of the back-map on three planes through the densest spot of the E7
                    1 mm check flags: row 1 E6 deployed chain (val83 refinement + E1f) and
                    row 2 E7 chain, exact det J (autograd, utils/e7_exactdet.make_phi) at voxel
                    centres, log10, det <= 0 green; row 3 the E7 cells that the straight-edge
                    1 mm 8-corner check flags (<chain>/ours_wayA_e7/<s>_detJ_cellmin.npy)

    python experiments/E7/e7_render.py --run R --scores <dir> --chain R/chain --out <dir>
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
from matplotlib.cm import ScalarMappable                                 # noqa: E402
from matplotlib.colors import Normalize                                  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from e0b_render import shaded, spots, COL, ZOOM, CLOSE                   # noqa: E402
from e0b_render import p2s_dist, load_subject_white, norm_to_world, slice_segments, DATA, TRIO  # noqa: E402
from cleanup_field_render import VIEWS, N_LH, surf_render                # noqa: E402
import torch                                                             # noqa: E402
import e6_chain as E                                                     # noqa: E402
from e7_exactdet import make_phi                                         # noqa: E402

E6V83 = E.V83                                                            # deployed val83_com fields

COL = {**COL, 'fast': COL['raw']}


def main():
    ap = argparse.ArgumentParser()
    for k in ('run', 'scores', 'chain', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--subjects', default='trio')
    a = ap.parse_args()
    R, out = Path(a.run).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    for s in (TRIO if a.subjects == 'trio' else a.subjects.split(',')):
        sd = DATA / 'scans' / s
        ref = nib.load(str(sd / 'seg4_white.nii.gz'))
        cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
        gv, gf, gn = load_subject_white(sd, ref)
        gw = norm_to_world(gv, ref)
        M = {}
        for name, sub in (('fast', 'fast'), ('final', 'final')):
            v, f = nib.freesurfer.read_geometry(str(R / sub / f'{s}.surf'))
            M[name] = (v.astype(np.float64) + cras, f.astype(np.int64))
        wr, f = M['fast']
        pairs = np.load(Path(a.scores).expanduser() / 'fast_files' / 'si' / f'{s}.npy')
        red = np.zeros(len(f), bool)
        if pairs.size:
            red[np.unique(pairs)] = True
        sp = spots(wr[f[red]].mean(1), 3.0, 4, 10.0)

        # (a) 3-D
        per = p2s_dist(M['final'][0], M['final'][1], gw, gf, N_LH, gn)
        m2g = np.concatenate([h[0] for h in per])
        both = np.concatenate([x for h in per for x in h])
        fig, axes = plt.subplots(3, 4, figsize=(18, 13), layout='constrained')
        for c, (hemi, (vname, dv, right)) in enumerate([(h, vw) for h in ('lh', 'rh') for vw in VIEWS[h]]):
            sel = f[:, 0] < N_LH if hemi == 'lh' else f[:, 0] >= N_LH
            shaded(axes[0, c], wr, f[sel], red[sel], dv, right)
            rc = wr[f[sel & red]].mean(1)
            if len(rc):
                axes[0, c].scatter(rc @ np.array(right, float), rc @ np.cross(right, dv), s=6, c='red', lw=0)
            axes[0, c].set_title(f'fast | {hemi} {vname} | red = crossing faces, drawn on top', fontsize=9)
            surf_render(axes[1, c], M['final'][0], M['final'][1][sel], m2g, dv, right)
            axes[1, c].set_title(f'final (field + repair) | {hemi} {vname}', fontsize=10)
        axes[0, 0].set_title(axes[0, 0].get_title() + f'\ncrossing faces {red.sum()} ({100 * red.mean():.4f} %)',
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
            ax.set_title(f'fast close-up {c + 1}: {cnt} crossing faces within 3 mm\n(red on top, 12 mm wide)',
                         fontsize=9)
        fig.colorbar(ScalarMappable(Normalize(0, 3), 'magma'), ax=axes[1], fraction=0.02,
                     label='final: distance to reference white (mm)')
        fig.suptitle(f'{s} | E7 fold-free pipeline | fast mesh crossing faces red', fontsize=12)
        fig.savefig(out / f'{s}_3d.png', dpi=90)
        plt.close(fig)

        # (b) slices
        inv = np.linalg.inv(ref.affine)
        mask = np.asarray(np.load(sd / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0.5
        mc = np.round(np.argwhere(mask).mean(0)).astype(int)
        fv = np.round(apply_affine(inv, sp[0][0])).astype(int) if sp else mc
        curves = [('reference', apply_affine(inv, gw), gf)] + [(k, apply_affine(inv, m[0]), m[1]) for k, m in M.items()]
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
                        ax.add_collection(LineCollection(seg, colors=COL[name], linewidths=1.0, label=name))
                if red.any():
                    seg = slice_segments(vraw, f[red], axis, sl)
                    if len(seg):
                        ax.add_collection(LineCollection(seg, colors='red', linewidths=3.0,
                                                         label='fast crossing faces'))
                if zoom:
                    p = [k for k in range(3) if k != axis]
                    x, y = fv[p[0]], fv[p[1]]
                    ax.set_xlim(x - ZOOM, x + ZOOM)
                    ax.set_ylim((y + ZOOM, y - ZOOM) if axis == 2 else (y - ZOOM, y + ZOOM))
                ax.set_title(f'{pname} (array axis {axis}) slice {sl}'
                             + (' | 40 mm zoom, densest crossing spot' if zoom else ''), fontsize=10)
                ax.set_xticks([]); ax.set_yticks([])
        axes[0, 1].legend(loc='lower right', fontsize=9)
        fig.suptitle(f'{s} | E7 | input SynthSeg class 3 (grey)', fontsize=12)
        fig.savefig(out / f'{s}_slices.png', dpi=80)
        plt.close(fig)

        # (c) det J of the back-map: exact (autograd) for E6 and E7, and E7's 1 mm 8-corner check
        d7 = np.load(Path(a.chain).expanduser() / 'ours_wayA_e7' / f'{s}_detJ_cellmin.npy')
        brain = np.asarray(nib.load(str(DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s /
                                        'norm_synthseg.nii.gz')).dataobj) > 0
        f7 = (d7 <= 0) & brain
        sp = E.Space(nib.load(str(DATA / 'scans' / E.TEMPLATE / 'seg35.nii.gz')))
        phis = []
        for v83, method in ((E6V83, 'ours_wayA_e1f'), (R, 'ours_wayA_e7')):
            E.V83 = v83
            phis.append(make_phi(E.Ours(s, method, sp), sp))
        hp = np.unravel_index(np.argmax(uniform_filter(f7.astype(np.float32), 9)), d7.shape)
        cm = plt.get_cmap('RdBu_r').copy()
        cm.set_under('lime')
        cm.set_bad('black')
        fig, axes = plt.subplots(3, 3, figsize=(16, 16), layout='constrained')
        for c, (axis, pname) in enumerate(((0, 'sagittal'), (1, 'axial'), (2, 'coronal'))):
            q = [k for k in range(3) if k != axis]
            g = np.stack(np.meshgrid(np.arange(256), np.arange(256), indexing='ij'), -1).reshape(-1, 2)
            ijk = np.zeros((len(g), 3))
            ijk[:, axis], ijk[:, q[0]], ijk[:, q[1]] = hp[axis] + 0.5, g[:, 0] + 0.5, g[:, 1] + 0.5
            bm = np.take(brain, hp[axis], axis=axis)
            for r, (name, phi) in enumerate((('E6 back-map (deployed refinement + E1f), exact det J', phis[0]),
                                            ('E7 back-map, exact det J', phis[1]))):
                x = torch.from_numpy(ijk).requires_grad_(True)
                t = phi(x)
                J = torch.stack([torch.autograd.grad(t[:, k].sum(), x, retain_graph=k < 2)[0] for k in range(3)], 1)
                det = torch.linalg.det(J).detach().numpy().reshape(256, 256)
                lg = np.where(det > 0, np.clip(np.log10(np.maximum(det, 1e-6)), -0.999, 1.0), -10.0)
                lg[~bm] = np.nan
                im = axes[r, c].imshow(lg.T, cmap=cm, vmin=-1.0, vmax=1.0, origin='lower', interpolation='nearest')
                axes[r, c].set_title(f'{name}\n{pname} (array axis {axis}) slice {hp[axis]} | '
                                     f'brain points with det J <= 0 here: {int(((det <= 0) & bm).sum())}', fontsize=9)
            img = np.where(np.take(d7, hp[axis], axis=axis) > 0, 1.0, 0.0)
            img[~bm] = np.nan
            axes[2, c].imshow(img.T, cmap='RdBu_r', vmin=-1, vmax=1.5, origin='lower', interpolation='nearest')
            axes[2, c].contour(np.take(f7, hp[axis], axis=axis).T.astype(float), levels=[0.5], colors='lime',
                               linewidths=0.8)
            axes[2, c].set_title(f'E7 back-map, straight-edge 1 mm 8-corner check (E6 method)\n'
                                 f'cells it flags (green outline) here: {int(np.take(f7, hp[axis], axis=axis).sum())}',
                                 fontsize=9)
        for ax in axes.ravel():
            ax.set_xticks([]); ax.set_yticks([])
        fig.colorbar(im, ax=axes[:2], fraction=0.02, label='log10 det J, clipped to [-1, 1] (green = det J <= 0 only, black = outside brain)')
        fig.suptitle(f'{s} | back-map det J through the densest spot of 1 mm check flags | 1 mm check flags '
                     f'{int(f7.sum())} brain cells ({100 * f7.sum() / brain.sum():.3f} %)', fontsize=12)
        fig.savefig(out / f'{s}_detJ.png', dpi=80)
        plt.close(fig)
        print(f'[render] {s} done', flush=True)


if __name__ == '__main__':
    main()
