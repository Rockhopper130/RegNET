"""E6 figures for the trio (numbers in titles only). Into --out:
    <s>_aseg.png      rows: subject SynthSeg, then the template label map warped by each
                      method; columns: sagittal (array axis 0), axial (1), coronal (2)
                      through the brain centre; FreeSurfer LUT colours
    <s>_aseg_diff.png same slices; grey = brain, red = warped label differs from SynthSeg
    <s>_detJ.png      log10 of the smallest one-sided corner det J of each 1 mm cell of the
                      composed pull map; black = folded cell (det <= 0)
    <s>_parcel.png    3-D: subject TopoFit white surface with its own aparc labels; the
                      main-row mesh (Way A + repair) with the template's labels carried
                      over by vertex index; and the same mesh with mismatches red
                      (fwd direction: each mesh vertex vs the nearest subject vertex)
Reads the saved maps of utils/e6_chain.py (--chain) and meshes of utils/e6_parcel.py.

    python experiments/E6/e6_render.py --chain <E6>/chain --out <E6>/render
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse              # noqa: E402
import sys                   # noqa: E402
from pathlib import Path     # noqa: E402

import numpy as np           # noqa: E402
import nibabel as nib        # noqa: E402
from nibabel.freesurfer.io import read_geometry, read_annot   # noqa: E402
from scipy.spatial import cKDTree   # noqa: E402

import matplotlib            # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                    # noqa: E402
from matplotlib.collections import PolyCollection                  # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from visualize_mesh import load_subject_white, norm_to_world       # noqa: E402
from e6_chain import DATA, TRIO, BASE, Space                              # noqa: E402
from e6_parcel import FSAVG, LAB, ARM_PATH                         # noqa: E402

LUTF = Path('~/shared_scratch/tools/freesurfer/freesurfer/FreeSurferColorLUT.txt').expanduser()
METHODS = [('ours_wayA', 'ours full chain (with Way A)'), ('ours_refined', 'ours without Way A'),
           ('ants', 'ANTs SyN'), ('synthmorph', 'SynthMorph')]
PLANES = ['sagittal (axis 0)', 'axial (axis 1)', 'coronal (axis 2)']
VIEWS = [('lh lateral', 0, (1, 0, 0), (0, -1, 0)), ('rh lateral', 1, (-1, 0, 0), (0, 1, 0))]


def fs_lut():
    lut = np.zeros((256, 3))
    for line in LUTF.read_text().splitlines():
        p = line.split()
        if len(p) >= 5 and p[0].isdigit() and int(p[0]) < 256:
            lut[int(p[0])] = [int(x) / 255 for x in p[2:5]]
    return lut


def slices(vol, c):
    return [vol[c[0]], vol[:, c[1]], vol[:, :, c[2]]]


def show(ax, img, title):
    ax.imshow(img, interpolation='nearest')
    ax.set_title(title, fontsize=7)
    ax.set_axis_off()


def surf(ax, v, f, fcol, d, right):
    d, right = np.array(d, float), np.array(right, float)
    up = np.cross(right, d)
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    shade = 0.35 + 0.65 * np.abs(n @ d)
    order = np.argsort(-(t.mean(1) @ d))
    xy = np.stack([t @ right, t @ up], -1)[order]
    ax.add_collection(PolyCollection(xy, facecolors=fcol[order] * shade[order, None],
                                     edgecolors='none', antialiased=False))
    ax.set_xlim(xy[..., 0].min(), xy[..., 0].max())
    ax.set_ylim(xy[..., 1].min(), xy[..., 1].max())
    ax.set_aspect('equal')
    ax.set_axis_off()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chain', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', default=','.join(TRIO))
    a = ap.parse_args()
    ch, out = Path(a.chain).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    lut = fs_lut()
    ctab = []
    for h in ('lh', 'rh'):
        _, ct, _ = read_annot(str(FSAVG / f'{h}.aparc.annot'))
        ctab.append(ct[:, :3] / 255.0)
    pcol = lambda lab: np.where(lab[:, None] >= 0, ctab[0][np.maximum(lab, 0)], 0.6)   # noqa: E731
    for s in a.subjects.split(','):
        syn_img = nib.load(str(DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s / 'norm_synthseg.nii.gz'))
        syn = np.asarray(syn_img.dataobj).astype(np.int64)
        c = np.round(np.argwhere(syn > 0).mean(0)).astype(int)
        ms = [(m, t) for m, t in METHODS if (ch / m / f'{s}_warped_fs.nii.gz').is_file()]
        warped = {m: np.asarray(nib.load(str(ch / m / f'{s}_warped_fs.nii.gz')).dataobj).astype(np.int64)
                  for m, _ in ms}
        for kind in ('aseg', 'aseg_diff'):
            fig, axs = plt.subplots(len(ms) + 1, 3, figsize=(9, 3 * (len(ms) + 1)))
            for r, (name, vol) in enumerate([('subject SynthSeg', syn)] + [(t, warped[m]) for m, t in ms]):
                for k, sl in enumerate(slices(vol, c)):
                    if kind == 'aseg':
                        img = lut[np.clip(sl, 0, 255)]
                    else:
                        ref = slices(syn, c)[k]
                        img = np.ones(sl.shape + (3,))
                        img[(ref > 0) | (sl > 0)] = 0.75
                        img[(sl != ref)] = [0.85, 0.1, 0.1]
                        img[(sl == 0) & (ref == 0)] = 1.0
                    show(axs[r, k], img, f'{name}\n{PLANES[k]}')
            fig.suptitle(f'{s}: {"template label map warped to the subject" if kind == "aseg" else "red = label differs from SynthSeg"}',
                         fontsize=9)
            fig.tight_layout()
            fig.savefig(out / f'{s}_{kind}.png', dpi=130)
            plt.close(fig)
        dms = [(m, t) for m, t in [('ours_network', 'ours: network')] + METHODS
               if (ch / m / f'{s}_detJ_cellmin.npy').is_file()]
        fig, axs = plt.subplots(len(dms), 3, figsize=(9, 3 * len(dms)), squeeze=False)
        for r, (m, t) in enumerate(dms):
            d = np.load(ch / m / f'{s}_detJ_cellmin.npy')
            for k, sl in enumerate(slices(d, c)):
                img = plt.get_cmap('coolwarm')((np.log10(np.clip(sl, 1e-3, None)) + 1) / 2)[..., :3]
                img[np.isnan(sl)] = 1.0
                img[sl <= 0] = 0.0
                show(axs[r, k], img, f'{t}: {100 * np.mean(d[np.isfinite(d)] <= 0):.2f} % of box cells folded\n{PLANES[k]}')
        fig.suptitle(f'{s}: log10 smallest corner det J per cell (blue < 1 < red, range 0.1 to 10); black = folded',
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f'{s}_detJ.png', dpi=130)
        plt.close(fig)
        # parcel 3-D
        sd = DATA / 'scans' / s
        ref = nib.load(str(sd / 'seg4_white.nii.gz'))
        sp = Space(ref)
        gv, gf, n_lh = load_subject_white(sd, ref)
        G = norm_to_world(gv, ref)
        rows = [('subject TopoFit white, its own labels', G, gf, pcol(LAB))]
        for name, path in (('ours main row (Way A + repair)', ARM_PATH['wayA_repair'](s)),
                           ('ANTs SyN push', BASE / 'ants' / f'{s}.surf')):
            if not Path(path).is_file():
                continue
            W, f = read_geometry(str(path))
            W = W.astype(np.float64) + sp.cras
            true = np.empty(len(W), np.int64)
            for w0, w1 in ((0, n_lh), (n_lh, len(W))):
                true[w0:w1] = LAB[w0:w1][cKDTree(G[w0:w1]).query(W[w0:w1])[1]]
            mis = np.where(((LAB >= 0) | (true >= 0)) & (LAB != true), 1, 0)
            rows += [(f'{name}, template labels', W, f, pcol(LAB)),
                     (f'{name}: mismatch red ({100 * mis[(LAB >= 0) | (true >= 0)].mean():.1f} %)', W, f,
                      np.where(mis[:, None] == 1, [[0.85, 0.1, 0.1]], [[0.8, 0.8, 0.8]]))]
        fig, axs = plt.subplots(len(rows), 2, figsize=(9, 3.4 * len(rows)))
        for r, (title, v, ff, col) in enumerate(rows):
            for k, (vn, hemi, dvec, right) in enumerate(VIEWS):
                sel = (ff < n_lh).all(1) if hemi == 0 else (ff >= n_lh).all(1)
                fc = col[ff[sel]].mean(1)
                surf(axs[r, k], v, ff[sel], fc, dvec, right)
                axs[r, k].set_title(f'{title}\n{vn}', fontsize=8)
        fig.suptitle(f'{s}: parcel transfer (Desikan-Killiany)', fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f'{s}_parcel.png', dpi=130)
        plt.close(fig)
        print('[render]', s, flush=True)


if __name__ == '__main__':
    main()
