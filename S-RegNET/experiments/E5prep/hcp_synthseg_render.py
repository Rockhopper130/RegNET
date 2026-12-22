"""
Slice overlays for the HCP SynthSeg input maps (utils/hcp_synthseg_inputs.py):
SynthSeg-made map vs GT-in map, three views, one PNG per subject.

Rows: white class-3 outline (GT green, SynthSeg magenta) on the conformed T1;
      pial class-3 outline, same colours;
      white 5-class map from SynthSeg; white 5-class map from GT.
Columns: sagittal, axial, coronal through the class-3 centre. The grid is LIA:
array axis 0 = sagittal, 1 = axial, 2 = coronal.

Usage (cluster, CPU, from S-RegNET):
    python experiments/E5prep/hcp_synthseg_render.py --maps ~/shared_scratch/exp_20261216/E5prep/maps \
        --subjects 101107,102614,103212 --out ~/shared_scratch/exp_20261216/E5prep/render
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import nibabel as nib
import numpy as np

HCP = Path('~/shared_scratch/hcp_data').expanduser()
CMAP5 = ListedColormap(['black', '#d62728', '#2ca02c', '#f0f0f0', '#1f77b4'])
VIEWS = ('sagittal (axis 0)', 'axial (axis 1)', 'coronal (axis 2)')


def cut(vol, axis, i):
    """2-D slice shown with superior / anterior up."""
    s = np.take(vol, i, axis=axis)
    return {0: s, 1: np.flipud(s.T), 2: s.T}[axis]


def load(p):
    return np.asarray(nib.load(str(p)).dataobj)


def render(maps, sid, out):
    d = maps / sid
    t1 = load(d / 'T1_conf.nii.gz').astype(np.float32)
    ssw, gtw = load(d / 'synthseg_white.nii.gz'), load(d / 'gt_white.nii.gz')
    ssp, gtp = load(d / 'synthseg_pial.nii.gz'), load(HCP / sid / 'seg_pial.nii.gz')
    centre = np.argwhere(gtw == 3).mean(0).round().astype(int)
    vmax = np.percentile(t1[t1 > 0], 99.5)

    fig, ax = plt.subplots(4, 3, figsize=(13, 17))
    for j, axis in enumerate(range(3)):
        i = centre[axis]
        bg = cut(t1, axis, i)
        for r, (ss, gt, name) in enumerate([(ssw, gtw, 'white'), (ssp, gtp, 'pial')]):
            a = ax[r, j]
            a.imshow(bg, cmap='gray', vmin=0, vmax=vmax)
            a.contour(cut(gt, axis, i) == 3, levels=[0.5], colors='lime', linewidths=0.7)
            a.contour(cut(ss, axis, i) == 3, levels=[0.5], colors='magenta', linewidths=0.7)
            a.set_title(f'{name} class 3, {VIEWS[axis]} slice {i}\nGT green, SynthSeg magenta', fontsize=9)
        for r, (m, name) in enumerate([(ssw, 'SynthSeg'), (gtw, 'GT')], start=2):
            ax[r, j].imshow(cut(m, axis, i), cmap=CMAP5, vmin=0, vmax=4, interpolation='nearest')
            ax[r, j].set_title(f'white 5-class, {name}, {VIEWS[axis]} slice {i}\n'
                               'red cortex, green other, white class 3, blue CSF', fontsize=9)
    for a in ax.ravel():
        a.axis('off')
    fig.suptitle(f'HCP {sid}: SynthSeg input map vs GT-in map (conformed 256^3, 1 mm, LIA)')
    fig.tight_layout()
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{sid}_synthseg_vs_gt.png', dpi=110)
    plt.close(fig)
    print(out / f'{sid}_synthseg_vs_gt.png')


def main():
    ap = argparse.ArgumentParser(description='SynthSeg vs GT-in slice overlays for HCP')
    ap.add_argument('--maps', required=True)
    ap.add_argument('--subjects', required=True, help='comma list or a file with one id per line')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    p = Path(a.subjects)
    sids = p.read_text().split() if p.is_file() else [s for s in a.subjects.split(',') if s]
    for s in sids:
        render(Path(a.maps).expanduser(), s, Path(a.out).expanduser())


if __name__ == '__main__':
    main()
