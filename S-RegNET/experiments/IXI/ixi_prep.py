"""
IXI T1 / T2 / PD inputs for the white pipeline (plan experiment E7, "IXI").

Steps (run from S-RegNET, CPU, NumPy/SciPy/nibabel/matplotlib only):

    select  subjects with T1, T1 SynthSeg, T2 and PD: the 10 of the October
            ixi_infer n=10 run first, then extra ones spread over the 3 sites
    build   per subject one conformed grid (256^3 1 mm LIA, brain centre of mass
            on the template's, made from the T1 SynthSeg exactly as the ixi
            branch's convert_ixi_synthseg.py does) and on it, per modality m,
            <root>/scans_<m>/<s>/{norm_synthseg.nii.gz, synthseg_white_onehot_v1.npy,
            t1.nii.gz}. T2/PD labels come in already rigidly moved onto the T1
            SynthSeg grid (ANTs, nearest neighbour; code/run_reg.sh).
    dice    per-class Dice of T2 and PD vs T1 on the conformed grid, plus the
            rebuilt T1 vs ixi_infer/scans for the subjects in both -> dice.csv
    render  3 slices per subject: T1 / T2 / PD class-3 outlines on the T1, and
            the moved T2 and PD scans with the T1 outline (registration check)

    python experiments/IXI/ixi_prep.py select --root ~/shared_scratch/exp_20261216/IXI
    python experiments/IXI/ixi_prep.py build  --root ~/shared_scratch/exp_20261216/IXI
    python experiments/IXI/ixi_prep.py dice   --root ~/shared_scratch/exp_20261216/IXI
    python experiments/IXI/ixi_prep.py render --root ~/shared_scratch/exp_20261216/IXI \\
        --subjects IXI002-Guys-0828,IXI012-HH-1211,IXI035-IOP-0873
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from label_mapping import remap_to_5class

SIZE = 256
CONFORMED = np.array([[-1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)
TEMPLATE_INPUT = ('/shared/scratch/0/home/v_nishchay_nilabh/oasis_data/scans/'
                  'OASIS_OAS1_0406_MR1/synthseg_white_onehot_v1.npy')
HOME = Path('~/shared_scratch').expanduser()
T1_DIR = HOME / 'IXI-T1'
T1_SS_DIR = HOME / 'IXI-T1_synthseg_shared'
INFER_SCANS = HOME / 'ixi_infer/scans'
MODS = ('t1', 't2', 'pd')
SITES = ('Guys', 'HH', 'IOP')
N_PICK = 20


def subjects(root):
    return (root / 'subjects.txt').read_text().split()


def t1_labels_path(root, s, arm='v1'):
    """Existing IXI T1 SynthSeg (made with --v1), else one from this run."""
    p = T1_SS_DIR / f'{s}-T1_synthseg.nii.gz'
    return p if arm == 'v1' and p.exists() else root / f'synthseg/{arm}/T1/{s}-T1_synthseg.nii.gz'


def labels_path(root, s, m, arm):
    return (t1_labels_path(root, s, arm) if m == 't1'
            else root / 'reg' / s / f'{m.upper()}_synthseg_{arm}_on_t1.nii.gz')


def scans_dir(root, m, arm='v1'):
    return root / (f'scans_{m}' if arm == 'v1' else f'scans_{m}_{arm}')


def brain_com(mask):
    return np.argwhere(mask).mean(0)


def resample(img, affine, order, shape=(SIZE,) * 3):
    """img onto the grid of `affine` / `shape` through world space."""
    vox_map = np.linalg.inv(img.affine) @ affine
    ijk = np.indices(shape, dtype=np.float32).reshape(3, -1)
    src = vox_map[:3, :3] @ ijk + vox_map[:3, 3:]
    out = map_coordinates(np.asarray(img.dataobj, dtype=np.float32 if order else None),
                          src, order=order, mode='constant')
    return out.reshape(shape)


def one_hot(classes):
    return np.stack([(classes == c) for c in range(5)]).astype(np.uint8)


def cmd_select(args):
    root = args.root
    names = lambda f: {l.split('/')[-1].rsplit('-', 1)[0] for l in f.read_text().split()
                       if l.endswith('.nii.gz')}
    t2, pd = names(root / 'raw/IXI-T2_list.txt'), names(root / 'raw/IXI-PD_list.txt')
    t1 = {p.name[:-len('-T1.nii.gz')] for p in T1_DIR.glob('*-T1.nii.gz')}
    t1ss = {p.name[:-len('-T1_synthseg.nii.gz')] for p in T1_SS_DIR.glob('*-T1_synthseg.nii.gz')}
    full = t1 & t2 & pd
    print(f'T1 {len(t1)}, T1 SynthSeg {len(t1ss)}, T2 {len(t2)}, PD {len(pd)}, '
          f'T1+T2+PD {len(full)}, also T1 SynthSeg {len(full & t1ss)}')
    first = [s for s in (INFER_SCANS / 'subjects.txt').read_text().split() if s in full]
    print(f'ixi_infer subjects with all three: {len(first)} of 10 {first}')
    pool = sorted((full & t1ss) - set(first))
    picked = list(first)
    rng = np.random.default_rng(args.seed)
    per_site = {site: [s for s in pool if s.split('-')[1] == site] for site in SITES}
    for site in per_site:
        rng.shuffle(per_site[site])
    while len(picked) < N_PICK:  # round robin over the sites, fewest picked first
        site = min(SITES, key=lambda x: (sum(s.split('-')[1] == x for s in picked), SITES.index(x)))
        picked.append(per_site[site].pop())
    (root / 'subjects.txt').write_text('\n'.join(picked) + '\n')
    for site in SITES:
        print(site, sum(s.split('-')[1] == site for s in picked))
    print('\n'.join(picked))


def cmd_build(args):
    root = args.root
    com_tpl = brain_com(np.load(TEMPLATE_INPUT).argmax(0) > 0)
    for s in subjects(root):
        ss = nib.load(t1_labels_path(root, s))
        lab = np.asarray(ss.dataobj).astype(np.int64)
        com_w = ss.affine[:3, :3] @ brain_com(remap_to_5class(lab) > 0) + ss.affine[:3, 3]
        affine = np.eye(4)
        affine[:3, :3] = CONFORMED
        affine[:3, 3] = com_w - CONFORMED @ com_tpl
        t1_out = root / 'scans_t1' / s / 't1.nii.gz'
        for m in MODS:
            img = nib.load(labels_path(root, s, m, args.arm))
            assert np.allclose(img.affine, ss.affine, atol=1e-4) and img.shape == ss.shape, (s, m)
            conf = resample(img, affine, 0).astype(np.int32)
            d = scans_dir(root, m, args.arm) / s
            d.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(conf, affine), d / 'norm_synthseg.nii.gz')
            np.save(d / 'synthseg_white_onehot_v1.npy', one_hot(remap_to_5class(conf)))
            if m == 't1' and args.arm == 'v1':
                t1 = nib.load(T1_DIR / f'{s}-T1.nii.gz')
                nib.save(nib.Nifti1Image(resample(t1, affine, 1), affine), t1_out)
            elif not (d / 't1.nii.gz').exists():
                (d / 't1.nii.gz').symlink_to(t1_out)
        print(f'[ixi] {s}: built t1/t2/pd ({args.arm}), brain com world {np.round(com_w, 1)}', flush=True)


def dice(a, b):
    return 2.0 * np.logical_and(a, b).sum() / max(a.sum() + b.sum(), 1)


def cmd_dice(args):
    root = args.root
    rows = []
    for s in subjects(root):
        cls = {m: np.load(scans_dir(root, m, args.arm) / s / 'synthseg_white_onehot_v1.npy').argmax(0)
               for m in MODS}
        row = {'subject': s, 'site': s.split('-')[1]}
        for m in ('t2', 'pd'):
            for c in range(1, 5):
                row[f'{m}_vs_t1_c{c}'] = dice(cls[m] == c, cls['t1'] == c)
            row[f'{m}_c3_ml'] = int((cls[m] == 3).sum()) / 1000
        row['t1_c3_ml'] = int((cls['t1'] == 3).sum()) / 1000
        if args.arm == 'v1':  # rebuilt T1 vs the October ixi_infer input, where it exists
            old = INFER_SCANS / s / 'synthseg_white_onehot_v1.npy'
            row['t1_vs_ixi_infer_diff_vox'] = (int((np.load(old).argmax(0) != cls['t1']).sum())
                                              if old.exists() else '')
        else:
            v1 = np.load(scans_dir(root, 't1') / s / 'synthseg_white_onehot_v1.npy').argmax(0)
            row['t1_vs_t1v1_c3'] = dice(v1 == 3, cls['t1'] == 3)
        rows.append(row)
        print(' '.join(f'{k}={v:.3f}' if isinstance(v, float) else f'{k}={v}'
                       for k, v in row.items()), flush=True)
    keys = list(rows[0])
    mean = {'subject': 'MEAN', 'site': ''}
    for k in keys[2:]:
        vals = [r[k] for r in rows if r[k] != '']
        mean[k] = float(np.mean(vals)) if vals else ''
    with open(root / f'dice_{args.arm}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows + [mean]:
            w.writerow({k: f'{v:.4f}' if isinstance(v, float) else v for k, v in r.items()})
    print('MEAN ' + ' '.join(f'{k}={v:.4f}' for k, v in mean.items() if isinstance(v, float)))


def cmd_render(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    root = args.root
    out = root / 'render'
    out.mkdir(exist_ok=True)
    colours = {'t1': 'red', 't2': 'cyan', 'pd': 'yellow'}
    views = ('sagittal', 'axial', 'coronal')  # LIA: axis 0, 1, 2

    def cut(vol, a, i):
        sl = np.take(vol, i, axis=a)
        return sl.T if a else sl  # rows: inferior-down for sag/cor, anterior for axial

    for s in args.subjects.split(','):
        t1img = nib.load(root / 'scans_t1' / s / 't1.nii.gz')
        t1, aff = t1img.get_fdata(), t1img.affine
        cls = {m: np.load(root / f'scans_{m}' / s / 'synthseg_white_onehot_v1.npy').argmax(0)
               for m in MODS}
        moved = {m: resample(nib.load(root / 'reg' / s / f'{m.upper()}_to_T1_Warped.nii.gz'), aff, 1)
                 for m in ('t2', 'pd')}
        mask = cls['t1'] == 3
        centre = np.round(brain_com(mask)).astype(int)
        rows = [('T1 scan, class 3 outline: T1 red, T2 cyan, PD yellow', t1, MODS),
                ('T2 moved to T1 (rigid), T1 class 3 outline', moved['t2'], ('t1',)),
                ('PD moved to T1 (rigid), T1 class 3 outline', moved['pd'], ('t1',))]
        fig, axes = plt.subplots(3, 3, figsize=(15, 15), facecolor='black')
        for r, (title, img, outl) in enumerate(rows):
            hi = np.percentile(img[img > 0], 99.5) if (img > 0).any() else 1
            for a, ax in enumerate(axes[r]):
                origin = 'lower' if a == 1 else 'upper'
                ax.imshow(cut(img, a, centre[a]), cmap='gray', vmin=0, vmax=hi, origin=origin)
                for m in outl:
                    ax.contour(cut(cls[m] == 3, a, centre[a]).astype(float), [0.5],
                               colors=colours[m], linewidths=0.7)
                ax.set_title(f'{views[a]} {centre[a]}' + (f'\n{title}' if a == 1 else ''),
                             color='white', fontsize=10)
                ax.axis('off')
        fig.suptitle(s, color='white')
        fig.tight_layout()
        fig.savefig(out / f'{s}_t1_t2_pd.png', dpi=110, facecolor='black')
        plt.close(fig)
        print(f'[ixi] wrote {out / f"{s}_t1_t2_pd.png"}', flush=True)


def main():
    ap = argparse.ArgumentParser(description='IXI T1/T2/PD inputs for the white pipeline')
    ap.add_argument('step', choices=('select', 'build', 'dice', 'render'))
    ap.add_argument('--root', type=lambda p: Path(p).expanduser(),
                    default=HOME / 'exp_20261216/IXI')
    ap.add_argument('--arm', choices=('v1', 'robust'), default='v1',
                    help="SynthSeg setting of the label maps (the conformed grid always comes from v1 T1)")
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--subjects', default='')
    args = ap.parse_args()
    globals()[f'cmd_{args.step}'](args)


if __name__ == '__main__':
    main()
