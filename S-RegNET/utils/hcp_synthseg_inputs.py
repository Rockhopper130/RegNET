"""
HCP SynthSeg -> model input maps on the HCP GT-in grid: conformed 256^3 1 mm LIA,
the affine read from <hcp_dir>/<id>/aparc+aseg_conf.nii.gz (made by convert_hcp_pial.py).

  conform  T1w/T1w_acpc_dc_restore.nii.gz (0.7 mm) -> T1_conf.nii.gz on that grid
           (trilinear). SynthSeg runs on this image, so its labels land on the GT grid
           directly (OASIS ran SynthSeg on the 1 mm conformed norm.mgz the same way).
  build    SynthSeg labels -> into <out>/<id>/:
             synthseg_conf.nii.gz                 raw SynthSeg labels on the grid (hemisphere split, clean-up)
             synthseg_white.nii.gz, _onehot.npy   OASIS white-interior layout (label_mapping.LABEL_MAPPING),
                                                  same as synthseg_white_onehot_v1.npy
             synthseg_pial.nii.gz, _onehot.npy    pial-nish layout: class 3 = cortex + white interior,
                                                  class 1 empty (convert_hcp_pial.LUT, i.e. label set 'a')
             gt_white.nii.gz, _onehot.npy         white map from aparc+aseg_conf, OASIS seg4_white layout
                                                  (+ corpus callosum / WM hypointensities in class 3)
             check.json                           Dice per class vs GT, centre-of-mass offsets, grid checks
           A label map on any other grid (for example SynthSeg run on the native 0.7 mm T1)
           is resampled nearest-neighbour onto the GT grid; check.json records that.
  summary  every <out>/*/check.json -> <out>/../summary.csv plus mean / min / worst-5 printout.

Usage (cluster, CPU, from S-RegNET):
    python utils/hcp_synthseg_inputs.py conform --subject 101107 --out /var/tmp/x/101107_T1_conf.nii.gz
    python utils/hcp_synthseg_inputs.py build --subject 101107 --synthseg /var/tmp/x/101107_ss.nii.gz \
        --out ~/shared_scratch/exp_20261216/E5prep/maps
    python utils/hcp_synthseg_inputs.py summary --out ~/shared_scratch/exp_20261216/E5prep/maps
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from convert_hcp_pial import LUT as PIAL_LUT, SIZE, resample, to_one_hot   # noqa: E402
from label_mapping import LABEL_MAPPING                                     # noqa: E402

HCP = Path('~/shared_scratch/hcp_data').expanduser()
WHITE_LUT = np.zeros(3000, dtype=np.uint8)
for _src, _dst in LABEL_MAPPING.items():
    WHITE_LUT[_src] = _dst
# aparc+aseg has labels OASIS seg35 and SynthSeg lack: corpus callosum (251-255) and WM
# hypointensities (77). In OASIS (and in SynthSeg) those voxels are cerebral WM (2/41),
# so the GT white map puts them in class 3 too; LABEL_MAPPING alone would leave a hole.
GT_WHITE_LUT = WHITE_LUT.copy()
GT_WHITE_LUT[[77, 251, 252, 253, 254, 255]] = 3


def grid(sid):
    img = nib.load(str(HCP / sid / 'aparc+aseg_conf.nii.gz'))
    return img, img.affine


def conform(sid, out):
    _, aff = grid(sid)
    t1 = nib.load(str(HCP / sid / 'T1w' / 'T1w_acpc_dc_restore.nii.gz'))
    vox_map = np.linalg.inv(t1.affine) @ aff
    ijk = np.indices((SIZE,) * 3, dtype=np.float32).reshape(3, -1)
    src = vox_map[:3, :3] @ ijk + vox_map[:3, 3:]
    data = map_coordinates(np.asarray(t1.dataobj, dtype=np.float32), src, order=1, mode='constant', cval=0)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(data.reshape((SIZE,) * 3).astype(np.float32), aff), str(out))


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * np.logical_and(a, b).sum() / s) if s else float('nan')


def com(mask):
    return np.argwhere(mask).mean(0) if mask.any() else np.full(3, np.nan)


def compare(ss5, gt5, name, classes):
    out = {}
    for c in classes:
        out[f'{name}_dice_c{c}'] = dice(ss5 == c, gt5 == c)
    off = com(ss5 == 3) - com(gt5 == 3)        # voxels = mm (1 mm grid), array axes (0 L, 1 I, 2 A)
    out[f'{name}_c3_com_offset_mm'] = [round(float(v), 3) for v in off]
    out[f'{name}_c3_com_offset_norm_mm'] = float(np.linalg.norm(off))
    out[f'{name}_c3_ml_ss'] = float((ss5 == 3).sum() / 1000)
    out[f'{name}_c3_ml_gt'] = float((gt5 == 3).sum() / 1000)
    return out


def save_map(out, prefix, seg5, aff):
    nib.save(nib.Nifti1Image(seg5.astype(np.uint8), aff), str(out / f'{prefix}.nii.gz'))
    np.save(out / f'{prefix}_onehot.npy', to_one_hot(seg5))


def build(sid, ss_path, out_root):
    gimg, aff = grid(sid)
    ss_img = nib.load(str(ss_path))
    same_grid = ss_img.shape[:3] == (SIZE,) * 3 and np.allclose(ss_img.affine, aff, atol=1e-4)
    ss = (np.asarray(ss_img.dataobj) if same_grid else resample(ss_img, aff)).astype(np.int16)
    aparc = np.asarray(gimg.dataobj).astype(np.int16)
    ribbon = np.asarray(nib.load(str(HCP / sid / 'ribbon_conf.nii.gz')).dataobj)
    gt_pial_img = nib.load(str(HCP / sid / 'seg_pial.nii.gz'))
    gt_pial = np.asarray(gt_pial_img.dataobj).astype(np.uint8)

    ss_white, ss_pial, gt_white = WHITE_LUT[ss], PIAL_LUT[ss], GT_WHITE_LUT[aparc]
    out = Path(out_root) / sid
    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(ss, aff), str(out / 'synthseg_conf.nii.gz'))
    save_map(out, 'synthseg_white', ss_white, aff)
    save_map(out, 'synthseg_pial', ss_pial, aff)
    save_map(out, 'gt_white', gt_white, aff)

    ribbon_white = np.isin(ribbon, (2, 41))
    rec = {
        'subject': sid,
        'synthseg_src': str(ss_path),
        'synthseg_src_shape': list(ss_img.shape[:3]),
        'synthseg_src_on_gt_grid': bool(same_grid),
        'affine_maxabs_diff_src_vs_gt': float(np.abs(ss_img.affine - aff).max()) if ss_img.affine.shape == aff.shape else None,
        'affine_maxabs_diff_gtpial_vs_gt': float(np.abs(gt_pial_img.affine - aff).max()),
        'ss_labels': sorted(int(v) for v in np.unique(ss)),
        'ss_labels_unmapped': sorted(int(v) for v in np.unique(ss) if v and v not in LABEL_MAPPING),
        **compare(ss_white, gt_white, 'white', range(1, 5)),
        **compare(ss_pial, gt_pial, 'pial', range(1, 5)),
        'white_c3_ss_vs_ribbon_white_dice': dice(ss_white == 3, ribbon_white),
        'white_c3_gt_vs_ribbon_white_dice': dice(gt_white == 3, ribbon_white),
        'fg_com_offset_mm': [round(float(v), 3) for v in com(ss > 0) - com(aparc > 0)],
    }
    (out / 'check.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if 'dice' in k or 'offset_norm' in k or 'grid' in k}, indent=1))


def summary(out_root):
    recs = [json.loads(p.read_text()) for p in sorted(Path(out_root).glob('*/check.json'))]
    if not recs:
        print('no check.json found')
        return
    keys = [k for k in recs[0] if isinstance(recs[0][k], (int, float, bool)) and k != 'subject']
    path = Path(out_root).parent / 'summary.csv'
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['subject', *keys])
        for r in recs:
            w.writerow([r['subject'], *[r.get(k) for k in keys]])
    print(f'n = {len(recs)} -> {path}')
    print(f'{"metric":40s} {"mean":>7s} {"min":>7s} {"max":>7s}  worst 5 (subject value)')
    for k in keys:
        v = np.array([float(r[k]) for r in recs])
        if np.all(np.isnan(v)):
            print(f'{k:40s}  all NaN')
            continue
        hi_bad = 'offset' in k
        order = np.argsort(-v if hi_bad else v)
        order = [i for i in order if not np.isnan(v[i])][:5]
        worst = ', '.join(f'{recs[i]["subject"]} {v[i]:.3f}' for i in order)
        print(f'{k:40s} {np.nanmean(v):7.3f} {np.nanmin(v):7.3f} {np.nanmax(v):7.3f}  {worst}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('cmd', choices=['conform', 'build', 'summary'])
    ap.add_argument('--subject', default='')
    ap.add_argument('--synthseg', default='', help='SynthSeg label map (build)')
    ap.add_argument('--out', required=True, help='conform: output T1 path; build/summary: maps root')
    a = ap.parse_args()
    if a.cmd == 'conform':
        conform(a.subject, a.out)
    elif a.cmd == 'build':
        build(a.subject, a.synthseg, a.out)
    else:
        summary(a.out)


if __name__ == '__main__':
    main()
