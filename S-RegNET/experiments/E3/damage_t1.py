"""E3 damage pilot, part 2: damaged copies of the T1 that SynthSeg ran on
(oasis_data/scans/<s>/norm.nii.gz, 256^3, 1 mm, LIA).

    3mm     mean over 3 x 3 x 3 voxel blocks (partial volume), saved at 3 mm isotropic
    thick5  mean over 5 voxels along array axis 1 (LIA: inferior-superior, so axial
            slices), saved at 1 x 5 x 1 mm
    noise   Rician noise: sqrt((x + n1)^2 + n2^2), n1, n2 ~ N(0, sigma),
            sigma = --noise_frac x mean intensity of SynthSeg white matter (labels 2, 41),
            seeded from --seed and the subject number

Each block's voxel centre is put at the block centre in world space, so the affine
stays exact. The last voxels that do not fill a block are dropped (background).
Writes <out>/<damage>/in/<s>.nii.gz (float32) and <out>/<damage>/in/<s>.json. Numbers only.

    python experiments/E3/damage_t1.py --damage 3mm --subjects trio --out <E3>/t1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import nibabel as nib

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import score_mesh as sm                          # DATA, SETS

SYNTHSEG = sm.DATA / 'oasis_synthseg/oasis_data_synthseg_version1/{s}/norm_synthseg.nii.gz'


def block_mean(x, aff, b):
    """Mean over blocks of size b = (b0, b1, b2) voxels; affine of the block centres."""
    n = [x.shape[i] // b[i] for i in range(3)]
    x = x[:n[0] * b[0], :n[1] * b[1], :n[2] * b[2]]
    y = x.reshape(n[0], b[0], n[1], b[1], n[2], b[2]).mean((1, 3, 5))
    m = np.eye(4)
    m[:3, :3] = np.diag(b)
    m[:3, 3] = (np.array(b) - 1) / 2.0
    return y, aff @ m


def run(s, a):
    img = nib.load(str(sm.DATA / 'scans' / s / 'norm.nii.gz'))
    x = np.asanyarray(img.dataobj).astype(np.float32)
    info = {'subject': s, 'damage': a.damage, 'src': str(img.get_filename())}
    if a.damage == '3mm':
        y, aff = block_mean(x, img.affine, (3, 3, 3))
    elif a.damage == 'thick5':
        y, aff = block_mean(x, img.affine, (1, 5, 1))
    else:
        lab = np.asanyarray(nib.load(str(SYNTHSEG).format(s=s)).dataobj)
        sigma = a.noise_frac * float(x[np.isin(lab, (2, 41))].mean())
        seed = a.seed + int(s.split('_')[2])
        rng = np.random.default_rng(seed)
        y = np.sqrt((x + rng.normal(0, sigma, x.shape)) ** 2 + rng.normal(0, sigma, x.shape) ** 2)
        aff = img.affine
        info.update({'noise_frac': a.noise_frac, 'sigma': sigma, 'seed': seed})
    out = Path(a.out).expanduser() / a.damage / 'in'
    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(y.astype(np.float32), aff), str(out / f'{s}.nii.gz'))
    info.update({'shape': list(y.shape), 'zooms': [float(v) for v in np.linalg.norm(aff[:3, :3], axis=0)]})
    (out / f'{s}.json').write_text(json.dumps(info, indent=1))
    print(f'[damage_t1] {a.damage} {s}: ' + ', '.join(f'{k} {v}' for k, v in info.items()), flush=True)


def main():
    ap = argparse.ArgumentParser(description='Damaged copies of the OASIS T1 (norm.nii.gz)')
    ap.add_argument('--damage', required=True, choices=('3mm', 'thick5', 'noise'))
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--noise_frac', type=float, default=0.10)
    a = ap.parse_args()
    for s in sm.SETS.get(a.subjects) or a.subjects.split(','):
        run(s, a)


if __name__ == '__main__':
    main()
