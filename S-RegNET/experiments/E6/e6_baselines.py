"""E6 comparison registrations: template label map -> subject label map with ANTs SyN
and SynthMorph. Numbers come from utils/e6_chain.py and utils/e6_parcel.py; this file
only runs the registrations and writes displacement volumes they read.

Both tools get the same pair of "pseudo-T1" images made from the label maps: every
FreeSurfer label gets a fixed grey value (LUT below, left = right), template seg35
decoded to FreeSurfer labels, subject = its SynthSeg map (the input of our method).

Per subject, into <out>/<method>/<s>/:
    phi_ras.nii.gz   (256,256,256,3) displacement in RAS mm on the subject grid:
                     subject voxel x -> template point x + phi(x)
    psi_ras.nii.gz   ants only: the same on the template grid, template -> subject
                     (SyN inverse warp + inverse affine)
    *.log, time.json
SynthMorph has no inverse output; e6_chain / e6_parcel invert phi by fixed point.

    python experiments/E6/e6_baselines.py --method ants --subjects trio --workers 3 --threads 8
    python experiments/E6/e6_baselines.py --method synthmorph --subjects trio --workers 3 --threads 8
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

import argparse              # noqa: E402
import json                  # noqa: E402
import shutil                # noqa: E402
import subprocess            # noqa: E402
import sys                   # noqa: E402
import time                  # noqa: E402
from multiprocessing import Pool   # noqa: E402
from pathlib import Path           # noqa: E402

import numpy as np                 # noqa: E402
import nibabel as nib              # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from e6_chain import DATA, TEMPLATE, TRIO, V83, BASE, seg35_fs   # noqa: E402

ENV = Path('~/shared_scratch/tools/env_baselines.sh').expanduser()
LUT = {2: 1.0, 41: 1.0, 3: .55, 42: .55, 4: .15, 43: .15, 5: .2, 44: .2, 7: .9, 46: .9,
       8: .5, 47: .5, 10: .8, 49: .8, 11: .65, 50: .65, 12: .7, 51: .7, 13: .85, 52: .85,
       14: .1, 15: .12, 16: .75, 17: .45, 53: .45, 18: .5, 54: .5, 24: .05, 26: .6, 58: .6,
       28: .78, 60: .78, 30: .7, 62: .7, 31: .25, 63: .25}


def pseudo(lab, aff, path):
    lut = np.zeros(256, np.float32)
    for k, v in LUT.items():
        lut[k] = v
    nib.save(nib.Nifti1Image(lut[lab.astype(np.int64)], aff), str(path))


def sh(cmd, log, threads):
    env = f'source {ENV} >/dev/null 2>&1; export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS={threads} ' \
          f'OMP_NUM_THREADS={threads}; '
    with open(log, 'a') as fh:
        fh.write(f'$ {cmd}\n')
        fh.flush()
        r = subprocess.run(['bash', '-c', env + cmd], stdout=fh, stderr=subprocess.STDOUT)
    if r.returncode:
        raise RuntimeError(f'{cmd} -> {r.returncode} (see {log})')


def save_ras(src_disp, ref_aff, out, lps):
    """ANTs (x,y,z,1,3) LPS or SynthMorph (x,y,z,3) RAS displacement -> (x,y,z,3) RAS."""
    img = nib.load(str(src_disp))
    assert np.allclose(img.affine, ref_aff, atol=1e-3), (src_disp, img.affine)
    d = np.asarray(img.dataobj, np.float32).reshape(img.shape[:3] + (3,))
    if lps:
        d[..., :2] *= -1
    nib.save(nib.Nifti1Image(d, ref_aff), str(out))


def job(task):
    try:
        return _job(task)
    except Exception as e:                                   # noqa: BLE001
        print(f'[{task[0]}] {task[1]} FAILED {e!r}', flush=True)
        return None


def _job(task):
    s, method, out, threads, smooth = task
    od = Path(out) / method / s
    if (od / 'phi_ras.nii.gz').is_file():
        return s
    od.mkdir(parents=True, exist_ok=True)
    wd = Path(f'/var/tmp/{os.environ["USER"]}-e6/{method}_{s}')
    wd.mkdir(parents=True, exist_ok=True)
    log = od / f'{method}.log'
    tpl, tref = seg35_fs(DATA / 'scans' / TEMPLATE / 'seg35.nii.gz')
    simg = nib.load(str(DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s / 'norm_synthseg.nii.gz'))
    pseudo(tpl, tref.affine, wd / 'mov.nii.gz')
    pseudo(np.asarray(simg.dataobj), simg.affine, wd / 'fix.nii.gz')
    t0 = time.time()
    if method == 'ants':
        lin = '-c [1000x500x250,1e-6,10] -f 4x2x1 -s 2x1x0vox'
        ms = 'MeanSquares[fix.nii.gz,mov.nii.gz,1,32,Regular,0.25]'
        sh(f'cd {wd} && antsRegistration -d 3 --float 1 -o [a_,] -n Linear '
           f'-r [fix.nii.gz,mov.nii.gz,1] -t Rigid[0.1] -m {ms} {lin} -t Affine[0.1] -m {ms} {lin} '
           f'-t SyN[0.1,3,0] -m MeanSquares[fix.nii.gz,mov.nii.gz,1] -c [100x70x50x20,1e-6,10] '
           f'-f 8x4x2x1 -s 3x2x1x0vox', log, threads)
        t_reg = time.time() - t0
        sh(f'cd {wd} && antsApplyTransforms -d 3 -r fix.nii.gz -o [phi_lps.nii.gz,1] '
           f'-t a_1Warp.nii.gz -t a_0GenericAffine.mat && '
           f'antsApplyTransforms -d 3 -r mov.nii.gz -o [psi_lps.nii.gz,1] '
           f'-t [a_0GenericAffine.mat,1] -t a_1InverseWarp.nii.gz', log, threads)
        save_ras(wd / 'phi_lps.nii.gz', simg.affine, od / 'phi_ras.nii.gz', lps=True)
        save_ras(wd / 'psi_lps.nii.gz', tref.affine, od / 'psi_ras.nii.gz', lps=True)
        for f in ('a_0GenericAffine.mat',):
            shutil.copy(wd / f, od / f)
    else:
        sm = f'-s {smooth} ' if smooth else ''
        lpy = Path(f'/var/tmp/{os.environ["USER"]}-e6/fspy/python')   # local copy: the NFS one
        smb = (f'{lpy}/bin/python3 {lpy}/scripts/mri_synthmorph'       # takes ~50 min to import TF
               if (lpy / 'bin/python3').is_file() else 'mri_synthmorph')
        sh(f'cd {wd} && {smb} -m affine -j {threads} -t aff.txt mov.nii.gz fix.nii.gz && '
           f'{smb} -m deform {sm}-j {threads} -i aff.txt -t def.nii.gz -o moved.nii.gz '
           f'mov.nii.gz fix.nii.gz', log, threads)
        t_reg = time.time() - t0
        save_ras(wd / 'def.nii.gz', simg.affine, od / 'phi_ras.nii.gz', lps=False)
        shutil.copy(wd / 'aff.txt', od / 'aff.txt')
    (od / 'time.json').write_text(json.dumps({'register_s': t_reg, 'total_s': time.time() - t0,
                                              'threads': threads}))
    shutil.rmtree(wd, ignore_errors=True)
    print(f'[{s}] {method} {t_reg:.0f}s', flush=True)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=('ants', 'synthmorph'), required=True)
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--out', default=str(BASE))
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--smooth', type=float, default=0.0, help='synthmorph -s (0 = its default)')
    a = ap.parse_args()
    subs = TRIO if a.subjects == 'trio' else (
        (V83 / 'subjects.txt').read_text().split() if a.subjects == 'all' else a.subjects.split(','))
    tasks = [(s, a.method, a.out, a.threads, a.smooth) for s in subs]
    with Pool(a.workers) as p:
        for s in p.imap_unordered(job, tasks):
            pass
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
