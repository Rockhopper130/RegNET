"""E6: SynthMorph (FreeSurfer 7.4.1 mri_synthmorph) for many subjects in one process.

FreeSurfer's own Python sits on the slow shared disk; importing TensorFlow from it took
more than 30 minutes per call. This runner uses ~/venv (TensorFlow 2.15, neurite,
voxelmorph: the only imports of the script; voxelmorph, neurite and pystrum taken from
FreeSurfer's own site-packages, copied to VXM) and runs FreeSurfer's unmodified script
file with runpy once per call, so the imports happen once per process. The model
weights come from $FREESURFER_HOME/models. Threads are set once before the first call
(the script's -j cannot be set twice in one process).

Same inputs and outputs as experiments/E6/e6_baselines.py --method synthmorph (pseudo-T1 images
from the label maps; affine, then deform initialised with it; phi_ras.nii.gz).

    FREESURFER_HOME=~/shared_scratch/tools/freesurfer/freesurfer \\
    python experiments/E6/e6_synthmorph.py --subjects trio --workers 3 --threads 8
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse              # noqa: E402
import json                  # noqa: E402
import runpy                 # noqa: E402
import shutil                # noqa: E402
import sys                   # noqa: E402
import time                  # noqa: E402
from multiprocessing import get_context   # noqa: E402
from pathlib import Path     # noqa: E402

import numpy as np           # noqa: E402
import nibabel as nib        # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from e6_baselines import pseudo, save_ras                       # noqa: E402
from e6_chain import DATA, TEMPLATE, TRIO, V83, BASE, seg35_fs   # noqa: E402

SCRIPT = Path(os.environ.get('FREESURFER_HOME', str(Path(
    '~/shared_scratch/tools/freesurfer/freesurfer').expanduser()))) / 'python/scripts/mri_synthmorph'


# the pip voxelmorph 0.2 in ~/venv lacks the transform(shift_center=...) the 7.4.1 script
# calls, so FreeSurfer's bundled voxelmorph/neurite/pystrum (pure Python) are copied here
VXM = f'/var/tmp/{os.environ["USER"]}-e6/fs_vxm'


def call(args, log):
    old = sys.argv, sys.stdout, sys.stderr
    with open(log, 'a') as fh:
        fh.write('$ mri_synthmorph ' + ' '.join(args) + '\n')
        fh.flush()
        sys.argv, sys.stdout, sys.stderr = ['mri_synthmorph'] + args, fh, fh
        try:
            runpy.run_path(str(SCRIPT), run_name='__main__')
        except SystemExit as e:
            if e.code not in (0, None):
                raise RuntimeError(f'mri_synthmorph exit {e.code}')
        finally:
            sys.argv, sys.stdout, sys.stderr = old


def worker(chunk, threads, out):
    sys.path.insert(0, VXM)                      # FreeSurfer's own voxelmorph + neurite
    import tensorflow as tf
    tf.config.threading.set_inter_op_parallelism_threads(threads)
    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tpl, tref = seg35_fs(DATA / 'scans' / TEMPLATE / 'seg35.nii.gz')
    for s in chunk:
        od = Path(out) / 'synthmorph' / s
        if (od / 'phi_ras.nii.gz').is_file():
            continue
        try:
            od.mkdir(parents=True, exist_ok=True)
            wd = Path(f'/var/tmp/{os.environ["USER"]}-e6/synthmorph_{s}')
            wd.mkdir(parents=True, exist_ok=True)
            simg = nib.load(str(DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s / 'norm_synthseg.nii.gz'))
            pseudo(tpl, tref.affine, wd / 'mov.nii.gz')
            pseudo(np.asarray(simg.dataobj), simg.affine, wd / 'fix.nii.gz')
            log = od / 'synthmorph.log'
            t0 = time.time()
            call(['-m', 'affine', '-t', str(wd / 'aff.txt'), str(wd / 'mov.nii.gz'), str(wd / 'fix.nii.gz')], log)
            t1 = time.time()
            call(['-m', 'deform', '-i', str(wd / 'aff.txt'), '-t', str(wd / 'def.nii.gz'),
                  '-o', str(wd / 'moved.nii.gz'), str(wd / 'mov.nii.gz'), str(wd / 'fix.nii.gz')], log)
            t2 = time.time()
            save_ras(wd / 'def.nii.gz', simg.affine, od / 'phi_ras.nii.gz', lps=False)
            shutil.copy(wd / 'aff.txt', od / 'aff.txt')
            (od / 'time.json').write_text(json.dumps({'affine_s': t1 - t0, 'deform_s': t2 - t1,
                                                      'threads': threads, 'device': 'cpu'}))
            shutil.rmtree(wd, ignore_errors=True)
            print(f'[{s}] synthmorph affine {t1 - t0:.0f}s deform {t2 - t1:.0f}s', flush=True)
        except Exception as e:                                   # noqa: BLE001
            print(f'[{s}] synthmorph FAILED {e!r}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--out', default=str(BASE))
    ap.add_argument('--workers', type=int, default=3)
    ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    subs = TRIO if a.subjects == 'trio' else (
        (V83 / 'subjects.txt').read_text().split() if a.subjects == 'all' else a.subjects.split(','))
    chunks = [subs[i::a.workers] for i in range(a.workers)]
    ctx = get_context('spawn')
    ps = [ctx.Process(target=worker, args=(c, a.threads, a.out)) for c in chunks if c]
    for p in ps:
        p.start()
    for p in ps:
        p.join()
    print('[done]', flush=True)


if __name__ == '__main__':
    main()
