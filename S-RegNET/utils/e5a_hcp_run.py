"""E5a: run the OASIS white pipeline and the label-map baselines on HCP subjects, unchanged.

utils/e7_pipeline.py (with t1_pipeline.py) and utils/label_map_baselines.py read their
inputs from hard-coded OASIS paths (t1_pipeline.DATA / SYNTHSEG, score_mesh.DATA). This
wrapper builds an OASIS-shaped folder of symlinks for the HCP subjects and points those
module paths at it before the scripts run. Nothing else changes: same model, checkpoint,
OASIS 0406 template, config and recipe.

  layout     <root>/<variant>/ with, per subject s:
               scans/<s>/synthseg_white_onehot_v1.npy   the model input (config input_seg_filename)
               scans/<s>/seg4_white{.nii.gz,_onehot.npy} GT white map (geometry reference, grid)
               scans/<s>/norm.nii.gz                  E5prep T1_conf (T1 on the grid, for figures)
               scans/<s>/white_sdf_v1.npy, white_surf_v1.npz   E5a refs (utils/hcp_white_sdf.py)
               meshes/<s>/lh.white, rh.white          E5a refs (scanner mm, no volume info)
               oasis_synthseg/oasis_data_synthseg_version1/<s>/norm_synthseg.nii.gz
                                                      label volume the clean-up splits lh / rh by
             variant synthseg: input = E5prep SynthSeg white map, labels = raw SynthSeg
             variant gtin:     input = E5prep GT white map (the perfect-input row), labels =
                               aparc+aseg_conf with cortex 1000s -> 3, 2000s -> 42, corpus
                               callosum 251-255 and WM spots 77 -> 0 (assigned to the nearest
                               side), written to <root>/gtin_labels/<s>.nii.gz
  e7         utils/e7_pipeline.py on <layout>, all its flags passed through
  baselines  utils/label_map_baselines.py on <layout> (mc_raw, topo_fill), flags passed through
  fs         utils/fs_label_only.py (FreeSurfer label-only, E2's recipe) on <layout>, flags passed
             through; pass subjects as a comma list ('trio' there means the OASIS trio)
  render     utils/score_render.py on <layout> (medial mask 3-D views from score_mesh_hcp.py's
             mask files, slice contours on the T1), flags passed through. Its titles say
             'TopoFit'; on HCP the reference is the HCP FreeSurfer white surface

All writes .surf in world - centre of the 256^3 grid: score with utils/score_mesh_hcp.py
--coords surf.

    python utils/e5a_hcp_run.py layout --root <E5a>/layout --subjects <list>          # CPU
    python utils/e5a_hcp_run.py e7 --layout <E5a>/layout/synthseg -- \
        --subjects <list> --out <dir> --claim <dir> --device cuda:0                    # GPU
    python utils/e5a_hcp_run.py baselines --layout <E5a>/layout/synthseg -- \
        --subjects 101107,102614 --out <dir> --level 0.49 --lut <simple_lut_18_6.npy>  # CPU
    source ~/shared_scratch/tools/env_baselines.sh
    ~/venv/bin/python utils/e5a_hcp_run.py fs --layout <E5a>/layout/synthseg -- \
        --subjects 101107,102614,103212 --out <dir> --workers 6                       # CPU
    python utils/e5a_hcp_run.py render --layout <E5a>/layout/synthseg -- \
        --mask_dir <scores>_files/mask --subjects 101107 --out <dir> --mesh 'label=<dir>/{s}.surf'
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
UTILS = Path(__file__).resolve().parent
HCP = Path('~/shared_scratch/hcp_data').expanduser()
E5PREP = Path('~/shared_scratch/exp_20261216/E5prep/maps').expanduser()
REFS = Path('~/shared_scratch/exp_20261216/E5a/refs').expanduser()
SS_DIR = 'oasis_synthseg/oasis_data_synthseg_version1'


def link(dst, src):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src)


def gtin_labels(s, out):
    import numpy as np
    import nibabel as nib
    if out.is_file():
        return
    img = nib.load(str(HCP / s / 'aparc+aseg_conf.nii.gz'))
    lab = np.asarray(img.dataobj).astype(np.int16)
    lab = np.where((lab >= 1000) & (lab < 2000), 3, np.where((lab >= 2000) & (lab < 3000), 42, lab))
    lab[np.isin(lab, (77, 251, 252, 253, 254, 255))] = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(lab.astype(np.int16), img.affine), str(out))


def layout(root, subs):
    missing = []
    for s in subs:
        m, r = E5PREP / s, REFS / s
        if not (m / 'done').is_file():
            missing.append(s)
            continue
        gl = root / 'gtin_labels' / f'{s}.nii.gz'
        gtin_labels(s, gl)
        for var, inp, labels in (('synthseg', m / 'synthseg_white_onehot.npy', m / 'synthseg_conf.nii.gz'),
                                 ('gtin', m / 'gt_white_onehot.npy', gl)):
            d = root / var
            link(d / 'scans' / s / 'synthseg_white_onehot_v1.npy', inp)
            link(d / 'scans' / s / 'seg4_white.nii.gz', m / 'gt_white.nii.gz')
            link(d / 'scans' / s / 'seg4_white_onehot.npy', m / 'gt_white_onehot.npy')
            link(d / 'scans' / s / 'norm.nii.gz', m / 'T1_conf.nii.gz')
            link(d / SS_DIR / s / 'norm_synthseg.nii.gz', labels)
            for name in ('white_sdf_v1.npy', 'white_surf_v1.npz'):
                link(d / 'scans' / s / name, r / name)
            for name in ('lh.white', 'rh.white'):
                link(d / 'meshes' / s / name, r / name)
    done = [s for s in subs if s not in missing]
    for var in ('synthseg', 'gtin'):
        (root / var).mkdir(parents=True, exist_ok=True)
        (root / var / 'subjects.txt').write_text('\n'.join(done) + '\n')
    print(f'[layout] {len(done)} subjects linked under {root}/{{synthseg,gtin}}; '
          f'{len(missing)} without E5prep maps yet: {" ".join(missing)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('layout', 'e7', 'baselines', 'fs', 'render'))
    ap.add_argument('--root', help='layout: output root')
    ap.add_argument('--subjects', help='layout: file with one id per line or comma list')
    ap.add_argument('--layout', help='e7 / baselines: <root>/synthseg or <root>/gtin')
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != '--']
    if a.cmd == 'layout':
        p = Path(a.subjects).expanduser()
        subs = p.read_text().split() if p.is_file() else a.subjects.split(',')
        layout(Path(a.root).expanduser(), subs)
        return
    lay = Path(a.layout).expanduser().resolve()
    sys.path.insert(0, str(UTILS))
    if a.cmd == 'e7':
        sys.argv = [str(UTILS / 'e7_pipeline.py'), *rest]
        import e7_pipeline as E                     # parses its flags, patches the refinement
        E.T.DATA, E.T.SYNTHSEG = lay, lay / SS_DIR
        E.main()
    elif a.cmd == 'render':
        import score_render as R
        R.DATA = lay                                # slice_figure -> <layout>/scans/<s>/norm.nii.gz
        sys.argv = [str(UTILS / 'score_render.py'), *rest]
        R.main()
    elif a.cmd == 'fs':
        sys.path.append(str(Path('~/shared_scratch/pp_campaign/code').expanduser()))   # pp_common
        import score_mesh as sm
        sm.DATA = lay                               # subject_ref -> grid, affine and model input
        import fs_label_only as FS
        FS.SYNTHSEG = lay / SS_DIR / '{s}' / 'norm_synthseg.nii.gz'
        sys.argv = [str(UTILS / 'fs_label_only.py'), *rest]
        FS.main()
    else:
        sys.path.append(str(Path('~/shared_scratch/pp_campaign/code').expanduser()))   # pp_common
        import score_mesh as sm
        sm.DATA = lay                               # subject_ref -> <layout>/scans/<s>/seg4_white.nii.gz
        import label_map_baselines as L
        L.SYNTHSEG = lay / SS_DIR / '{s}' / 'norm_synthseg.nii.gz'
        sys.argv = [str(UTILS / 'label_map_baselines.py'), *rest]
        L.main()


if __name__ == '__main__':
    main()
