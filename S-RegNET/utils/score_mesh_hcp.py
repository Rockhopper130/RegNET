"""score_mesh.py for HCP subjects: same metrics, same columns, same code (imported, not
edited); only the reference and the medial-wall labels change.

  reference   the subject's HCP FreeSurfer white surface,
              <hcp_dir>/<s>/Native_surf/<s>.{L,R}.white.native.surf.gii (scanner mm, the
              same space as the GT-in grid aparc+aseg_conf.nii.gz), lh then rh
  grid        <hcp_dir>/<s>/aparc+aseg_conf.nii.gz (conformed 256^3, 1 mm, LIA): --coords surf
              means world - centre of this volume, which is what our pipeline and
              label_map_baselines.py write for HCP inputs on this grid
  medial wall score_mesh.medial_mask's rule (2 mm ball, medial voxels outnumber cortex
              voxels), run on aparc+aseg_conf.nii.gz instead of OASIS seg35: cortex =
              aparc labels 1000-1999 (lh) / 2000-2999 (rh), medial = score_mesh.MEDIAL +
              the other hemisphere's WM + corpus callosum 251-255 (aparc+aseg labels the
              callosum apart; OASIS seg35 calls it WM, so there the other-side-WM term
              catches it). The HCP atlas medial-wall ROI is not in hcp_data, so not used.
  template    faces_match_template compares with score_mesh.TEMPLATE (the OASIS 0406 white
              template, which the white model deforms on HCP too)

--mesh patterns: {s} subject, {hemi} lh/rh (score_mesh), or {H} L/R (HCP .gii naming, one
file per hemisphere). --mesh gt scores the reference itself. 'trio' = HCP 101107, 102614,
103212. Exact crossing test: set SCORE_SI_SITE (see E0-scorer.md) or pass --no_si.

    SCORE_SI_SITE=/var/tmp/v_nishchay_nilabh-e0/site python utils/score_mesh_hcp.py \
        --mesh '<dir>/{s}.surf' --subjects trio --out <dir>/scores.csv --workers 8
"""
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_mesh as sm                                              # noqa: E402

HCP = Path('~/shared_scratch/hcp_data').expanduser()
TRIO = ['101107', '102614', '103212']
CC = (251, 252, 253, 254, 255)


def hcp_ref(s):
    return nib.load(str(HCP / s / 'aparc+aseg_conf.nii.gz'))


def read_pair(pattern):
    """lh then rh from a pattern with {H} (L/R): (verts, faces, n_lh)."""
    (lv, lf, _), (rv, rf, _) = (sm.read_mesh(pattern.format(H=h)) for h in 'LR')
    return np.concatenate([lv, rv]), np.concatenate([lf, rf + len(lv)]), len(lv)


def hcp_white(s):
    """Reference white surface in world mm: (verts, faces, n_lh)."""
    return read_pair(str(HCP / s / 'Native_surf' / f'{s}.{{H}}.white.native.surf.gii'))


def medial_mask(gt_w, g_nlh, ref):
    """score_mesh.medial_mask on aparc+aseg (see module docstring)."""
    lab = np.asarray(ref.dataobj).astype(np.int32)
    fs = np.where((lab >= 1000) & (lab < 2000), 3, np.where((lab >= 2000) & (lab < 3000), 42, lab))
    fs = np.clip(fs, 0, 255).astype(np.int16)
    vox = apply_affine(np.linalg.inv(ref.affine), gt_w)
    r = int(np.ceil(sm.MASK_RADIUS_MM)) + 1
    off = np.stack(np.meshgrid(*[np.arange(-r + 1, r + 1)] * 3, indexing='ij'), -1).reshape(-1, 3)
    mask, empty = np.zeros(len(gt_w), bool), 0
    is_ctx = np.isin(np.arange(256), sm.CORTEX)
    for h, lo0, hi0 in (('lh', 0, g_nlh), ('rh', g_nlh, len(gt_w))):
        is_med = np.isin(np.arange(256), sm.MEDIAL + (sm.OTHER_WM[h],) + CC)
        for lo in range(lo0, hi0, 20000):
            hi = min(lo + 20000, hi0)
            p = vox[lo:hi]
            idx = np.floor(p).astype(int)[:, None, :] + off[None]
            near = np.linalg.norm(idx - p[:, None, :], axis=2) <= sm.MASK_RADIUS_MM
            idx = np.clip(idx, 0, np.array(fs.shape) - 1)
            v = fs[idx[..., 0], idx[..., 1], idx[..., 2]]
            n_med = (is_med[v] & near).sum(1)
            n_ctx = (is_ctx[v] & near).sum(1)
            mask[lo:hi] = n_med > n_ctx
            empty += int(((n_med + n_ctx) == 0).sum())
    return mask, empty


def job(a):
    """score_mesh.job with the HCP reference, grid and medial mask."""
    s, pattern, coords, do_si, tpl_faces, outdir, no_ref = a
    if no_ref:
        if '{H}' in pattern:
            w, f, n_lh = read_pair(pattern.format(s=s, H='{H}'))
        else:                                        # as score_mesh.job
            w, f, stamp = sm.read_mesh(pattern.format(s=s))
            m = sm.re.search(r'n_lh=(\d+)', stamp)
            n_lh = int(m.group(1)) if m else sm.N_LH_TPL
        gt = mask = None
    else:
        ref = hcp_ref(s)
        gt_w, gf, g_nlh = hcp_white(s)
        mpath = outdir / 'mask' / f'{s}.npz'
        if mpath.is_file():
            mask = np.load(mpath)['mask']
        else:
            mask, n_empty = medial_mask(gt_w, g_nlh, ref)
            np.savez_compressed(mpath, mask=mask, n_lh=g_nlh, n_unlabelled=n_empty,
                                gt_verts_world=gt_w.astype(np.float32), gt_faces=gf.astype(np.int32))
        if pattern == 'gt':
            w, f, n_lh = gt_w, gf, g_nlh
        elif '{H}' in pattern:
            w, f, n_lh = read_pair(pattern.format(s=s, H='{H}'))
            if coords == 'surf':
                w = w + apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
        else:
            w, f, n_lh = sm.load_world(pattern, s, ref, coords, gt_w, g_nlh)
        gt = (gt_w, gf, g_nlh)
    same = f.shape == tpl_faces.shape and np.array_equal(f, tpl_faces)
    row = {'subject': s, 'faces_match_template': same}
    r, pairs = sm.score_mesh(w, f, n_lh, gt, mask, same, do_si)
    row.update(r)
    row.update(sm.nonmanifold(w, f, n_lh))
    if do_si:
        np.save(outdir / 'si' / f'{s}.npy', pairs)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    return row


if __name__ == '__main__':
    # score_mesh.main unchanged, with this job and the HCP trio (fork: workers see the patch)
    sm.job, sm.SETS = job, {'trio': TRIO}
    sm.main()
