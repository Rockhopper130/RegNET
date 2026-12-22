"""White-surface baselines that read only the label map our method reads:
class 3 of scans/<s>/synthseg_white_onehot_v1.npy, split into lh / rh by the nearest
left vs right SynthSeg label (pp_common.hemi_masks), as the paper's
'SynthSeg mask, marching cubes' row (main_metrics.mc_mesh).

    mc_raw     marching cubes per hemisphere (synthseg_topology_baseline.surface_of), no repair
    topo_fill  per hemisphere, the set grown from its deepest voxel by adding only simple
               points (topo_fill.grow, (18, 6) = what marching cubes counts), so genus 0
               by construction; then the same marching cubes

--level: marching-cubes level. At 0.5 (the paper's MC rows) voxels that touch only
by an edge or corner tie and pinch the surface (non-manifold edges, inflated handle
counts); 0.49 breaks every tie the same way. Output dirs get a _l049 suffix off 0.5.

Writes <out>/<method>/<s>.surf (FreeSurfer, world - volume centre, lh then rh, 'n_lh='
stamp; score with utils/score_mesh.py --coords surf) and <out>/topo_fill/<s>_topo.nii.gz
(0 bg, 1 lh, 2 rh). CPU only. Numbers only.

    python utils/label_map_baselines.py --subjects trio --out <dir> [--lut <simple_lut_18_6.npy>]
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine

import score_mesh as sm                         # puts the repo + pp_campaign code on sys.path
from pp_common import hemi_masks
from skimage.measure import marching_cubes
from topo_fill import grow, simple_lut

SYNTHSEG = sm.DATA / 'oasis_synthseg/oasis_data_synthseg_version1/{s}/norm_synthseg.nii.gz'
LUT = None


def surface_of(mask, ref, level):
    """synthseg_topology_baseline.surface_of with the level as a parameter."""
    v, f = marching_cubes(np.pad(mask, 1).astype(np.float32), level)[:2]
    return apply_affine(ref.affine, v - 1.0), f.astype(np.int64)


def write_surf(path, hemis, ref, s):
    (vl, fl), (vr, fr) = hemis
    cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.freesurfer.write_geometry(str(path), (np.concatenate([vl, vr]) - cras).astype(np.float32),
                                  np.concatenate([fl, fr + len(vl)]).astype(np.int32),
                                  create_stamp=f'n_lh={len(vl)} subject={s}')


def run(s, out, level):
    sd, ref = sm.subject_ref(s)
    mask = np.asarray(np.load(sd / 'synthseg_white_onehot_v1.npy', mmap_mode='r')[3]) > 0.5
    labels = np.asanyarray(nib.load(str(SYNTHSEG).format(s=s)).dataobj).astype(np.int64)
    lh, rh = hemi_masks(mask, labels)
    tag = '' if level == 0.5 else f'_l{str(level).replace(".", "")}'
    write_surf(out / f'mc_raw{tag}' / f'{s}.surf', [surface_of(m, ref, level) for m in (lh, rh)], ref, s)
    topo = [grow(m, LUT) for m in (lh, rh)]
    write_surf(out / f'topo_fill{tag}' / f'{s}.surf', [surface_of(m, ref, level) for m in topo], ref, s)
    nib.save(nib.Nifti1Image((topo[0] + 2 * topo[1]).astype(np.uint8), ref.affine),
             str(out / f'topo_fill{tag}' / f'{s}_topo.nii.gz'))
    kept = [f'{h} {int(t.sum())}/{int(m.sum())} vox' for h, t, m in zip(('lh', 'rh'), topo, (lh, rh))]
    print(f'[baselines] {s}: topo_fill kept ' + ', '.join(kept), flush=True)


def main():
    ap = argparse.ArgumentParser(description='mc_raw and topo_fill white meshes from the SynthSeg map')
    ap.add_argument('--subjects', required=True, help='trio | comma list')
    ap.add_argument('--out', required=True)
    ap.add_argument('--lut', default=None, help='cached simple_lut_18_6.npy (built if missing)')
    ap.add_argument('--level', type=float, default=0.5)
    ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    global LUT
    LUT = simple_lut(Path(a.lut).expanduser() if a.lut else out / 'simple_lut_18_6.npy', 18, 32)
    subs = sm.SETS.get(a.subjects) or a.subjects.split(',')
    with Pool(min(a.workers, len(subs))) as p:
        p.starmap(run, [(s, out, a.level) for s in subs])


if __name__ == '__main__':
    main()
