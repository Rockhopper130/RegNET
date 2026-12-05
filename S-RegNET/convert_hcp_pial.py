"""
HCP aparc+aseg (0.7 mm, 260x311x260, LAS) -> FreeSurfer-conformed 256^3 1 mm
LIA grid, 5-class PIAL-interior labels. Nearest neighbour; one world frame, so
the native surfaces (gii, world mm) line up with the new affine unchanged. The
brain's bounding-box centre lands on the grid centre (voxel 127.5).

Classes: 0 bg, 1 EMPTY, 2 other brain, 3 pial-surface interior, 4 CSF.
Class 3 is chosen by PIAL_INTERIOR below (the one switch). 'ribbon' takes it
from FreeSurfer's ribbon.nii.gz (built from the surfaces: Dice 0.98 vs the
filled pial mesh at 1 mm, labels-only 'a' is 0.96); every other class comes from
aparc+aseg, and label-class-3 voxels outside the ribbon become background.
--rebuild re-derives the classes from the saved *_conf.nii.gz, no resampling.

Per subject, into <out_dir>/<id>/:
    seg_pial.nii.gz          5-class labels (uint8)
    seg_pial_onehot.npy      (5,256,256,256) uint8
    aparc+aseg_conf.nii.gz   conformed raw labels (to re-derive classes cheaply)
    ribbon_conf.nii.gz       conformed ribbon
--template <id> also writes <out_dir>/template_<id>/ with the same seg files
named template_pial_seg* plus template_pial_mesh_repaired.npz (verts_norm vs
the conformed grid) and template_prep_report.json.
--splits writes <out_dir>/{train,val}.txt from {train,val}_mahith.txt membership.

Usage (cluster, CPU, from S-RegNET):
    python convert_hcp_pial.py --hcp_dir ~/shared_scratch/hcp_data --subjects 100307,100408
    python convert_hcp_pial.py --hcp_dir ~/shared_scratch/hcp_data --all --workers 16 --splits
    python convert_hcp_pial.py --hcp_dir ~/shared_scratch/hcp_data --template 100206
"""

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import map_coordinates

from label_mapping import LABEL_MAPPING

SIZE = 256
CONFORMED = np.array([[-1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=float)   # LIA, 1 mm

# ---------------------------------------------------------------------------
# CLASS-3 SWITCH: which aparc+aseg labels make up the pial-surface interior.
# 'a' = LABEL_MAPPING cortex (class 1, incl. 1001-1035/2001-2035) + white-surface
# interior (class 3). The other sets add labels on top of 'a'; see
# utils/hcp_pial_label_probe.py for how each scores against the pial fill.
PIAL_INTERIOR = 'ribbon'
PIAL_INTERIOR_EXTRA = {
    'ribbon': [],
    'a': [],
    'b': [1000, 2000],                                  # "unknown" cortex
    'c': [17, 53, 18, 54],                              # hippocampus, amygdala
    'f': [77, 251, 252, 253, 254, 255],                 # WM hypointensities, corpus callosum
    'g': [77, 251, 252, 253, 254, 255, 1000, 2000],
}
# ---------------------------------------------------------------------------


def build_lut():
    lut = np.zeros(3000, dtype=np.uint8)
    for src, dst in LABEL_MAPPING.items():
        lut[src] = 3 if dst in (1, 3) else dst
    lut[PIAL_INTERIOR_EXTRA[PIAL_INTERIOR]] = 3
    return lut


LUT = build_lut()


def classes(aparc, ribbon):
    seg5 = LUT[aparc]
    if PIAL_INTERIOR == 'ribbon':
        seg5[seg5 == 3] = 0
        seg5[ribbon > 0] = 3
    return seg5


def conformed_affine(img, labels):
    """LIA 1 mm affine whose voxel 127.5 is the world centre of the brain bbox."""
    idx = np.argwhere(labels > 0)
    corners = np.stack([idx.min(0), idx.max(0)])
    world = nib.affines.apply_affine(img.affine, corners)
    centre = world.mean(0)
    aff = np.eye(4)
    aff[:3, :3] = CONFORMED
    aff[:3, 3] = centre - CONFORMED @ np.full(3, (SIZE - 1) / 2)
    return aff, np.abs(world[1] - world[0]) + np.abs(np.diag(img.affine)[:3])


def resample(img, affine):
    vox_map = np.linalg.inv(img.affine) @ affine
    ijk = np.indices((SIZE,) * 3, dtype=np.float32).reshape(3, -1)
    src = vox_map[:3, :3] @ ijk + vox_map[:3, 3:]
    out = map_coordinates(np.asarray(img.dataobj), src, order=0, mode='constant', cval=0)
    return out.reshape((SIZE,) * 3)


def to_one_hot(seg5):
    return np.stack([(seg5 == c) for c in range(5)]).astype(np.uint8)


def conform_subject(subj_dir):
    """Conform one subject; returns (seg5, aparc_conf, ribbon_conf, affine, stats)."""
    t1w = subj_dir / 'T1w'
    img = nib.load(str(t1w / 'aparc+aseg.nii.gz'))
    labels = np.asarray(img.dataobj).astype(np.int32)
    aff, extent = conformed_affine(img, labels)
    aparc = resample(img, aff).astype(np.int16)
    ribbon = resample(nib.load(str(t1w / 'ribbon.nii.gz')), aff).astype(np.uint8)
    seg5 = classes(aparc, ribbon)
    vox_ml = float(np.prod(img.header.get_zooms()[:3]))
    nz = np.argwhere(aparc > 0)
    stats = {
        'subject': subj_dir.name,
        'native_shape': 'x'.join(map(str, labels.shape)),
        'brain_extent_mm': 'x'.join(f'{e:.1f}' for e in extent),
        'brain_ml_native': round((labels > 0).sum() * vox_ml / 1000, 2),
        'brain_ml_conf': round(len(nz) / 1000, 2),
        'min_margin_vox': int(min(nz.min(), (SIZE - 1 - nz.max(0)).min())),
        'class3_ml_conf': round((seg5 == 3).sum() / 1000, 2),
    }
    return seg5, aparc, ribbon, aff, stats


def save_subject(out, prefix, seg5, aparc, ribbon, aff):
    out.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(seg5.astype(np.uint8), aff), str(out / f'{prefix}.nii.gz'))
    np.save(out / f'{prefix}_onehot.npy', to_one_hot(seg5))
    nib.save(nib.Nifti1Image(aparc, aff), str(out / 'aparc+aseg_conf.nii.gz'))
    nib.save(nib.Nifti1Image(ribbon, aff), str(out / 'ribbon_conf.nii.gz'))


def convert_one(job):
    hcp_dir, sid, overwrite, rebuild = job
    out = hcp_dir / sid
    if not (overwrite or rebuild) and (out / 'seg_pial_onehot.npy').exists() and (out / 'ribbon_conf.nii.gz').exists():
        return {'subject': sid, 'status': 'skipped'}
    try:
        if rebuild:
            img = nib.load(str(out / 'aparc+aseg_conf.nii.gz'))
            aparc, aff = np.asarray(img.dataobj).astype(np.int16), img.affine
            ribbon = np.asarray(nib.load(str(out / 'ribbon_conf.nii.gz')).dataobj)
            seg5 = classes(aparc, ribbon)
            stats = {'subject': sid, 'class3_ml_conf': round((seg5 == 3).sum() / 1000, 2)}
        else:
            seg5, aparc, ribbon, aff, stats = conform_subject(hcp_dir / sid)
        save_subject(out, 'seg_pial', seg5, aparc, ribbon, aff)
        return {**stats, 'status': 'ok'}
    except Exception as e:  # noqa: BLE001 - logged per subject, run continues
        return {'subject': sid, 'status': f'error: {e}'}


def build_template(hcp_dir, sid):
    from prepare_hcp_template import process_surface_pair
    seg5, aparc, ribbon, aff, stats = conform_subject(hcp_dir / sid)
    out = hcp_dir / f'template_{sid}'
    save_subject(out, 'template_pial_seg', seg5, aparc, ribbon, aff)
    ref = nib.load(str(out / 'template_pial_seg.nii.gz'))
    surf = hcp_dir / sid / 'Native_surf'
    st0, st1 = process_surface_pair(surf / f'{sid}.L.pial.native.surf.gii',
                                    surf / f'{sid}.R.pial.native.surf.gii',
                                    ref, out / 'template_pial_mesh_repaired.npz', surf_name='Pial')
    report = {'subject': sid, 'pial_interior': PIAL_INTERIOR, 'conform': stats,
              'pial_self_intersections_before': st0, 'pial_self_intersections_after': st1}
    (out / 'template_prep_report.json').write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report, indent=1, default=float))


def split_ids(path):
    ids = []
    for line in Path(path).read_text().split():
        parts = Path(line).parts
        ids.append(parts[parts.index('T1w') - 1] if 'T1w' in parts else line)
    return ids


def main():
    ap = argparse.ArgumentParser(description='HCP aparc+aseg -> conformed 256^3 pial 5-class one-hot')
    ap.add_argument('--hcp_dir', required=True, help='dir with <id>/T1w, <id>/Native_surf, *_mahith.txt')
    ap.add_argument('--subjects', default='', help='comma list of subject ids')
    ap.add_argument('--all', action='store_true', help='every numeric subject dir in --hcp_dir')
    ap.add_argument('--template', default='', help='subject id to build template_<id>/ from')
    ap.add_argument('--splits', action='store_true', help='write train.txt/val.txt (template excluded)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--rebuild', action='store_true',
                    help='re-derive classes from saved *_conf.nii.gz (after changing PIAL_INTERIOR)')
    args = ap.parse_args()
    hcp_dir = Path(args.hcp_dir).expanduser()
    print(f'[hcp_pial] class 3 = set {PIAL_INTERIOR!r}, extra labels {PIAL_INTERIOR_EXTRA[PIAL_INTERIOR]}')

    if args.template:
        build_template(hcp_dir, args.template)

    sids = [s for s in args.subjects.split(',') if s]
    if args.all:
        sids = sorted(p.name for p in hcp_dir.iterdir() if p.name.isdigit())
    if sids:
        stats_path = hcp_dir / '_logs' / 'conform_stats.csv'
        stats_path.parent.mkdir(exist_ok=True)
        rows = []
        with Pool(args.workers) as pool:
            for i, r in enumerate(pool.imap_unordered(convert_one, [(hcp_dir, s, args.overwrite, args.rebuild) for s in sids])):
                rows.append(r)
                if r['status'] != 'ok' or i % 50 == 0:
                    print(f'[hcp_pial] {i + 1}/{len(sids)} {r}', flush=True)
        fields = sorted({k for r in rows for k in r}, key=lambda k: (k != 'subject', k))
        with open(stats_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)
        print(f'[hcp_pial] ok {sum(r["status"] == "ok" for r in rows)} / skipped '
              f'{sum(r["status"] == "skipped" for r in rows)} / failed '
              f'{sum(r["status"].startswith("error") for r in rows)} -> {stats_path}')

    if args.splits:
        for split in ('train', 'val'):
            ids = [s for s in split_ids(hcp_dir / f'{split}_mahith.txt') if s != (args.template or '100206')]
            have = [s for s in ids if (hcp_dir / s / 'seg_pial_onehot.npy').exists()]
            (hcp_dir / f'{split}.txt').write_text(
                ''.join(f'{hcp_dir / s / "seg_pial_onehot.npy"}\n' for s in have))
            print(f'[hcp_pial] {split}.txt: {len(have)} / {len(ids)} listed subjects have outputs')


if __name__ == '__main__':
    main()
