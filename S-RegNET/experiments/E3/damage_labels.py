"""E3 damage pilot: damaged SynthSeg label maps, and the inputs every arm reads,
rebuilt with the repo's own converter (convert_synthseg_one_hot.remap_to_onehot).

Per damage and subject, writes <out>/<damage>/scans/<s>/:
    norm_synthseg.nii.gz           damaged FreeSurfer-label map (clean map's grid and header)
    synthseg_white_onehot_v1.npy   remap_to_onehot(damaged map): the file every arm reads
    damage_changed.nii.gz          1 where the label changed, else 0
    damage.json                    damage, level, seed, voxel counts, bridge / hole centres
    seg4_white.nii.gz, seg4_white_onehot.npy, white_sdf_v1.npy, white_surf_v1.npz
                                   links to the clean subject's files (grid, printed metrics only)
and <out>/<damage>/meshes -> the clean meshes folder,
and <out>/<damage>/scans/OASIS_OAS1_0406_MR1 -> link to the template subject, so a config
whose template_seg_path sits in <out>/<damage>/scans finds the damaged subjects.

Damages (every random choice seeded from --seed and the subject number):
    none     the clean map, unchanged. The rebuilt one-hot is compared byte for byte
             with the existing synthseg_white_onehot_v1.npy (printed).
    bridges  thin bridges of white matter across sulci: a straight run of 1..--gap
             sulcal voxels (cortex, CSF or background) along one array axis between two
             white-matter voxels of the same hemisphere that are not connected inside a
             (2*--box+1)^3 box around the gap (6-connected class-3 map), drawn with a
             2 x 2 voxel cross-section (only sulcal voxels are overwritten).
             --n per hemisphere, centres at least --sep mm apart.
    holes    balls of white matter relabelled as that hemisphere's cortex: --n per hemisphere
             near the boundary (centre depth 1.5..2.5 mm in the class-3 map, radius
             --r_edge, cuts through thin blades) and --n_deep deep ones (depth >= 6 mm,
             radius --r_deep, closed cavities). Centres at least --sep mm apart.
    blocky   nearest-label resample to --block mm and back to 1 mm (each block takes the
             label at its centre voxel).
    labels   an external label map (--labels, e.g. SynthSeg on a damaged T1), resampled to
             the clean grid by nearest neighbour through the two affines.

    python experiments/E3/damage_labels.py --damage bridges --subjects trio --out <dir> [--seed 0]
Numbers only.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import score_mesh as sm                          # puts the repo on sys.path, DATA, SETS
from convert_synthseg_one_hot import remap_to_onehot
from label_mapping import LABEL_MAPPING

SYNTHSEG = sm.DATA / 'oasis_synthseg/oasis_data_synthseg_version1/{s}/norm_synthseg.nii.gz'
TEMPLATE = 'OASIS_OAS1_0406_MR1'
LINKS = ('seg4_white.nii.gz', 'seg4_white_onehot.npy', 'white_sdf_v1.npy', 'white_surf_v1.npz')
WM_LABEL = {2: 'lh', 41: 'rh'}
CORTEX_OF = {2: 3, 41: 42}
SULCAL = (0, 3, 42, 24)
SIX = ndimage.generate_binary_structure(3, 1)
LUT = np.zeros(max(LABEL_MAPPING) + 1, np.int64)
LUT[list(LABEL_MAPPING)] = list(LABEL_MAPPING.values())


def class3(lab):
    """label_mapping.remap_to_5class(lab) == 3, by lookup (same mapping, faster)."""
    return LUT[np.clip(lab, 0, len(LUT) - 1)] * (lab < len(LUT)) == 3


def shifted(a, k, axis):
    """b[x] = a[x + k e_axis], zero outside."""
    b = np.zeros_like(a)
    n = a.shape[axis]
    src = [slice(None)] * 3
    dst = [slice(None)] * 3
    if k >= 0:
        src[axis], dst[axis] = slice(k, n), slice(0, n - k)
    else:
        src[axis], dst[axis] = slice(0, n + k), slice(-k, n)
    b[tuple(dst)] = a[tuple(src)]
    return b


def bridges(lab, rng, a):
    m3 = class3(lab)
    gap_ok = np.isin(lab, SULCAL) & ~m3
    cands = []
    for ax in range(3):
        for g in range(1, a.gap + 1):
            ok = np.isin(shifted(lab, -1, ax), list(WM_LABEL)) & (shifted(lab, -1, ax) == shifted(lab, g, ax))
            for k in range(g):
                ok &= shifted(gap_ok, k, ax)
            for x in np.argwhere(ok):
                cands.append((x, ax, g))
    order = rng.permutation(len(cands))
    out, centres, count = lab.copy(), [], {'lh': 0, 'rh': 0}
    for i in order:
        x, ax, g = cands[i]
        e = np.eye(3, dtype=int)[ax]
        p, q = x - e, x + g * e
        hemi = WM_LABEL[int(lab[tuple(p)])]
        if count[hemi] >= a.n:
            if min(count.values()) >= a.n:
                break
            continue
        mid = (p + q) / 2.0
        if centres and np.min(np.linalg.norm(np.array([c for c, _ in centres]) - mid, axis=1)) < a.sep:
            continue
        lo = np.maximum(np.round(mid).astype(int) - a.box, 0)
        box = m3[lo[0]:lo[0] + 2 * a.box + 1, lo[1]:lo[1] + 2 * a.box + 1, lo[2]:lo[2] + 2 * a.box + 1]
        cc = ndimage.label(box, SIX)[0]
        if cc[tuple(p - lo)] == cc[tuple(q - lo)]:
            continue
        b, c = [i for i in range(3) if i != ax]
        eb, ec = np.eye(3, dtype=int)[b], np.eye(3, dtype=int)[c]
        for k in range(g):
            for db in (0, 1):
                for dc in (0, 1):
                    v = tuple(x + k * e + db * eb + dc * ec)
                    if gap_ok[v]:
                        out[v] = lab[tuple(p)]
        centres.append((mid, hemi))
        count[hemi] += 1
    return out, {'bridges_lh': count['lh'], 'bridges_rh': count['rh'], 'candidates': len(cands),
                 'centres': [[*map(float, c), h] for c, h in centres]}


def ball(r):
    k = int(np.ceil(r))
    g = np.mgrid[-k:k + 1, -k:k + 1, -k:k + 1]
    return np.argwhere((g ** 2).sum(0) <= r * r) - k


def holes(lab, rng, a):
    m3 = class3(lab)
    depth = ndimage.distance_transform_edt(m3)
    wm = np.isin(lab, list(WM_LABEL))
    out, centres, info = lab.copy(), [], {}
    for kind, sel, n, r in (('edge', wm & (depth >= 1.5) & (depth <= 2.5), a.n, a.r_edge),
                            ('deep', wm & (depth >= 6), a.n_deep, a.r_deep)):
        pts = np.argwhere(sel)
        pts = pts[rng.permutation(len(pts))]
        count = {'lh': 0, 'rh': 0}
        offs = ball(r)
        for x in pts:
            hemi = WM_LABEL[int(lab[tuple(x)])]
            if count[hemi] >= n:
                if min(count.values()) >= n:
                    break
                continue
            if centres and np.min(np.linalg.norm(np.array([c for c, _, _ in centres]) - x, axis=1)) < a.sep:
                continue
            v = x + offs
            v = v[np.all((v >= 0) & (v < np.array(lab.shape)), 1)]
            v = tuple(v.T)
            hit = lab[v] == lab[tuple(x)]
            out[tuple(c[hit] for c in v)] = CORTEX_OF[int(lab[tuple(x)])]
            centres.append((x.astype(float), hemi, kind))
            count[hemi] += 1
        info[f'holes_{kind}_lh'], info[f'holes_{kind}_rh'] = count['lh'], count['rh']
    info['centres'] = [[*map(float, c), h, k] for c, h, k in centres]
    return out, info


def blocky(lab, a):
    idx = [np.minimum(a.block * (np.arange(n) // a.block) + a.block // 2, n - 1) for n in lab.shape]
    return lab[np.ix_(*idx)], {}


def external(img, a):
    src = nib.load(a.labels_tpl.format(s=a._s))
    sl = np.asanyarray(src.dataobj).astype(np.int64)
    vox = np.stack(np.meshgrid(*[np.arange(n) for n in img.shape[:3]], indexing='ij'), -1).reshape(-1, 3)
    m = np.linalg.inv(src.affine) @ img.affine
    xyz = vox @ m[:3, :3].T + m[:3, 3]
    out = ndimage.map_coordinates(sl, xyz.T, order=0, cval=0).reshape(img.shape[:3])
    return out.astype(np.int64), {'labels_src': str(a.labels_tpl.format(s=a._s)),
                                  'src_shape': list(sl.shape),
                                  'src_zooms': [float(z) for z in src.header.get_zooms()[:3]]}


def run(s, a):
    img = nib.load(str(SYNTHSEG).format(s=s))
    lab = np.asanyarray(img.dataobj).astype(np.int64)
    seed = a.seed + int(s.split('_')[2])
    rng = np.random.default_rng(seed)
    if a.damage == 'bridges':
        out, info = bridges(lab, rng, a)
    elif a.damage == 'holes':
        out, info = holes(lab, rng, a)
    elif a.damage == 'blocky':
        out, info = blocky(lab, a)
    elif a.damage == 'labels':
        a._s = s
        out, info = external(img, a)
    else:
        out, info = lab.copy(), {}
    name = a.name or a.damage
    root = Path(a.out).expanduser() / name / 'scans'
    sd = root / s
    sd.mkdir(parents=True, exist_ok=True)
    tpl = root / TEMPLATE
    if not tpl.exists():
        os.symlink(sm.DATA / 'scans' / TEMPLATE, tpl)
    if not (root.parent / 'meshes').exists():          # code that maps /scans/ to /meshes/
        os.symlink(sm.DATA / 'meshes', root.parent / 'meshes')
    for f in LINKS:
        if not (sd / f).exists():
            os.symlink(sm.DATA / 'scans' / s / f, sd / f)
    nib.save(nib.Nifti1Image(out.astype(np.int32), img.affine, img.header), str(sd / 'norm_synthseg.nii.gz'))
    onehot = remap_to_onehot(out)
    np.save(sd / 'synthseg_white_onehot_v1.npy', onehot)
    changed = out != lab
    nib.save(nib.Nifti1Image(changed.astype(np.uint8), img.affine), str(sd / 'damage_changed.nii.gz'))
    c3_old, c3_new = class3(lab), onehot[3] > 0
    level = {k: getattr(a, k) for k in ('gap', 'box', 'n', 'n_deep', 'r_edge', 'r_deep', 'sep', 'block')}
    info.update({'subject': s, 'damage': a.damage, 'name': name, 'seed': seed, 'level': level,
                 'labels_changed_vox': int(changed.sum()),
                 'class3_added_vox': int((c3_new & ~c3_old).sum()),
                 'class3_removed_vox': int((c3_old & ~c3_new).sum()),
                 'class3_vox_clean': int(c3_old.sum()), 'class3_vox_damaged': int(c3_new.sum())})
    if a.damage == 'none':
        ref = np.load(sm.DATA / 'scans' / s / 'synthseg_white_onehot_v1.npy')
        info['rebuild_equal_existing'] = bool(ref.dtype == onehot.dtype and np.array_equal(ref, onehot))
    (sd / 'damage.json').write_text(json.dumps(info, indent=1))
    print(f'[damage] {name} {s}: ' + ', '.join(f'{k} {v}' for k, v in info.items()
                                              if k not in ('centres', 'level')), flush=True)


def main():
    ap = argparse.ArgumentParser(description='Damaged SynthSeg label maps and rebuilt arm inputs')
    ap.add_argument('--damage', required=True, choices=('none', 'bridges', 'holes', 'blocky', 'labels'))
    ap.add_argument('--name', default=None, help='output folder name (default: --damage)')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--gap', type=int, default=3, help='bridges: longest sulcal run, voxels')
    ap.add_argument('--box', type=int, default=8, help='bridges: half side of the connectivity box')
    ap.add_argument('--n', type=int, default=15, help='bridges / edge holes per hemisphere')
    ap.add_argument('--n_deep', type=int, default=5, help='deep holes per hemisphere')
    ap.add_argument('--r_edge', type=float, default=2.5)
    ap.add_argument('--r_deep', type=float, default=2.0)
    ap.add_argument('--sep', type=float, default=15.0, help='mm between damage centres')
    ap.add_argument('--block', type=int, default=3, help='blocky: block size, voxels (= mm)')
    ap.add_argument('--labels', dest='labels_tpl', default=None,
                    help="labels: path with {s}, e.g. <dir>/{s}/synthseg.nii.gz")
    a = ap.parse_args()
    for s in sm.SETS.get(a.subjects) or a.subjects.split(','):
        run(s, a)


if __name__ == '__main__':
    main()
