"""
Which HCP aparc+aseg labels sit inside the pial surfaces?

Per subject, at native 0.7 mm: ray-parity fill of lh.pial and rh.pial, then
  1. a vertex check: the aparc+aseg / ribbon labels under the pial and white
     vertices (are the gii vertices on the cortex in voxel space?);
  2. per aparc+aseg label: voxel count and fraction inside the lh fill, the rh
     fill and either;
  3. Dice of candidate pial-interior label sets vs the fill and vs ribbon>0.
Numbers only. Writes per-subject CSVs and one summary JSON to --output_dir.

Run on the cluster (from S-RegNET):
    python utils/hcp_pial_label_probe.py --hcp_dir ~/shared_scratch/hcp_data \
        --subjects 100206,100307,100408,101107,102614 \
        --output_dir ~/shared_scratch/hcp_data/_qc/label_probe
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_mapping import LABEL_MAPPING
from make_white_sdf import inside_mask

CORTEX_A = [k for k, v in LABEL_MAPPING.items() if v in (1, 3)]
HIPPO_AMYG = [17, 53, 18, 54]
UNKNOWN_CTX = [1000, 2000]
WM_HYPO = [77]
CC = [251, 252, 253, 254, 255]


def load_surf_vox(path, ref):
    g = nib.load(str(path))
    return (apply_affine(np.linalg.inv(ref.affine), g.darrays[0].data.astype(np.float64)),
            np.asarray(g.darrays[1].data, dtype=np.int64))


def dice(a, b):
    s = a.sum() + b.sum()
    return 0.0 if s == 0 else float(2.0 * (a & b).sum() / s)


def vertex_labels(vox, vol):
    i = np.clip(np.rint(vox).astype(int), 0, np.array(vol.shape) - 1)
    u, c = np.unique(vol[i[:, 0], i[:, 1], i[:, 2]], return_counts=True)
    o = np.argsort(-c)
    return {int(k): round(float(n) / len(vox), 4) for k, n in zip(u[o][:8], c[o][:8])}


def probe(subj_dir):
    sid = subj_dir.name
    ref = nib.load(str(subj_dir / 'T1w' / 'aparc+aseg.nii.gz'))
    aseg = np.asarray(ref.dataobj).astype(np.int32)
    ribbon = np.asarray(nib.load(str(subj_dir / 'T1w' / 'ribbon.nii.gz')).dataobj).astype(np.int32)
    surf = subj_dir / 'Native_surf'

    out = {'subject': sid, 'shape': list(aseg.shape),
           'zooms': [float(z) for z in ref.header.get_zooms()[:3]],
           'axcodes': ''.join(nib.aff2axcodes(ref.affine)), 'vertex_check': {}}
    fills = {}
    for h in 'LR':
        for s in ('pial', 'white'):
            vox, faces = load_surf_vox(surf / f'{sid}.{h}.{s}.native.surf.gii', ref)
            out['vertex_check'][f'{h}.{s}'] = {
                'n_verts': len(vox),
                'outside_volume': int(((vox < -0.5) | (vox > np.array(aseg.shape) - 0.5)).any(1).sum()),
                'aparc_aseg_top': vertex_labels(vox, aseg),
                'ribbon': vertex_labels(vox, ribbon)}
            fills[f'{h}.{s}'] = inside_mask(vox, faces, aseg.shape)

    lh, rh = fills['L.pial'], fills['R.pial']
    pial = lh | rh
    white = fills['L.white'] | fills['R.white']
    out['pial_fill_voxels'] = {'lh': int(lh.sum()), 'rh': int(rh.sum()), 'overlap_lh_rh': int((lh & rh).sum())}

    rows = []
    for lab in np.unique(aseg):
        m = aseg == lab
        n = int(m.sum())
        rows.append({'label': int(lab), 'n_vox': n,
                     'in_lh_pial': (lh & m).sum() / n, 'in_rh_pial': (rh & m).sum() / n,
                     'in_pial': (pial & m).sum() / n, 'in_white': (white & m).sum() / n,
                     'in_ribbon': ((ribbon > 0) & m).sum() / n,
                     'mapped_class': LABEL_MAPPING.get(int(lab), 0)})

    isin = lambda labs: np.isin(aseg, labs)
    a = isin(CORTEX_A)
    inside_majority = [r['label'] for r in rows if r['label'] != 0 and r['in_pial'] > 0.5]
    cands = {
        'a_LM_1u3': a,
        'b_a+unknown1000/2000': a | isin(UNKNOWN_CTX),
        'c_a+hippo+amyg': a | isin(HIPPO_AMYG),
        'd_ribbon>0': ribbon > 0,
        'e_a+WMhypo77': a | isin(WM_HYPO),
        'f_a+77+CC251-255': a | isin(WM_HYPO + CC),
        'g_a+77+CC+1000/2000': a | isin(WM_HYPO + CC + UNKNOWN_CTX),
        'h_a+77+CC+1000/2000+hippo+amyg': a | isin(WM_HYPO + CC + UNKNOWN_CTX + HIPPO_AMYG),
        'i_labels_>50%_in_pial': isin(inside_majority),
        'j_ribbon>0_or_a': (ribbon > 0) | a,
    }
    out['labels_>50%_in_pial'] = inside_majority
    out['dice'] = {k: {'vs_pial_fill': dice(v, pial), 'vs_ribbon': dice(v, ribbon > 0),
                       'vox': int(v.sum())} for k, v in cands.items()}
    out['dice']['white_fill_ref'] = {'white_fill_vs_ribbon_wm': dice(white, np.isin(ribbon, [2, 41])),
                                     'pial_fill_vs_ribbon': dice(pial, ribbon > 0)}
    return out, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hcp_dir', required=True)
    ap.add_argument('--subjects', required=True)
    ap.add_argument('--output_dir', required=True)
    args = ap.parse_args()
    od = Path(args.output_dir).expanduser()
    od.mkdir(parents=True, exist_ok=True)

    summary = []
    for sid in args.subjects.split(','):
        out, rows = probe(Path(args.hcp_dir).expanduser() / sid)
        with open(od / f'{sid}_labels.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            for r in sorted(rows, key=lambda r: -r['n_vox']):
                w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
        summary.append(out)
        print(json.dumps(out['dice'], indent=1), flush=True)
    (od / 'summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
