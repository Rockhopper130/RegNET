"""E6 tables from utils/e6_chain.py JSONs (+ the SynthSeg vs FreeSurfer seg35 reference Dice).
Numbers only. Writes into --out:
    per_subject.csv        one row per subject x method: mean Dice, class-3 Dice, health
    structure_dice.csv     mean Dice per structure per method (vs SynthSeg and vs GT seg35)
    summary.md             markdown tables: method means, worst structures, field health

    python experiments/E6/e6_summary.py --chain <E6>/chain --out <E6>/summary
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse              # noqa: E402
import csv                   # noqa: E402
import json                  # noqa: E402
import sys                   # noqa: E402
from multiprocessing import Pool   # noqa: E402
from pathlib import Path     # noqa: E402

import numpy as np           # noqa: E402
import nibabel as nib        # noqa: E402

_ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from e6_chain import DATA, STRUCT, NAMES, seg35_fs, dice_rows   # noqa: E402

ORDER = ['ours_affine', 'ours_network', 'ours_refined', 'ours_wayA', 'ours_wayA_e1f', 'ants', 'synthmorph']


def ref_job(s):
    syn = np.asarray(nib.load(str(DATA / 'oasis_synthseg/oasis_data_synthseg_version1' / s /
                                  'norm_synthseg.nii.gz')).dataobj).astype(np.int16)
    gt, _ = seg35_fs(DATA / 'scans' / s / 'seg35.nii.gz')
    return dice_rows(gt, syn, STRUCT)


def ms(x):
    x = np.asarray([v for v in x if v is not None and v == v], float)
    return f'{x.mean():.3f} ± {x.std():.3f}' if len(x) else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chain', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=16)
    a = ap.parse_args()
    ch, out = Path(a.chain).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    R = {m: [json.loads(p.read_text()) for p in sorted((ch / m).glob('*.json'))]
         for m in ORDER if (ch / m).is_dir()}
    subs = sorted({r['subject'] for rr in R.values() for r in rr})
    with Pool(a.workers) as p:
        ref = dict(zip(subs, p.map(ref_job, subs)))
    cols = ['subject', 'method', 'dice_synthseg_mean', 'dice_gt_mean', 'dice_class3_synthseg',
            'fold_central_brain_pct', 'fold_cell_brain_pct', 'fold_cell_box_pct', 'detJ_min_cell',
            'detJ_p1', 'detJ_p99', 'logdetJ_std', 'ic_mean', 'ic_p99', 'ic_max',
            'native_svf_fold_cell_brain_pct', 'native_svf_fold_central_brain_pct',
            'native_wayA_fold_cell_brain_pct', 'native_wayA_fold_central_brain_pct', 'seconds']
    rows = []
    for m, rr in R.items():
        for r in rr:
            row = {k: r.get(k) for k in cols}
            ic = r.get('ic_mm') or {}
            row.update(ic_mean=ic.get('mean'), ic_p99=ic.get('p99'), ic_max=ic.get('max'))
            for comp in ('svf', 'wayA'):
                n = (r.get('native') or {}).get(comp) or {}
                row[f'native_{comp}_fold_cell_brain_pct'] = n.get('fold_cell_brain_pct')
                row[f'native_{comp}_fold_central_brain_pct'] = n.get('fold_central_brain_pct')
            rows.append(row)
    with open(out / 'per_subject.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    sd = {}
    with open(out / 'structure_dice.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['label', 'name', 'synthseg_vs_gt'] + [f'{m}_vs_synthseg' for m in R] +
                    [f'{m}_vs_gt' for m in R])
        for L in STRUCT:
            k = str(L)
            refv = np.nanmean([ref[s][k] for s in subs])
            a_ = [np.nanmean([r['dice_synthseg'][k] for r in R[m]]) for m in R]
            b_ = [np.nanmean([r['dice_gt'][k] for r in R[m]]) for m in R]
            sd[L] = (refv, dict(zip(R, a_)), dict(zip(R, b_)))
            wr.writerow([L, NAMES[L], f'{refv:.4f}'] + [f'{x:.4f}' for x in a_ + b_])
    md = [f'n subjects: {len(subs)}; methods: ' + ', '.join(f'{m} ({len(R[m])})' for m in R), '',
          '## Method means (mean ± std over subjects)', '',
          '| Method | Dice vs SynthSeg (31 structures) | Dice vs GT seg35 | Class-3 Dice vs SynthSeg |',
          '|---|---|---|---|']
    for m, rr in R.items():
        md.append(f'| {m} | {ms([r["dice_synthseg_mean"] for r in rr])} | '
                  f'{ms([r["dice_gt_mean"] for r in rr])} | {ms([r["dice_class3_synthseg"] for r in rr])} |')
    md.append(f'| reference: GT seg35 vs SynthSeg | {ms([np.nanmean(list(ref[s].values())) for s in subs])} | | |')
    md += ['', '## Per structure (mean Dice vs SynthSeg)', '',
           '| Structure | SynthSeg vs GT | ' + ' | '.join(R) + ' |', '|---|---|' + '---|' * len(R)]
    for L in STRUCT:
        refv, a_, _ = sd[L]
        md.append(f'| {NAMES[L]} | {refv:.3f} | ' + ' | '.join(f'{a_[m]:.3f}' for m in R) + ' |')
    for m in R:
        worst = sorted(STRUCT, key=lambda L: sd[L][1][m])[:6]
        md.append(f'\nWorst 6 for {m}: ' + ', '.join(f'{NAMES[L]} {sd[L][1][m]:.3f}' for L in worst))
    md += ['', '## Field health of the composed pull map, 1 mm grid, brain voxels (mean ± std)', '',
           '| Method | Folded, central (%) | Folded cells, one-sided (%) | Smallest corner det | det J p1 | det J p99 | std log det J | Inverse error mean (mm) | p99 (mm) | max (mm) |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for m, rr in R.items():
        sel = [x for x in rows if x['method'] == m]
        g = lambda k: ms([x[k] for x in sel])   # noqa: E731
        md.append(f'| {m} | {g("fold_central_brain_pct")} | {g("fold_cell_brain_pct")} | {g("detJ_min_cell")} | '
                  f'{g("detJ_p1")} | {g("detJ_p99")} | {g("logdetJ_std")} | {g("ic_mean")} | {g("ic_p99")} | {g("ic_max")} |')
    md += ['', '## Native grids (no resampling), brain cells (%)', '',
           '| Method | SVF central | SVF one-sided | Way A central | Way A one-sided |', '|---|---|---|---|---|']
    for m in R:
        sel = [x for x in rows if x['method'] == m]
        if sel and sel[0]['native_svf_fold_cell_brain_pct'] is not None:
            g = lambda k: ms([x[k] for x in sel])   # noqa: E731
            md.append(f'| {m} | {g("native_svf_fold_central_brain_pct")} | {g("native_svf_fold_cell_brain_pct")} | '
                      f'{g("native_wayA_fold_central_brain_pct")} | {g("native_wayA_fold_cell_brain_pct")} |')
    md += ['', '## Folded cells by SynthSeg tissue class (composed map, %)', '',
           '| Method | cortex | other brain | white interior | CSF |', '|---|---|---|---|---|']
    for m, rr in R.items():
        if rr and rr[0].get('fold_cell_pct_by_class'):
            md.append(f'| {m} | ' + ' | '.join(ms([r['fold_cell_pct_by_class'][c] for r in rr])
                                             for c in ('cortex', 'other_brain', 'white_interior', 'csf')) + ' |')
    (out / 'summary.md').write_text('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
