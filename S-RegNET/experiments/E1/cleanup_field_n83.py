"""Way A at n=83: collect one setting (and its _repair) into per-subject and
mean/std tables, next to the fast mesh and the clean-up (E0 scores). Numbers only.

Reads
    --fast, --final              E0 scorer CSVs (one row per subject)
    <root>/scores/<tag>/<s>.csv  E0 scorer, one CSV per subject (field only, field + repair)
    <root>/fits/<tag>/<s>.json   fit rows (leftover, det J, Dice, time); <s>_field.npz (det J)
    <root>/fits/<tag>_repair/<s>.json   repair size and time
Writes into --out
    per_subject.csv   one row per subject, columns <method>_<metric> for fast / field /
                      repair / cleanup, gain kept, folds, Dice, repair size, times
    mean_std.csv      mean, std, median, min, max of every numeric column
    paired.txt        paired differences field + repair (and field) minus clean-up:
                      mean, 95 % t CI, 90 % t CI, TOST p (margin --margin mm), Wilcoxon p
gain kept = (fast - X) / (fast - cleanup), per subject.

    python experiments/E1/cleanup_field_n83.py --root ~/shared_scratch/exp_20261216/E1b --tag h1_s0.01 \\
        --fast <E0>/v83/ours_fast.csv --final <E0>/v83/ours_final.csv --out <E1b>/summary
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
import nibabel as nib

V83 = Path('~/shared_scratch/paper_20261016/val83_com').expanduser()
COLS = {'assd': 'p2s_mean_mm', 'hd90': 'p2s_hd90_mm', 'hd95': 'p2s_hd95_mm', 'hd99': 'p2s_hd99_mm',
        'm_assd': 'm_p2s_mean_mm', 'm_hd95': 'm_p2s_hd95_mm', 'si_exact_pct': 'si_exact_faces_pct',
        'handles_lh': 'handles_lh', 'handles_rh': 'handles_rh', 'comp_lh': 'comp_lh', 'comp_rh': 'comp_rh',
        'q_minang_p1': 'q_minang_p1_deg', 'q_aspect_p99': 'q_aspect_p99',
        'q_dihedral_mean': 'q_dihedral_mean_deg'}
GAIN = ('assd', 'hd90', 'hd95', 'hd99', 'm_assd', 'm_hd95')


def read_csv(p):
    with open(p) as fh:
        return {r['subject']: r for r in csv.DictReader(fh)}


def folds(npz, s):
    """Grid points with det J <= 0: whole box and within 3 mm of the fast mesh."""
    z = np.load(npz)
    det = z['detJ'].astype(np.float32)
    nz, ny, nx = det.shape
    lo, h = z['lo'], float(z['h'])
    bad = np.argwhere(det <= 0)                                  # (k, 3) as z, y, x
    n_band = 0
    if len(bad):
        b, _ = nib.freesurfer.read_geometry(str(V83 / 'clean/before' / f'{s}.surf'))
        p = lo + h * bad[:, ::-1]
        n_band = int((cKDTree(b).query(p, distance_upper_bound=3.0)[0] <= 3.0).sum())
    return {'fold_count_box': int(len(bad)), 'fold_count_band3mm': n_band, 'grid_points': int(det.size)}


def paired(x, y, margin):
    d = np.asarray(x) - np.asarray(y)
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    t95, t90 = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.95, n - 1)
    p_lo = 1 - stats.t.cdf((m + margin) / se, n - 1)              # H0: d <= -margin
    p_hi = stats.t.cdf((m - margin) / se, n - 1)                  # H0: d >= +margin
    return {'n': n, 'mean_diff': m, 'sd_diff': d.std(ddof=1), 'ci95': (m - t95 * se, m + t95 * se),
            'ci90': (m - t90 * se, m + t90 * se), 'tost_p': max(p_lo, p_hi),
            't_test_p': stats.ttest_1samp(d, 0).pvalue, 'wilcoxon_p': stats.wilcoxon(d).pvalue}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--tag', default='h1_s0.01')
    ap.add_argument('--fast', required=True)
    ap.add_argument('--final', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--margin', type=float, default=0.05)
    a = ap.parse_args()
    root, out = Path(a.root).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    src = {'fast': read_csv(a.fast), 'cleanup': read_csv(a.final)}
    rows = []
    for s in sorted(src['fast']):
        sc = {m: root / 'scores' / t / f'{s}.csv' for m, t in (('field', a.tag), ('repair', f'{a.tag}_repair'))}
        jf = root / 'fits' / a.tag / f'{s}.json'
        jr = root / 'fits' / f'{a.tag}_repair' / f'{s}.json'
        if not (all(p.is_file() for p in sc.values()) and jf.is_file() and jr.is_file()):
            continue
        sr = {**src, **{m: read_csv(p) for m, p in sc.items()}}
        r = {'subject': s}
        for m in ('fast', 'field', 'repair', 'cleanup'):
            for k, c in COLS.items():
                r[f'{m}_{k}'] = float(sr[m][s][c])
        for m in ('field', 'repair'):
            for k in GAIN:
                r[f'{m}_{k}_gain_kept'] = ((r[f'fast_{k}'] - r[f'{m}_{k}'])
                                           / (r[f'fast_{k}'] - r[f'cleanup_{k}']))
        f, p = json.loads(jf.read_text()), json.loads(jr.read_text())
        r.update(dice_before=f['dice3_before'], dice_after_field=f['dice3_after_phi'],
                 res_mean=f['res_mm']['mean'], res_p95=f['res_mm']['p95'], res_max=f['res_mm']['max'],
                 fold_pct_band3mm=f['fold_pct_band3mm'], fold_pct_box=f['fold_pct_box'],
                 detJ_min=f['detJ_min'], detJ_p001_band=f['detJ_p001_band'],
                 inv_err_mean=f['inv_consistency_mm']['mean'], inv_err_max=f['inv_consistency_mm']['max'],
                 **folds(root / 'fits' / a.tag / f'{s}_field.npz', s),
                 repair_moved_pct=p['moved_pct'], repair_move_mean_mm=p['move_mean_of_moved_mm'],
                 repair_move_max_mm=p['move_max_mm'], repair_rounds=p['rounds'],
                 fit_s=f['fit_seconds'], repair_s=p['seconds'], field_plus_repair_s=f['fit_seconds'] + p['seconds'])
        rows.append(r)
    with open(out / 'per_subject.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    num = [k for k in rows[0] if k != 'subject']
    with open(out / 'mean_std.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['metric', 'n', 'mean', 'std', 'median', 'min', 'max'])
        for k in num:
            x = np.array([r[k] for r in rows], float)
            w.writerow([k, len(x), x.mean(), x.std(ddof=1), np.median(x), x.min(), x.max()])
    lines = [f'n = {len(rows)}; difference = X - cleanup (mm); TOST margin {a.margin} mm']
    for m in ('repair', 'field'):
        for k in ('assd', 'hd95', 'm_assd', 'm_hd95'):
            t = paired([r[f'{m}_{k}'] for r in rows], [r[f'cleanup_{k}'] for r in rows], a.margin)
            lines.append(f"{m:7s} {k:7s} mean {t['mean_diff']:+.4f} sd {t['sd_diff']:.4f} "
                         f"95% CI [{t['ci95'][0]:+.4f}, {t['ci95'][1]:+.4f}] "
                         f"90% CI [{t['ci90'][0]:+.4f}, {t['ci90'][1]:+.4f}] TOST p {t['tost_p']:.3g} "
                         f"t-test p {t['t_test_p']:.3g} Wilcoxon p {t['wilcoxon_p']:.3g}")
    for m in ('field', 'repair'):
        for k in ('assd', 'hd95'):
            g = np.array([r[f'{m}_{k}_gain_kept'] for r in rows])
            lines.append(f'{m} {k} gain kept < 0.9: {int((g < 0.9).sum())} of {len(g)}')
    worst = sorted(rows, key=lambda r: r['repair_assd_gain_kept'])[:5]
    lines.append('worst 5 by field + repair ASSD gain kept:')
    for r in worst:
        lines.append(f"  {r['subject']} assd fast/repair/cleanup {r['fast_assd']:.3f}/{r['repair_assd']:.3f}/"
                     f"{r['cleanup_assd']:.3f} gain {r['repair_assd_gain_kept']:.3f}; hd95 "
                     f"{r['fast_hd95']:.3f}/{r['repair_hd95']:.3f}/{r['cleanup_hd95']:.3f} gain "
                     f"{r['repair_hd95_gain_kept']:.3f}; repair moved {r['repair_moved_pct']:.2f} % "
                     f"max {r['repair_move_max_mm']:.2f} mm; field-only gain {r['field_assd_gain_kept']:.3f}")
    g = sorted(rows, key=lambda r: r['repair_assd_gain_kept'])
    lines.append(f"best / median / worst by field + repair ASSD gain kept: {g[-1]['subject']} "
                 f"{g[-1]['repair_assd_gain_kept']:.3f} / {g[len(g) // 2]['subject']} "
                 f"{g[len(g) // 2]['repair_assd_gain_kept']:.3f} / {g[0]['subject']} {g[0]['repair_assd_gain_kept']:.3f}")
    (out / 'paired.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
