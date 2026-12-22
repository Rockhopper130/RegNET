"""E1e: n=83 tables for Way A on the 0.5 mm grid, and paired tests (numbers only).

Reads E0 scorer CSVs (one row per subject):
    --field, --repair      E1e field only and field + repair
    --fast, --final        ours fast and ours clean-up (E0/v83)
    --fs                   FreeSurfer label-only (E2n83/scores/fs_orig.csv)
    --e1b                  1 mm field + repair (E1b/scores/h1_s0.01_repair.csv)
and per-subject JSONs in --fits (fit: <s>_timing.json, folds: <s>_folds.json) and
--rep (repair: <s>.json).
Writes into --out: per_subject.csv, mean_std.csv, paired.txt.
Paired test: difference = A - B (mm), mean, 90 % t CI, TOST p (margin --margin),
Wilcoxon p, count of subjects with A < B. gain kept = (fast - X) / (fast - clean-up).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = {'assd': 'p2s_mean_mm', 'hd90': 'p2s_hd90_mm', 'hd95': 'p2s_hd95_mm', 'hd99': 'p2s_hd99_mm',
           'm_assd': 'm_p2s_mean_mm', 'm_hd95': 'm_p2s_hd95_mm'}
MESH = {'si_exact_pct': 'si_exact_faces_pct', 'aspect_p99': 'q_aspect_p99', 'minang_p1': 'q_minang_p1_deg',
        'dihedral_mean': 'q_dihedral_mean_deg', 'handles': 'handles', 'components': 'components'}


def paired(a, b, margin):
    d = np.asarray(a) - np.asarray(b)
    n, m, se = len(d), d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    t90 = stats.t.ppf(0.95, n - 1)
    p_lo = 1 - stats.t.cdf((m + margin) / se, n - 1)
    p_hi = stats.t.cdf((m - margin) / se, n - 1)
    return {'n': n, 'mean_diff': m, 'ci90_lo': m - t90 * se, 'ci90_hi': m + t90 * se,
            'tost_p': max(p_lo, p_hi), 'wilcoxon_p': stats.wilcoxon(d).pvalue, 'a_better': int((d < 0).sum())}


def main():
    ap = argparse.ArgumentParser()
    for k in ('field', 'repair', 'fast', 'final', 'fs', 'e1b', 'fits', 'rep', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--margin', type=float, default=0.05)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rd = {k: pd.read_csv(Path(getattr(a, k)).expanduser()).set_index('subject')
          for k in ('field', 'repair', 'fast', 'final', 'fs', 'e1b')}
    subs = sorted(set.intersection(*[set(df.index) for df in rd.values()]))
    fits, rep = Path(a.fits).expanduser(), Path(a.rep).expanduser()
    rows = []
    for s in subs:
        r = {'subject': s}
        for m, df in rd.items():
            for k, c in {**METRICS, **MESH}.items():
                if c in df.columns:
                    r[f'{m}_{k}'] = float(df.loc[s, c])
        for m in ('field', 'repair', 'e1b'):
            for k in METRICS:
                r[f'{m}_{k}_gain_kept'] = (r[f'fast_{k}'] - r[f'{m}_{k}']) / (r[f'fast_{k}'] - r[f'final_{k}'])
        t = json.loads((fits / f'{s}_timing.json').read_text())
        fo = json.loads((fits / f'{s}_folds.json').read_text())
        p = json.loads((rep / f'{s}.json').read_text())
        r.update(dice_before=t['dice3_before'], dice_after_field=t['dice3_after_phi'],
                 res_mean=t['res_mm']['mean'], res_p95=t['res_mm']['p95'], res_max=t['res_mm']['max'],
                 central_detJ_min=t['detJ_min'], central_fold_pct_band3mm=t['fold_pct_band3mm'],
                 inv_err_mean=t['inv_consistency_mm']['mean'], inv_err_max=t['inv_consistency_mm']['max'],
                 cell_det_min=fo['cell_det_min'], cell_det_min_band3mm=fo['cell_det_min_band3mm'],
                 folded_cells_box=fo['cell_det_le0_count_box'], folded_cells_pct_box=fo['cell_det_le0_pct_box'],
                 folded_cells_band3mm=fo['cell_det_le0_count_band3mm'],
                 folded_cells_pct_band3mm=fo['cell_det_le0_pct_band3mm'],
                 grid_nodes=int(np.prod(t['grid'])), peak_alloc_GB=t['peak_alloc_GB'],
                 repair_rounds=p['rounds'], repair_pairs_left=p['pairs_left'], repair_moved_pct=p['moved_pct'],
                 repair_move_mean_mm=p['move_mean_of_moved_mm'], repair_move_max_mm=p['move_max_mm'],
                 repair_peak_GB=p['peak_alloc_GB'], repair_s=p['seconds'],
                 **{f't_{k}': x for k, x in t['seconds'].items()},
                 t_way_a_total=t['way_a_gpu_total_s'])
        r['t_fit_plus_repair'] = r['t_fit'] + r['repair_s']
        r['t_way_a_plus_repair'] = r['t_way_a_total'] + r['repair_s']
        rows.append(r)
    df = pd.DataFrame(rows).set_index('subject')
    df.to_csv(out / 'per_subject.csv')
    desc = df.agg(['count', 'mean', 'std', 'median', 'min', 'max']).T
    desc.to_csv(out / 'mean_std.csv')
    L = [f'n = {len(df)}; difference = A - B (mm); TOST margin {a.margin} mm; a_better = subjects with A < B']
    for an in ('repair', 'field'):
        for bn in ('fs', 'final', 'e1b'):
            for k in ('assd', 'hd95', 'm_assd'):
                t = paired(df[f'{an}_{k}'], df[f'{bn}_{k}'], a.margin)
                L.append(f"{an:6s} vs {bn:5s} {k:6s} diff {t['mean_diff']:+.4f} 90% CI [{t['ci90_lo']:+.4f}, "
                         f"{t['ci90_hi']:+.4f}] TOST p {t['tost_p']:.3g} Wilcoxon p {t['wilcoxon_p']:.3g} "
                         f"A better {t['a_better']}/{t['n']}")
    for m in ('field', 'repair', 'e1b', 'final', 'fs', 'fast'):
        si = df[f'{m}_si_exact_pct']
        L.append(f'{m:6s} crossing faces {si.mean():.5f} % ± {si.std():.5f}, subjects with 0: {(si == 0).sum()}'
                 f'/{len(si)}; aspect p99 {df[f"{m}_aspect_p99"].mean():.2f}')
    for m in ('field', 'repair', 'e1b'):
        for k in ('assd', 'hd95'):
            g = df[f'{m}_{k}_gain_kept']
            L.append(f'{m} {k} gain kept {g.mean():.4f} ± {g.std():.4f} (min {g.min():.3f}, max {g.max():.3f}), '
                     f'< 0.9: {(g < 0.9).sum()}')
    (out / 'paired.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    print(desc.to_string())


if __name__ == '__main__':
    main()
