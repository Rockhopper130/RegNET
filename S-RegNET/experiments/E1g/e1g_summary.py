"""E1g: n=83 tables for Way A, 0.5 mm grid, 8-corner fold term, and paired tests (numbers only).

Reads E0 scorer CSVs (one row per subject): --field, --repair (E1g), --fast, --final (E0/v83),
--fs (E2n83 FreeSurfer label-only), --e1e (0.5 mm central term + repair), --e1f (1 mm 8-corner
term + repair). Per-subject JSONs: --fits (<s>_timing.json, <s>_folds.json from utils/e1g_fit.py),
--rep (<s>.json from experiments/E1f/e1f_repair.py). Writes per_subject.csv, mean_std.csv, paired.txt into --out.
Paired test (utils/e1e_summary.paired): difference = A - B (mm), 90 % t CI, TOST p, Wilcoxon p,
subjects with A < B. gain kept = (fast - X) / (fast - clean-up).
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from e1e_summary import METRICS, MESH, paired                            # noqa: E402

CSVS = ('field', 'repair', 'fast', 'final', 'fs', 'e1e', 'e1f')
OURS = ('field', 'repair', 'e1e', 'e1f')


def main():
    ap = argparse.ArgumentParser()
    for k in CSVS + ('fits', 'rep', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--margin', type=float, default=0.05)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    rd = {k: pd.read_csv(Path(getattr(a, k)).expanduser()).set_index('subject') for k in CSVS}
    subs = sorted(set.intersection(*[set(df.index) for df in rd.values()]))
    fits, rep = Path(a.fits).expanduser(), Path(a.rep).expanduser()
    rows = []
    for s in subs:
        r = {'subject': s}
        for m, df in rd.items():
            for k, c in {**METRICS, **MESH}.items():
                if c in df.columns:
                    r[f'{m}_{k}'] = float(df.loc[s, c])
        for m in OURS:
            for k in METRICS:
                r[f'{m}_{k}_gain_kept'] = (r[f'fast_{k}'] - r[f'{m}_{k}']) / (r[f'fast_{k}'] - r[f'final_{k}'])
        t = json.loads((fits / f'{s}_timing.json').read_text())
        fo = json.loads((fits / f'{s}_folds.json').read_text())
        p = json.loads((rep / f'{s}.json').read_text())
        r.update(dice_before=t['dice3_before'], dice_after_field=t['dice3_after_phi'],
                 res_mean=t['res_mm']['mean'], res_p95=t['res_mm']['p95'], res_max=t['res_mm']['max'],
                 central_detJ_min=t['detJ_min'], extra_iters=t['extra_iters'], grid_cells_nodes=t['grid'],
                 inv_err_mean=t['inv_consistency_mm']['mean'], inv_err_max=t['inv_consistency_mm']['max'],
                 cells=fo['cells'], cells_band3mm=fo['cells_band3mm'],
                 **{k: x for k, x in fo.items() if k.startswith(('cell_det', 'f16_'))},
                 peak_alloc_GB=t['peak_alloc_GB'], gpu=t['gpu'],
                 repair_device=p['device'], repair_rounds=p['rounds'], repair_pairs_left=p['pairs_left'],
                 repair_moved_pct=p['moved_pct'], repair_move_mean_mm=p['move_mean_of_moved_mm'],
                 repair_move_max_mm=p['move_max_mm'], repair_peak_GB=p['peak_alloc_GB'], t_repair=p['seconds'],
                 **{f't_{k}': x for k, x in t['seconds'].items()}, t_way_a_total=t['way_a_gpu_total_s'])
        rows.append(r)
    df = pd.DataFrame(rows).set_index('subject')
    df.to_csv(out / 'per_subject.csv')
    desc = df.drop(columns=['gpu', 'repair_device', 'grid_cells_nodes']).agg(
        ['count', 'mean', 'std', 'median', 'min', 'max']).T
    desc.to_csv(out / 'mean_std.csv')
    L = [f'n = {len(df)}; difference = A - B (mm); TOST margin {a.margin} mm; a_better = subjects with A < B']
    for an in ('repair', 'field'):
        for bn in ('fs', 'final', 'e1e', 'e1f'):
            for k in ('assd', 'hd95', 'm_assd'):
                t = paired(df[f'{an}_{k}'], df[f'{bn}_{k}'], a.margin)
                L.append(f"{an:6s} vs {bn:5s} {k:6s} diff {t['mean_diff']:+.4f} 90% CI [{t['ci90_lo']:+.4f}, "
                         f"{t['ci90_hi']:+.4f}] TOST p {t['tost_p']:.3g} Wilcoxon p {t['wilcoxon_p']:.3g} "
                         f"A better {t['a_better']}/{t['n']}")
    for m in CSVS:
        si = df[f'{m}_si_exact_pct']
        L.append(f'{m:6s} ASSD {df[f"{m}_assd"].mean():.4f} HD95 {df[f"{m}_hd95"].mean():.4f} '
                 f'crossing faces {si.mean():.5f} % ± {si.std():.5f}, subjects with 0: {(si == 0).sum()}'
                 f'/{len(si)}; aspect p99 {df[f"{m}_aspect_p99"].mean():.2f}')
    for m in OURS:
        for k in ('assd', 'hd95', 'm_assd'):
            g = df[f'{m}_{k}_gain_kept']
            L.append(f'{m} {k} gain kept {g.mean():.4f} ± {g.std():.4f} (min {g.min():.3f}, max {g.max():.3f}), '
                     f'< 0.9: {(g < 0.9).sum()}')
    for c in ('cell_det_le0_count_box', 'f16_cell_det_le0_count_box', 'cell_det_le0_count_band3mm'):
        L.append(f'{c}: subjects with > 0: {(df[c] > 0).sum()}/{len(df)}, total {df[c].sum()}')
    L.append(f'cell_det_min: min {df.cell_det_min.min():.4f}, mean {df.cell_det_min.mean():.4f}; '
             f'f16 min {df.f16_cell_det_min.min():.4f}; extra steps used by {(df.extra_iters > 0).sum()} subjects '
             f'(max {df.extra_iters.max()})')
    L.append(f'repair on cpu: {(df.repair_device == "cpu").sum()} subjects; pairs left > 0: '
             f'{(df.repair_pairs_left > 0).sum()}')
    (out / 'paired.txt').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))
    print(desc.to_string())


if __name__ == '__main__':
    main()
