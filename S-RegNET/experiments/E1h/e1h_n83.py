"""E1h: n=83 table for 0.5 mm Way A fields after the fold polish, and paired tests (numbers only).

--variant j8000 (default) uses E1g's weight-8000 fields as below. Any other variant (e.g. j300_it200_noextra)
uses E1h/fits/<variant> as the unpolished fields; every subject then goes through polish83/<variant>.

Per subject: if polish83/j8000/<s>_polish.json exists, the polished field is used (folds from
polish83/j8000/<s>_folds.json, scores from scores83/j8000[_repair]/<s>.csv); otherwise the E1g field
was already above --stop everywhere and is used as E1g wrote it (folds E1g/fits/.../<s>_folds.json,
scores E1g/scores/h0.5_s0.01_os_j8000[_repair]/<s>.csv).
Compared with E1g unpolished, E1e (0.5 mm, no 8-corner term), clean-up and FreeSurfer label-only.
Writes <out>/per_subject.csv, mean_std.csv, paired.txt. Difference = polished minus other (mm).

    python experiments/E1h/e1h_n83.py --out ~/shared_scratch/exp_20261216/E1h/summary83
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from e1e_summary import METRICS, paired                                  # noqa: E402

X = Path('~/shared_scratch/exp_20261216').expanduser()
H, G = X / 'E1h', X / 'E1g'


def row(p):
    return pd.read_csv(p).iloc[0] if p.is_file() else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--margin', type=float, default=0.05)
    ap.add_argument('--stop', type=float, default=0.01, help='the polish threshold used')
    ap.add_argument('--variant', default='j8000')
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    ref = {'e1e': X / 'E1e/scores/h0.5_s0.01_repair.csv', 'final': X / 'E0/v83/ours_final.csv',
           'fast': X / 'E0/v83/ours_fast.csv', 'fs': X / 'E2n83/scores/fs_orig.csv'}
    ref = {k: pd.read_csv(p).set_index('subject') for k, p in ref.items()}
    var = a.variant
    base_fit = G / 'fits/h0.5_s0.01_os_j8000' if var == 'j8000' else H / 'fits' / var
    base_sc = G / 'scores/h0.5_s0.01_os_j8000'
    rows = []
    for s in (G / 'subjects83.txt').read_text().split():
        pol = (H / 'polish83' / var / f'{s}_polish.json').is_file()
        fdir = H / 'polish83' / var if pol else base_fit
        if not (fdir / f'{s}_folds.json').is_file() or not (base_fit / f'{s}_folds.json').is_file():
            continue
        fo = json.loads((fdir / f'{s}_folds.json').read_text())
        g0 = json.loads((base_fit / f'{s}_folds.json').read_text())
        if not pol and (var != 'j8000' or min(g0['cell_det_min'], g0['f16_cell_det_min']) <= a.stop):
            continue                                                     # polish still to come

        sc = {'field': row((H / 'scores83' / var if pol else base_sc) / f'{s}.csv'),
              'repair': row((H / 'scores83' / f'{var}_repair' if pol else Path(f'{base_sc}_repair')) / f'{s}.csv'),
              'e1g_repair': row(G / 'scores/h0.5_s0.01_os_j8000_repair' / f'{s}.csv')}
        if any(v is None for v in sc.values()):
            continue
        r = {'subject': s, 'polished': pol, 'fit_folded': g0['cell_det_le0_count_box'],
             'fit_folded_f16': g0['f16_cell_det_le0_count_box'],
             'fit_detmin': min(g0['cell_det_min'], g0['f16_cell_det_min']),
             'folded': fo['cell_det_le0_count_box'], 'folded_f16': fo['f16_cell_det_le0_count_box'],
             'detmin': min(fo['cell_det_min'], fo['f16_cell_det_min'])}
        if pol:
            pj = json.loads((H / 'polish83' / var / f'{s}_polish.json').read_text())
            r.update({'inv_folded': fo['inv_cell_det_le0_count_box'], 'polish_s': pj['seconds_polish'],
                      'polish_rounds': len(pj['rounds']) - 1, 'mesh_move_max_mm': pj['mesh_move_mm']['max'],
                      'res_mean_mm': pj['res_mm_after']['mean']})
        for k, v in sc.items():
            for m, c in METRICS.items():
                r[f'{k}_{m}'] = float(v[c])
            r[f'{k}_si_pct'] = float(v['si_exact_faces_pct'])
            r[f'{k}_handles'] = int(v['handles'])
            r[f'{k}_pieces'] = int(v['components'])
        for k, df in ref.items():
            if s in df.index:
                for m, c in METRICS.items():
                    r[f'{k}_{m}'] = float(df.loc[s, c])
        rows.append(r)
    df = pd.DataFrame(rows).set_index('subject')
    df.to_csv(out / 'per_subject.csv')
    df.describe().T[['count', 'mean', 'std', 'min', 'max']].to_csv(out / 'mean_std.csv')
    lines = [f'variant {var}: n = {len(df)} subjects, polished {int(df.polished.sum())}']
    for other in ('e1g_repair', 'e1e', 'final', 'fs'):
        for m in ('assd', 'hd95', 'm_assd'):
            ok = df[[f'repair_{m}', f'{other}_{m}']].dropna()
            if len(ok) < 3:
                continue
            p = paired(ok[f'repair_{m}'], ok[f'{other}_{m}'], a.margin)
            lines.append(f'repair vs {other} {m}: n {p["n"]} mean {p["mean_diff"]:+.4f} CI90 '
                         f'{p["ci90_lo"]:+.4f} to {p["ci90_hi"]:+.4f} TOST p {p["tost_p"]:.3g} '
                         f'wilcoxon p {p["wilcoxon_p"]:.3g} better {p["a_better"]}')
    (out / 'paired.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(df[['folded', 'folded_f16', 'detmin', 'repair_assd', 'repair_hd95', 'repair_si_pct']].describe().T)


if __name__ == '__main__':
    main()
