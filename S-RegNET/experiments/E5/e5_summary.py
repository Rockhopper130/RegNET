"""E5: HCP white tables and paired tests (numbers only).

    --score name=<csv>   score CSVs from utils/score_mesh_hcp.py (repeat), e.g. final=, fs=, mc=
    --pair  A:B          paired tests A - B on ASSD, HD95, masked ASSD, masked HD95 (repeat)
    --run   <dir>        optional E7 run dir: timing/<s>.json (utils/e7_pipeline.py)
    --fs_timing <dir>    optional utils/fs_label_only.py timing dir (<s>_<hemi>.json)
Subjects = those in every score CSV. Paired test as utils/e1e_summary.paired: mean, 90 % t CI,
TOST p (margin --margin mm), Wilcoxon p, subjects with A < B. Writes <out>/tables.md and
<out>/per_subject.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from e1e_summary import METRICS, paired                                  # noqa: E402
from e7_summary import ms                                                # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--score', action='append', required=True)
    ap.add_argument('--pair', action='append', default=[])
    ap.add_argument('--run', default='')
    ap.add_argument('--fs_timing', default='')
    ap.add_argument('--margin', type=float, default=0.05)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    sc = {}
    for x in a.score:
        k, p = x.split('=', 1)
        sc[k] = pd.read_csv(Path(p).expanduser()).set_index('subject')
        sc[k].index = sc[k].index.astype(str)
    subs = sorted(set.intersection(*[set(d.index) for d in sc.values()]))
    L = [f'# E5 tables (n = {len(subs)})', '', '## Distances and mesh (mean ± std, mm)', '',
         '| Mesh | ASSD | HD90 | HD95 | HD99 | ASSD m | HD95 m | crossing faces % | subjects with 0 crossings '
         '| handles lh+rh (mean, max) | pieces lh+rh (max) |', '|---|---|---|---|---|---|---|---|---|---|---|']
    df = pd.DataFrame(index=subs)
    for m, d in sc.items():
        d = d.loc[subs]
        for k, c in METRICS.items():
            df[f'{m}_{k}'] = d[c].astype(float)
        si = d['si_exact_faces_pct'].astype(float) if 'si_exact_faces_pct' in d else pd.Series(np.nan, index=subs)
        hd = (d['handles_lh'] + d['handles_rh']).astype(float)
        pc = (d['comp_lh'] + d['comp_rh']).astype(float)
        df[f'{m}_si_pct'], df[f'{m}_handles'], df[f'{m}_pieces'] = si, hd, pc
        L.append(f'| {m} | ' + ' | '.join(ms(d[METRICS[k]]) for k in ('assd', 'hd90', 'hd95', 'hd99', 'm_assd', 'm_hd95'))
                 + f' | {si.mean():.5f} | {(si == 0).sum()}/{len(si)} | {hd.mean():.2f}, {hd.max():.0f} | {pc.max():.0f} |')
    if a.pair:
        L += ['', f'## Paired tests (margin {a.margin} mm, 90 % CI)', '',
              '| A vs B | metric | mean diff A-B | 90 % CI | TOST p | Wilcoxon p | A better |', '|---|---|---|---|---|---|---|']
        for pr in a.pair:
            an, bn = pr.split(':')
            for k in ('assd', 'hd95', 'm_assd', 'm_hd95'):
                t = paired(df[f'{an}_{k}'], df[f'{bn}_{k}'], a.margin)
                L.append(f"| {an} vs {bn} | {k} | {t['mean_diff']:+.4f} | [{t['ci90_lo']:+.4f}, {t['ci90_hi']:+.4f}] "
                         f"| {t['tost_p']:.3g} | {t['wilcoxon_p']:.3g} | {t['a_better']}/{t['n']} |")
    if a.run:
        R = Path(a.run).expanduser()
        tj = {s: json.loads((R / 'timing' / f'{s}.json').read_text()) for s in subs if (R / 'timing' / f'{s}.json').is_file()}
        tr = pd.DataFrame({s: {**{f't_{k}': x for k, x in j['seconds'].items()}, 'method_s': j['method_s'],
                               'total_s': j['total_s'], 'peak_total_GB': j['peak_alloc_GB']['total_GB'],
                               'ref_rv_brain_n': j['refined_folds']['rv_cell_fold_brain_n'],
                               'wa_fwd_folded_cells': j['waya_folds']['fwd_folded_cells'],
                               'wa_bwd_folded_cells': j['waya_folds']['bwd_folded_cells'],
                               'si_faces_final': j['si_faces_final']} for s, j in tj.items()}).T.astype(float)
        df = df.join(tr)
        L += ['', f'## Our pipeline: time per step (s) and folds (n = {len(tr)})', '',
              '| Item | mean | median | min | max |', '|---|---|---|---|---|']
        for c in [c for c in tr.columns if c.startswith('t_') and not c.startswith('t_cmp_')] + \
                 ['method_s', 'total_s', 'peak_total_GB', 'ref_rv_brain_n', 'wa_fwd_folded_cells',
                  'wa_bwd_folded_cells', 'si_faces_final']:
            x = tr[c]
            L.append(f'| {c} | {x.mean():.2f} | {x.median():.2f} | {x.min():.2f} | {x.max():.2f} |')
    if a.fs_timing:
        T = Path(a.fs_timing).expanduser()
        rows = {}
        for s in subs:
            js = [json.loads((T / f'{s}_{h}.json').read_text()) for h in ('lh', 'rh') if (T / f'{s}_{h}.json').is_file()]
            if len(js) == 2:
                rows[s] = {'fs_s_lh_plus_rh': sum(j['seconds']['total_recon_all_stages'] for j in js),
                           'fs_holes_nofix': sum(j['euler_nofix']['holes'] for j in js),
                           'fs_holes_orig': sum(j['euler_orig']['holes'] for j in js)}
        ft = pd.DataFrame.from_dict(rows, orient='index')
        df = df.join(ft)
        L += ['', f'## FreeSurfer label-only: time and holes (n = {len(ft)})', '',
              '| Item | mean | median | min | max |', '|---|---|---|---|---|']
        for c in ft.columns:
            x = ft[c].astype(float)
            L.append(f'| {c} | {x.mean():.1f} | {x.median():.1f} | {x.min():.1f} | {x.max():.1f} |')
    df.to_csv(out / 'per_subject.csv')
    (out / 'tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
