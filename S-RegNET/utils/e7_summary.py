"""E7: n=83 tables and paired tests for the fold-free pipeline (numbers only).

Reads, for an E7 run dir R:
    --scores dir with fast.csv, clean.csv, field.csv, final.csv (E0 scorer)
    --fs, --deployed, --e1f      comparison score CSVs (FreeSurfer label-only, deployed
                                 clean-up E0/v83/ours_final.csv, E1f field + repair)
    R/timing/<s>.json            step times, peak memory, field folds (utils/e7_pipeline.py)
    --chain dir: <method>/<s>.json (experiments/E7/e7_chain.py); --e6chain: E6's chain dir
    --parcel dir: per_subject.csv (experiments/E7/e7_parcel.py); --e6parcel: E6's parcel_e1f dir
Writes <out>/per_subject.csv and <out>/tables.md.
Paired test: difference = A - B (mm), mean, 90 % t CI, TOST p (margin 0.05 mm), Wilcoxon p,
count of subjects with A < B.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1e_summary import METRICS, MESH, paired                            # noqa: E402

MESHES = ('fast', 'clean', 'field', 'final')


def ms(x):
    x = np.asarray(x, float)
    return f'{x.mean():.4f} ± {x.std(ddof=1):.4f}' if len(x) > 1 else f'{x.mean():.4f}'


def chain_rows(d, method, subs):
    rows = {}
    for s in subs:
        p = Path(d) / method / f'{s}.json'
        if p.is_file():
            j = json.loads(p.read_text())
            rows[s] = {'dice31': j['dice_synthseg_mean'], 'dice31_gt': j['dice_gt_mean'],
                       'dice3': j['dice_class3_synthseg'], 'fold_cell_brain_pct': j['fold_cell_brain_pct'],
                       'fold_cell_brain_n': j['fold_cell_brain_n'], 'fold_central_brain_pct': j['fold_central_brain_pct'],
                       'detJ_min_cell': j['detJ_min_cell'], 'detJ_p1': j['detJ_p1'], 'detJ_p99': j['detJ_p99'],
                       'logdetJ_std': j['logdetJ_std'],
                       'ic_mean': (j.get('ic_mm') or {}).get('mean', np.nan),
                       'ic_p99': (j.get('ic_mm') or {}).get('p99', np.nan),
                       'ic_max': (j.get('ic_mm') or {}).get('max', np.nan)}
    return pd.DataFrame.from_dict(rows, orient='index')


def main():
    ap = argparse.ArgumentParser()
    for k in ('run', 'scores', 'fs', 'deployed', 'e1f', 'chain', 'e6chain', 'parcel', 'e6parcel', 'out'):
        ap.add_argument(f'--{k}', required=True)
    ap.add_argument('--margin', type=float, default=0.05)
    a = ap.parse_args()
    R, out = Path(a.run).expanduser(), Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    sc = {m: pd.read_csv(Path(a.scores).expanduser() / f'{m}.csv').set_index('subject') for m in MESHES}
    for k in ('fs', 'deployed', 'e1f'):
        sc[k] = pd.read_csv(Path(getattr(a, k)).expanduser()).set_index('subject')
    subs = sorted(set.intersection(*[set(df.index) for df in sc.values()]))
    L = [f'# E7 tables (n = {len(subs)})', '']

    L += ['## Distances and mesh (mean ± std)', '',
          '| Mesh | ASSD | HD90 | HD95 | HD99 | ASSD m | HD95 m | crossing faces % | subjects with 0 crossings | handles (sum lh+rh, mean) | aspect p99 |',
          '|---|---|---|---|---|---|---|---|---|---|---|']
    df = pd.DataFrame(index=subs)
    for m, d in sc.items():
        d = d.loc[subs]
        for k, c in {**METRICS, **MESH}.items():
            if c in d.columns:
                df[f'{m}_{k}'] = d[c].astype(float)
        hd = d['handles_lh'] + d['handles_rh'] if 'handles_lh' in d.columns else pd.Series(np.nan, index=subs)
        df[f'{m}_handles_sum'] = hd
        si = d['si_exact_faces_pct'].astype(float)
        L.append(f'| {m} | ' + ' | '.join(ms(d[METRICS[k]]) for k in ('assd', 'hd90', 'hd95', 'hd99', 'm_assd', 'm_hd95'))
                 + f' | {si.mean():.5f} | {(si == 0).sum()}/{len(si)} | {hd.mean():.2f} | {d["q_aspect_p99"].mean():.2f} |')

    L += ['', '## Paired tests, A = E7 final (field + repair)', '',
          '| B | metric | mean diff A-B | 90 % CI | TOST p | Wilcoxon p | A better |', '|---|---|---|---|---|---|---|']
    for an in ('final', 'clean'):
        for bn in ('fs', 'deployed', 'e1f') + (('clean',) if an == 'final' else ()):
            for k in ('assd', 'hd95', 'm_assd', 'm_hd95'):
                t = paired(df[f'{an}_{k}'], df[f'{bn}_{k}'], a.margin)
                L.append(f"| {an} vs {bn} | {k} | {t['mean_diff']:+.4f} | [{t['ci90_lo']:+.4f}, {t['ci90_hi']:+.4f}] "
                         f"| {t['tost_p']:.3g} | {t['wilcoxon_p']:.3g} | {t['a_better']}/{t['n']} |")

    # timing and own-grid folds
    tj = {s: json.loads((R / 'timing' / f'{s}.json').read_text()) for s in subs if (R / 'timing' / f'{s}.json').is_file()}
    tr = pd.DataFrame({s: {**{f't_{k}': x for k, x in j['seconds'].items()}, 'method_s': j['method_s'],
                           'total_s': j['total_s'], 'peak_refine_GB': j['peak_alloc_GB']['refine_GB'],
                           'peak_total_GB': j['peak_alloc_GB']['total_GB'], 'gpu': j['gpu'],
                           **{f'ref_{k}': x for k, x in j['refined_folds'].items()},
                           **{f'wa_{k}': x for k, x in j['waya_folds'].items()},
                           'wa_extra_steps': j['waya']['extra_steps'], 'wa_res_mean_mm': j['waya']['res_mean_mm'],
                           'si_faces_clean': j['si_faces_clean'], 'si_faces_final': j['si_faces_final']}
                       for s, j in tj.items()}).T
    df = df.join(tr)
    L += ['', f'## Time per step (s, n = {len(tr)})', '', '| Step | mean | median | min | max |', '|---|---|---|---|---|']
    for c in [c for c in tr.columns if c.startswith('t_') and not c.startswith('t_cmp_')] + ['method_s', 'total_s',
                                                                                             'peak_refine_GB', 'peak_total_GB']:
        x = tr[c].astype(float)
        L.append(f'| {c} | {x.mean():.1f} | {x.median():.1f} | {x.min():.1f} | {x.max():.1f} |')
    L.append(f"\nGPUs: {tr['gpu'].value_counts().to_dict()}")

    L += ['', '## 8-corner folds of each field on its own grid', '',
          '| Field | folded cells, mean % | brain cells folded, mean % | subjects with any folded (brain) cell | smallest det J (min over subjects) |',
          '|---|---|---|---|---|']
    for tag, name in (('fw', 'refined exp(+v), warps the template map'), ('rv', 'refined exp(-v), moves the mesh')):
        L.append(f"| {name} | {tr[f'ref_{tag}_cell_fold_pct'].astype(float).mean():.5f} | "
                 f"{tr[f'ref_{tag}_cell_fold_brain_pct'].astype(float).mean():.5f} | "
                 f"{(tr[f'ref_{tag}_cell_fold_brain_n'].astype(float) > 0).sum()}/{len(tr)} | "
                 f"{tr[f'ref_{tag}_cell_det_min'].astype(float).min():.4f} |")
    for tag, name in (('fwd', 'Way A exp(+v), moves the mesh'), ('bwd', 'Way A exp(-v), back-map')):
        L.append(f"| {name} | {tr[f'wa_{tag}_folded_pct'].astype(float).mean():.5f} | (whole box) | "
                 f"{(tr[f'wa_{tag}_folded_cells'].astype(float) > 0).sum()}/{len(tr)} | "
                 f"{tr[f'wa_{tag}_cell_det_min'].astype(float).min():.4f} |")
    L.append(f"\nWay A extra steps used by {(tr['wa_extra_steps'].astype(float) > 0).sum()} subjects; "
             f"crossing faces after clean-up (GPU test) > 0 in {(tr['si_faces_clean'].astype(float) > 0).sum()}, "
             f"after repair > 0 in {(tr['si_faces_final'].astype(float) > 0).sum()}")

    # chain
    L += ['', '## Back-map chain (E6 check), 1 mm grid, brain cells', '',
          '| Map | n | 31-structure Dice | Dice vs GT seg35 | class 3 Dice | folded, central % | folded cells, 8-corner % | subjects with 0 folded cells | folded cells per subject (mean / max) | smallest corner det J (min) | det J p1 | det J p99 | std log det J | round trip mean / p99 / max (mm) |',
          '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, d, m in (('E7 refined (affine + refined field)', a.chain, 'ours_refined'),
                       ('E7 full chain (back-map)', a.chain, 'ours_wayA_e7'),
                       ('E6 refined (deployed)', a.e6chain, 'ours_refined'),
                       ('E6 full chain with E1f', a.e6chain, 'ours_wayA_e1f')):
        c = chain_rows(Path(d).expanduser(), m, subs)
        if not len(c):
            continue
        if name.startswith('E7'):
            df = df.join(c.add_prefix(f'{m}_'))
        L.append(f"| {name} | {len(c)} | {ms(c.dice31)} | {c.dice31_gt.mean():.4f} | {ms(c.dice3)} | "
                 f"{c.fold_central_brain_pct.mean():.4f} | {c.fold_cell_brain_pct.mean():.4f} (max {c.fold_cell_brain_pct.max():.4f}) | "
                 f"{(c.fold_cell_brain_n == 0).sum()}/{len(c)} | {c.fold_cell_brain_n.mean():.1f} / {c.fold_cell_brain_n.max():.0f} | "
                 f"{c.detJ_min_cell.min():.3f} | {c.detJ_p1.mean():.3f} | {c.detJ_p99.mean():.2f} | {c.logdetJ_std.mean():.3f} | "
                 f"{c.ic_mean.mean():.3f} / {c.ic_p99.mean():.3f} / {c.ic_max.mean():.2f} |")

    # parcels
    L += ['', '## Parcel transfer', '', '| Arm | n | region agreement | surface parcel Dice | vertex sliding median (mm) | recon-all-clinical agreement |',
          '|---|---|---|---|---|---|']
    for d, arms in ((a.parcel, ('e7_clean', 'e7_field', 'e7_repair')), (a.e6parcel, ('e1f_repair', 'wayA_repair'))):
        p = Path(d).expanduser() / 'per_subject.csv'
        if not p.is_file():
            continue
        pp = pd.read_csv(p)
        for arm in arms:
            q = pp[(pp.arm == arm) & pp.subject.isin(subs)]
            if len(q):
                if arm.startswith('e7'):
                    df = df.join(q.set_index('subject')[['agree', 'dice_mean', 'corr_dist_med_mm']].add_prefix(f'{arm}_'))
                L.append(f'| {arm} | {len(q)} | {q.agree.mean():.4f} | {q.dice_mean.mean():.4f} | '
                         f'{q.corr_dist_med_mm.mean():.2f} | {q.clin_agree.mean():.4f} |')
    df.to_csv(out / 'per_subject.csv')
    (out / 'tables.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
