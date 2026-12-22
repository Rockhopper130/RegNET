"""E1c: one row per fit setting from the scorer CSVs and fit JSONs (numbers only).

    python experiments/E1c/field_si_table.py --scores <E1c>/scores --fits <E1c>/fits \\
        --e1 ~/shared_scratch/exp_20261216/E1 --tags h1_s0.01_os,...
Gain kept = (fast - fit) / (fast - clean-up), per subject, then trio mean.
E1 tags (h1_s0.01, h0.5_s0.01, h1_s0.01_repair) are read from the E1 folders.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']
COLS = ('p2s_mean_mm', 'p2s_hd95_mm', 'm_p2s_mean_mm', 'm_p2s_hd95_mm', 'si_exact_faces_pct')


def read(p):
    with open(p) as fh:
        return {r['subject']: r for r in csv.DictReader(fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--fits', required=True)
    ap.add_argument('--e1', default='~/shared_scratch/exp_20261216/E1')
    ap.add_argument('--tags', required=True)
    ap.add_argument('--csv', default='')
    a = ap.parse_args()
    e1 = Path(a.e1).expanduser()
    S, Fd = Path(a.scores).expanduser(), Path(a.fits).expanduser()
    bef, aft = read(e1 / 'scores/before.csv'), read(e1 / 'scores/after.csv')
    hdr = ['tag', 'ASSD', 'ASSD gain kept', 'HD95', 'HD95 gain kept', 'masked ASSD gain kept',
           'masked HD95 gain kept', 'crossing faces %', 'crossing per subject %', 'leftover mean/p95/max mm',
           'inverse err mean/max mm', 'cell det J min', 'cell det<=0 % box', 'fit s']
    print('| ' + ' | '.join(hdr) + ' |')
    print('|' + '---|' * len(hdr))
    out = []
    for tag in a.tags.split(','):
        sp = S / f'{tag}.csv'
        if not sp.is_file():
            sp = e1 / 'scores' / f'{tag}.csv'
        if not sp.is_file():
            continue
        sc = read(sp)
        g = {k: [] for k in COLS}
        val = {k: [] for k in COLS}
        for s in TRIO:
            for k in COLS:
                x, b0, a0 = float(sc[s][k]), float(bef[s][k]), float(aft[s][k])
                val[k].append(x)
                if k != 'si_exact_faces_pct':
                    g[k].append((b0 - x) / (b0 - a0))
        fj = []
        for s in TRIO:
            for base in (Fd / tag, e1 / 'fits' / tag):
                if (base / f'{s}.json').is_file():
                    fj.append(json.loads((base / f'{s}.json').read_text()))
                    break
        def jm(fn):
            try:
                return float(np.mean([fn(j) for j in fj])) if len(fj) == 3 else float('nan')
            except (KeyError, TypeError):
                return float('nan')
        row = [tag, f'{np.mean(val["p2s_mean_mm"]):.4f}', f'{np.mean(g["p2s_mean_mm"]):.3f}',
               f'{np.mean(val["p2s_hd95_mm"]):.4f}', f'{np.mean(g["p2s_hd95_mm"]):.3f}',
               f'{np.mean(g["m_p2s_mean_mm"]):.3f}', f'{np.mean(g["m_p2s_hd95_mm"]):.3f}',
               f'{np.mean(val["si_exact_faces_pct"]):.4f}',
               ' / '.join(f'{x:.4f}' for x in val['si_exact_faces_pct']),
               f'{jm(lambda j: j["res_mm"]["mean"]):.3f} / {jm(lambda j: j["res_mm"]["p95"]):.3f} / '
               f'{jm(lambda j: j["res_mm"]["max"]):.2f}',
               f'{jm(lambda j: j["inv_consistency_mm"]["mean"]):.3f} / {jm(lambda j: j["inv_consistency_mm"]["max"]):.2f}',
               f'{jm(lambda j: j.get("cell_det_min", np.nan)):.3f}',
               f'{jm(lambda j: j.get("cell_det_le0_pct_box", np.nan)):.4f}',
               f'{jm(lambda j: j.get("fit_seconds", np.nan)):.0f}']
        out.append(row)
        print('| ' + ' | '.join(row) + ' |')
    if a.csv:
        with open(Path(a.csv).expanduser(), 'w', newline='') as fh:
            w = csv.writer(fh)
            w.writerow(hdr)
            w.writerows(out)


if __name__ == '__main__':
    main()
