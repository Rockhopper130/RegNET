"""E1h: per-subject table of fit, polish, folds, repair and scores for each variant (numbers only).

For each variant name <v> (a folder polish/<v>, made by experiments/E1h/e1h_fit.py from <src>):
fit time and peak memory from <src>/<s>_timing.json, folds before the polish from
<v>/<s>_polish.json, folds after from <v>/<s>_folds.json, repair from polish/<v>_repair/<s>.json,
scores from scores/polish_<v>[__*].csv (field only) and scores/polish_<v>_repair[__*].csv.
Prints a markdown table and writes <out>.csv.

    python experiments/E1h/e1h_summary.py --root ~/shared_scratch/exp_20261216/E1h --variants j1000,j8000 --out <file>
"""
import argparse
import csv
import json
from pathlib import Path

COLS = ['variant', 'subject', 'fit_s', 'fit_steps', 'peak_GB', 'folded_before', 'folded_f16_before',
        'detmin_before', 'folded_after', 'folded_f16_after', 'detmin_after', 'inv_folded_after',
        'inv_detmin_after', 'polish_s', 'mesh_move_max_mm', 'res_mean_mm', 'field_assd', 'field_hd95',
        'field_si_pct', 'repair_rounds', 'repair_moved_pct', 'assd', 'hd95', 'assd_masked', 'si_pct',
        'handles', 'pieces']


def scores(d, name):
    """Rows of <d>/<name>.csv and <d>/<name>__*.csv (later batches of the same variant)."""
    out = {}
    for p in [d / f'{name}.csv'] + sorted(d.glob(f'{name}__*.csv')):
        if p.is_file():
            out.update({r['subject']: r for r in csv.DictReader(open(p))})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--variants', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    R = Path(a.root).expanduser()
    rows = []
    for v in a.variants.split(','):
        d = R / 'polish' / v
        f_sc, r_sc = scores(R / 'scores', f'polish_{v}'), scores(R / 'scores', f'polish_{v}_repair')
        for pj in sorted(d.glob('*_polish.json')):
            p = json.loads(pj.read_text())
            s = p['subject']
            t = json.loads((Path(p['src']) / f'{s}_timing.json').read_text())
            fo = json.loads((d / f'{s}_folds.json').read_text())
            rp = R / 'polish' / f'{v}_repair' / f'{s}.json'
            rj = json.loads(rp.read_text()) if rp.is_file() else {}
            fs, rs = f_sc.get(s, {}), r_sc.get(s, {})
            r0 = p['rounds'][0]
            rows.append({
                'variant': v, 'subject': s[11:15], 'fit_s': round(t['seconds']['fit'], 1),
                'fit_steps': t.get('iters'), 'peak_GB': round(t['peak_alloc_GB'], 2),
                'folded_before': r0['folded_f32'], 'folded_f16_before': r0['folded_f16'],
                'detmin_before': round(r0['worst'], 4), 'folded_after': fo['cell_det_le0_count_box'],
                'folded_f16_after': fo['f16_cell_det_le0_count_box'],
                'detmin_after': round(min(fo['cell_det_min'], fo['f16_cell_det_min']), 4),
                'inv_folded_after': fo['inv_cell_det_le0_count_box'],
                'inv_detmin_after': round(fo['inv_cell_det_min'], 2),
                'polish_s': round(p['seconds_polish'], 1), 'mesh_move_max_mm': round(p['mesh_move_mm']['max'], 4),
                'res_mean_mm': round(p['res_mm_after']['mean'], 5),
                'field_assd': round(float(fs['p2s_mean_mm']), 4) if fs else '',
                'field_hd95': round(float(fs['p2s_hd95_mm']), 4) if fs else '',
                'field_si_pct': round(float(fs['si_exact_faces_pct']), 4) if fs else '',
                'repair_rounds': rj.get('rounds', ''), 'repair_moved_pct': round(rj['moved_pct'], 2) if rj else '',
                'assd': round(float(rs['p2s_mean_mm']), 4) if rs else '',
                'hd95': round(float(rs['p2s_hd95_mm']), 4) if rs else '',
                'assd_masked': round(float(rs['m_p2s_mean_mm']), 4) if rs else '',
                'si_pct': round(float(rs['si_exact_faces_pct']), 4) if rs else '',
                'handles': rs.get('handles', ''), 'pieces': rs.get('components', '')})
    with open(Path(a.out).expanduser(), 'w', newline='') as fh:
        w = csv.DictWriter(fh, COLS)
        w.writeheader()
        w.writerows(rows)
    print('| ' + ' | '.join(COLS) + ' |')
    print('|' + '---|' * len(COLS))
    for r in rows:
        print('| ' + ' | '.join(str(r[c]) for c in COLS) + ' |')


if __name__ == '__main__':
    main()
