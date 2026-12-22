"""E0c: per-arm tables (per subject + mean) from the E0c CSVs, ctrl taken from E0b. Numbers only.

    python experiments/E0c/e0c_table.py --e0c ~/shared_scratch/exp_20261216/E0c \\
        --e0b ~/shared_scratch/exp_20261216/E0b > <E0c>/tables.md
"""
import argparse
import csv
import re
from pathlib import Path

ARMS = ('ctrl', 'w10', 'w100', 'w1000', 'w10000')
COLS = [  # (header, source, key, format)
    ('Brain cells folded, field %', 'cells', 'fw_cell_fold_brain_pct', '{:.3f}'),
    ('Brain cells folded, inverse %', 'cells', 'rv_cell_fold_brain_pct', '{:.3f}'),
    ('All cells folded, field %', 'cells', 'fw_cell_fold_pct', '{:.3f}'),
    ('All cells folded, inverse %', 'cells', 'rv_cell_fold_pct', '{:.3f}'),
    ('Min corner det, inverse', 'cells', 'rv_cell_det_min', '{:.2f}'),
    ('Dice3', 'cells', 'dice3', '{:.4f}'),
    ('Raw ASSD', 'raw', 'p2s_mean_mm', '{:.3f}'),
    ('Raw HD95', 'raw', 'p2s_hd95_mm', '{:.3f}'),
    ('Raw crossing %', 'raw', 'si_exact_faces_pct', '{:.4f}'),
    ('Move mean', 'move', 'mean_mm', '{:.3f}'),
    ('Move p95', 'move', 'p95_mm', '{:.3f}'),
    ('Repair crossings', 'rep', 'first', '{:.0f}'),
    ('Repair rounds', 'rep', 'rounds', '{:.0f}'),
    ('Clean-up s', 'move', 'wall_s', '{:.0f}'),
    ('Final ASSD', 'final', 'p2s_mean_mm', '{:.3f}'),
    ('Final HD95', 'final', 'p2s_hd95_mm', '{:.3f}'),
    ('Final HD99', 'final', 'p2s_hd99_mm', '{:.3f}'),
    ('Final crossing %', 'final', 'si_exact_faces_pct', '{:.4f}'),
    ('Final handles', 'final', 'handles', '{:.0f}'),
]


def load(p, arm=None):
    if not Path(p).is_file():
        return {}
    return {r['subject']: r for r in csv.DictReader(open(p)) if arm is None or r.get('arm') == arm}


def repair(logdir):
    """Crossings at the clean-up's first repair step and number of repair rounds, per subject."""
    out = {}
    for f in Path(logdir).glob('*.log'):
        t = f.read_text()
        m = re.search(r'self-int iter 1\].*?-> ([\d,]+) crossings', t)
        out[f.stem] = {'first': m[1].replace(',', '') if m else '0',
                       'rounds': str(len(re.findall(r'\[repair\] iter', t)))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e0c', required=True)
    ap.add_argument('--e0b', required=True)
    a = ap.parse_args()
    C, B = Path(a.e0c).expanduser(), Path(a.e0b).expanduser()
    cells = {}
    for p in (C / 'field_cells.csv', C / 'field_cells_w10000.csv'):
        if p.is_file():
            for r in csv.DictReader(open(p)):
                cells.setdefault(r['arm'], {})[r['subject']] = r
    for arm in ARMS:
        D = B if arm == 'ctrl' else C
        src = {'cells': cells.get(arm, {}), 'raw': load(D / f'scores/{arm}_raw.csv'),
               'move': load(D / f'scores/{arm}_move.csv'), 'final': load(D / f'scores/{arm}_final.csv'),
               'rep': repair(D / 'clean' / arm / 'logs')}
        print(f'\n### {arm}\n')
        print('| Subject | ' + ' | '.join(c[0] for c in COLS) + ' |')
        print('|---' * (len(COLS) + 1) + '|')
        vals = {c[0]: [] for c in COLS}
        for s in sorted(src['raw']):
            cells_ = []
            for h, so, k, fmt in COLS:
                try:
                    v = float(src[so].get(s, {}).get(k, ''))
                    vals[h].append(v)
                    cells_.append(fmt.format(v))
                except ValueError:
                    cells_.append('-')
            print(f'| {s[11:15]} | ' + ' | '.join(cells_) + ' |')
        print('| mean | ' + ' | '.join(fmt.format(sum(vals[h]) / len(vals[h])) if vals[h] else '-'
                                        for h, _, _, fmt in COLS) + ' |')


if __name__ == '__main__':
    main()
