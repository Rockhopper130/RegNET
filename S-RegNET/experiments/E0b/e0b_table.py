"""E0b: one markdown table per arm (per subject + mean) from the E0b CSVs. Numbers only.

    python experiments/E0b/e0b_table.py --e0b ~/shared_scratch/exp_20261216/E0b > <E0b>/tables.md
"""
import argparse
import csv
from pathlib import Path

ARMS = ('ctrl', 'jac0', 'jac0_nrm0')
COLS = [  # (header, source, key, format)
    ('Fold fwd-diff rv %', 'field', 'rv_fold_fd_pct', '{:.4f}'),
    ('Fold careful rv %', 'field', 'rv_fold_os_pct', '{:.3f}'),
    ('Fold careful fw %', 'field', 'fw_fold_os_pct', '{:.3f}'),
    ('Mesh verts by careful fold %', 'field', 'rv_meshv_fold_os_pct', '{:.1f}'),
    ('Dice3 warped map vs input', 'field', 'dice3', '{:.4f}'),
    ('Raw ASSD', 'raw', 'p2s_mean_mm', '{:.3f}'),
    ('Raw HD95', 'raw', 'p2s_hd95_mm', '{:.3f}'),
    ('Raw crossing faces %', 'raw', 'si_exact_faces_pct', '{:.4f}'),
    ('Move mean', 'move', 'mean_mm', '{:.3f}'),
    ('Move p95', 'move', 'p95_mm', '{:.3f}'),
    ('Move max', 'move', 'max_mm', '{:.2f}'),
    ('Moved > 0.1 mm %', 'move', 'moved_gt0.1_pct', '{:.1f}'),
    ('Clean-up s', 'move', 'wall_s', '{:.0f}'),
    ('Final ASSD', 'final', 'p2s_mean_mm', '{:.3f}'),
    ('Final HD95', 'final', 'p2s_hd95_mm', '{:.3f}'),
    ('Final HD99', 'final', 'p2s_hd99_mm', '{:.3f}'),
    ('Final crossing faces %', 'final', 'si_exact_faces_pct', '{:.4f}'),
    ('Final handles', 'final', 'handles', '{:.0f}'),
]


def load(p, arm=None):
    if not Path(p).is_file():
        return {}
    rows = list(csv.DictReader(open(p)))
    return {r['subject']: r for r in rows if arm is None or r.get('arm') == arm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e0b', required=True)
    E = Path(ap.parse_args().e0b).expanduser()
    for arm in ARMS:
        src = {'field': load(E / 'field/field.csv', arm), 'raw': load(E / f'scores/{arm}_raw.csv'),
               'move': load(E / f'scores/{arm}_move.csv'), 'final': load(E / f'scores/{arm}_final.csv')}
        subs = sorted(src['raw'])
        print(f'\n### {arm}\n')
        print('| Subject | ' + ' | '.join(c[0] for c in COLS) + ' |')
        print('|---' * (len(COLS) + 1) + '|')
        vals = {c[0]: [] for c in COLS}
        for s in subs:
            cells = []
            for h, so, k, fmt in COLS:
                v = src[so].get(s, {}).get(k, '')
                try:
                    v = float(v)
                    vals[h].append(v)
                    cells.append(fmt.format(v))
                except ValueError:
                    cells.append('-')
            print(f'| {s[11:15]} | ' + ' | '.join(cells) + ' |')
        print('| mean | ' + ' | '.join(fmt.format(sum(vals[h]) / len(vals[h])) if vals[h] else '-'
                                        for h, _, _, fmt in COLS) + ' |')


if __name__ == '__main__':
    main()
