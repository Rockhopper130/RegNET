"""Per-subject wall-clock per stage, read from an existing run's logs (numbers only).

Reads a val83_com-style run dir:
    logs/opt.log            network + refinement (instance_opt_surface.py): only one
                            total '[surf] wall <s> s' line for all subjects and arms,
                            so only a per-subject average is possible
    logs/push.log           '[time] push <s> s | ...' after '[self-int <subj>_<arm>]'
    clean/logs/<subj>.log   '[cleanup] <cumulative s> s  <stage>' lines
    clean/walls.txt         '<subj> exit=<k> wall_s=<s>' (whole clean-up incl. start-up)
The clean-up ran PAR subjects in parallel on a shared machine, so its times
include waiting for CPU.

    python experiments/E0/score_timing.py --run ~/shared_scratch/paper_20261016/val83_com [--subjects trio]
"""
import argparse
import re
from pathlib import Path

import numpy as np

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def fit_times(log):
    if not log.is_file():
        return None, 'no opt.log'
    t = log.read_text()
    wall = re.findall(r'\[surf\] wall ([\d.]+) s', t)
    subs = re.findall(r'\[surf\] === subject \d+/(\d+):', t)
    if not wall or not subs:
        return None, 'opt.log has no wall line'
    return float(wall[-1]) / int(subs[0]), f'total {float(wall[-1]):.0f} s / {subs[0]} subjects (all arms in one pass)'


def push_times(log):
    out = {}
    if not log.is_file():
        return out
    cur = None
    for line in log.read_text().splitlines():
        m = re.search(r'\[self-int (\S+)_(baseline|dice50|symM50)\]', line)
        if m:
            cur = m.groups()
        m = re.search(r'\[time\] push ([\d.]+) s', line)
        if m and cur:
            out.setdefault(cur[0], {})[cur[1]] = float(m.group(1))
            cur = None
    return out


def clean_stages(log):
    """[(stage, seconds)] from cumulative '[cleanup] T s  stage' lines."""
    if not log.is_file():
        return []
    prev, out = 0.0, []
    for m in re.finditer(r'^\[cleanup\] ([\d.]+) s  (.+)$', log.read_text(), re.M):
        t = float(m.group(1))
        name = m.group(2).split(' (')[0].split(' |')[0].strip()
        out.append(('write' if name.startswith('wrote') else name, t - prev))
        prev = t
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--run', required=True)
    ap.add_argument('--subjects', default='all', help="all | trio | comma list")
    a = ap.parse_args()
    run = Path(a.run).expanduser()
    subs = (run / 'subjects.txt').read_text().split() if a.subjects == 'all' else (
        TRIO if a.subjects == 'trio' else a.subjects.split(','))

    fit, note = fit_times(run / 'logs' / 'opt.log')
    print(f'fit (network + refinement): {"n/a" if fit is None else f"{fit:.1f} s per subject (average)"}; {note}')
    push = push_times(run / 'logs' / 'push.log')
    walls = {}
    if (run / 'clean' / 'walls.txt').is_file():
        for m in re.finditer(r'(\S+) exit=\d+ wall_s=(\d+)', (run / 'clean' / 'walls.txt').read_text()):
            walls[m.group(1)] = int(m.group(2))

    stages = {s: clean_stages(run / 'clean' / 'logs' / f'{s}.log') for s in subs}
    names = []
    for st in stages.values():
        names += [n for n, _ in st if n not in names]
    hdr = ['subject', 'push_symM50_s'] + [f'cl:{n[:18]}' for n in names] + ['clean_wall_s']
    print(' | '.join(hdr))
    rows = []
    for s in subs:
        d = dict(stages[s])
        r = [push.get(s, {}).get('symM50', np.nan)] + [d.get(n, np.nan) for n in names] + [walls.get(s, np.nan)]
        rows.append(r)
        print(' | '.join([s] + [f'{x:.1f}' for x in r]))
    arr = np.array(rows, float)
    if len(arr):
        print(' | '.join(['mean'] + [f'{x:.1f}' for x in np.nanmean(arr, 0)]))
        print(' | '.join(['median'] + [f'{x:.1f}' for x in np.nanmedian(arr, 0)]))
    missing = [s for s in subs if not stages[s]]
    if missing:
        print(f'no clean-up stage times for {len(missing)} subjects: {",".join(missing)}')


if __name__ == '__main__':
    main()
