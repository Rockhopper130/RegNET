"""Collect the Way A probe: fit rows (fits/<tag>/<s>.json) + scorer CSVs
(scores/<tag>.csv, scores/before.csv, scores/after.csv) -> per-subject and
per-setting tables, with the share of the clean-up gain the field keeps:
    gain kept = (before - fit) / (before - after)
for ASSD, HD90, HD95, HD99, whole and medial-wall masked. A <tag>_repair setting
(experiments/E1/cleanup_field_repair.py) reuses the field rows of <tag>. Also a leave-one-out
pick: the setting with the best mean ASSD gain on two subjects, read on the third.
Numbers only.

    python experiments/E1/cleanup_field_summary.py --root ~/shared_scratch/exp_20261216/E1
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

DIST = [('p2s_mean_mm', 'assd'), ('p2s_hd90_mm', 'hd90'), ('p2s_hd95_mm', 'hd95'),
        ('p2s_hd99_mm', 'hd99'), ('m_p2s_mean_mm', 'm_assd'), ('m_p2s_hd95_mm', 'm_hd95')]
MESH = ['si_exact_faces_pct', 'handles_lh', 'handles_rh', 'comp_lh', 'comp_rh',
        'q_minang_p1_deg', 'q_aspect_p99', 'q_dihedral_mean_deg']


def read_scores(p):
    with open(p) as fh:
        return {r['subject']: r for r in csv.DictReader(fh)}


def score_row(sc, s, prefix):
    return {f'{prefix}{name}': float(sc[s][k]) for k, name in DIST} | \
           {f'{prefix}{k}': float(sc[s][k]) for k in MESH}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    a = ap.parse_args()
    root = Path(a.root).expanduser()
    sc = root / 'scores'
    bef, aft = read_scores(sc / 'before.csv'), read_scores(sc / 'after.csv')
    subs = sorted(bef)
    rows = []
    for tag in sorted(p.stem for p in sc.glob('*.csv') if p.stem not in ('before', 'after')):
        fit = read_scores(sc / f'{tag}.csv')
        for s in subs:
            j = root / 'fits' / tag.removesuffix('_repair') / f'{s}.json'
            if s not in fit or not j.is_file():
                continue
            fr = json.loads(j.read_text())
            r = {'tag': tag, 'subject': s, 'spacing': fr['spacing'], 'smooth': fr['smooth']}
            r.update(score_row(fit, s, ''))
            for _, name in DIST:
                b, af = float(bef[s][dict((v, k) for k, v in DIST)[name]]), \
                        float(aft[s][dict((v, k) for k, v in DIST)[name]])
                r[f'{name}_gain_kept'] = (b - r[name]) / (b - af)
            r.update(res_mean=fr['res_mm']['mean'], res_p95=fr['res_mm']['p95'],
                     res_max=fr['res_mm']['max'], fold_band=fr['fold_pct_band3mm'],
                     fold_box=fr['fold_pct_box'], detJ_min=fr['detJ_min'],
                     ic_mean=fr['inv_consistency_mm']['mean'], ic_max=fr['inv_consistency_mm']['max'],
                     dice_before=fr.get('dice3_before'), dice_phi=fr.get('dice3_after_phi'),
                     fit_s=fr['fit_seconds'])
            rows.append(r)
    with open(root / 'summary_per_subject.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    num = [k for k in rows[0] if k not in ('tag', 'subject')]
    means = []
    for tag in dict.fromkeys(r['tag'] for r in rows):
        rr = [r for r in rows if r['tag'] == tag]
        means.append({'tag': tag, 'n': len(rr)} | {k: float(np.mean([r[k] for r in rr])) for k in num})
    with open(root / 'summary_mean.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(means[0])); w.writeheader(); w.writerows(means)

    def show(cols, title):
        print(f'\n== {title}')
        print(f"{'tag':16s} " + ' '.join(f'{c[:13]:>13s}' for c in cols))
        for m in means:
            print(f"{m['tag']:16s} " + ' '.join(f'{m.get(c, float("nan")):13.4f}' for c in cols))
    show(['n', 'assd', 'assd_gain_kept', 'hd95', 'hd95_gain_kept', 'hd90_gain_kept', 'hd99_gain_kept',
          'm_assd_gain_kept', 'm_hd95_gain_kept'], 'distances and gain kept (mean over subjects)')
    show(['si_exact_faces_pct', 'res_mean', 'res_p95', 'res_max', 'fold_band', 'fold_box', 'detJ_min',
          'ic_mean', 'ic_max', 'dice_before', 'dice_phi', 'fit_s'], 'field, fit, mesh, Dice')
    show(['q_minang_p1_deg', 'q_aspect_p99', 'q_dihedral_mean_deg', 'handles_lh', 'handles_rh',
          'comp_lh', 'comp_rh'], 'mesh quality and topology')

    print('\n== before / after (mean over subjects)')
    for name, src in (('before', bef), ('after', aft)):
        r = {k: np.mean([score_row(src, s, '')[k] for s in subs]) for k in score_row(src, subs[0], '')}
        print(name, {k: round(v, 4) for k, v in r.items()})

    print('\n== leave-one-out pick (best mean ASSD gain on the other two subjects)')
    tags = [m['tag'] for m in means if m['n'] == len(subs)]
    for held in subs:
        tr = {t: np.mean([r['assd_gain_kept'] for r in rows if r['tag'] == t and r['subject'] != held])
              for t in tags}
        pick = max(tr, key=tr.get)
        h = next(r for r in rows if r['tag'] == pick and r['subject'] == held)
        best = max((r for r in rows if r['subject'] == held and r['tag'] in tags),
                   key=lambda r: r['assd_gain_kept'])
        print(f"held {held}: pick {pick} (train gain {tr[pick]:.4f}) -> held-out ASSD gain "
              f"{h['assd_gain_kept']:.4f}, HD95 gain {h['hd95_gain_kept']:.4f}; "
              f"best on held-out {best['tag']} {best['assd_gain_kept']:.4f}")


if __name__ == '__main__':
    main()
