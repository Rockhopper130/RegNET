"""E1c: tables and histograms from field_si_diagnose.py output (numbers and figures only).

    python experiments/E1c/field_si_summary.py --diag <E1c>/diag --tags h1_s0.01,h0.5_s0.01
Prints markdown tables; writes <diag>/kinds.csv and <diag>/hist_<tag>.png.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from field_si_render import kinds                                         # noqa: E402

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def med(x):
    return f'{np.median(x):.3f}' if len(x) else '-'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--diag', required=True)
    ap.add_argument('--tags', default='h1_s0.01,h0.5_s0.01')
    a = ap.parse_args()
    d = Path(a.diag).expanduser()
    rows = []
    for tag in a.tags.split(','):
        Z = {s: dict(np.load(d / f'{s}_{tag}_pairs.npz')) for s in TRIO}
        S = {s: json.loads((d / f'{s}_{tag}_summary.json').read_text()) for s in TRIO}
        print(f'\n### {tag}: vertices of crossing faces vs all vertices (trio, per subject mean of stats)\n')
        print('| Quantity | All vertices mean | p95 | share > 0.5 mm | Crossing-face vertices mean | p95 | share > 0.5 mm |')
        print('|---|---|---|---|---|---|---|')
        for k, lab in (('left', 'leftover (mm)'), ('inv', 'round-trip inverse error (mm)'),
                       ('move', 'clean-up move (mm)')):
            al = [S[s][f'{k}_all'] for s in TRIO]
            cr = [S[s][f'{k}_cross'] for s in TRIO]
            f = lambda L, q: np.mean([x[q] for x in L])              # noqa: E731
            print(f'| {lab} | {f(al, "mean"):.3f} | {f(al, "p95"):.3f} | {100 * f(al, "frac_gt_0.5"):.2f} % '
                  f'| {f(cr, "mean"):.3f} | {f(cr, "p95"):.3f} | {100 * f(cr, "frac_gt_0.5"):.2f} % |')
        al = [S[s]['cdet_all_verts'] for s in TRIO]
        cr = [S[s]['cdet_cross_verts'] for s in TRIO]
        print(f'| one-sided cell det J (min over cell) | {np.mean([x["mean"] for x in al]):.3f} | '
              f'| | {np.mean([x["mean"] for x in cr]):.3f} | | |')
        print('\nGrid nodes with one-sided det J <= 0 (whole box): '
              + ', '.join(f'{s[10:14]} {S[s]["grid_cdet_le0_pct_box"]:.3f} %' for s in TRIO))

        allz = {k: np.concatenate([Z[s][k] for s in TRIO]) for k in Z[TRIO[0]]}
        K = kinds(allz)
        n = len(K)
        print(f'\n### {tag}: kinds of crossing pairs (trio pooled, {n} pairs)\n')
        print('| Kind | Pairs | Share | Gap fast mm (median) | Gap clean-up mm (median) | Gap clean-up < 0.05 mm '
              '| Dihedral clean-up deg (median) | Leftover max mm (median) | Move diff mm (median) '
              '| One-sided det J < 0 | Medial wall | Crossed in fast | Still cross cut x4 / x16 / x64 |')
        print('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
        for kind in ('share_vertex', 'near', 'far'):
            m = K == kind
            if not m.any():
                continue
            print(f'| {kind} | {m.sum()} | {100 * m.mean():.1f} % | {med(allz["gap_before_mm"][m])} | '
                  f'{med(allz["gap_after_mm"][m])} | {100 * (allz["gap_after_mm"][m] < 0.05).mean():.0f} % | '
                  f'{med(allz["dihed_after_deg"][m])} | {med(allz["left_max_mm"][m])} | {med(allz["dmove_mm"][m])} | '
                  f'{100 * (allz["cdet_min"][m] < 0).mean():.0f} % | {100 * allz["medial"][m].mean():.0f} % | '
                  f'{allz["cross_before"][m].sum()} | '
                  + ' / '.join(f'{100 * allz[f"sub_cross_L{L}"][m].mean():.0f} %' if f'sub_cross_L{L}' in allz else '-'
                             for L in (1, 2, 3)) + ' |')
        print('\nRegion of crossing pairs vs all vertices (rough, by position):')
        for r in ('frontal', 'parietal', 'temporal', 'occipital'):
            share_all = np.mean([S[s]['region_all_verts'].get(r, 0) for s in TRIO])
            print(f'- {r}: pairs {100 * (allz["region"] == r).mean():.1f} %, all vertices {100 * share_all:.1f} %')
        print(f'- medial wall: pairs {100 * allz["medial"].mean():.1f} %, all vertices '
              f'{np.mean([S[s]["medial_all_verts_pct"] for s in TRIO]):.1f} %')
        print(f'- geodesic <= 3 mm: {100 * (allz["geo_mm"] <= 3).mean():.1f} %, <= 10 mm: '
              f'{100 * (allz["geo_mm"] <= 10).mean():.1f} %, other hemisphere: {(allz["hemi"] == 2).sum()}')
        for s in TRIO:
            rows.append([tag, s, len(Z[s]['face_a'])] + [int((kinds(Z[s]) == k).sum()) for k in ('share_vertex', 'near', 'far')]
                        + [int(Z[s][f'sub_cross_L{L}'].sum()) if f'sub_cross_L{L}' in Z[s] else -1 for L in (1, 2, 3)])

        fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), layout='constrained')
        for ax, k, lab, bins in zip(axes, ('gap_after_mm', 'left_max_mm', 'cdet_min', 'dihed_after_deg'),
                                    ('gap between the 2 faces in the clean-up mesh (mm)',
                                     'largest leftover at the 6 vertices (mm)',
                                     'smallest one-sided det J in their cells',
                                     'angle between face normals, clean-up mesh (deg)'),
                                    (np.linspace(0, 0.3, 61), np.linspace(0, 1.5, 61),
                                     np.linspace(-2, 1.5, 71), np.linspace(0, 180, 37))):
            for kind, c in (('share_vertex', '#2563eb'), ('near', '#db2777'), ('far', '#16a34a')):
                m = K == kind
                if m.any():
                    ax.hist(np.clip(allz[k][m], bins[0], bins[-1]), bins=bins, alpha=0.55, color=c,
                            label=f'{kind} ({m.sum()})')
            ax.set_xlabel(lab, fontsize=9)
        axes[0].legend(fontsize=8)
        fig.suptitle(f'{tag}: crossing face pairs of the field-only mesh, trio pooled', fontsize=11)
        fig.savefig(d / f'hist_{tag}.png', dpi=100)
        plt.close(fig)
    with open(d / 'kinds.csv', 'w') as fh:
        fh.write('tag,subject,pairs,share_vertex,near,far,still_x4,still_x16,still_x64\n')
        for r in rows:
            fh.write(','.join(map(str, r)) + '\n')
    print('\n' + '\n'.join(','.join(map(str, r)) for r in rows))


if __name__ == '__main__':
    main()
