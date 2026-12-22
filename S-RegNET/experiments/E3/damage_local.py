"""E3: distances near the damage sites only (numbers only).

For each damage folder with site centres (damage.json 'centres', voxel ijk) and each arm,
takes the output-mesh vertices within --radius mm of any site and their point-to-triangle
distance to the TopoFit reference white (same hemisphere, evaluate_all.p2s_dist). Per site,
the largest such distance is the site's error. The same sites are also measured on the
clean-input meshes (val83_com, baselines_20261214, E2), so the change is the damage's own effect. Writes <out>/<damage>_local.csv
(subject, input damaged|clean, arm, n_sites, n_verts, mean, p95, max, sites_over_1mm, sites_over_2mm).

    python experiments/E3/damage_local.py --damage L1_bridges --out <E3>/scores_local
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
from nibabel.affines import apply_affine
from scipy.spatial import cKDTree

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import score_mesh as sm
from evaluate_all import p2s_dist
from visualize_mesh import load_subject_white, norm_to_world

E = Path('~/shared_scratch/exp_20261216/E3').expanduser()
ARMS = {'ours_before': 'ours/{D}/clean/before/{s}.surf', 'ours_after': 'ours/{D}/clean/after/{s}.surf',
        'mc_raw_l049': 'base/{D}/mc_raw_l049/{s}.surf', 'topo_fill_l049': 'base/{D}/topo_fill_l049/{s}.surf',
        'fs_orig': 'base/{D}/fs/meshes/fs_orig/{s}.surf', 'bs_m100000': 'base/{D}/bs/meshes/bs_m100000/{s}.surf'}
SS = Path('~/shared_scratch').expanduser()
CLEAN = {'ours_before': SS / 'paper_20261016/val83_com/clean/before/{s}.surf',
         'ours_after': SS / 'paper_20261016/val83_com/clean/after/{s}.surf',
         'mc_raw_l049': SS / 'baselines_20261214/mc_raw_l049/{s}.surf',
         'topo_fill_l049': SS / 'baselines_20261214/topo_fill_l049/{s}.surf',
         'fs_orig': SS / 'exp_20261216/E2/fs/meshes/fs_orig/{s}.surf',
         'bs_m100000': SS / 'exp_20261216/E2/bs/meshes/bs_m100000/{s}.surf'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--damage', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--radius', type=float, default=5.0)
    a = ap.parse_args()
    rows = []
    for s in sm.SETS['trio']:
        sd, ref = sm.subject_ref(s)
        cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
        gv, gf, gn = load_subject_white(sd, ref)
        gw = norm_to_world(gv, ref)
        info = json.loads((E / 'data' / a.damage / 'scans' / s / 'damage.json').read_text())
        sites = apply_affine(ref.affine, np.array([c[:3] for c in info['centres']], float))
        for (inp, arm), path in [(('damaged', k), E / p.format(D=a.damage, s=s)) for k, p in ARMS.items()] + \
                                 [(('clean', k), Path(str(p).format(s=s))) for k, p in CLEAN.items()]:
            if not path.is_file():
                continue
            v, f, stamp = sm.read_mesh(str(path))
            n_lh = int(re.search(r'n_lh=(\d+)', stamp).group(1)) if 'n_lh=' in stamp else len(v) // 2
            w = v + cras
            d = np.concatenate([h[0] for h in p2s_dist(w, f, gw, gf, n_lh, gn)])
            near = cKDTree(w).query_ball_point(sites, a.radius)
            per_site = np.array([d[i].max() if len(i) else np.nan for i in near])
            idx = np.unique(np.concatenate([np.array(i, int) for i in near]))
            dv = d[idx]
            rows.append({'subject': s, 'input': inp, 'arm': arm, 'n_sites': len(sites), 'n_verts': len(idx),
                         'mean': float(dv.mean()), 'p95': float(np.percentile(dv, 95)), 'max': float(dv.max()),
                         'sites_over_1mm': int(np.nansum(per_site > 1)), 'sites_over_2mm': int(np.nansum(per_site > 2))})
            print(rows[-1], flush=True)
    out = Path(a.out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    with open(out / f'{a.damage}_local.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


if __name__ == '__main__':
    main()
