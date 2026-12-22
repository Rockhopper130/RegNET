"""Way A probe, side check: how large is the vertex-only crossing repair
(repair_template_mesh.repair, the push's --repair) still needed after the fitted
field? Reads fits/<tag>/<s>.surf, writes fits/<tag>_repair/<s>.surf + <s>.json
(rounds, seconds, per-vertex move stats). Numbers only.

    python experiments/E1/cleanup_field_repair.py --fits <E1>/fits --tag h1_s0.01
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from repair_template_mesh import repair                                 # noqa: E402

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fits', required=True)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--max_iter', type=int, default=60, help='repair rounds cap (repair() default 60)')
    a = ap.parse_args()
    src = Path(a.fits).expanduser() / a.tag
    out = src.parent / (f'{a.tag}_repair' + (f'_it{a.max_iter}' if a.max_iter != 60 else ''))
    out.mkdir(exist_ok=True)
    for s in (TRIO if a.subjects == 'trio' else a.subjects.split(',')):
        v, f = nib.freesurfer.read_geometry(str(src / f'{s}.surf'))
        t0 = time.time()
        w, hist = repair(v.astype(np.float64), f.astype(np.int64), max_iter=a.max_iter)
        d = np.linalg.norm(w - v, axis=1)
        row = {'subject': s, 'tag': a.tag, 'seconds': time.time() - t0,
               'rounds': sum(h['si_pairs'] > 0 for h in hist),
               'faces_crossing_start_oldtest': hist[0]['si_faces'],
               'moved_verts': int((d > 0).sum()), 'moved_pct': float(100 * (d > 0).mean()),
               'move_max_mm': float(d.max()),
               'move_mean_of_moved_mm': float(d[d > 0].mean()) if (d > 0).any() else 0.0}
        nib.freesurfer.write_geometry(str(out / f'{s}.surf'), w.astype(np.float32), f)
        (out / f'{s}.json').write_text(json.dumps(row, indent=1))
        print(row, flush=True)


if __name__ == '__main__':
    main()
