"""Time the vertex-only repair (repair_template_mesh.repair, unchanged, CPU) on
field-moved meshes, and split its time into the crossing test (detect) and the
rest (patch rings + smoothing). Numbers only.

Reads <src>/<s>.surf, writes <dst>/<s>.surf + <s>_repair_timing.json.

    python experiments/E1d/field_gpu_repair_timing.py --src <E1d>/gpu/rep2 --dst <E1d>/gpu/rep2_repair
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import repair_template_mesh as rtm                                        # noqa: E402

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--subjects', default='trio')
    a = ap.parse_args()
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    dst.mkdir(parents=True, exist_ok=True)

    calls = []
    detect0 = rtm.detect

    def timed_detect(*args, **kw):
        t0 = time.perf_counter()
        r = detect0(*args, **kw)
        calls.append(time.perf_counter() - t0)
        return r
    rtm.detect = timed_detect

    for s in (TRIO if a.subjects == 'trio' else a.subjects.split(',')):
        calls.clear()
        t0 = time.perf_counter()
        v, f = nib.freesurfer.read_geometry(str(src / f'{s}.surf'))
        t_load = time.perf_counter() - t0
        t0 = time.perf_counter()
        w, hist = rtm.repair(v.astype(np.float64), f.astype(np.int64))
        t_rep = time.perf_counter() - t0
        t0 = time.perf_counter()
        nib.freesurfer.write_geometry(str(dst / f'{s}.surf'), w.astype(np.float32), f)
        t_write = time.perf_counter() - t0
        d = np.linalg.norm(w - v, axis=1)
        row = {'subject': s, 'load_s': t_load, 'repair_s': t_rep, 'write_s': t_write,
               'detect_calls': len(calls), 'detect_s': float(sum(calls)),
               'detect_s_each': [round(x, 2) for x in calls],
               'other_s': t_rep - float(sum(calls)),
               'rounds': sum(h['si_pairs'] > 0 for h in hist),
               'faces_crossing_start_oldtest': hist[0]['si_faces'],
               'narrowphase_pairs_first': hist[0]['si_narrowphase'],
               'candidates_first': hist[0]['si_candidates'],
               'moved_pct': float(100 * (d > 0).mean()), 'move_max_mm': float(d.max())}
        (dst / f'{s}_repair_timing.json').write_text(json.dumps(row, indent=1))
        print({k: x for k, x in row.items() if k != 'detect_s_each'}, flush=True)


if __name__ == '__main__':
    main()
