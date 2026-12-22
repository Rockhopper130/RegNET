"""E7 follow-up: finish the vertex repair with the scorer's own crossing test.

Why: the GPU repair test (t1_cleanup_gpu.detect_lean) runs on float64
vertices and skips every face pair that shares a vertex. The scorer
(utils/score_si_exact.py, CGAL exact kernel) reads the float32 .surf and counts
a shared-vertex pair if the two faces also meet away from that vertex. So a
mesh can pass the GPU test and still fail the scorer (OASIS_OAS1_0076_MR1).

exact_fix(v, f): round to float32 (what write_geometry stores), then while
the exact test finds crossing pairs: smooth the faces of those pairs plus k
rings (the repair_template_mesh.repair step: umbrella, lam 0.3, 5 inner
steps), round to float32 again and re-test. A mesh with no exact pair is
returned unchanged apart from the float32 rounding (identical to what is
written anyway).

Standalone (numbers only):
    python utils/e7_exactfix.py --surf in.surf --out out.surf
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repair_template_mesh as R                                        # noqa: E402
from score_si_exact import exact_pairs                                  # noqa: E402


def f32(v):
    return np.asarray(v, np.float32).astype(np.float64)


def exact_fix(v, f, k=2, lam=0.3, inner=5, max_iter=50, k_max=8):
    """Returns (float32-valued verts as float64, info)."""
    t0 = time.time()
    v0 = f32(v)
    v = v0.copy()
    src, dst, deg = R.adjacency(f, len(v))
    counts, prev = [], None
    for _ in range(max_iter + 1):
        P = exact_pairs(v, f)
        counts.append(len(P))
        if len(P) == 0 or len(counts) > max_iter:
            break
        if prev is not None and len(P) >= prev and k < k_max:
            k += 1
        prev = len(P)
        seed = np.isin(np.arange(len(v)), f[np.unique(P)])
        ring = R.rings(seed, src, dst, k)
        w = np.where(ring >= 0, lam * (1.0 - ring / (k + 1.0)), 0.0)[:, None]
        for _ in range(inner):
            v += w * R.umbrella(v, src, dst, deg)
        v = f32(v)
    d = np.linalg.norm(v - v0, axis=1)
    return v, {'exact_pairs_per_round': counts, 'exact_pairs_left': counts[-1],
               'moved_verts': int((d > 0).sum()), 'move_max_mm': float(d.max()),
               'seconds': time.time() - t0}


def main():
    import nibabel as nib
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--surf', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    v, f = nib.freesurfer.read_geometry(a.surf)
    f = f.astype(np.int64)
    w, info = exact_fix(v.astype(np.float64), f)
    nib.freesurfer.write_geometry(a.out, w.astype(np.float32), f.astype(np.int32))
    print(json.dumps(info))


if __name__ == '__main__':
    main()
