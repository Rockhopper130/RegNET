"""Exact self-crossing test for a triangle mesh (numbers only).

libigl's copyleft/cgal remesh_self_intersections with detect_only=True: CGAL's
exact kernel (Epeck), so no rounding decides a near-touch. Unlike
mesh_flip_probe.self_intersections it does not skip faces that share a vertex:
two faces that share one vertex count as crossing if they meet anywhere else;
two faces that share an edge count if they overlap beyond that edge (coplanar
fold-over). Faces that touch only at their shared vertex or edge do not count.

libigl/CGAL live only in ~/shared_scratch/tools/venv_baselines, so the scorer
(run in ~/venv) calls exact_pairs(), which runs this file in that venv:
    <venv_baselines>/bin/python utils/score_si_exact.py in.npz out.npy
in.npz holds v (n,3) float64 and f (m,3) int64; out.npy gets the (k,2) crossing
face pairs.

The shared disk can take minutes to import numpy/scipy/igl from that venv. If
SCORE_SI_SITE names a local folder holding copies of its numpy, numpy.libs,
scipy, scipy.libs and igl, the child imports from there instead:
    L=/var/tmp/$USER-si_site; mkdir -p $L
    cp -r <venv_baselines>/lib/python3.10/site-packages/{numpy,numpy.libs,scipy,scipy.libs,igl} $L/
    export SCORE_SI_SITE=$L
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __name__ == '__main__' and os.environ.get('SCORE_SI_SITE'):
    sys.path.insert(0, os.environ['SCORE_SI_SITE'])
import numpy as np                                                    # noqa: E402

VENV_PY = Path('~/shared_scratch/tools/venv_baselines/bin/python').expanduser()


def exact_pairs(v, f):
    """(k, 2) int64 face pairs that cross, by the exact test in the baselines venv."""
    with tempfile.TemporaryDirectory(dir='/var/tmp', ignore_cleanup_errors=True) as d:   # local disk
        src, dst = Path(d) / 'in.npz', Path(d) / 'out.npy'
        np.savez(src, v=np.asarray(v, np.float64), f=np.asarray(f, np.int64))
        flags = ['-I', '-S'] if os.environ.get('SCORE_SI_SITE') else ['-I']
        subprocess.run([str(VENV_PY), *flags, __file__, str(src), str(dst)], check=True)
        return np.load(dst).reshape(-1, 2).astype(np.int64)


def adjacency(f, pairs):
    """Shared vertex count (0, 1 or 2) of each crossing pair."""
    a, b = f[pairs[:, 0]], f[pairs[:, 1]]
    return (a[:, :, None] == b[:, None, :]).any(2).sum(1)


if __name__ == '__main__':
    import igl.copyleft.cgal as cg
    d = np.load(sys.argv[1])
    _, _, IF, _, _ = cg.remesh_self_intersections(d['v'], d['f'], detect_only=True,
                                                  cutoff=2**31 - 1)
    np.save(sys.argv[2], np.asarray(IF, np.int64).reshape(-1, 2))
