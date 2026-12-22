"""E7: E6's chain check (utils/e6_chain.py, imported, not edited) on E7's saved fields.

Points E6's paths at an E7 run dir R (utils/e7_pipeline.py --out):
    R/eval/flows/<s>_symM50.npz   refined field + COM affine (replaces val83_com)
    R/fits/<tag>/<s>_field.npz    Way A field
Methods: ours_refined (affine + refined field) and ours_wayA_e7 (full back-map chain:
exp(-v_A), then the refined field, then the affine). Outputs as E6: <out>/<method>/<s>.json
(Dice per structure, class 3 Dice, 8-corner folds on brain cells, round trip).

    python experiments/E7/e7_chain.py --run R --tag both --methods ours_refined,ours_wayA_e7 \\
        --subjects <file or comma list> --out R/chain --workers 12 --threads 3 [--save trio]
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
import argparse          # noqa: E402
import sys               # noqa: E402
from pathlib import Path  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True)
ap.add_argument('--tag', default='both')
a, rest = ap.parse_known_args()

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import e6_chain as E     # noqa: E402

R = Path(a.run).expanduser()
E.V83 = R
E.WAYA['ours_wayA_e7'] = R / 'fits' / a.tag
if '--subjects' in rest:
    i = rest.index('--subjects') + 1
    p = Path(rest[i]).expanduser()
    if p.is_file():
        rest[i] = ','.join(p.read_text().split())
sys.argv = [sys.argv[0]] + rest
E.main()
