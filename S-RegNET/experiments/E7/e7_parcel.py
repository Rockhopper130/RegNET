"""E7: E6's parcel-transfer test (utils/e6_parcel.py, imported, not edited) on E7 meshes.

Adds arms for an E7 run dir R (utils/e7_pipeline.py --out):
    e7_clean   R/clean/<s>.surf     after the GPU clean-up
    e7_field   R/fits/<tag>/<s>.surf  Way A field only
    e7_repair  R/final/<s>.surf     field + repair (the main row)

    python experiments/E7/e7_parcel.py --run R --tag both --arms e7_clean,e7_field,e7_repair \\
        --subjects <file or comma list> --out <dir> --workers 24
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
import e6_parcel as P    # noqa: E402

R = Path(a.run).expanduser()
P.ARM_PATH.update({'e7_clean': lambda s: R / 'clean' / f'{s}.surf',
                   'e7_field': lambda s: R / 'fits' / a.tag / f'{s}.surf',
                   'e7_repair': lambda s: R / 'final' / f'{s}.surf'})
if '--subjects' in rest:
    i = rest.index('--subjects') + 1
    p = Path(rest[i]).expanduser()
    if p.is_file():
        rest[i] = ','.join(p.read_text().split())
sys.argv = [sys.argv[0]] + rest
P.main()
