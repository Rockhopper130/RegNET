"""E0b: run the deployed symM refinement (E3's code_eval copy of
bandlimit_opt/instance_opt_surface.py, unchanged) with fold-related terms switched.

    --jac_w W           overrides config loss.jacobian (deployed 0.005) for this run
    --drop_terms a,b    removes these mesh terms from the symM objective (e.g. mesh_normal)
Every other argument goes to instance_opt_surface.py as it is.

    python experiments/E0b/e0b_refine.py --code <code_eval>/S-RegNET --jac_w 0 --drop_terms mesh_normal \\
        -- --checkpoint <ckpt> --config config_white_r192_ft.yaml --subjects <s> --arms symM@50 ...
"""
import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True, help='S-RegNET dir of the code copy to run')
ap.add_argument('--jac_w', type=float, default=None)
ap.add_argument('--drop_terms', default='')
a, rest = ap.parse_known_args()
rest = [x for x in rest if x != '--']

here = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p not in ('', here)]
sys.path.insert(0, str(Path(a.code).resolve() / 'bandlimit_opt'))
import instance_opt_surface as m                                        # noqa: E402

drop = {t for t in a.drop_terms.split(',') if t}
assert drop <= set(m.MESH_TERMS), f'unknown terms {drop - set(m.MESH_TERMS)}'
m.MESH_TERMS = tuple(t for t in m.MESH_TERMS if t not in drop)

if a.jac_w is not None:
    _load = m.load_config

    def load_config(path):
        cfg = _load(path)
        cfg['loss']['jacobian'] = a.jac_w
        return cfg
    m.load_config = load_config

print(f'[e0b] code {a.code} | jacobian weight '
      f'{"config" if a.jac_w is None else a.jac_w} | mesh terms {m.MESH_TERMS}', flush=True)
sys.argv = [m.__file__] + rest
m.main()
