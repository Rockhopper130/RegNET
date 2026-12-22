"""E0c: the deployed symM refinement (E3's code_eval copy of instance_opt_surface.py,
unchanged) with an 8-corner fold term added to its Jacobian penalty.

The refinement's `jacobian` term is losses.jacobian_det_loss(flow_fw) +
jacobian_det_loss(flow_rv) (forward differences only), times config loss.jacobian. This
wrapper replaces losses.jacobian_det_loss by
    keep * original(flow) + (w8 / jac_w) * mean_corners mean_cells relu(eps - det J)
so the new term enters the objective with weight w8 on both exp(+v) and exp(-v). det J is
taken at the 8 corners of every 192^3 grid cell, one-sided edge differences inside the cell,
displacement in voxels (utils/e1f_fit.py's term, eps 0.1 there).

    python experiments/E0c/e0c_refine.py --code <code_eval>/S-RegNET --w8 10 [--eps 0.1] [--keep 1] \\
        -- --checkpoint <ckpt> --config config_white_r192_ft.yaml --subjects <s> --arms symM@50 ...
"""
import argparse
import sys
from pathlib import Path

import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True)
ap.add_argument('--w8', type=float, required=True, help='weight of the 8-corner term')
ap.add_argument('--eps', type=float, default=0.1, help='margin: penalise det J below this')
ap.add_argument('--keep', type=float, default=1.0, help='factor on the original term (0 = replace)')
a, rest = ap.parse_known_args()
rest = [x for x in rest if x != '--']

here = Path(__file__).resolve().parent
sys.path = [p for p in sys.path if p not in ('', str(here))]
sys.path.insert(0, str(Path(a.code).resolve() / 'bandlimit_opt'))
import instance_opt_surface as m                                        # noqa: E402
import losses                                                           # noqa: E402

sys.path.append(str(here.parents[1] / 'utils'))
from e0c_field import corner_det, edge_diffs, to_vox                    # noqa: E402

_orig = losses.jacobian_det_loss
_jac_w = {}


def _corner(c, u):
    dx, dy, dz = edge_diffs(u)
    return F.relu(a.eps - corner_det(dx, dy, dz, c)).mean()


def corner_term(flow):
    """Each corner recomputed in the backward pass (checkpoint), so only one corner's
    tensors live at a time."""
    u = to_vox(flow)
    return sum(checkpoint(_corner, c, u, use_reentrant=False) for c in range(8)) / 8


def jacobian_det_loss(flow):
    return a.keep * _orig(flow) + (a.w8 / _jac_w['w']) * corner_term(flow)


losses.jacobian_det_loss = jacobian_det_loss
_load = m.load_config


def load_config(path):
    cfg = _load(path)
    _jac_w['w'] = float(cfg['loss']['jacobian'])
    assert _jac_w['w'] > 0, 'the wrapper scales through the config jacobian weight'
    return cfg


m.load_config = load_config
print(f'[e0c] code {a.code} | 8-corner weight {a.w8} eps {a.eps} | original term x{a.keep}',
      flush=True)
sys.argv = [m.__file__] + rest
m.main()
