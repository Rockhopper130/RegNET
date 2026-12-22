"""E0c: 8-corner (cell) fold check of refined fields, plus warped-map Dice. Numbers only.

Per arm and subject, reads <dir>/flows/<s>_symM50.npz, integrates exactly as the refinement
(code_eval stn, 7 squarings) both exp(+v) (fw, warps the template map) and exp(-v) (rv, its
inverse, moves the mesh), and writes, for each:
    cell_fold_pct / cell_fold_brain_pct   share of grid cells (192^3 grid) where det J <= 0 at
                                          any of the 8 corners, one-sided edge differences
                                          inside the cell (E1c/E1f/E6 check); brain = cells
                                          whose first corner is inside the input brain mask
    cell_det_min                          smallest corner det J
    fd_fold_pct                           forward differences only, det J < 0, border left out
    dice3                                 class 3 of the warped template map vs the input map

    python utils/e0c_field.py --code <code_eval>/S-RegNET --arm ctrl=<E0b>/refine/ctrl \\
        --arm w10=<E0c>/refine/w10 --out <E0c>/field.csv --device cuda:0
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def corner_det(dx, dy, dz, c):
    """det J at corner c (bit 0 x, bit 1 y, bit 2 z) of every cell, from views of the edge
    differences (no stacked 3x3 tensor, to save memory)."""
    ox, oy, oz = c & 1, (c >> 1) & 1, (c >> 2) & 1
    gx = dx[:, oz:dz.shape[1] + oz, oy:dy.shape[2] + oy, :]
    gy = dy[:, oz:dz.shape[1] + oz, :, ox:dx.shape[3] + ox]
    gz = dz[:, :, oy:dy.shape[2] + oy, ox:dx.shape[3] + ox]
    a, b, cc = gx[0] + 1, gy[0], gz[0]                   # row 0: d u_x / d (x, y, z)
    d, e, f = gx[1], gy[1] + 1, gz[1]
    g, h, i = gx[2], gy[2], gz[2] + 1
    return a * (e * i - f * h) - b * (d * i - f * g) + cc * (d * h - e * g)


def edge_diffs(u):
    U = u[0]
    return (U[:, :, :, 1:] - U[:, :, :, :-1], U[:, :, 1:, :] - U[:, :, :-1, :],
            U[:, 1:, :, :] - U[:, :-1, :, :])


def cell_dets(u):
    """utils/e1f_fit.cell_dets with h = 1: u (1, 3, D, H, W) displacement in voxels, channels
    x(W), y(H), z(D); det J at the 8 corners of every cell, each (D-1, H-1, W-1)."""
    dx, dy, dz = edge_diffs(u)
    return [corner_det(dx, dy, dz, c) for c in range(8)]


def to_vox(flow):
    """Normalized flow (B, 3, D, H, W) -> displacement in voxels (align_corners=False)."""
    D, H, W = flow.shape[2:]
    return flow * torch.tensor([W / 2, H / 2, D / 2], device=flow.device,
                               dtype=flow.dtype).view(1, 3, 1, 1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True)
    ap.add_argument('--config', default='config_white_r192_ft.yaml')
    ap.add_argument('--arm', action='append', required=True, help='name=refine dir')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:0')
    a = ap.parse_args()
    code = Path(a.code).resolve()
    sys.path[:0] = [str(code), str(code / 'utils'), str(code / 'bandlimit_opt')]
    from inference import load_config, load_template_seg                 # noqa: E402
    from losses import jacobian_det                                      # noqa: E402
    from model import SpatialTransformer                                 # noqa: E402
    from train import _warp_template                                     # noqa: E402
    from instance_opt_bandlimited import integrate, load_onehot          # noqa: E402

    cfg = load_config(str(code / a.config))
    ts = tuple(cfg['model']['target_size'])
    D, H, W = ts
    dev = torch.device(a.device)
    stn = SpatialTransformer(size=ts, device=dev).to(dev)
    tpl = load_template_seg(cfg, ts).unsqueeze(0).to(dev)
    scans = Path(cfg['data']['template_seg_path']).parent.parent
    inner = (slice(1, -1),) * 3
    rows = []
    with torch.no_grad():
        for spec in a.arm:
            arm, d = spec.split('=', 1)
            for s in TRIO:
                z = np.load(Path(d) / 'flows' / f'{s}_symM50.npz')
                aff = torch.tensor(z['affine_matrix'], device=dev)[None].float()
                inp = load_onehot(scans / s / cfg['data']['input_seg_filename'], ts).to(dev)
                brain = (inp.argmax(1)[0] > 0)[:-1, :-1, :-1]
                row = {'arm': arm, 'subject': s}
                for tag in ('fw', 'rv'):
                    flow = integrate(torch.tensor(z[f'vel_{tag}'], device=dev)[None].float(), stn)
                    if tag == 'fw':
                        warped = _warp_template(tpl, flow, aff, stn)
                        w3, i3 = warped.argmax(1)[0] == 3, inp.argmax(1)[0] == 3
                        row['dice3'] = float(2 * (w3 & i3).sum() / (w3.sum() + i3.sum()))
                    cmin = None
                    for dc in cell_dets(to_vox(flow)):
                        cmin = dc if cmin is None else torch.minimum(cmin, dc)
                    bad = cmin <= 0
                    fd = jacobian_det(flow)[0][inner]
                    row[f'{tag}_cell_fold_pct'] = float(bad.float().mean() * 100)
                    row[f'{tag}_cell_fold_brain_pct'] = float(bad[brain].float().mean() * 100)
                    row[f'{tag}_cell_det_min'] = float(cmin.min())
                    row[f'{tag}_fd_fold_pct'] = float((fd < 0).float().mean() * 100)
                rows.append(row)
                print(json.dumps(row), flush=True)
    with open(a.out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
