"""E0b: folding of the refined fields and Dice of the warped template map. Numbers only.

Per arm and subject, reads <refine>/<arm>/flows/<s>_symM50.npz (raw velocities + affine),
integrates exactly as the refinement does (code_eval stn, 7 squarings) and writes:
    fold_fd_pct / min_fd       share of grid points with det J < 0, forward differences only
                               (losses.jacobian_det, the check the penalty and the refinement
                               use); its last plane per axis is zero padding, so all shares
                               skip the 1-point border of the 192^3 grid
    fold_os_pct / min_os       share with det J <= 0, careful check (E1c): det J at each grid
                               point is the min over the 8 forward/backward difference choices
    fold_os_brain_pct          careful check, only grid points inside the input brain mask
    fold_combo<c>_pct          careful check split by difference choice c (bit k = backward
                               along axis k: x, y, z); combo0 = forward only
    rv_meshv_fold_{fd,os}_pct  share of template mesh vertices (affine undone, where the push
                               samples rv) whose 8 surrounding grid points include a folded one
    for both fields: fw (template map -> subject) and rv (moves the mesh)
    dice3                      class 3 of the warped template map (affine, then flow_fw)
                               vs class 3 of the input SynthSeg map, 192^3
    ref_maxdiff                max |vel_fw - val83 vel_fw| (only with --ref_flows)
Also saves the careful det J of both fields as float16 (<out>/<arm>/<s>_detJ.npz).

    python experiments/E0b/e0b_field.py --code <code_eval>/S-RegNET --refine <E0b>/refine \\
        --arms ctrl,jac0,jac0_nrm0 --out <E0b>/field --device cuda:0
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']
CLS = 3
IN = (slice(1, -1),) * 3                           # skip the 1-point border


def onesided_det(u):
    """u (3, D, H, W) displacement in voxels, channels x(W), y(H), z(D). Min over the 8
    forward/backward difference choices of det(I + du/dx) per grid point, and the share
    of interior points with det <= 0 for each choice."""
    g = {}
    for ax, dim in ((0, 3), (1, 2), (2, 1)):
        d = u.diff(dim=dim)
        pad_f = [0] * 6
        pad_b = [0] * 6
        k = 2 * (3 - dim)                                   # F.pad order: last dim first
        pad_f[k + 1], pad_b[k] = 1, 1
        g[ax] = (torch.nn.functional.pad(d, pad_f), torch.nn.functional.pad(d, pad_b))
    out = torch.full(u.shape[1:], float('inf'), device=u.device)
    combo = []
    for c in range(8):
        G = [g[ax][(c >> ax) & 1] for ax in range(3)]      # G[ax][comp] = d u_comp / d x_ax
        J = [[G[col][row] + (1.0 if row == col else 0.0) for col in range(3)] for row in range(3)]
        det = (J[0][0] * (J[1][1] * J[2][2] - J[1][2] * J[2][1])
               - J[0][1] * (J[1][0] * J[2][2] - J[1][2] * J[2][0])
               + J[0][2] * (J[1][0] * J[2][1] - J[1][1] * J[2][0]))
        out = torch.minimum(out, det)
        combo.append(float((det[IN] <= 0).float().mean() * 100))
    return out, combo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True)
    ap.add_argument('--config', default='config_white_r192_ft.yaml')
    ap.add_argument('--refine', required=True)
    ap.add_argument('--arms', default='ctrl,jac0,jac0_nrm0')
    ap.add_argument('--ref_flows', default=None, help='val83 flows dir, compared for arm ctrl')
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
    from visualize_mesh import load_template_mesh, undo_affine           # noqa: E402

    cfg = load_config(str(code / a.config))
    ts = tuple(cfg['model']['target_size'])
    dev = torch.device(a.device)
    stn = SpatialTransformer(size=ts, device=dev).to(dev)
    tpl = load_template_seg(cfg, ts).unsqueeze(0).to(dev)
    scans = Path(cfg['data']['template_seg_path']).parent.parent
    tverts = torch.tensor(load_template_mesh(cfg, None)[0], dtype=torch.float32, device=dev)
    out = Path(a.out).expanduser()
    rows = []
    with torch.no_grad():
        for arm in a.arms.split(','):
            (out / arm).mkdir(parents=True, exist_ok=True)
            for s in TRIO:
                z = np.load(Path(a.refine) / arm / 'flows' / f'{s}_symM50.npz')
                aff = torch.tensor(z['affine_matrix'], device=dev)[None].float()
                inp = load_onehot(scans / s / cfg['data']['input_seg_filename'], ts).to(dev)
                brain = (inp.argmax(1)[0] > 0)[IN]
                D, H, W = ts
                vn = undo_affine(tverts, aff)                      # normalized xyz
                vox = ((vn + 1) * torch.tensor([W, H, D], device=dev) - 1) / 2
                lo = vox.floor().long()
                row = {'arm': arm, 'subject': s}
                dets = {}
                for tag in ('fw', 'rv'):
                    flow = integrate(torch.tensor(z[f'vel_{tag}'], device=dev)[None].float(), stn)
                    if tag == 'fw':
                        warped = _warp_template(tpl, flow, aff, stn)
                        w3, i3 = warped.argmax(1)[0] == CLS, inp.argmax(1)[0] == CLS
                        row['dice3'] = float(2 * (w3 & i3).sum() / (w3.sum() + i3.sum()))
                    fd = jacobian_det(flow)[0] / ((2.0 / D) * (2.0 / H) * (2.0 / W))
                    u = flow[0] * torch.tensor([W / 2, H / 2, D / 2], device=dev)[:, None, None, None]
                    os_, combo = onesided_det(u)
                    row[f'{tag}_fold_fd_pct'] = float((fd[IN] < 0).float().mean() * 100)
                    row[f'{tag}_min_fd'] = float(fd[IN].min())
                    row[f'{tag}_fold_os_pct'] = float((os_[IN] <= 0).float().mean() * 100)
                    row[f'{tag}_fold_os_n'] = int((os_[IN] <= 0).sum())
                    row[f'{tag}_fold_os_brain_pct'] = float((os_[IN][brain] <= 0).float().mean() * 100)
                    row[f'{tag}_min_os'] = float(os_[IN].min())
                    for c, v in enumerate(combo):
                        row[f'{tag}_fold_combo{c}_pct'] = v
                    if tag == 'rv':
                        for name, bad in (('fd', fd < 0), ('os', os_ <= 0)):
                            hit = torch.zeros(len(lo), dtype=torch.bool, device=dev)
                            for c in range(8):
                                o = torch.tensor([(c >> k) & 1 for k in range(3)], device=dev)
                                i = (lo + o).clamp(min=0)
                                i = torch.minimum(i, torch.tensor([W - 1, H - 1, D - 1], device=dev))
                                hit |= bad[i[:, 2], i[:, 1], i[:, 0]]
                            row[f'rv_meshv_fold_{name}_pct'] = float(hit.float().mean() * 100)
                    dets[tag] = os_.cpu().numpy().astype(np.float16)
                if a.ref_flows and arm == 'ctrl':
                    r = np.load(Path(a.ref_flows) / f'{s}_symM50.npz')
                    row['ref_maxdiff'] = float(np.abs(r['vel_fw'] - z['vel_fw']).max())
                np.savez_compressed(out / arm / f'{s}_detJ.npz', fw=dets['fw'], rv=dets['rv'])
                rows.append(row)
                print(json.dumps(row), flush=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / 'field.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'[e0b] wrote {out / "field.csv"}', flush=True)


if __name__ == '__main__':
    main()
