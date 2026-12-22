"""T1b: the whole GT-free pipeline in one process, timed per step (numbers only).

Per subject, from the SynthSeg input only:
  1. read      input one-hot .npy + SynthSeg label volume (files only)
  2. refine    net + symM@50 refinement (instance_opt_surface.py's arm, COM affine,
               lowpass_init 144, delta 96^3), with every GT read and GT metric removed
  3. push      template mesh through exp(-v) after the affine (push_optimized_mesh.py's
               svf_inv push), rounded as the .surf it used to write
  4. clean     GPU clean-up (t1_cleanup_gpu.clean, same chain as the val83 clean-up)
  5. waya      Way A fit of one invertible field from the pushed mesh to the clean mesh:
               fast  = E1d (field_gpu_fit.fit, central-difference fold term, weight 10)
               fold-free = E1f (e1f_fit.fit, 8-corner fold term, weight 1000)
               then the pushed mesh is moved through that field
  6. repair    vertex-only repair (E1d's crossing test, lean memory), up to 300 rounds
  7. write     final mesh <out>/<s>.surf (surface RAS, lh then rh)
Outputs per subject <out>/<s>.surf and <out>/<s>_timing.json. One-off costs (CUDA, model,
template) go to <out>/setup_timing.json.

The refinement imports the frozen deployed code (--model_code: 135b845 + COM patch, the
code val83_com ran), because losses/model/train on this branch differ. Its modules load
first, so later imports cannot swap them. TF32 stays at torch's defaults for refine, push
and fit (as their own scripts ran) and is off for the clean-up (as t1_cleanup_gpu runs).

    python utils/t1_pipeline.py --subjects trio --waya fast --device cuda:0 --out <dir>
"""
import argparse
import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from nibabel.affines import apply_affine

DATA = Path('/shared/scratch/0/home/v_nishchay_nilabh/oasis_data')
SYNTHSEG = DATA / 'oasis_synthseg/oasis_data_synthseg_version1'
TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']
MODEL_CODE = '~/shared_scratch/exp_20261216/E3/code_eval/S-RegNET'
CKPT = '~/shared_scratch/white_r192_ft/eval_symM50_n10/ckpt_lp96_ep40.pth'
TF32 = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--subjects', default='trio', help='trio or comma list')
ap.add_argument('--waya', choices=('fast', 'foldfree'), default='fast')
ap.add_argument('--model_code', default=MODEL_CODE)
ap.add_argument('--checkpoint', default=CKPT)
ap.add_argument('--config', default='config_white_r192_ft.yaml', help='under --model_code')
ap.add_argument('--repair_rounds', type=int, default=300)
ap.add_argument('--threads', type=int, default=8)
ap.add_argument('--device', default='cuda:0')
ap.add_argument('--out', required=True)
args = ap.parse_args()

code = Path(args.model_code).expanduser()
sys.path[:0] = [str(code), str(code / 'utils'), str(code / 'bandlimit_opt')]
import instance_opt_surface as ios                                       # noqa: E402
from instance_opt_bandlimited import WM, build_velocities, lowpass, net_init  # noqa: E402
from inference import load_config, setup_inference                       # noqa: E402
from losses import MESH_TERMS, SegRegistrationLoss, mesh_regularizers, mesh_structure  # noqa: E402
from visualize_run import detect_affine                                  # noqa: E402
from visualize_mesh import (integrate_svf, load_template_mesh, mm_per_norm, norm_to_world,  # noqa: E402
                            ref_for, sample_field, undo_affine)
from push_optimized_mesh import load_cortex_mask                         # noqa: E402
from git_provenance import write_git_sha                                 # noqa: E402
sys.path.append(str(Path(__file__).resolve().parent))
import t1_cleanup_gpu as C                                               # noqa: E402
import field_gpu_fit as fgf                                              # noqa: E402
import e1f_fit                                                           # noqa: E402
for m in ('losses', 'model', 'train', 'inference', 'repair_template_mesh'):    # frozen code only
    assert Path(sys.modules[m].__file__).resolve().is_relative_to(code.resolve()), sys.modules[m].__file__


@contextmanager
def tf32(on):
    """on=None: torch's defaults (saved before t1_cleanup_gpu turned TF32 off)."""
    old = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = TF32 if on is None else (on, on)
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = old


class Clock:
    def __init__(self, dev, tag):
        self.dev, self.tag, self.t = dev, tag, {}
        self.sync()
        self.t0 = self.last = time.perf_counter()

    def sync(self):
        if self.dev.type == 'cuda':
            torch.cuda.synchronize(self.dev)

    def __call__(self, key, s=''):
        self.sync()
        now = time.perf_counter()
        dt, self.last = now - self.last, now
        self.t[key] = self.t.get(key, 0.0) + dt
        print(f'[{self.tag}] {now - self.t0:7.1f} s  (+{dt:6.1f})  {key} {s}', flush=True)


def setup(dev):
    """Model, loss, template mesh and its operators: once per process."""
    cfg = load_config(str(code / args.config))
    d = cfg['data']
    ctx = setup_inference(str(Path(args.checkpoint).expanduser()), str(code / args.config), str(dev),
                          use_affine=detect_affine(str(Path(args.checkpoint).expanduser())), verbose=False)
    weights = dict(cfg['loss'])
    class_weights = weights.pop('class_weights', None)
    weights['lambda_prior'] = 0.0
    loss_fn = SegRegistrationLoss(weights=weights, class_weights=class_weights)
    verts_np, faces, n_lh = load_template_mesh(cfg, None)
    cortex = load_cortex_mask(d['cortex_labels_dir'])
    mesh = {'verts_t': torch.tensor(verts_np, dtype=torch.float32, device=dev), 'faces': faces,
            'cortex': cortex, 'cortex_t': torch.tensor(cortex, device=dev),
            'ops': mesh_structure(faces, len(verts_np),
                                  mm_per_norm(nib.load(ref_for(d['template_seg_path']))), dev),
            'sdf_tpl': torch.tensor(np.load(d['template_white_sdf_path']), dtype=torch.float32,
                                    device=dev)[None, None]}
    return cfg, ctx, loss_fn, mesh


def refine(name, onehot, ctx, mesh, loss_fn, dev, clk):
    """instance_opt_surface.probe_subject + optimize for symM@50 (its defaults), GT-free:
    no GT seg, GT SDF, metrics or snapshots. Returns (vel_fw, affine)."""
    ts, stn = ctx['target_size'], ctx['stn']
    input_seg = F.interpolate(torch.tensor(onehot, dtype=torch.float32).unsqueeze(0),
                              size=ts, mode='nearest').to(dev)            # = load_onehot
    with torch.no_grad():
        affine_net = ctx['model'].affine_net(ctx['template_seg'], input_seg)
    affine = ios.com_affine(name, ctx['template_seg'], input_seg, affine_net, mesh['ops']['mm'])
    vel_fw0, _, lambda_map, affine = net_init(ctx['model'], ctx['template_seg'], input_seg, affine)
    sdf_in = torch.tensor(ios.mask_sdf(onehot[WM] > 0.5), dtype=torch.float32, device=dev)[None, None]
    pts_cx, _ = ios.input_surface_points(onehot)
    verts_all = undo_affine(mesh['verts_t'], affine)
    s = {'template_seg': ctx['template_seg'], 'fit_seg': input_seg, 'lambda_map': lambda_map,
         'affine': affine, 'stn': stn, 'loss_fn': loss_fn, 'target_size': ts, 'dev': dev,
         'tied': True, 'vel_fw0': lowpass(vel_fw0, 144, ts), 'vel_rv0': None,
         'sdf_fit': sdf_in, 'sdf_tpl': mesh['sdf_tpl'], 'tail_frac': 0.10,
         'pts_metric': torch.tensor(ios.subsample(pts_cx, ios.N_METRIC_PTS), device=dev),
         'pts_rev': torch.tensor(pts_cx, device=dev), 'verts_all': verts_all,
         'cortex_t': mesh['cortex_t'], 'mesh_ops': mesh['ops']}
    with torch.no_grad():                    # probe_subject's calibration, input side only
        vf, vr = build_velocities(torch.zeros(1, 3, 1, 1, 1, device=dev), s)
        _, t0 = ios.loss_and_terms(vf, vr, s)
        w = loss_fn.weights
        data0 = float(w['dice'] * t0['dice'] + w['cross_entropy'] * t0['cross_entropy'])
        pushed = verts_all + sample_field(ios.integrate(vr, stn), verts_all)
        ws = data0 / float(ios.surface_terms(sdf_in, pushed[mesh['cortex_t']])[0])
        wr = data0 / float(ios.reverse_distance(ios.integrate(vf, stn), s, s['pts_metric'])[0])
        wm = {k: ios.MESH_FRAC * data0 / max(float(x), ios.MESH_EPS)
              for k, x in mesh_regularizers(pushed, verts_all, mesh['ops']).items()}
    w_full = {'surface': ws, 'surface_tail': 0.5 * ws, 'surface_rev': wr, 'surface_rev_tail': 0.5 * wr,
              'bending': w['bending'], 'jacobian': w['jacobian'],
              'dice': 2.0 * w['dice'], 'cross_entropy': 2.0 * w['cross_entropy'],
              **{k: wm[k] for k in MESH_TERMS}}
    keys = ios.arm_terms(ios.ARMS['symM'])
    clk('refine_prep', f'(data term {data0:.4f}, {len(pts_cx):,} interface points)')
    delta = torch.zeros(1, 3, 96, 96, 96, device=dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=1e-3)
    for it in range(50):                     # optimize(): surface weights ramp over 25 steps
        r = min(1.0, (it + 1) / 25)
        s['w_sdf'] = {k: v * r if k in ios.SURF_TERMS else v for k, v in w_full.items()}
        opt.zero_grad()
        total, _ = ios.dicesdf_objective(*build_velocities(delta, s), s, s['w_sdf'], keys)
        total.backward()
        opt.step()
    vf, _ = build_velocities(delta.detach(), s)
    clk('refine', f'(loss at step 50 {float(total):.5f})')
    return vf, affine


@torch.no_grad()
def push(vel_fw, affine, mesh, ref, ctx):
    """push_optimized_mesh.eval_pair's svf_inv push + save_deformed_surf rounding.
    Returns world mm (float64, as the clean-up reads the .surf back)."""
    flow_inv = integrate_svf(-vel_fw, ctx['stn'])
    v_a = undo_affine(mesh['verts_t'], affine)
    v = (v_a + sample_field(flow_inv, v_a)).cpu().numpy()
    return norm_to_world(v, ref)


def run_subject(s, setup_out, dev, out):
    cfg, ctx, loss_fn, mesh = setup_out
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)
    clk = Clock(dev, s[11:15])
    onehot = np.load(DATA / 'scans' / s / cfg['data']['input_seg_filename'])
    img = nib.load(str(SYNTHSEG / s / 'norm_synthseg.nii.gz'))
    labels = np.asanyarray(img.dataobj).astype(np.int16)
    clk('read')
    aff = img.affine
    cras = apply_affine(aff, np.array(img.shape[:3], float) / 2.0)
    f = mesh['faces'].astype(np.int64)
    with tf32(None):
        vel_fw, affine = refine(s, onehot, ctx, mesh, loss_fn, dev, clk)
        v_push = C.as_saved(push(vel_fw, affine, mesh, img, ctx), cras)
    del vel_fw, affine
    if dev.type == 'cuda':
        torch.cuda.empty_cache()
    clk('push')
    with tf32(False):
        mask = onehot[WM].astype(np.uint8) > 0
        v_clean, n_si_clean = C.clean(v_push, f, mask, labels, aff, cras, mesh['cortex'], dev,
                                      lambda k, m='': clk('clean_' + k, m))
    b = (v_push - cras).astype(np.float32)                               # the .surf values
    a = (v_clean - cras).astype(np.float32)
    lo, hi = np.minimum(b.min(0), a.min(0)) - 8.0, np.maximum(b.max(0), a.max(0)) + 8.0
    with tf32(None):
        grid = fgf.Grid(lo, hi, 1.0)
        fa = SimpleNamespace(lr=0.02, iters=200, steps=7, smooth=0.01, jac_eps=0.1,
                             jac_w=10.0 if args.waya == 'fast' else 1000.0, extra_iters=50, extra_rounds=4)
        if args.waya == 'fast':
            v, _ = fgf.fit(b, a, grid, fa, fa.smooth)
            extra = 0
        else:
            v, _, extra = e1f_fit.fit(b, a, grid, fa)
        clk('waya_fit', f'({args.waya}, grid {grid.shape}, extra steps {extra})')
        with torch.no_grad():
            bt = torch.from_numpy(b).float().to(dev)
            pb = (bt + grid.sample(fgf.expmap(v, grid, fa.steps), bt)).cpu().numpy().astype(np.float32)
            clk('waya_push')
            cell_min = float(e1f_fit.cell_min(v, grid, fa.steps).min())
        clk('check_field', f'(8-corner smallest cell det J {cell_min:.4f})')
    del v, bt
    w = C.repair(pb.astype(np.float64), f, dev, max_iter=args.repair_rounds)
    clk('repair')
    n_si = int(C.hits(w, f, dev).sum())
    clk('check_mesh', f'| self-intersecting faces {n_si}')
    nib.freesurfer.write_geometry(str(out / f'{s}.surf'), w.astype(np.float32), f.astype(np.int32))
    clk('write')
    t = clk.t
    row = {'subject': s, 'waya': args.waya, 'seconds': t,
           'method_s': sum(x for k, x in t.items() if k not in ('read', 'write', 'check_field', 'check_mesh')),
           'total_s': sum(t.values()), 'si_faces_clean': n_si_clean, 'si_faces_final': n_si,
           'cell_det_min_8corner': cell_min, 'waya_extra_steps': extra,
           'peak_alloc_GB': torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == 'cuda' else 0,
           'loadavg': open('/proc/loadavg').read().split()[:3], 'gpu': torch.cuda.get_device_name(dev)}
    (out / f'{s}_timing.json').write_text(json.dumps(row, indent=1))
    print(f'[{s[11:15]}] method {row["method_s"]:.1f} s | total {row["total_s"]:.1f} s | peak '
          f'{row["peak_alloc_GB"]:.2f} GB', flush=True)


def main():
    torch.set_num_threads(args.threads)
    C.NT = args.threads
    dev = torch.device(args.device)
    fgf.DEV = dev
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    prov = threading.Thread(target=write_git_sha, args=(out,))
    prov.start()
    t0 = time.perf_counter()
    torch.zeros(1, device=dev)
    t_cuda = time.perf_counter() - t0
    st = setup(dev)
    t_setup = time.perf_counter() - t0 - t_cuda
    prov.join()
    (out / 'setup_timing.json').write_text(json.dumps(
        {'cuda_init_s': t_cuda, 'setup_s': t_setup, 'args': vars(args)}, indent=1))
    print(f'[setup] cuda {t_cuda:.1f} s | model + template {t_setup:.1f} s', flush=True)
    for s in TRIO if args.subjects == 'trio' else args.subjects.split(','):
        run_subject(s, st, dev, out)


if __name__ == '__main__':
    main()
