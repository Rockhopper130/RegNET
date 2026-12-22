"""Q1 Part B: the deployed symM refinement (E3's code_eval copy of
bandlimit_opt/instance_opt_surface.py, unchanged on disk) plus one triangle-shape term.

mesh_shape = mean over faces of relu(K - free) ** pow, where K is the conformal
distortion of the 2-D map from each affine-aligned template triangle to the
pushed triangle: K = (s1^2 + s2^2) / (2 s1 s2) (1 = shape kept; s1/s2 = 2 gives
1.25, 3 gives 1.67). It joins the three mesh terms: calibrated like them
(MESH_FRAC x the data term over its iteration-0 value), then multiplied by
--shape_w. Every other argument goes to instance_opt_surface.py as it is.

    python experiments/Q1/q1_refine.py --code <code_eval>/S-RegNET --shape_w 1 --shape_free 1.0833 \\
        -- --checkpoint <ckpt> --config config_white_r192_ft.yaml --subjects <s> --arms symM@50 ...
"""
import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('--code', required=True, help='S-RegNET dir of the code copy to run')
ap.add_argument('--shape_w', type=float, default=1.0)
ap.add_argument('--shape_free', type=float, default=1.0833, help='K below this is free (1.0833 = stretch 1.5)')
ap.add_argument('--shape_pow', type=float, default=2.0)
ap.add_argument('--template_npz', default=None,
                help='alternative template mesh (verts_norm, faces, n_lh; q1_remesh.py push writes one); '
                     'its cortex mask = the original template vertex nearest to each vertex')
a, rest = ap.parse_known_args()
rest = [x for x in rest if x != '--']

here = str(Path(__file__).resolve().parent)
sys.path = [p for p in sys.path if p not in ('', here)]
sys.path.insert(0, str(Path(a.code).resolve() / 'bandlimit_opt'))
import torch                                                            # noqa: E402
import instance_opt_surface as m                                        # noqa: E402

_REF = {}


def shape_K(vp, vr, faces):
    """Per-face conformal distortion of the map vr-triangle -> vp-triangle."""
    key = (vr.data_ptr(), vr.shape[0], tuple(vr[:3].flatten().tolist()))   # ptr can be reused
    if key not in _REF:                                  # the reference is a constant per subject
        _REF.clear()
        with torch.no_grad():
            t0 = vr.float()[faces]
            ea, eb = t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0]
            n = torch.cross(ea, eb, dim=1)
            n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)
            u = ea / ea.norm(dim=1, keepdim=True).clamp_min(1e-12)
            w = torch.cross(n, u, dim=1)
            p = (ea * u).sum(1).clamp_min(1e-9)
            q = (eb * u).sum(1)
            r = (eb * w).sum(1).clamp_min(1e-9)
            _REF[key] = (1 / p, -q / (p * r), 1 / r)
    i11, i12, i22 = _REF[key]
    t1 = vp.float()[faces]
    A, B = t1[:, 1] - t1[:, 0], t1[:, 2] - t1[:, 0]
    c1 = A * i11[:, None]
    c2 = A * i12[:, None] + B * i22[:, None]
    g11, g22, g12 = (c1 * c1).sum(1), (c2 * c2).sum(1), (c1 * c2).sum(1)
    det = (g11 * g22 - g12 * g12).clamp_min(1e-20)
    return (g11 + g22) / (2 * det.sqrt())


_mesh_reg = m.mesh_regularizers


def mesh_regularizers(v_pushed, v_ref, ops):
    out = _mesh_reg(v_pushed, v_ref, ops)
    K = shape_K(v_pushed, v_ref, ops['faces'])
    out['mesh_shape'] = torch.relu(K - a.shape_free).pow(a.shape_pow).mean()
    return out


m.mesh_regularizers = mesh_regularizers
m.MESH_TERMS = tuple(m.MESH_TERMS) + ('mesh_shape',)

_optimize = m.optimize


def optimize(base, s, args, *rest_, **kw):
    if 'mesh_shape' in s.get('w_sdf', {}):
        s['w_sdf']['mesh_shape'] *= a.shape_w
        print(f"[q1] {base}: mesh_shape weight x{a.shape_w} -> {s['w_sdf']['mesh_shape']:.4g}", flush=True)
    return _optimize(base, s, args, *rest_, **kw)


m.optimize = optimize

if a.template_npz:
    import numpy as np
    from scipy.spatial import cKDTree
    _ltm, _lcm = m.load_template_mesh, m.load_cortex_mask
    _orig = {}

    def load_template_mesh(cfg, surf):
        _orig['v'] = _ltm(cfg, surf)[0]
        z = np.load(a.template_npz)
        return z['verts_norm'].astype(np.float32), z['faces'].astype(np.int64), int(z['n_lh'])

    def load_cortex_mask(d):
        c = _lcm(d)
        z = np.load(a.template_npz)
        return c[cKDTree(_orig['v']).query(z['verts_norm'])[1]]

    m.load_template_mesh, m.load_cortex_mask = load_template_mesh, load_cortex_mask
print(f'[q1] code {a.code} | mesh terms {m.MESH_TERMS} | shape_w {a.shape_w} free {a.shape_free} '
      f'pow {a.shape_pow} | template {a.template_npz or "config"}', flush=True)
sys.argv = [m.__file__] + rest
m.main()
