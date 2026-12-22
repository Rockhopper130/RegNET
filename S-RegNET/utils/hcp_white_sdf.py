"""
HCP white-surface references in the OASIS format (utils/make_white_sdf.py, imported):
signed distance to the HCP FreeSurfer white surface on the subject's GT-in grid
(<hcp_dir>/<s>/aparc+aseg_conf.nii.gz: conformed 256^3, 1 mm, LIA).

The HCP surfaces T1w/Native/<s>.{L,R}.white.native.surf.gii (here under
<hcp_dir>/<s>/Native_surf/) hold scanner mm in the same space as that grid, so they
are used as world coordinates directly (no c_ras shift).

  build   per subject, into <out>/<s>/:
            white_sdf_v1.npy    float16 (256,256,256), (i,j,k) layout, mm, negative inside,
                                clamped to +-10: same distance and sign code as OASIS
            white_surf_v1.npz   verts_norm float32 (N,3) normalized coords of the grid,
                                n_lh int (lh then rh): same keys as OASIS
            lh.white, rh.white  FreeSurfer geometry in scanner mm with no volume info
                                (visualize_mesh._read_hemi adds c_ras = 0), so repo tools
                                that look for <meshes>/<s>/lh.white read them as is
          plus <out>/../sdf_qc.csv (one row per subject, make_white_sdf.qc columns)
  render  slice check for one subject: the SDF zero level on the conformed T1 and on the
          GT white map (E5prep maps), with the GT class-3 outline and the mesh cut

Run from the cluster S-RegNET dir, CPU only (~/venv):
    python utils/hcp_white_sdf.py build --subjects <list or comma ids> --out <E5a>/refs --workers 40
    python utils/hcp_white_sdf.py render --subjects 101107 --out <E5a>/refs \
        --maps ~/shared_scratch/exp_20261216/E5prep/maps --fig <E5a>/render
"""
import argparse
import csv
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from make_white_sdf import (PASS, QC_FIELDS, SDF_NAME, SURF_NAME, inside_mask, qc,   # noqa: E402
                            unsigned_distance)
from visualize_mesh import world_to_norm                                            # noqa: E402

HCP = Path('~/shared_scratch/hcp_data').expanduser()


def hcp_white(s, hcp=HCP):
    """(world verts lh then rh float64, faces int64, n_lh) from the HCP .gii pair."""
    d = Path(hcp) / s / 'Native_surf'
    vs, fs = [], []
    for h in 'LR':
        g = nib.load(str(d / f'{s}.{h}.white.native.surf.gii'))
        vs.append(g.agg_data('pointset').astype(np.float64))
        fs.append(g.agg_data('triangle').astype(np.int64))
    return np.concatenate(vs), np.concatenate([fs[0], fs[1] + len(vs[0])]), len(vs[0])


def hcp_ref(s, hcp=HCP):
    return nib.load(str(Path(hcp) / s / 'aparc+aseg_conf.nii.gz'))


def build_one(job):
    import torch
    torch.set_num_threads(1)
    s, out = job
    t0 = time.time()
    try:
        ref = hcp_ref(s)
        w, f, n_lh = hcp_white(s)
        vn = world_to_norm(w, ref)
        d = unsigned_distance(ref, w, f)
        inside = inside_mask(apply_affine(np.linalg.inv(ref.affine), w), f, ref.shape[:3])
        sdf = np.where(inside, -d, d).astype(np.float16)
        o = out / s
        o.mkdir(parents=True, exist_ok=True)
        np.save(o / SDF_NAME, sdf)
        np.savez(o / SURF_NAME, verts_norm=vn.astype(np.float32), n_lh=n_lh)
        lhf = f[:, 0] < n_lh
        nib.freesurfer.write_geometry(str(o / 'lh.white'), w[:n_lh].astype(np.float32), f[lhf].astype(np.int32))
        nib.freesurfer.write_geometry(str(o / 'rh.white'), w[n_lh:].astype(np.float32),
                                      (f[~lhf] - n_lh).astype(np.int32))
        row = qc(sdf, vn, w, f, ref, inside)
    except Exception as e:
        return {'subject': s, 'error': f'{type(e).__name__}: {e}', 'seconds': time.time() - t0}
    row.update(subject=s, seconds=time.time() - t0)
    return row


def build(subs, out, workers, force):
    todo = [s for s in subs if force or not ((out / s / SDF_NAME).is_file() and (out / s / SURF_NAME).is_file())]
    print(f'[hcp_sdf] {len(subs) - len(todo)} of {len(subs)} already built, {len(todo)} to do, '
          f'{workers} workers', flush=True)
    path = out.parent / 'sdf_qc.csv'
    new = not path.is_file()
    rows = []
    with open(path, 'a', newline='') as fh, Pool(max(1, min(workers, len(todo) or 1))) as pool:
        wr = csv.DictWriter(fh, fieldnames=(*QC_FIELDS, 'error'))
        if new:
            wr.writeheader()
        for i, r in enumerate(pool.imap_unordered(build_one, [(s, out) for s in todo]), 1):
            wr.writerow(r)
            fh.flush()
            rows.append(r)
            if 'error' in r:
                print(f"[hcp_sdf] {i}/{len(todo)} {r['subject']} FAILED {r['error']}", flush=True)
                continue
            flag = '' if all(r[k] <= v for k, v in PASS.items()) and r['sign_ok_frac'] > 0.99 else '  <-- outside QC thresholds'
            print(f"[hcp_sdf] {i}/{len(todo)} {r['subject']} |sdf| at verts mean {r['surf_abs_mean_mm']:.4f} "
                  f"p99 {r['surf_abs_p99_mm']:.4f} mm | sign_ok {r['sign_ok_frac']:.5f} | inside "
                  f"{r['inside_ml']:.0f} mL | {r['seconds']:.0f} s{flag}", flush=True)
    ok = [r for r in rows if 'error' not in r]
    for k in ('surf_abs_mean_mm', 'surf_abs_p99_mm', 'sign_ok_frac', 'inside_ml', 'seconds'):
        if ok:
            v = np.array([r[k] for r in ok])
            print(f'[hcp_sdf] {k:17s} mean {v.mean():9.4f} min {v.min():9.4f} max {v.max():9.4f}')
    print(f'[hcp_sdf] built {len(ok)}, failed {len(rows) - len(ok)}')


def render(s, out, maps, fig_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from visualize_mesh import slice_segments
    ref = hcp_ref(s)
    sdf = np.load(out / s / SDF_NAME).astype(np.float32)
    t1 = np.asarray(nib.load(str(maps / s / 'T1_conf.nii.gz')).dataobj, np.float32)
    gtw = np.asarray(nib.load(str(maps / s / 'gt_white.nii.gz')).dataobj)
    w, f, n_lh = hcp_white(s)
    vox = apply_affine(np.linalg.inv(ref.affine), w)
    c = np.argwhere(gtw == 3).mean(0).round().astype(int)
    c[0] += 30                                                   # sagittal cut through one hemisphere, not the midline
    vmax = np.percentile(t1[t1 > 0], 99.5)
    views = ('sagittal (axis 0)', 'axial (axis 1)', 'coronal (axis 2)')
    fg, ax = plt.subplots(2, 3, figsize=(15, 10.5))
    for a in range(3):
        sl = lambda vol: np.take(vol, c[a], axis=a).T            # rows = 2nd remaining axis
        seg = slice_segments(vox, f, a, c[a])                    # (n,2,2) in the remaining (u, v) axes
        for r, (bg, kw, name) in enumerate([(sl(t1), dict(cmap='gray', vmin=0, vmax=vmax), 'T1_conf'),
                                            (sl((gtw == 3).astype(np.float32)), dict(cmap='gray', vmin=0, vmax=1.5),
                                             'GT white map class 3')]):
            x = ax[r, a]
            x.imshow(bg, origin='upper', **kw)
            x.contour(sl(sdf), levels=[0.0], colors='magenta', linewidths=0.8)
            x.contour(sl((gtw == 3).astype(np.float32)), levels=[0.5], colors='lime', linewidths=0.5)
            if len(seg):
                x.add_collection(LineCollection(list(seg), colors='cyan', linewidths=0.4, alpha=0.8))
            x.set_title(f'{name}, {views[a]} slice {c[a]}\nSDF zero magenta, GT map class 3 green, '
                        f'.gii mesh cut cyan', fontsize=9)
            x.axis('off')
    fg.suptitle(f'HCP {s}: white SDF zero level (|sdf| check), conformed 256^3 1 mm LIA, image rows = '
                f'array axis order (no flips)', fontsize=10)
    fg.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    p = fig_dir / f'{s}_white_sdf_check.png'
    fg.savefig(p, dpi=110)
    plt.close(fg)
    inside_gt = (gtw == 3)
    print(p, '| voxel agreement sdf<0 vs GT map class 3: Dice '
          f'{2 * np.logical_and(sdf < 0, inside_gt).sum() / ((sdf < 0).sum() + inside_gt.sum()):.4f}')


def main():
    ap = argparse.ArgumentParser(description='HCP white SDF references (OASIS format)')
    ap.add_argument('cmd', choices=('build', 'render'))
    ap.add_argument('--subjects', required=True, help='file with one id per line or comma list')
    ap.add_argument('--out', required=True, help='refs root: <out>/<s>/white_sdf_v1.npy ...')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--maps', default='~/shared_scratch/exp_20261216/E5prep/maps', help='render: E5prep maps')
    ap.add_argument('--fig', default='', help='render: figure dir')
    a = ap.parse_args()
    p = Path(a.subjects).expanduser()
    subs = p.read_text().split() if p.is_file() else [s for s in a.subjects.split(',') if s]
    out = Path(a.out).expanduser()
    if a.cmd == 'build':
        out.mkdir(parents=True, exist_ok=True)
        build(subs, out, a.workers, a.force)
    else:
        for s in subs:
            render(s, out, Path(a.maps).expanduser(), Path(a.fig).expanduser())


if __name__ == '__main__':
    main()
