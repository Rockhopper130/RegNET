"""IXIrun: our white pipeline and recon-all-clinical on IXI T1, T2 and PD (numbers and figures only).

utils/e7_pipeline.py reads t1_pipeline.DATA / SYNTHSEG (hard-coded OASIS paths). As in
utils/e5a_hcp_run.py, this wrapper points them at an OASIS-shaped folder; nothing else
changes (model, checkpoint, OASIS 0406 template, config, recipe). IXI has no reference
surface: the clean-up splits lh / rh by the SynthSeg label map of the same scan (as the
October GT-free ixi_infer run did).

Space: every mesh is written / compared in the subject's T1 world (scanner RAS mm of the
raw T1 and its SynthSeg map). Files use the repo's .surf convention: T1 world minus the
centre of the subject's conformed 256^3 grid (IXI/scans_t1/<s>/norm_synthseg.nii.gz). Our
T1, T2 and PD maps share that grid, so our .surf files need nothing. recon-all-clinical
surfaces: own tkr RAS + c_ras from the surface footer = the input scan's world; T2 / PD
world goes to T1 world through the inverse of IXI/reg/<s>/<M>_to_T1_0GenericAffine.mat
(ANTs rigid, fixed = raw T1, moving = raw T2 / PD; ITK maps fixed -> moving in LPS).

  layout   <B>/layout/<m>/scans/<s>/{synthseg_white_onehot_v1.npy, norm_synthseg.nii.gz}
           local copies of IXI/scans_<m>/<s>/ (m = t1, t2, pd)
  e7       utils/e7_pipeline.py with --layout <B>/layout/<m>, its flags passed through
  racsurf  recon-all-clinical lh/rh.white -> one .surf (lh then rh, 'n_lh=' stamp) in the
           T1 .surf convention; --check prints the ANTs direction check
  compare  test mesh vs reference mesh per subject: point-to-triangle distances
           (evaluate_all.p2s_dist, lh vs lh, rh vs rh), the four directed arrays pooled:
           ASSD, HD90, HD95, HD99, plus per hemisphere and per direction
  render   3-D views (T1 / T2 / PD, one method per figure) and slice overlays on the T1
  summary  tables (mean, SD, paired Wilcoxon ours vs recon-all-clinical), markdown

    python experiments/IXI/ixirun_run.py layout --out <B>/layout
    python experiments/IXI/ixirun_run.py e7 --layout <B>/layout/t1 -- --subjects <list> --out <dir> \
        --claim <dir> --exact_fix --device cuda:0
    python experiments/IXI/ixirun_run.py racsurf --rac <B>/rac --out <R>/rac_surf [--check]
    python experiments/IXI/ixirun_run.py compare --test '<dir>/{s}.surf' --ref '<dir>/{s}.surf' --out x.csv
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
UTILS = Path(__file__).resolve().parents[2] / 'utils'
IXI = Path('~/shared_scratch/exp_20261216/IXI').expanduser()
MODS = ('t1', 't2', 'pd')
N_LH_TPL = 163842


def subjects(arg):
    p = Path(arg or IXI / 'subjects.txt').expanduser()
    return p.read_text().split() if p.is_file() else arg.split(',')


def cras_t1(s):
    import numpy as np
    import nibabel as nib
    from nibabel.affines import apply_affine
    img = nib.load(str(IXI / 'scans_t1' / s / 'norm_synthseg.nii.gz'))
    return apply_affine(img.affine, np.array(img.shape[:3], float) / 2.0)


def read_joined(path):
    """(verts, faces, n_lh) of a .surf holding lh then rh."""
    import numpy as np
    import nibabel as nib
    v, f, stamp = nib.freesurfer.read_geometry(str(path), read_stamp=True)
    m = re.search(r'n_lh=(\d+)', stamp or '')
    n_lh = int(m.group(1)) if m else N_LH_TPL
    f = f.astype(np.int64)
    assert ((f < n_lh).any(1) == (f < n_lh).all(1)).all(), path
    return v.astype(np.float64), f, n_lh


# ---------------- layout ----------------
def cmd_layout(a):
    import shutil
    out = Path(a.out).expanduser()
    for m in MODS:
        for s in subjects(a.subjects):
            d = out / m / 'scans' / s
            d.mkdir(parents=True, exist_ok=True)
            for name in ('synthseg_white_onehot_v1.npy', 'norm_synthseg.nii.gz'):
                if not (d / name).is_file():
                    shutil.copy2(IXI / f'scans_{m}' / s / name, d / name)
        print(f'[layout] {m}: {len(subjects(a.subjects))} subjects', flush=True)


# ---------------- recon-all-clinical surfaces ----------------
def ants_rigid(mat):
    """(A, c, t) of an ITK MatrixOffset transform: y = A (x - c) + c + t, LPS, fixed -> moving."""
    import numpy as np
    from scipy.io import loadmat
    d = loadmat(str(mat))
    key = [k for k in d if k.startswith(('AffineTransform', 'MatrixOffsetTransform'))][0]
    p = d[key].ravel()
    return p[:9].reshape(3, 3), d['fixed'].ravel(), p[9:12]


def moving_to_fixed_ras(pts, mat):
    """Points in the moving scan's world (RAS) -> fixed (T1) world (RAS), inverse of the ITK map."""
    import numpy as np
    A, c, t = ants_rigid(mat)
    flip = np.array([-1.0, -1.0, 1.0])
    y = pts * flip
    x = (y - c - t) @ np.linalg.inv(A).T + c
    return x * flip


def ants_check(s, M):
    """Direction check: T1 voxel centres -> forward ITK map -> raw <M> scan, sampled, vs
    ANTs' own <M>_to_T1_Warped.nii.gz at those voxels (correlation, mean abs diff)."""
    import numpy as np
    import nibabel as nib
    from nibabel.affines import apply_affine
    from scipy.ndimage import map_coordinates
    reg = IXI / 'reg' / s
    warped = nib.load(str(reg / f'{M}_to_T1_Warped.nii.gz'))
    raw = nib.load(str(IXI / 'raw' / M / f'{s}-{M}.nii.gz'))
    wv, rv = warped.get_fdata(), raw.get_fdata()
    rng = np.random.default_rng(0)
    ijk = np.stack([rng.integers(20, n - 20, 20000) for n in wv.shape[:3]], 1).astype(float)
    x = apply_affine(warped.affine, ijk)
    A, c, t = ants_rigid(reg / f'{M}_to_T1_0GenericAffine.mat')
    flip = np.array([-1.0, -1.0, 1.0])
    y = ((x * flip - c) @ A.T + c + t) * flip                       # forward: T1 -> moving
    back = moving_to_fixed_ras(y, reg / f'{M}_to_T1_0GenericAffine.mat')
    samp = map_coordinates(rv, apply_affine(np.linalg.inv(raw.affine), y).T, order=1)
    ref = wv[tuple(ijk.astype(int).T)]
    keep = ref > np.percentile(ref, 50)
    return {'subject': s, 'mod': M, 'corr': float(np.corrcoef(samp[keep], ref[keep])[0, 1]),
            'mean_abs_rel': float(np.abs(samp[keep] - ref[keep]).mean() / ref[keep].mean()),
            'roundtrip_mm': float(np.abs(back - x).max())}


def tkr_to_world(v, meta):
    """FreeSurfer surface (tkr RAS of its volume geometry) -> scanner RAS. recon-all-clinical
    keeps oblique direction cosines, so this is vox2ras @ inv(vox2ras_tkr), not tkr + c_ras."""
    import numpy as np
    dims, vs = np.asarray(meta['volume'], float), np.asarray(meta['voxelsize'], float)
    mdc = np.stack([meta['xras'], meta['yras'], meta['zras']], 1).astype(float)
    scan = np.eye(4)
    scan[:3, :3] = mdc * vs
    scan[:3, 3] = np.asarray(meta['cras'], float) - scan[:3, :3] @ (dims / 2)
    tkr = np.array([[-vs[0], 0, 0, vs[0] * dims[0] / 2], [0, 0, vs[2], -vs[2] * dims[2] / 2],
                    [0, -vs[1], 0, vs[1] * dims[1] / 2], [0, 0, 0, 1]])
    m = scan @ np.linalg.inv(tkr)
    return v @ m[:3, :3].T + m[:3, 3]


def cmd_racsurf(a):
    import numpy as np
    import nibabel as nib
    rac, out = Path(a.rac).expanduser(), Path(a.out).expanduser()
    rows = []
    for M in ('T1', 'T2', 'PD'):
        (out / M.lower()).mkdir(parents=True, exist_ok=True)
        for s in subjects(a.subjects):
            sd = rac / M / s / 'surf'
            if not (sd / 'rh.white').is_file():
                print(f'[racsurf] {M} {s}: no rh.white', flush=True)
                continue
            vs, fs = [], []
            for h in ('lh', 'rh'):
                v, f, meta = nib.freesurfer.read_geometry(str(sd / f'{h}.white'), read_metadata=True)
                vs.append(tkr_to_world(v.astype(np.float64), meta))
                fs.append(f.astype(np.int64))
            w = np.concatenate(vs)
            if M != 'T1':
                w = moving_to_fixed_ras(w, IXI / 'reg' / s / f'{M}_to_T1_0GenericAffine.mat')
            f = np.concatenate([fs[0], fs[1] + len(vs[0])])
            nib.freesurfer.write_geometry(str(out / M.lower() / f'{s}.surf'), (w - cras_t1(s)).astype(np.float32),
                                          f.astype(np.int32), create_stamp=f'n_lh={len(vs[0])} rac {M}')
            if a.check and M != 'T1':
                rows.append(ants_check(s, M))
                print(rows[-1], flush=True)
    if rows:
        with open(out / 'ants_direction_check.csv', 'w', newline='') as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)


# ---------------- distances ----------------
def compare_one(job):
    import numpy as np
    sys.path[:0] = [str(UTILS)]
    from evaluate_all import p2s_dist
    s, test, ref = job
    if not (Path(test.format(s=s)).is_file() and Path(ref.format(s=s)).is_file()):
        return None
    tw, tf, tn = read_joined(test.format(s=s))
    rw, rf, rn = read_joined(ref.format(s=s))
    p2s = p2s_dist(tw, tf, rw, rf, tn, rn)                          # [(t2r_lh, r2t_lh), (.._rh)]
    row = {'subject': s}

    def put(prefix, arrs):
        x = np.concatenate(arrs)
        row[f'{prefix}assd_mm'] = float(x.mean())
        for q in (90, 95, 99):
            row[f'{prefix}hd{q}_mm'] = float(np.percentile(x, q))
    put('', [d for h in p2s for d in h])
    for h, (a, b) in zip(('lh', 'rh'), p2s):
        put(f'{h}_', [a, b])
    row['test_to_ref_mean_mm'] = float(np.concatenate([h[0] for h in p2s]).mean())
    row['ref_to_test_mean_mm'] = float(np.concatenate([h[1] for h in p2s]).mean())
    row['n_test_verts'], row['n_ref_verts'] = len(tw), len(rw)
    print(f"[compare] {s} assd {row['assd_mm']:.4f} hd95 {row['hd95_mm']:.4f}", flush=True)
    return row


def cmd_compare(a):
    from multiprocessing import Pool
    test, ref = str(Path(a.test).expanduser()), str(Path(a.ref).expanduser())
    with Pool(a.workers) as p:
        rows = [r for r in p.map(compare_one, [(s, test, ref) for s in subjects(a.subjects)]) if r]
    out = Path(a.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print(f'[compare] {len(rows)} rows -> {out}', flush=True)


# ---------------- renders ----------------
def cmd_render(a):
    import numpy as np
    import nibabel as nib
    from nibabel.affines import apply_affine
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    sys.path[:0] = [str(UTILS.parent), str(UTILS)]
    from score_render import surf_render
    from visualize_mesh import slice_segments
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    methods = [kv.split('=', 1) for kv in a.method]                 # label=pattern with {s} {m}
    cols = {'t1': np.array([0.35, 0.75, 0.95]), 't2': np.array([0.98, 0.57, 0.24]),
            'pd': np.array([0.96, 0.45, 0.71])}
    hexc = {'t1': '#38bdf8', 't2': '#fb923c', 'pd': '#f472b6'}
    views = [('lh lateral', 'lh', (1, 0, 0), (0, -1, 0)), ('lh medial', 'lh', (-1, 0, 0), (0, 1, 0)),
             ('rh lateral', 'rh', (-1, 0, 0), (0, 1, 0)), ('top', None, (0, 0, -1), (1, 0, 0))]
    for s in subjects(a.subjects):
        off = cras_t1(s)
        meshes = {}
        for lab, pat in methods:
            for m in MODS:
                p = Path(pat.format(s=s, m=m))
                if p.is_file():
                    meshes[(lab, m)] = read_joined(p)
        # 3-D: one figure per method, rows T1 / T2 / PD
        for lab, _ in methods:
            fig, axs = plt.subplots(3, len(views), figsize=(5 * len(views), 13))
            for i, m in enumerate(MODS):
                for j, (vname, h, d, r) in enumerate(views):
                    ax = axs[i, j]
                    ax.set_axis_off()
                    if (lab, m) not in meshes:
                        continue
                    w, f, n_lh = meshes[(lab, m)]
                    sel = (f[:, 0] < n_lh) if h == 'lh' else (f[:, 0] >= n_lh) if h == 'rh' else slice(None)
                    surf_render(ax, w, f[sel], cols[m], d, r)
                    ax.set_title(f'{m.upper()} | {vname}', fontsize=11)
            fig.suptitle(f'{s}: {lab} white surface from T1 / T2 / PD (T1 world)', fontsize=13)
            fig.tight_layout()
            fig.savefig(out / f'{s}_{lab.replace(" ", "_")}_3d.png', dpi=90)
            plt.close(fig)
        # slices: T1 scan (conformed), contours of T1 / T2 / PD, one row per method
        img = nib.load(str(IXI / 'scans_t1' / s / 't1.nii.gz'))
        vol = np.asarray(img.dataobj, np.float32)
        inv = np.linalg.inv(img.affine)
        c = np.array(vol.shape) // 2
        if meshes:
            w0 = next(iter(meshes.values()))[0]
            c = np.round(apply_affine(inv, w0 + off).mean(0)).astype(int)
        c[0] += 28                                                   # sagittal cut through one hemisphere
        names = {0: 'sagittal (axis 0)', 1: 'axial (axis 1)', 2: 'coronal (axis 2)'}
        fig, axs = plt.subplots(len(methods), 3, figsize=(21, 7.2 * len(methods)), squeeze=False)
        for i, (lab, _) in enumerate(methods):
            for j, axis in enumerate((2, 1, 0)):
                ax = axs[i, j]
                ax.imshow(np.take(vol, c[axis], axis=axis).T, cmap='gray', origin='upper')
                for m in MODS:
                    if (lab, m) not in meshes:
                        continue
                    w, f, _ = meshes[(lab, m)]
                    seg = slice_segments(apply_affine(inv, w + off), f, axis, c[axis] + 0.0)
                    ax.add_collection(LineCollection(seg, colors=hexc[m], linewidths=0.9, label=m.upper()))
                ax.set_title(f'{lab} | {names[axis]}, slice {c[axis]}')
                ax.set_axis_off()
            axs[i, 0].legend(loc='lower left', fontsize=9, framealpha=0.8)
        fig.suptitle(f'{s}: contours on the conformed T1 (T1 world)', fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        fig.savefig(out / f'{s}_slices.png', dpi=100)
        plt.close(fig)
        print(f'[render] {s}', flush=True)


# ---------------- summary ----------------
def cmd_summary(a):
    """Tables from the compare CSVs, the scorer CSVs (--no_ref) and the run times."""
    import json
    import numpy as np
    from scipy.stats import wilcoxon
    R = Path(a.root).expanduser()
    lines = []

    def load(p):
        with open(p) as fh:
            return {r['subject']: r for r in csv.DictReader(fh)}

    def ms(x):
        x = np.asarray(x, float)
        return f'{x.mean():.3f} ± {x.std(ddof=1):.3f}' if len(x) > 1 else (f'{x[0]:.3f}' if len(x) else 'n/a')
    keys = ('assd_mm', 'hd90_mm', 'hd95_mm', 'hd99_mm')
    comps = sorted((R / 'compare').glob('*.csv'))
    tabs = {p.stem: load(p) for p in comps}
    lines += ['## Distances (mm, mean ± SD over subjects)', '',
              '| Test vs reference | n | ASSD | HD90 | HD95 | HD99 |', '|---|---|---|---|---|---|']
    for k, t in tabs.items():
        lines.append(f'| {k} | {len(t)} | ' + ' | '.join(ms([float(r[c]) for r in t.values()]) for c in keys) + ' |')
    lines += ['', '## Paired Wilcoxon, ours vs recon-all-clinical (two-sided, same subjects)', '',
              '| Comparison | metric | n | ours mean | rac mean | mean diff (ours - rac) | p |', '|---|---|---|---|---|---|---|']
    pairs = [(f'ours_{m}_vs_{o}_t1', f'rac_{m}_vs_{r}_t1') for m in ('t2', 'pd')
             for o, r in (('ours', 'rac'), ('rac', 'rac'), ('ours', 'ours'))]   # own T1, rac T1, our T1
    for ours_k, rac_k in pairs:
        if ours_k not in tabs or rac_k not in tabs:
            continue
        common = sorted(set(tabs[ours_k]) & set(tabs[rac_k]))
        for c in ('assd_mm', 'hd95_mm'):
            o = np.array([float(tabs[ours_k][s][c]) for s in common])
            r = np.array([float(tabs[rac_k][s][c]) for s in common])
            p = wilcoxon(o, r).pvalue if len(common) > 5 else float('nan')
            lines.append(f'| {ours_k} vs {rac_k} | {c} | {len(common)} | {o.mean():.3f} | {r.mean():.3f} | '
                         f'{(o - r).mean():+.3f} | {p:.2g} |')
    lines += ['', '## Topology and exact crossings per mesh (scorer, no reference)', '',
              '| Mesh set | n | exact crossing faces % (mean, max) | handles lh+rh (max) | pieces lh+rh (min, max) | non-manifold edges (max) |',
              '|---|---|---|---|---|---|']
    for p in sorted((R / 'scores').glob('*.csv')):
        t = list(load(p).values())
        si = [float(r['si_exact_faces_pct']) for r in t]
        hd = [int(r['handles_lh']) + int(r['handles_rh']) for r in t]
        pc = [int(r['comp_lh']) + int(r['comp_rh']) for r in t]
        nm = [int(r['nonmanifold_edges_lh']) + int(r['nonmanifold_edges_rh']) for r in t]
        lines.append(f'| {p.stem} | {len(t)} | {np.mean(si):.4f}, {max(si):.4f} | {max(hd)} | {min(pc)}, {max(pc)} | {max(nm)} |')
    lines += ['', '## Time per scan (s, mean ± SD; median; max)', '', '| Method | scan | n | time | median | max |',
              '|---|---|---|---|---|---|']
    for m in MODS:
        t = [json.loads(p.read_text()) for p in sorted((R / 'ours' / m / 'timing').glob('*.json'))]
        for k in ('method_s', 'total_s'):
            x = [r[k] for r in t]
            if x:
                lines.append(f'| ours ({k}) | {m.upper()} | {len(x)} | {ms(x)} | {np.median(x):.0f} | {max(x):.0f} |')
    tfile = R / 'rac' / 'times.txt'
    if tfile.is_file():
        tt = {}
        for ln in tfile.read_text().split('\n'):
            mm = re.match(r'(\w+) (\S+) rc=0 seconds=(\d+)', ln)
            if mm:
                tt.setdefault(mm.group(1), {})[mm.group(2)] = int(mm.group(3))
        for M, d in tt.items():
            x = list(d.values())
            lines.append(f'| recon-all-clinical (wall, see threads in log) | {M} | {len(x)} | {ms(x)} | {np.median(x):.0f} | {max(x):.0f} |')
    text = '\n'.join(lines) + '\n'
    (R / 'summary.md').write_text(text)
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', choices=('layout', 'e7', 'racsurf', 'compare', 'render', 'summary'))
    ap.add_argument('--subjects', default='', help='file or comma list (default IXI/subjects.txt)')
    ap.add_argument('--out')
    ap.add_argument('--layout')
    ap.add_argument('--rac')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--test')
    ap.add_argument('--ref')
    ap.add_argument('--method', action='append', default=[], help="render: label=pattern with {s} and {m}")
    ap.add_argument('--root')
    ap.add_argument('--workers', type=int, default=8)
    a, rest = ap.parse_known_args()
    rest = [x for x in rest if x != '--']
    if a.cmd == 'e7':
        lay = Path(a.layout).expanduser().resolve()
        sys.path.insert(0, str(UTILS))
        sys.argv = [str(UTILS / 'e7_pipeline.py'), *rest]
        import e7_pipeline as E                     # parses its flags, patches the refinement
        E.T.DATA, E.T.SYNTHSEG = lay, lay / 'scans'
        E.main()
        return
    {'layout': cmd_layout, 'racsurf': cmd_racsurf, 'compare': cmd_compare,
     'render': cmd_render, 'summary': cmd_summary}[a.cmd](a)


if __name__ == '__main__':
    main()
