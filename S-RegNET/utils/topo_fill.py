"""
Genus-0 voxel map of the final white mesh, by homotopic region growing with
simple points (Kriegeskorte & Goebel 2001).

Filling the genus-0 mesh straight into voxels (make_white_sdf.inside_mask)
gives ~1,500 marching-cubes handles at 1 mm: thin blades break and touch. Here
each hemisphere is GROWN instead: start from a 3x3x3 cube at its deepest
voxel, then add voxels inside the mesh, deepest first, but only a voxel that is
a SIMPLE point for (26, 6) connectivity (Bertrand & Malandain 1994):

    T26   = 1   the 26-connected foreground in its 26-neighbourhood is one piece
    T6bar = 1   the 6-connected background in its 18-neighbourhood that touches
                it by a face is one piece

Adding a simple point never changes topology, so each hemisphere stays one
piece with no cavity and no handle under (26, 6). A skipped voxel is
re-tried whenever one of its neighbours is added. rh grows inside its mesh
minus the lh voxels, so the label map is exactly the two grown sets.

--fg 18 grows under (18, 6) instead: skimage marching cubes joins voxels that
share an edge but not ones that share only a corner, and splits background
voxels that share only an edge, i.e. it counts under (18, 6). There T18 = 1:
one 18-piece among the foreground of the 26-neighbourhood that holds a point
of the 18-neighbourhood.

The simple-point test is a 2^26-entry lookup table (built once, vectorised,
cached as <output_dir>/simple_lut_<fg>_6.npy); growth is a plain Python heap loop.

The checks do not trust the growth bookkeeping: scipy islands (26-conn),
sealed background cavities (6-conn), skimage euler_number(connectivity=3)
(a genus-0 solid is 1 = islands - tunnels + cavities; 26 only, skimage has
no 18), and marching-cubes
pieces / handles (synthseg_topology_baseline). Resolutions: 1 mm native grid;
0.5 = mesh filled on the 2x grid, Dice vs the nearest-upsampled input;
0.5->1 = that map downsampled to 1 mm by majority vote, checked again.

Writes <output_dir>/<subj>_topo_{1,0.5}mm.nii.gz (0 bg, 1 lh, 2 rh), rows in
<output_dir>/topo_fill.csv (+ MEAN per dataset x res) and render/ figures.
Meshes: one file with lh then rh (pattern with {s}) or one per hemisphere
({s} and {hemi}); coords = world - volume centre. CPU only.

    python utils/topo_fill.py --dataset ixi --scans_dir ~/shared_scratch/ixi_infer/scans \\
        --subjects IXI002-Guys-0828 --ref_name norm_synthseg.nii.gz --t1_name t1.nii.gz \\
        --surf '~/shared_scratch/ixi_infer/n10/clean/{s}_clean_deformed.white.surf' \\
        --output_dir ~/shared_scratch/ixi_infer/topo_fill
"""

import argparse
import csv
import sys
import time
from heapq import heappop, heappush
from multiprocessing import Pool
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import nibabel as nib
from nibabel.affines import apply_affine
from scipy import ndimage as ndi
from skimage.measure import euler_number, marching_cubes

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils'), str(_ROOT / 'bandlimit_opt')]

from synthseg_topology_baseline import mesh_stats, surface_of
from make_white_sdf import inside_mask
from render_deformed_mesh import BG, TXT, axis_names

WM = 3
N_LH = 163842
NBR = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
       if (a, b, c) != (0, 0, 0)]                      # bit k of a config = NBR[k]
CHUNK = 1 << 20
LUT = None                                             # set in main, shared by fork


# ---------------------------------------------------------------- simple points
def _adjacency(dist):
    p = np.array(NBR)
    return [np.array([j for j in range(26) if j != k and dist(p[k] - p[j])])
            for k in range(26)]


ADJ26 = _adjacency(lambda d: np.abs(d).max() == 1)
ADJ18 = _adjacency(lambda d: np.abs(d).max() == 1 and np.abs(d).sum() <= 2)
ADJ6 = _adjacency(lambda d: np.abs(d).sum() == 1)
N18 = np.array([np.abs(d).sum() <= 2 for d in NBR])
FACE = np.array([k for k, d in enumerate(NBR) if np.abs(d).sum() == 1])


def _pieces(active, adj, touch=None):
    """Connected pieces per row (a config) by min-label propagation on the
    fixed 26-node graph; with `touch`, only pieces holding one of those nodes."""
    lab = np.where(active, np.arange(26, dtype=np.int8), np.int8(127))
    while True:
        old = lab.copy()
        for k, nb in enumerate(adj):
            lab[:, k] = np.where(active[:, k], np.minimum(lab[:, k], lab[:, nb].min(1)), 127)
        if np.array_equal(old, lab):
            break
    if touch is None:
        return (lab == np.arange(26)).sum(1)
    s = np.sort(lab[:, touch], 1)
    return (s[:, 0] != 127) + ((s[:, 1:] != s[:, :-1]) & (s[:, 1:] != 127)).sum(1)


def _lut_chunk(start, fg_conn):
    bits = (np.arange(start, start + CHUNK, dtype=np.uint32)[:, None] >> np.arange(26)) & 1
    fg = bits.astype(bool)
    t_fg = _pieces(fg, ADJ26) if fg_conn == 26 else _pieces(fg, ADJ18, np.flatnonzero(N18))
    return (t_fg == 1) & (_pieces(~fg & N18, ADJ6, FACE) == 1)


def simple_lut(path, fg_conn, workers):
    """bytes of length 2^26: lut[config] == 1 iff the centre is simple (fg_conn, 6)."""
    if not path.is_file():
        t = time.time()
        with Pool(workers) as pool:
            lut = np.concatenate(pool.starmap(
                _lut_chunk, [(i, fg_conn) for i in range(0, 1 << 26, CHUNK)]))
        np.save(path, np.packbits(lut))
        print(f"[lut] built {path} in {time.time() - t:.0f} s, "
              f"{lut.mean() * 100:.1f}% of configs simple", flush=True)
    return np.unpackbits(np.load(path)).tobytes()


# ---------------------------------------------------------------- growth
def grow(target, lut):
    """Largest set reachable from a 3x3x3 seed cube at the deepest voxel of
    `target` by adding simple points, deepest (EDT) first."""
    sl = ndi.find_objects(target.astype(np.uint8))[0]
    t = np.pad(target[sl], 1)
    depth = ndi.distance_transform_edt(t).astype(np.float32)
    assert depth.max() >= 2, 'target too thin for a 3x3x3 seed'
    s1, s2 = t.shape[1] * t.shape[2], t.shape[2]
    offs = [a * s1 + b * s2 + c for a, b, c in NBR]
    bits = [(o, 1 << k) for k, o in enumerate(offs)]
    T, D = memoryview(t.ravel().view(np.uint8)), memoryview(depth.ravel())
    grown = np.zeros(t.size, np.uint8)
    S, inq = memoryview(grown), bytearray(t.size)

    p0 = int(np.argmax(depth))
    cube = [p0] + [p0 + o for o in offs]
    for p in cube:
        S[p] = 1
    heap, n = [], 0
    for p in cube:
        for o in offs:
            q = p + o
            if T[q] and not S[q] and not inq[q]:
                inq[q] = 1
                n += 1
                heappush(heap, (-D[q], n, q))
    while heap:
        _, _, p = heappop(heap)
        inq[p] = 0
        c = 0
        for o, b in bits:
            if S[p + o]:
                c |= b
        if not lut[c]:
            continue                        # re-queued when a neighbour is added
        S[p] = 1
        for o in offs:
            q = p + o
            if T[q] and not S[q] and not inq[q]:
                inq[q] = 1
                n += 1
                heappush(heap, (-D[q], n, q))
    out = np.zeros_like(target)
    out[sl] = grown.reshape(t.shape)[1:-1, 1:-1, 1:-1].astype(bool)
    return out


# ---------------------------------------------------------------- checks
def mc(mask, aff):
    """Marching-cubes pieces / handles at the repo's level 0.5, its count of
    edges not shared by exactly 2 faces (0/1 data ties at 0.5 and gives a
    non-manifold mesh, which inflates the handle formula), and pieces / handles
    at level 0.49, where every tie resolves the same way (manifold, (18, 6))."""
    v, f = surface_of(mask, SimpleNamespace(affine=aff))
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    nonmanifold = int((np.unique(e, axis=0, return_counts=True)[1] != 2).sum())
    st = mesh_stats(v, f)
    st49 = mesh_stats(*marching_cubes(np.pad(mask, 1).astype(np.float32), 0.49)[:2])
    return {'mc_pieces': st['surf_components'], 'mc_handles': st['handles'],
            'mc_nonmanifold': nonmanifold,
            'mc49_pieces': st49['surf_components'], 'mc49_handles': st49['handles']}


def topology(mask, aff, fg):
    """fg = foreground connectivity (26 or 18); background is 6-connected."""
    m = np.pad(mask, 1)
    return {**mc(mask, aff),
            'islands': ndi.label(m, ndi.generate_binary_structure(3, 3 if fg == 26 else 2))[1],
            'cavities': ndi.label(~m)[1] - 1,                  # 6-conn; 1 = the outside
            'euler': int(euler_number(m, connectivity=3)) if fg == 26 else ''}


def dice(a, b):
    return 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)


def up2(x):
    return x.repeat(2, 0).repeat(2, 1).repeat(2, 2)


def majority_down(lab):
    s = lab.shape
    b = lab.reshape(s[0] // 2, 2, s[1] // 2, 2, s[2] // 2, 2)
    return np.argmax(np.stack([(b == l).sum((1, 3, 5)) for l in range(3)]), 0).astype(np.uint8)


def row_for(lab, aff, fg, synth, plain, gt, plain_mc, synth_mc):
    lh, rh = lab == 1, lab == 2
    topo = lh | rh
    r = {**{f'input_{k}': v for k, v in synth_mc.items()},
         **{f'plain_{k}': v for k, v in plain_mc.items()}}
    for h, m in (('lh', lh), ('rh', rh)):
        st = topology(m, aff, fg)
        r.update({f'{h}_{k}': v for k, v in st.items()})
        r[f'{h}_genus0'] = int(st['islands'] == 1 and st['cavities'] == 0 and (
            st['euler'] == 1 if fg == 26 else st['mc49_pieces'] == 1 and st['mc49_handles'] == 0))
    r['lh_rh_touch'] = int((ndi.binary_dilation(lh, np.ones((3, 3, 3))) & rh).any())
    r['vox_topo'], r['vox_plain'] = int(topo.sum()), int(plain.sum())
    r['dice_synthseg'], r['dice_plain'] = dice(topo, synth), dice(topo, plain)
    r['dice_gt'] = dice(topo, gt) if gt is not None else ''
    return r


# ---------------------------------------------------------------- per subject
def load_hemis(pattern, s, ref):
    cras = apply_affine(ref.affine, np.array(ref.shape[:3], float) / 2.0)
    if '{hemi}' in pattern:
        out = []
        for h in ('lh', 'rh'):
            v, f = nib.freesurfer.read_geometry(str(Path(pattern.format(s=s, hemi=h)).expanduser()))
            out.append((v + cras, f))
        return out
    v, f = nib.freesurfer.read_geometry(str(Path(pattern.format(s=s)).expanduser()))
    return [(v[:N_LH] + cras, f[f[:, 0] < N_LH]), (v[N_LH:] + cras, f[f[:, 0] >= N_LH] - N_LH)]


def run_subject(a, s):
    sd = Path(a.scans_dir).expanduser() / s
    ref = nib.load(sd / a.ref_name)
    shape = np.array(ref.shape[:3])
    hemis = load_hemis(a.surf, s, ref)
    synth1 = np.load(sd / a.input_name)[WM] > 0.5
    gt1 = np.load(sd / a.gt_name)[WM] > 0.5 if a.gt_name else None
    rows, maps, tag = [], {}, '' if a.fg == 26 else f'_fg{a.fg}'
    for res in (float(x) for x in a.res.split(',')):
        f = int(round(1 / res))
        aff = ref.affine @ np.array([[res, 0, 0, (res - 1) / 2], [0, res, 0, (res - 1) / 2],
                                     [0, 0, res, (res - 1) / 2], [0, 0, 0, 1]])
        sh = tuple(shape * f)
        plain = [inside_mask(apply_affine(np.linalg.inv(aff), v), fc, sh) for v, fc in hemis]
        t = time.time()
        lh = grow(plain[0], LUT)
        rh = grow(plain[1] & ~lh, LUT)
        grow_s = time.time() - t
        lab = lh.astype(np.uint8) + 2 * rh.astype(np.uint8)
        nib.save(nib.Nifti1Image(lab, aff), Path(a.output_dir) / f'{s}_topo{tag}_{res:g}mm.nii.gz')
        up = (lambda x: x) if f == 1 else up2
        synth, gt, plain_u = up(synth1), None if gt1 is None else up(gt1), plain[0] | plain[1]
        base = {'subject': s, 'dataset': a.dataset, 'conn': f'{a.fg},6', 'grow_s': round(grow_s, 1),
                'plain_lh_rh_overlap': int((plain[0] & plain[1]).sum())}
        maps[res] = (lab, plain_u, mc(plain_u, aff), mc(synth, aff))
        rows.append({**base, 'res': f'{res:g}',
                     **row_for(lab, aff, a.fg, synth, plain_u, gt, maps[res][2], maps[res][3])})
        if f == 2 and 1.0 in maps:
            _, plain1, plain1_mc, synth1_mc = maps[1.0]
            rows.append({**base, 'res': f'{res:g}->1',
                         **row_for(majority_down(lab), ref.affine, a.fg, synth1, plain1, gt1,
                                   plain1_mc, synth1_mc)})
        for r in rows[-1 - (f == 2 and 1.0 in maps):]:
            print(f"[topo] {s} {r['res']} mm: grow {grow_s:.0f} s | " + ' | '.join(
                f"{h} islands {r[h + '_islands']} cav {r[h + '_cavities']} euler {r[h + '_euler']} "
                f"MC {r[h + '_mc_pieces']}/{r[h + '_mc_handles']} "
                f"(@0.49 {r[h + '_mc49_pieces']}/{r[h + '_mc49_handles']})" for h in ('lh', 'rh'))
                + f" | dice synthseg {r['dice_synthseg']:.4f} plain {r['dice_plain']:.4f}",
                flush=True)
    if 1.0 in maps:
        t1 = nib.load(sd / a.t1_name).get_fdata()
        render(s, t1, synth1, maps[1.0][0] > 0, maps[1.0][1], axis_names(ref),
               Path(a.output_dir) / 'render', tag)
    return rows


# ---------------------------------------------------------------- figures
def _panel(ax, t1, synth, topo, left, a, idx, crop=None, hi=1.0):
    sl = tuple(slice(None) if d != a else idx for d in range(3))
    im = [x[sl].T for x in (t1, synth, topo, left)]
    if crop is not None:
        im = [x[crop] for x in im]
    ax.imshow(im[0], cmap='gray', origin='lower', vmin=0, vmax=hi)
    ax.imshow(np.ma.masked_where(~im[3], im[3]), cmap='autumn_r', origin='lower', alpha=0.6)
    ax.contour(im[1].astype(float), [0.5], colors='red', linewidths=0.8)
    ax.contour(im[2].astype(float), [0.5], colors='cyan', linewidths=0.8)
    ax.axis('off')


def render(s, t1, synth, topo, plain, names, out, tag, half=24):
    out.mkdir(exist_ok=True)
    left = plain & ~topo
    hi = np.percentile(t1[synth], 99.5) * 1.1
    title = 'T1, input class 3 (red), topo fill (cyan), mesh fill left out (yellow)'
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), facecolor=BG)
    for a, ax in enumerate(axes):
        idx = int(np.argmax(left.sum(tuple(d for d in range(3) if d != a))))
        _panel(ax, t1, synth, topo, left, a, idx, hi=hi)
        ax.set_title(f'{names[a]} @ {idx}', color=TXT)
    fig.suptitle(f'{s}: {title}', color=TXT, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / f'{s}{tag}_slices.png', dpi=150, facecolor=BG)
    plt.close(fig)

    c = np.unravel_index(np.argmax(ndi.uniform_filter(left.astype(np.float32), 9)), left.shape)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), facecolor=BG)
    for a, ax in enumerate(axes):
        u, v = [c[d] for d in range(3) if d != a]                 # image cols, rows
        crop = (slice(max(v - half, 0), v + half), slice(max(u - half, 0), u + half))
        _panel(ax, t1, synth, topo, left, a, int(c[a]), crop, hi)
        ax.set_title(f'{names[a]} @ {c[a]}', color=TXT)
    fig.suptitle(f'{s}: close-up at voxel {tuple(int(x) for x in c)}, {title}',
                 color=TXT, fontweight='bold')
    fig.tight_layout()
    fig.savefig(out / f'{s}{tag}_closeup.png', dpi=150, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------- main
def write_csv(path, new_rows):
    rows = [r for r in csv.DictReader(open(path))] if path.is_file() else []
    rows = [r for r in rows if r['subject'] != 'MEAN'] + new_rows
    keys = list(dict.fromkeys(k for r in rows for k in r))
    for g in dict.fromkeys((r['dataset'], r['conn'], r['res']) for r in rows):
        grp = [r for r in rows if (r['dataset'], r['conn'], r['res']) == g]
        mean = {'subject': 'MEAN', **dict(zip(('dataset', 'conn', 'res'), g))}
        for k in keys:
            vals = [r.get(k) for r in grp]
            if k not in mean and all(v not in (None, '') for v in vals):
                try:
                    mean[k] = round(float(np.mean([float(v) for v in vals])), 4)
                except ValueError:
                    pass
        rows.append(mean)
    with open(path, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description='Genus-0 label map of the final white mesh')
    ap.add_argument('--dataset', required=True, help='tag for the CSV rows')
    ap.add_argument('--scans_dir', required=True)
    ap.add_argument('--subjects', required=True, help='comma list')
    ap.add_argument('--surf', required=True, help='mesh path pattern with {s} [and {hemi}]')
    ap.add_argument('--ref_name', required=True, help='reference nii in the subject dir')
    ap.add_argument('--t1_name', required=True)
    ap.add_argument('--input_name', default='synthseg_white_onehot_v1.npy')
    ap.add_argument('--gt_name', default=None, help='one-hot GT (class 3) for Dice, optional')
    ap.add_argument('--res', default='1,0.5', help='voxel sizes in mm (1 and/or 0.5)')
    ap.add_argument('--output_dir', required=True)
    ap.add_argument('--fg', type=int, default=26, choices=(26, 18),
                    help='foreground connectivity; background is 6 (18 = what marching cubes counts)')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()

    out = Path(a.output_dir).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    a.output_dir = str(out)
    global LUT
    LUT = simple_lut(out / f'simple_lut_{a.fg}_6.npy', a.fg, 32)
    subjects = [s for s in a.subjects.split(',') if s]
    with Pool(min(a.workers, len(subjects))) as pool:
        rows = sum(pool.starmap(run_subject, [(a, s) for s in subjects]), [])
    write_csv(out / 'topo_fill.csv', rows)
    print(f"[topo] -> {out / 'topo_fill.csv'}", flush=True)


if __name__ == '__main__':
    main()
