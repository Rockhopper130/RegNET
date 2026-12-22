"""E6 parcel-transfer test for the Way A meshes and the ANTs / SynthMorph pushes.

Same test and scoring as ~/shared_scratch/parc_transfer_20261102/parc_transfer.py
(copied here because that script reads the config's unreadable v_mahith_reddy data
paths at import). Every mesh is the 0406 template ?h.white (fsaverage ico7), so its
vertex i carries the fsaverage Desikan-Killiany label aparc[i]; the subject's TopoFit
?h.white vertex j carries aparc[j]. Labels are compared by nearest vertex within a
hemisphere, both ways (fwd: mesh -> subject, rev: subject -> mesh); medial wall and
unknown are one non-cortex class. Plus the vertex sliding distance |W_i - G_i| over
cortical vertices (median and mean, mm), and the recon-all-clinical check where it
exists (22 subjects).

Arms
    cleaned      val83_com/clean/after/<s>.surf (re-run, must equal Nov 2026 numbers)
    wayA_field   E1b fits/h1_s0.01/<s>.surf
    wayA_repair  E1b fits/h1_s0.01_repair/<s>.surf (the main row)
    ants, synthmorph  template mesh pushed by psi of utils/e6_chain.Disp (written to
                 <base>/<method>/<s>.surf, world RAS mm, cras 0)

    python utils/e6_parcel.py --arms cleaned,wayA_field,wayA_repair,ants,synthmorph \\
        --subjects all --out ~/shared_scratch/exp_20261216/E6/parcel --workers 24
"""
import os
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_k, '1')

import argparse              # noqa: E402
import csv                   # noqa: E402
import json                  # noqa: E402
import sys                   # noqa: E402
from multiprocessing import Pool   # noqa: E402
from pathlib import Path           # noqa: E402

import numpy as np                 # noqa: E402
import nibabel as nib              # noqa: E402
from nibabel.freesurfer.io import read_geometry, read_annot, write_geometry   # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(_ROOT), str(_ROOT / 'utils')]
from visualize_mesh import load_subject_white, norm_to_world                 # noqa: E402
from e6_chain import DATA, TEMPLATE, TRIO, V83, BASE, SS, Space, Disp        # noqa: E402

FSAVG = Path('/shared/scratch/0/home/v_mahith_reddy/freesurfer/subjects/fsaverage/label')
CLIN = SS / 'recon-all-clinical/mri_outputs'
E1B = SS / 'exp_20261216/E1b/fits'
E1F = SS / 'exp_20261216/E1f/fits/h1_s0.01_os_j1000'
TEMPLATE_MESH = DATA / 'meshes' / TEMPLATE / 'repaired/template_wm_mesh_repaired.npz'
ARM_PATH = {'cleaned': lambda s: V83 / 'clean/after' / f'{s}.surf',
            'wayA_field': lambda s: E1B / 'h1_s0.01' / f'{s}.surf',
            'wayA_repair': lambda s: E1B / 'h1_s0.01_repair' / f'{s}.surf',
            'e1f_field': lambda s: E1F / f'{s}.surf',
            'e1f_repair': lambda s: E1F.with_name(E1F.name + '_repair') / f'{s}.surf'}


def fsavg_labels():
    out, names = [], None
    for h in ('lh', 'rh'):
        lab, _, nm = read_annot(str(FSAVG / f'{h}.aparc.annot'))
        names = [n.decode() for n in nm]
        lab = lab.astype(np.int64)
        lab[lab <= 0] = -1
        out.append(lab)
    return np.concatenate(out), names


LAB, NAMES = fsavg_labels()
REGIONS = sorted(set(LAB[LAB >= 0].tolist()))


def nn(src, dst):
    return cKDTree(dst).query(src, workers=1)[1]


def score(pred, true, hemi_of):
    m = (pred >= 0) | (true >= 0)
    out = {'agree': float((pred[m] == true[m]).mean())}
    dice = {}
    for h in (0, 1):
        sel = hemi_of == h
        p, t = pred[sel], true[sel]
        for r in REGIONS:
            a, b = p == r, t == r
            n = int(a.sum()) + int(b.sum())
            if n:
                dice[f"{'lr'[h]}h.{NAMES[r]}"] = 2.0 * int((a & b).sum()) / n
    out['dice'] = dice
    out['dice_mean'] = float(np.mean(list(dice.values())))
    return out


def run_pair(W, n_lh, G, g_nlh, glab):
    fwd_true = np.empty(len(W), np.int64)
    rev_pred = np.empty(len(G), np.int64)
    loop = np.empty(len(G), np.int64)
    for (w0, w1), (g0, g1) in (((0, n_lh), (0, g_nlh)), ((n_lh, len(W)), (g_nlh, len(G)))):
        j = nn(W[w0:w1], G[g0:g1])
        fwd_true[w0:w1] = glab[g0:g1][j]
        i = nn(G[g0:g1], W[w0:w1])
        rev_pred[g0:g1] = LAB[w0:w1][i]
        loop[g0:g1] = fwd_true[w0:w1][i]
    hw = np.r_[np.zeros(n_lh, int), np.ones(len(W) - n_lh, int)]
    hg = np.r_[np.zeros(g_nlh, int), np.ones(len(G) - g_nlh, int)]
    return {'fwd': score(LAB, fwd_true, hw), 'rev': score(rev_pred, glab, hg),
            'loop': score(loop, glab, hg)}


def clinical(subj):
    d = CLIN / f"OAS1_{subj.split('_')[2]}_clinical"
    if not all((d / p).is_file() for p in ('label/lh.aparc.annot', 'label/rh.aparc.annot',
                                           'surf/lh.white', 'surf/rh.white')):
        return None
    vs, ls = [], []
    for h in ('lh', 'rh'):
        c, _, meta = read_geometry(str(d / f'surf/{h}.white'), read_metadata=True)
        vs.append(c + meta.get('cras', np.zeros(3)))
        lab, _, nm = read_annot(str(d / f'label/{h}.aparc.annot'))
        idx = {n: k for k, n in enumerate(NAMES)}
        lut = np.array([idx.get(n.decode(), -1) for n in nm] + [-1])
        lab = np.where(lab < 0, len(nm), lab)
        l2 = lut[lab]
        l2[~np.isin(l2, REGIONS)] = -1
        ls.append(l2)
    return np.concatenate(vs), len(vs[0]), np.concatenate(ls)


def arm_mesh(arm, s, tv_world, tf, sp):
    if arm in ARM_PATH:
        c, f = read_geometry(str(ARM_PATH[arm](s)))
        assert len(c) == len(tv_world) and np.array_equal(f, tf), (s, arm)
        return c.astype(np.float64) + sp.cras
    out = BASE / arm / f'{s}.surf'
    if out.is_file():
        return read_geometry(str(out))[0].astype(np.float64) + sp.cras
    W = Disp(s, arm, sp).psi(tv_world)
    write_geometry(str(out), (W - sp.cras).astype(np.float32), tf)
    return W


def job(task):
    subj, arms = task
    sd = DATA / 'scans' / subj
    ref = nib.load(str(sd / 'seg4_white.nii.gz'))
    sp = Space(ref)
    gv, _, g_nlh = load_subject_white(sd, ref)
    G = norm_to_world(gv, ref)
    d = np.load(TEMPLATE_MESH)
    tv, tf, n_lh = d['verts_norm'].astype(np.float64), d['faces'].astype(np.int64), int(d['n_lh'])
    assert len(gv) == len(tv) == len(LAB) and g_nlh == n_lh == len(LAB) // 2
    tref = nib.load(str(DATA / 'scans' / TEMPLATE / 'seg4_white.nii.gz'))
    tvw = norm_to_world(tv, tref)
    clin = clinical(subj)
    rows = []
    for arm in arms:
        W = arm_mesh(arm, subj, tvw, tf, sp)
        r = run_pair(W, n_lh, G, g_nlh, LAB)
        dist = np.linalg.norm(W - G, axis=1)[LAB >= 0]
        row = {'subject': subj, 'arm': arm, 'corr_dist_med_mm': float(np.median(dist)),
               'corr_dist_mean_mm': float(dist.mean())}
        for k in ('fwd', 'rev', 'loop'):
            row[f'{k}_agree'] = r[k]['agree']
            row[f'{k}_dice_mean'] = r[k]['dice_mean']
        row['agree'] = 0.5 * (r['fwd']['agree'] + r['rev']['agree'])
        row['dice_mean'] = 0.5 * (r['fwd']['dice_mean'] + r['rev']['dice_mean'])
        row['dice'] = {k: 0.5 * (r['fwd']['dice'].get(k, np.nan) + r['rev']['dice'].get(k, np.nan))
                       for k in set(r['fwd']['dice']) | set(r['rev']['dice'])}
        if clin is not None:
            C, c_nlh, clab = clin
            rc = run_pair(W, n_lh, C, c_nlh, clab)
            row['clin_agree'] = 0.5 * (rc['fwd']['agree'] + rc['rev']['agree'])
            row['clin_dice_mean'] = 0.5 * (rc['fwd']['dice_mean'] + rc['rev']['dice_mean'])
        rows.append(row)
    print(subj, ' '.join(f"{r['arm']}={r['agree']:.3f}" for r in rows), flush=True)
    return rows


def stats(x):
    x = np.asarray([v for v in x if v == v], float)
    return {'n': len(x), 'mean': float(x.mean()), 'median': float(np.median(x)),
            'min': float(x.min()), 'max': float(x.max())} if len(x) else {'n': 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', default='cleaned,wayA_field,wayA_repair')
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    subs = TRIO if a.subjects == 'trio' else (
        (V83 / 'subjects.txt').read_text().split() if a.subjects == 'all' else a.subjects.split(','))
    arms = a.arms.split(',')
    with Pool(a.workers) as p:
        res = [r for rr in p.imap(job, [(s, arms) for s in subs]) for r in rr]
    cols = ['subject', 'arm', 'agree', 'fwd_agree', 'rev_agree', 'loop_agree', 'dice_mean',
            'fwd_dice_mean', 'rev_dice_mean', 'loop_dice_mean', 'corr_dist_med_mm',
            'corr_dist_mean_mm', 'clin_agree', 'clin_dice_mean']
    with open(out / 'per_subject.csv', 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        wr.writeheader()
        for r in res:
            wr.writerow(r)
    regions = sorted({k for r in res for k in r['dice']})
    with open(out / 'per_subject_region_dice.csv', 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['subject', 'arm'] + regions)
        for r in res:
            wr.writerow([r['subject'], r['arm']] + [r['dice'].get(k, '') for k in regions])
    summ = {}
    for arm in arms:
        rr = [r for r in res if r['arm'] == arm]
        s = {c: stats([r.get(c, np.nan) for r in rr]) for c in cols[2:]}
        s = {k: v for k, v in s.items() if v['n']}
        reg = {k: float(np.nanmean([r['dice'].get(k, np.nan) for r in rr])) for k in regions}
        s['worst5_regions'] = sorted(reg.items(), key=lambda kv: kv[1])[:5]
        s['region_dice'] = reg
        summ[arm] = s
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print('[done]', out, flush=True)


if __name__ == '__main__':
    main()
