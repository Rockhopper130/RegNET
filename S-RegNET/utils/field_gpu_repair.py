"""Vertex-only repair with the crossing test on the GPU (numbers only).

Copy of repair_template_mesh.repair (not edited). The smoothing steps are the
same numpy code. Only detect() is re-written in torch (float64), following the
original step by step: grid-cell broadphase (cell = 2 x p99 triangle radius),
box-overlap filter, drop pairs that share a vertex, six Moller-Trumbore
segment tests per pair. The cluster count of the original is not needed by the
loop and is skipped.

    python utils/field_gpu_repair.py --src <dir> --dst <dir> --device cuda:0 [--check]
--check also runs the original numpy detect each round and records any
difference in the crossing faces.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import repair_template_mesh as rtm                                        # noqa: E402

TRIO = ['OASIS_OAS1_0115_MR1', 'OASIS_OAS1_0146_MR1', 'OASIS_OAS1_0199_MR1']


def seg_hits_tri(P, Q, T, eps=1e-14):
    D, e1, e2 = Q - P, T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    pv = torch.cross(D, e2, dim=1)
    det = (e1 * pv).sum(1)
    ok = det.abs() >= eps
    inv = torch.where(ok, 1.0 / torch.where(ok, det, torch.ones_like(det)), torch.zeros_like(det))
    tv = P - T[:, 0]
    qv = torch.cross(tv, e1, dim=1)
    u = (tv * pv).sum(1) * inv
    w = (D * qv).sum(1) * inv
    t = (e2 * qv).sum(1) * inv
    return ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (t >= 0) & (t <= 1)


def tri_tri_cross(A, B):
    hit = torch.zeros(len(A), dtype=torch.bool, device=A.device)
    for X, Y in ((A, B), (B, A)):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            hit |= seg_hits_tri(X[:, a], X[:, b], Y)
    return hit


def cell_pairs(lo, hi, h):
    dev = lo.device
    c_lo = torch.floor(lo / h).long()
    c_hi = torch.floor(hi / h).long()
    span = c_hi - c_lo + 1
    cnt = span.prod(1)
    tri = torch.repeat_interleave(torch.arange(len(lo), device=dev), cnt)
    k = torch.arange(int(cnt.sum()), device=dev) - torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt)
    nx, ny = torch.repeat_interleave(span[:, 0], cnt), torch.repeat_interleave(span[:, 1], cnt)
    off = torch.stack([k % nx, (k // nx) % ny, k // (nx * ny)], 1)
    g = torch.repeat_interleave(c_lo, cnt, dim=0) + off - c_lo.min(0).values
    dim = c_hi.max(0).values - c_lo.min(0).values + 1
    ids = (g[:, 2] * dim[1] + g[:, 1]) * dim[0] + g[:, 0]
    ids_s, order = torch.sort(ids, stable=True)
    tri_s = tri[order]
    new = torch.ones(len(ids_s), dtype=torch.bool, device=dev)
    new[1:] = ids_s[1:] != ids_s[:-1]
    start = torch.nonzero(new).squeeze(1)
    size = torch.diff(torch.cat([start, torch.tensor([len(ids_s)], device=dev)]))
    out = []
    for s in torch.unique(size[size > 1]).tolist():
        blk = tri_s[start[size == s][:, None] + torch.arange(s, device=dev)]
        a, b = torch.triu_indices(s, s, 1, device=dev)
        out.append(torch.stack([blk[:, a].reshape(-1), blk[:, b].reshape(-1)], 1))
    if not out:
        return torch.zeros((0, 2), dtype=torch.long, device=dev)
    p = torch.cat(out)
    p = torch.sort(p, 1).values
    key = p[:, 0] * (len(lo) + 1) + p[:, 1]
    u, inv = torch.unique(key, return_inverse=True)                       # = np.unique(return_index)
    first = torch.full((len(u),), len(key), dtype=torch.long, device=key.device)
    first.scatter_reduce_(0, inv, torch.arange(len(key), device=key.device), reduce='amin')
    return p[first]


def detect_gpu(v, faces_t, dev, cell=2.0, chunk=4_000_000):
    tri = torch.from_numpy(v).to(dev, torch.float64)[faces_t]
    lo, hi = tri.min(1).values, tri.max(1).values
    rad = torch.linalg.norm(tri - tri.mean(1, keepdim=True), dim=2).max(1).values
    h = cell * float(np.percentile(rad.cpu().numpy(), 99.0))
    pairs = cell_pairs(lo, hi, h)
    hit = torch.zeros(len(faces_t), dtype=torch.bool, device=dev)
    n_pairs, n_narrow = 0, 0
    for s in range(0, len(pairs), chunk):
        i, j = pairs[s:s + chunk].T
        m = (lo[i] <= hi[j]).all(1) & (lo[j] <= hi[i]).all(1)
        i, j = i[m], j[m]
        m = ~(faces_t[i][:, :, None] == faces_t[j][:, None, :]).any(2).any(1)
        i, j = i[m], j[m]
        n_narrow += len(i)
        x = tri_tri_cross(tri[i], tri[j])
        n_pairs += int(x.sum())
        hit[i[x]] = True
        hit[j[x]] = True
    hit = hit.cpu().numpy()
    return {'si_candidates': int(len(pairs)), 'si_narrowphase': n_narrow, 'si_pairs': n_pairs,
            'si_faces': int(hit.sum()), 'si_faces_pct': float(hit.mean() * 100)}, hit


def repair(v0, faces, dev, check=False, k=2, lam=0.3, inner=5, max_iter=60, cell=2.0, k_max=8):
    """repair_template_mesh.repair with detect -> detect_gpu (same loop)."""
    v = v0.astype(np.float64).copy()
    faces_t = torch.from_numpy(faces).to(dev)
    src, dst, deg = rtm.adjacency(faces, len(v))
    hist, prev, t_det, diffs = [], None, 0.0, []
    for it in range(1, max_iter + 1):
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        st, hit = detect_gpu(v, faces_t, dev, cell=cell)
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        t_det += time.perf_counter() - t0
        if check:
            st0, hit0 = rtm.detect(v, faces, cell=cell, quiet=True)
            diffs.append({'round': it, 'pairs_gpu': st['si_pairs'], 'pairs_cpu': st0['si_pairs'],
                          'cand_gpu': st['si_candidates'], 'cand_cpu': st0['si_candidates'],
                          'faces_differ': int((hit != hit0).sum())})
        hist.append(st)
        if st['si_pairs'] == 0:
            break
        if prev is not None and st['si_pairs'] >= prev and k < k_max:
            k += 1
        prev = st['si_pairs']
        ring = rtm.rings(np.isin(np.arange(len(v)), faces[hit]), src, dst, k)
        w = np.where(ring >= 0, lam * (1.0 - ring / (k + 1.0)), 0.0)[:, None]
        for _ in range(inner):
            v += w * rtm.umbrella(v, src, dst, deg)
    return v, hist, t_det, diffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--subjects', default='trio')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    dev = torch.device(a.device)
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    if dev.type == 'cuda':
        torch.zeros(1, device=dev)
    for s in (TRIO if a.subjects == 'trio' else a.subjects.split(',')):
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(dev)
        v, f = nib.freesurfer.read_geometry(str(src / f'{s}.surf'))
        t0 = time.perf_counter()
        w, hist, t_det, diffs = repair(v.astype(np.float64), f.astype(np.int64), dev, a.check)
        t_rep = time.perf_counter() - t0
        nib.freesurfer.write_geometry(str(dst / f'{s}.surf'), w.astype(np.float32), f)
        d = np.linalg.norm(w - v, axis=1)
        row = {'subject': s, 'device': str(dev), 'repair_s': t_rep if not a.check else None,
               'detect_s': t_det, 'detect_calls': len(hist),
               'rounds': sum(h['si_pairs'] > 0 for h in hist),
               'pairs_per_round': [h['si_pairs'] for h in hist],
               'moved_pct': float(100 * (d > 0).mean()), 'move_max_mm': float(d.max()),
               'peak_alloc_GB': torch.cuda.max_memory_allocated(dev) / 2 ** 30 if dev.type == 'cuda' else 0,
               'check': diffs}
        (dst / f'{s}_repair_timing.json').write_text(json.dumps(row, indent=1))
        print({k: x for k, x in row.items() if k != 'check'}, flush=True)
        if diffs:
            print('  check:', diffs, flush=True)


if __name__ == '__main__':
    main()
