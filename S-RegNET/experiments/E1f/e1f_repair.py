"""E1f: vertex-only repair with the GPU crossing test, for a list of subjects (numbers only).

Same as experiments/E1e/e1e_repair.py (calls utils/field_gpu_repair.repair, E1d, not edited,
up to --max_iter rounds), but if the GPU runs out of memory the subject is redone
with the same torch code on the CPU (same maths; recorded as device 'cpu').
Skips subjects whose <dst>/<s>.json exists or whose <src>/<s>_folds.json is missing.

    python experiments/E1f/e1f_repair.py --src <dir> --dst <dir> --subjects <file> --device cuda:0 --claim <dir>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import nibabel as nib
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
from field_gpu_repair import repair                                      # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--subjects', required=True, help='file with one per line, or comma list')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--max_iter', type=int, default=300)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--claim', default='', help='dir for per-subject claim folders (several workers, one list)')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    src, dst = Path(a.src).expanduser(), Path(a.dst).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    p = Path(a.subjects).expanduser()
    subs = p.read_text().split() if p.is_file() else a.subjects.split(',')
    if dev.type == 'cuda':
        torch.zeros(1, device=dev)
    for s in subs:
        if (dst / f'{s}.json').is_file() or not (src / f'{s}_folds.json').is_file():
            continue
        if a.claim:
            try:
                (Path(a.claim).expanduser() / s).mkdir(parents=True)
            except FileExistsError:
                continue
        v, f = nib.freesurfer.read_geometry(str(src / f'{s}.surf'))
        d_used = dev
        for d_used in ([dev, torch.device('cpu')] if dev.type == 'cuda' else [dev]):
            try:
                if d_used.type == 'cuda':
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(d_used)
                t0 = time.perf_counter()
                w, hist, t_det, _ = repair(v.astype(np.float64), f.astype(np.int64), d_used, max_iter=a.max_iter)
                break
            except torch.cuda.OutOfMemoryError:
                print(f'[{s}] GPU out of memory, redoing on CPU', flush=True)
        t_rep = time.perf_counter() - t0
        nib.freesurfer.write_geometry(str(dst / f'{s}.surf'), w.astype(np.float32), f)
        d = np.linalg.norm(w - v, axis=1)
        row = {'subject': s, 'device': str(d_used), 'seconds': t_rep, 'detect_s': t_det,
               'max_iter': a.max_iter, 'rounds': sum(h['si_pairs'] > 0 for h in hist),
               'pairs_left': hist[-1]['si_pairs'], 'faces_crossing_start_oldtest': hist[0]['si_faces'],
               'pairs_per_round': [h['si_pairs'] for h in hist],
               'moved_verts': int((d > 0).sum()), 'moved_pct': float(100 * (d > 0).mean()),
               'move_max_mm': float(d.max()),
               'move_mean_of_moved_mm': float(d[d > 0].mean()) if (d > 0).any() else 0.0,
               'peak_alloc_GB': torch.cuda.max_memory_allocated(d_used) / 2 ** 30 if d_used.type == 'cuda' else 0}
        (dst / f'{s}.json').write_text(json.dumps(row, indent=1))
        print({k: x for k, x in row.items() if k != 'pairs_per_round'}, flush=True)


if __name__ == '__main__':
    main()
