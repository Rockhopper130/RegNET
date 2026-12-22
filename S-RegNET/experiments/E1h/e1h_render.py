"""E1h renders: where the polish changed the field and the mesh (figures only).

For each subject, around the cell with the smallest 8-corner det J of the unpolished field:
  <s>_<name>_slices.png  3 orthogonal planes of the field grid (surface RAS x, y, z; not the
                         LIA array axes), +-6 mm. Rows: det J (smallest of 8 corners) before /
                         after the polish, colour -0.1 to 0.3 (red <= 0). Dots = fast mesh moved
                         by the field (vertices within 0.3 mm of the plane), black before, cyan after.
  <s>_<name>_3d.png      mesh faces within --r mm of that cell: field mesh before the polish,
                         after the polish, and after the polish coloured by vertex move (mm).

    python experiments/E1h/e1h_render.py --before <fits dir> --after <polish dir> --name j1000 --out <dir> --subjects <list>
"""
import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                          # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection                  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--before', required=True)
    ap.add_argument('--after', required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--subjects', required=True)
    ap.add_argument('--r', type=float, default=4.0)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    B, A = Path(a.before).expanduser(), Path(a.after).expanduser()
    for s in a.subjects.split(','):
        zb, za = np.load(B / f'{s}_field.npz'), np.load(A / f'{s}_field.npz')
        db, da = zb['detJ'].astype(np.float32), za['detJ'].astype(np.float32)
        h, lo = float(zb['h']), zb['lo']
        k = np.array(np.unravel_index(np.argmin(db), db.shape))         # cell z, y, x
        c = lo + h * (k[::-1] + 0.5)                                     # surface RAS x, y, z
        vb, f = nib.freesurfer.read_geometry(str(B / f'{s}.surf'))
        va, _ = nib.freesurfer.read_geometry(str(A / f'{s}.surf'))
        w = int(round(6 / h))
        fig, ax = plt.subplots(2, 3, figsize=(16, 9))
        for col, (axis, nm) in enumerate(((2, 'x (sagittal)'), (1, 'y (coronal)'), (0, 'z (axial)'))):
            rx = 2 - axis                                                # RAS index of the plane normal
            others = [i for i in range(3) if i != rx]
            for row, (d, lab) in enumerate(((db, 'before polish'), (da, 'after polish'))):
                sl = [slice(max(k[i] - w, 0), k[i] + w + 1) for i in range(3)]
                sl[axis] = k[axis]
                img = d[tuple(sl)]                       # 2-D, remaining array axes in z, y, x order
                ext_ax = [i for i in range(3) if i != axis]              # array axes kept
                ras = [2 - i for i in ext_ax]
                ext = [lo[ras[1]] + h * sl[ext_ax[1]].start, lo[ras[1]] + h * (sl[ext_ax[1]].start + img.shape[1]),
                       lo[ras[0]] + h * sl[ext_ax[0]].start, lo[ras[0]] + h * (sl[ext_ax[0]].start + img.shape[0])]
                cm = plt.get_cmap('viridis').copy()
                cm.set_under('red')
                im = ax[row, col].imshow(img, origin='lower', extent=ext, cmap=cm, vmin=1e-6, vmax=0.3,
                                         interpolation='nearest')
                for v, colr in ((vb, 'k'), (va, 'c')):
                    m = (np.abs(v[:, rx] - c[rx]) < 0.3) & np.all(np.abs(v - c) < 6, axis=1)
                    ax[row, col].scatter(v[m, ras[1]], v[m, ras[0]], s=2, c=colr)
                ax[row, col].set_title(f'{lab}, plane {nm}, min det {img.min():.3f}', fontsize=8)
                ax[row, col].set_xlabel(f'RAS {"xyz"[ras[1]]} (mm)')
                ax[row, col].set_ylabel(f'RAS {"xyz"[ras[0]]} (mm)')
        fig.colorbar(im, ax=ax, shrink=0.6, label='det J, smallest of 8 corners (red: <= 0)')
        fig.suptitle(f'{s} {a.name}: worst cell at RAS {np.round(c, 1)}; black = mesh before, cyan = after')
        fig.savefig(out / f'{s}_{a.name}_slices.png', dpi=110)
        plt.close(fig)
        sel = np.all(np.linalg.norm(vb[f] - c, axis=2) < a.r, axis=1)
        mv = np.linalg.norm(va - vb, axis=1)
        fig = plt.figure(figsize=(15, 5))
        for i, (v, lab, colour) in enumerate(((vb, 'field mesh before polish', None),
                                               (va, 'after polish', None),
                                               (va, f'after, coloured by move (max {mv[f[sel]].max():.4f} mm)', mv))):
            x = fig.add_subplot(1, 3, i + 1, projection='3d')
            pc = Poly3DCollection(v[f[sel]], linewidths=0.2, edgecolors='k')
            if colour is None:
                pc.set_facecolor((0.8, 0.8, 0.9))
            else:
                fc = colour[f[sel]].mean(1)
                pc.set_facecolor(plt.get_cmap('magma')(fc / max(fc.max(), 1e-9)))
            x.add_collection3d(pc)
            for j in range(3):
                getattr(x, f'set_{"xyz"[j]}lim')(c[j] - a.r, c[j] + a.r)
            x.set_title(lab, fontsize=8)
        fig.suptitle(f'{s} {a.name}: faces within {a.r} mm of the worst cell')
        fig.savefig(out / f'{s}_{a.name}_3d.png', dpi=110)
        plt.close(fig)
        print(s, 'worst cell', k.tolist(), 'det before', float(db.min()), 'after', float(da.min()), flush=True)


if __name__ == '__main__':
    main()
