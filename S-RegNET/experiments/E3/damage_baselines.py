"""E3: run a label-map baseline driver unchanged on a damaged data folder.

The drivers (label_map_baselines.py, fs_label_only.py, brainsuite_label_only.py) read
<DATA>/scans/<s>/synthseg_white_onehot_v1.npy, the grid of <DATA>/scans/<s>/seg4_white.nii.gz
and the SynthSeg map. This points DATA at --data (a damage folder written by
damage_labels.py) and the SynthSeg map at <data>/scans/<s>/norm_synthseg.nii.gz, then runs
the driver's own main() with the remaining arguments.

    python experiments/E3/damage_baselines.py --data <E3>/data/L1_bridges --driver fs_label_only \
        -- --subjects trio --out <dir> --workers 6
"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'utils'))
import score_mesh as sm                          # puts the repo on sys.path

sys.path.append(str(Path('~/shared_scratch/pp_campaign/code').expanduser()))   # pp_common


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data', required=True, help='damage folder holding scans/<s>/')
    ap.add_argument('--driver', required=True,
                    choices=('label_map_baselines', 'fs_label_only', 'brainsuite_label_only'))
    a, rest = ap.parse_known_args()
    data = Path(a.data).expanduser().resolve()
    sm.DATA = data
    synthseg = data / 'scans/{s}/norm_synthseg.nii.gz'
    import label_map_baselines
    label_map_baselines.SYNTHSEG = synthseg
    mod = importlib.import_module(a.driver)
    mod.SYNTHSEG = synthseg
    print(f'[damage_baselines] {a.driver}: DATA = {data}', flush=True)
    sys.argv = [a.driver] + [x for x in rest if x != '--']
    mod.main()


if __name__ == '__main__':
    main()
