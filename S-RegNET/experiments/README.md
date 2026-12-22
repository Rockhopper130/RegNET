# Experiment scripts

One-off scripts behind the logged paper experiments, grouped by experiment id.
The current pipeline (`e7_pipeline.py`), the scorers, the baselines and everything
shared between experiments live in `../utils/`.

Logs written before 2026-12-22 call these scripts `utils/<name>.py`. The file names
did not change. Logs are in `docs/diary/exp-logs/` (local, not in git).

| Folder | Scripts | Log |
|---|---|---|
| `E0/` | `score_timing.py` | `E0-scorer.md` |
| `E0b/` | `e0b_field.py`, `e0b_move.py`, `e0b_refine.py`, `e0b_table.py` | `E0b-no-jacobian.md` |
| `E0c/` | `e0c_refine.py`, `e0c_table.py` | `E0c-refine-8corner.md` |
| `E1/` | `cleanup_field_n83.py`, `cleanup_field_repair.py`, `cleanup_field_summary.py` | `E1-way-a-field-fit.md`, `E1b-way-a-n83.md` |
| `E1c/` | `field_si_diagnose.py`, `field_si_noise.py`, `field_si_render.py`, `field_si_summary.py`, `field_si_table.py` | `E1c-field-crossings.md` |
| `E1d/` | `field_gpu_compare.py`, `field_gpu_repair_timing.py` | `E1d-way-a-gpu-timing.md` |
| `E1e/` | `e1e_fit.py`, `e1e_repair.py` | `E1e-way-a-half-mm-n83.md` |
| `E1f/` | `e1f_repair.py`, `e1f_summary.py` | `E1f-way-a-foldfree-n83.md` |
| `E1g/` | `e1g_inverse_folds.py`, `e1g_summary.py` | `E1g-fold-free-half-mm-n83.md` |
| `E1h/` | `e1h_fit.py`, `e1h_n83.py`, `e1h_render.py`, `e1h_summary.py` | `E1h-fold-polish.md` |
| `E3/` | `damage_baselines.py`, `damage_labels.py`, `damage_local.py`, `damage_render.py`, `damage_t1.py` | `E3-damage-pilot.md` |
| `E5/` | `e5_crossprobe.py`, `e5_probe.py`, `e5_render.py`, `e5_summary.py` | `E5-hcp-white.md` |
| `E5prep/` | `hcp_synthseg_render.py` | `E5prep-hcp-synthseg-inputs.md` |
| `E6/` | `e6_baselines.py`, `e6_inverse_folds.py`, `e6_phase.py`, `e6_render.py`, `e6_summary.py`, `e6_synthmorph.py` | `E6-field-label-transfer.md` |
| `E7/` | `e7_chain.py`, `e7_finecheck.py`, `e7_parcel.py`, `e7_render.py` | `E7-foldfree-pipeline-n83.md` |
| `IXI/` | `ixi_prep.py`, `ixirun_run.py` | `IXI-t2pd-prep.md`, `IXI-t2pd-run.md` |
| `Q1/` | `q1_partb_prep.py`, `q1_refine.py`, `q1_remesh.py`, `q1_render.py`, `q1_stages.py`, `q1_wayA_shape.py` | `Q1-mesh-quality.md` |
| `T1/` | `t1_compare.py`, `t1_render.py`, `t1_stage_check.py` | `T1-cleanup-gpu-speed.md` |
