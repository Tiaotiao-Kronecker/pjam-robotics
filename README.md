# Point-JEPA WAM

Point-JEPA WAM is a research project for a world-model pipeline that combines:

- JEPA-style latent predictive learning
- Point-flow-inspired action and geometry modeling
- Planning-oriented control usage

## Initial Scope

- DROID-first data pipeline
- Stage-3 simulation mixing
- Disk-aware data and checkpoint management

## Layout

- `configs/`: data, model, train, and eval configs
- `src/`: data, models, trainers, eval, and utils code
- `scripts/`: data prep, training, and evaluation entrypoints
- `tests/`: smoke tests and regression tests
- `worklog/`: active session record and archived work snapshots
- `plan/`: in-repo planning and design documents

## Current Data Entrypoints

- `python scripts/bootstrap_storage.py --dry-run`
- `python scripts/space_monitor.py sample`
- `python scripts/space_monitor.py preflight --target-key dataset_curated --estimated-write-gb 20`
- `python scripts/check_real_manifest_readiness.py --sample-limit 8`
- `python scripts/build_droid_subset_index.py --input-root /path/to/droid_subset`
- `python scripts/build_droid_episodes.py --index /path/to/droid_metadata_index.jsonl`
- `python scripts/build_droid_manifest.py --episodes /path/to/episodes.jsonl --window-size 16 --stride 8`
- `python scripts/inspect_droid_dataset.py`
- `python scripts/inspect_droid_batch.py --batch-size 1 --image-size 128 128 --num-points 1024`
- `python scripts/inspect_action_pf_context.py --checkpoint /path/to/stage1_best.pt --train-config configs/train/generated/medium_compare_stage2_use_action_pf_geom_v3.json --manifest-path /home/user/dataset/pjwam/curated/v1/index/droid_test1_medium_val_pcd_apf_geom_v3.jsonl`
- `python scripts/train_stage1.py --config configs/train/stage1_jepa.json`

## Current Train Presets

- `configs/train/stage1_jepa.json`: baseline `E + P + L_jepa`
- `configs/train/stage2_use_actions.json`: action-conditioned predictor without `L_act`
- `configs/train/stage2_use_actions_lact.json`: action-conditioned predictor with `L_act`

Typical commands:

- `python scripts/train_stage1.py --config configs/train/stage1_jepa.json`
- `python scripts/train_stage1.py --config configs/train/stage2_use_actions.json`
- `python scripts/train_stage1.py --config configs/train/stage2_use_actions_lact.json`

## Preset Comparison

- `python scripts/run_stage1_ablation_suite.py --suite-name pilot_compare --manifest-path curated/v1/index/train.jsonl --val-manifest-path curated/v1/index/val.jsonl --epochs 1 --steps-per-epoch 50 --val-steps-per-epoch 20`

This runs the three official presets sequentially on the same train/val setup and writes a JSON plus Markdown report under `runs_root/ablation_reports/`.
Each run now carries a stable `config_fingerprint` and `run_tag` so repeated comparisons remain traceable even when experiment names branch.

## Manifest Readiness

- `python scripts/check_real_manifest_readiness.py --sample-limit 8`
- `python scripts/check_real_manifest_readiness.py --sample-limit 8 --report-json /home/user/dataset/pjwam/curated/v1/reports/real_manifest_readiness_latest.json`

The readiness checker validates whether `train.jsonl` and `val.jsonl` exist under the managed dataset root, verifies schema correctness, samples referenced assets, and reports whether the local dataset is ready for the ablation suite.
