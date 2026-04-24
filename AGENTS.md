# Repository Guidelines

## Project Structure & Module Organization
This repository is a Python-first research scaffold for Point-JEPA WAM. Keep runtime code under `src/`, organized by responsibility: `src/data/` for datasets and preprocessing, `src/models/` for network modules, `src/trainers/` for stage-specific training loops, `src/eval/` for offline and control evaluation, and `src/utils/` for shared helpers. Store config files in `configs/data/`, `configs/model/`, `configs/train/`, and `configs/eval/`. Put entrypoint scripts in `scripts/` and tests in `tests/`.

Use `worklog/active.md` as the current handoff document. Store session snapshots in `worklog/archive/`.

Do not commit datasets, checkpoints, or caches. Use external paths such as `/home/user/dataset/pjwam` and `/home/user/runs/pjwam`.

## Planning Documents
Project planning documents live in-repo at `/home/user/projects/point-jepa-wam/plan/2026-04-01_Point-JEPA-WAM`. Treat them as the current source of truth for research direction and storage policy.

- `AA_新主线_PointWorld_DreamZero_JEPA.md`: high-level research direction and method motivation.
- `AB_12周执行_PointWorld_DreamZero_JEPA.md`: 12-week execution outline.
- `AC_动机与优势对比_PointWorld_DreamZero_VJEPA2.md`: comparison against PointWorld, DreamZero, and V-JEPA 2.
- `AD_第一层计划_第一性原理.md`: first-layer problem framing, hypotheses, and success criteria.
- `AE_第二层计划_DROID先行_Stage3引入仿真.md`: implementation-layer plan, data flow, training stages, and constraints.
- `AF_贡献决策表_Point-JEPA_WAM.md`: candidate contribution matrix with success and kill criteria.
- `AG_损失函数设计_借鉴PointWorld但不照搬.md`: loss design principles and staged usage.
- `AH_本机磁盘与数据落地策略.md`: disk-budget constraints and dataset storage policy.
- `AI_磁盘空间监控器规划.md`: requirements for the local disk-usage monitor.
- `AJ_数据与产物目录布局规划.md`: canonical locations for raw data, cache, curated parquet, geometry assets, and runs.
- `Z_参考文献与基线链接_2026-04-01.md`: primary references and baseline links.

When implementation choices conflict with code convenience, prefer these planning docs and update them when the design changes materially.

## Build, Test, and Development Commands
No build system is committed yet, so keep commands simple and local:

- `python -m compileall src tests` checks Python syntax quickly.
- `python -m pytest tests` runs the test suite once tests exist.
- `python -m unittest tests.test_storage_layout` runs the storage bootstrap smoke tests.
- `python -m unittest discover -s tests -p 'test_droid_manifest.py'` runs the DROID manifest schema tests.
- `python scripts/bootstrap_storage.py --dry-run` previews canonical dataset and run directories.
- `python scripts/bootstrap_storage.py` creates the canonical dataset and run directories.
- `python scripts/space_monitor.py sample` collects one disk-usage snapshot for the managed paths.
- `python scripts/space_monitor.py watch --interval 300 --iterations 12` runs periodic disk monitoring.
- `python scripts/space_monitor.py preflight --target-key dataset_curated --estimated-write-gb 20` checks whether a preprocessing write fits the disk budget.
- `python scripts/check_real_manifest_readiness.py --sample-limit 8` checks whether a real train/val manifest pair is present and asset-complete under the managed dataset root.
- `python scripts/build_droid_subset_index.py --input-root /path/to/droid_subset` scans a downloaded DROID subset and emits the metadata index JSONL used by later curation steps.
- `python scripts/build_droid_episodes.py --index /path/to/droid_metadata_index.jsonl` converts real DROID raw-episode metadata into the intermediate episode JSONL used by curation.
- `python scripts/build_droid_manifest.py --episodes /path/to/episodes.jsonl --window-size 16 --stride 8` slices episode JSONL into a training-window manifest.
- `python scripts/inspect_droid_dataset.py` loads the configured manifest dataset and prints a summary.
- `python scripts/inspect_droid_batch.py --batch-size 1 --image-size 128 128 --num-points 1024` materializes the first training-side batch contract and prints tensor shapes.
- `python scripts/train_stage1.py --config configs/train/stage1_jepa.json` runs the Stage 1 baseline preset (`E + P + L_jepa`).
- `python scripts/train_stage1.py --config configs/train/stage2_use_actions.json` runs the first Stage 2 ablation preset with action-conditioned prediction and no `L_act`.
- `python scripts/train_stage1.py --config configs/train/stage2_use_actions_lact.json` runs the action-conditioned plus `L_act` preset.
- `python scripts/run_stage1_ablation_suite.py --suite-name pilot_compare --manifest-path curated/v1/index/train.jsonl --val-manifest-path curated/v1/index/val.jsonl --epochs 1 --steps-per-epoch 50 --val-steps-per-epoch 20` runs the three official presets sequentially and writes a comparison report.
- `python scripts/validate_droid_manifest.py <manifest.jsonl>` validates a window-manifest JSONL file.
- `python scripts/worklog.py status` prints the current working state.
- `python scripts/worklog.py refresh` refreshes the autogenerated worklog snapshot without overwriting manual notes.
- `python scripts/worklog.py snapshot --note "before trainer refactor"` archives the current worklog.
- `find . -maxdepth 2 -type f | sort` is useful for verifying repo layout during early setup.

When you add project tooling, document the exact command here and in `README.md`.
Comparison reports and training summaries now include `config_fingerprint` and `run_tag`; preserve these fields when adding downstream analysis scripts.
Manifest readiness reports can be written into `curated/v1/reports/` and should be treated as the canonical local status for whether ablation runs are currently unblocked.

## Coding Style & Naming Conventions
Use 4-space indentation and keep code compatible with modern Python 3. Prefer:

- `snake_case` for files, functions, variables, and config names
- `PascalCase` for classes
- short, explicit module names such as `droid_dataset.py` or `latent_predictor.py`

Keep functions small and typed where practical. Prefer explicit config fields over hidden defaults. Avoid notebook-only logic in core modules.

## Testing Guidelines
Use `unittest` in the current environment; `pytest` is not installed yet. Name test files `test_*.py` and mirror the module layout where possible, for example `tests/test_droid_dataset.py`. Add smoke tests first for data loading, config parsing, and model forward passes. New training or preprocessing code should ship with at least one deterministic regression or shape test.

## Commit & Pull Request Guidelines
This directory does not have Git history yet, so adopt a clean default now: use short, imperative commit subjects such as `Add DROID manifest schema` or `Implement disk space monitor`. Keep commits focused.

Pull requests should include:

- a short problem statement
- the approach taken
- commands run for validation
- any storage, dataset, or checkpoint impact
- sample metrics or screenshots when changing training or monitoring outputs

## Security & Configuration Tips
Never hardcode secrets or machine-specific tokens. Keep large paths configurable, and document any expected environment variables in `README.md`.
