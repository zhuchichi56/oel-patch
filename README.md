# oel-patch

Patch repo for modifications to [microsoft/LMOps](https://github.com/microsoft/LMOps) under `oel/`, used for textgame RL experiments on b200a.

Source: `/root/oel/LMOps` (microsoft/LMOps clone, branch `main`).

## Layout

- `lmops-changes/` — files changed vs upstream LMOps@main, mirroring original directory layout
  - `oel/scripts/textgame_*.sh` — textgame deploy/eval/extract/consolidate (modified)
  - `oel/verl/verl/trainer/ppo/ray_trainer.py` — verl trainer (modified)
  - `*.bak*` — pre-modification snapshots
  - `changes.patch` — `git diff HEAD` against upstream LMOps for re-application
- `logs/` — runtime artifacts from `/root/oel/LMOps/oel/`
  - `outputs/` — hydra/main_ppo logs (2026-05-05 ... 2026-05-07)
  - `wandb/` — wandb run metadata
- `top-level/` — analysis scripts and eval curve plots from `/root/oel/`
  - `analyze_oel_cost.py`, `plot_oel_curve.py`
  - `eval_curve_*.png`

## To re-apply on a fresh LMOps clone

```bash
git clone https://github.com/microsoft/LMOps.git
cd LMOps
git apply /path/to/oel-patch/lmops-changes/changes.patch
```

Or copy individual files from `lmops-changes/oel/` into the LMOps tree.
