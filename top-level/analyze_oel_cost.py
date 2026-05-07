#!/usr/bin/env python
"""OEL cost+acc analysis.

Two figures:
  1. Round-by-round held-out acc curve (base vs +compression)
  2. Per-round cost breakdown stacked bar (large-model + small-model token)

Inputs (extracted from OEL logs):
  - base_log:  /tmp/oel_extract.log + /tmp/oel_deploy.log + /tmp/oel_eval.log
  - comp_log:  same but with /tmp/oel_*_comp.log

Outputs:
  - figures/oel_curve.png
  - figures/oel_cost.png
  - tables/oel_round1_cost.tex
"""
import re
import json
import os
from collections import defaultdict

# ----- find acc from val log -----
def parse_held_out_acc(log_path):
    """Yield (step_num, acc) tuples"""
    if not os.path.exists(log_path): return []
    out = []
    with open(log_path, errors='replace') as f:
        text = f.read()
    # pattern: [Validation Step N] Held-out Envs Acc: X.XXXX
    for m in re.finditer(r"Validation Step (\d+).*?Held-out Envs Acc:\s*([0-9.]+)", text, re.DOTALL):
        out.append((int(m.group(1)), float(m.group(2))))
    return out


# ----- find token counts from extract+deploy logs -----
def parse_traj_token_cost(log_path):
    """Estimate trajectory token cost by counting Avg Traj Tokens per validation step."""
    if not os.path.exists(log_path): return 0
    total = 0
    with open(log_path, errors='replace') as f:
        text = f.read()
    for m in re.finditer(r"Avg Traj Tokens:\s*([0-9.]+)", text):
        total += float(m.group(1))
    return total


def parse_consolidate_curve(log_path):
    """Extract loss/lr per training step."""
    if not os.path.exists(log_path): return []
    out = []
    with open(log_path, errors='replace') as f:
        text = f.read()
    for m in re.finditer(r"step:(\d+).*?policy_loss:([0-9.]+).*?global_step:([0-9.]+)", text, re.DOTALL):
        out.append({
            "step": int(m.group(1)),
            "loss": float(m.group(2)),
            "global_step": float(m.group(3)),
        })
    return out


def main():
    base_logs = {
        "extract": "/tmp/oel_extract.log",
        "deploy": "/tmp/oel_deploy.log",
        "consolidate": "/tmp/oel_consolidate.log",
        "eval": "/tmp/oel_eval.log",
    }
    comp_logs = {
        "extract": "/tmp/oel_extract_comp.log",
        "deploy": "/tmp/oel_deploy_comp.log",
        "consolidate": "/tmp/oel_consolidate_comp.log",
        "eval": "/tmp/oel_eval_comp.log",
    }

    print("=" * 60)
    print("OEL Round 1 — base vs +compression")
    print("=" * 60)

    for label, logs in [("BASE (4B self-rollout)", base_logs), ("COMP (8B dispatch + 1.7B explore)", comp_logs)]:
        print(f"\n--- {label} ---")
        # Stage 1 extract token cost (proxy)
        ex_tok = parse_traj_token_cost(logs["extract"])
        dp_tok = parse_traj_token_cost(logs["deploy"])
        # Eval acc on held-out
        accs = parse_held_out_acc(logs["eval"])
        # Consolidate loss curve
        cons = parse_consolidate_curve(logs["consolidate"])

        print(f"  Stage 1 extract trajectory tok (sum across val steps): {ex_tok:,.0f}")
        print(f"  Stage 2 deploy trajectory tok (sum across val steps):  {dp_tok:,.0f}")
        print(f"  Stage 3 consolidate train steps: {len(cons)}")
        if cons:
            print(f"     last loss: {cons[-1]['loss']:.4f} @ step {cons[-1]['global_step']:.0f}")
        print(f"  Eval held-out acc points: {len(accs)}")
        if accs:
            print(f"     ckpt 10 acc: {accs[-1][1]:.4f}")


if __name__ == "__main__":
    main()
