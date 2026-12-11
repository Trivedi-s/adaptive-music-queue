"""Controlled H2 experiment; outputs are separate from the original results.

python scripts/gamma_ablation.py --episodes 20000 --runs 5 --eval-seeds 200 --jobs 4
For a smoke test use --episodes 20 --runs 1 --eval-seeds 2 --jobs 1 --output /tmp/amq-smoke

Within each training seed, gamma conditions share episode seeds, profile draws,
alpha and epsilon schedules. Evaluation uses the same held-out listeners for all
conditions, and reports undiscounted session return regardless of training gamma.
Bandits keep online exploration/adaptation, matching the original evaluation.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from amq import Catalog, PROFILES
from amq.agents import TDAgent
from amq.bandit_baselines import SelectorBanditAgent
from amq.evaluate import BanditAgent, evaluate, make_envs, train
def mean_ci(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), 0.0
    # Same t critical values as scripts/train_agents.py.
    t95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26}
    half = t95.get(len(values) - 1, 1.96) * values.std(ddof=1) / np.sqrt(len(values))
    return float(values.mean()), float(half)



def worker(method, run, gamma, episodes, eval_seeds):
    cat = Catalog.load()
    envs = make_envs(cat, PROFILES)
    agent = TDAgent(cat, method=method, alpha=0.02, gamma=gamma, seed=run)
    train(agent, envs, episodes, eval_every=episodes + 1, eval_seeds=1, seed=run)
    return method, run, gamma, evaluate(agent, envs, eval_seeds)


def report(rows, bandits, args):
    lines = [
        "# Gamma ablation (H2)",
        "",
        f"{args.episodes} episodes per condition; {args.runs} training seeds; "
        f"{args.eval_seeds} held-out listener seeds per profile. Alpha=0.02; "
        "same epsilon schedule and paired training/evaluation seeds across gamma conditions.",
        "Outcome: undiscounted 25-track session return; mean +/- 95% t CI over training seeds.",
        "The interval reflects training-seed variation, not all sources of uncertainty; intervals are exploratory and not adjusted for multiple comparisons.",
        "",
        "| Method | gamma | " + " | ".join(PROFILES) + " |",
        "|---|---|" + "---|" * len(PROFILES),
    ]
    for method in ("q_learning", "sarsa"):
        for gamma in (0.0, 0.5, 0.9):
            cells = []
            for p in PROFILES:
                vals = [r["mean_return"] for r in rows
                        if r["method"] == method and r["gamma"] == gamma and r["profile"] == p]
                m, h = mean_ci(vals)
                cells.append(f"{m:.3f} +/- {h:.3f}" if len(vals) > 1 else f"{m:.3f} (one run)")
            lines.append(f"| {method} | {gamma} | " + " | ".join(cells) + " |")
    lines += ["", "## Paired differences versus gamma=0", "",
              "Positive values favor the longer horizon. H2 concerns abrupt and explorer.",
              "", "| Method | gamma | Profile | Mean difference | 95% CI half-width |",
              "|---|---|---|---|---|"]
    for method in ("q_learning", "sarsa"):
        for gamma in (0.5, 0.9):
            for p in ("abrupt", "explorer"):
                values = {(r["run"], r["gamma"]): r["mean_return"] for r in rows
                          if r["method"] == method and r["profile"] == p}
                diff = [values[run, gamma] - values[run, 0.0] for run in range(args.runs)]
                m, h = mean_ci(diff)
                lines.append(f"| {method} | {gamma} | {p} | {m:.3f} | "
                             + (f"{h:.3f} |" if len(diff) > 1 else "not estimated |"))
    if args.runs > 1:
        lines += ["", "All paired difference intervals for abrupt/explorer include zero in this run "
                  "if the absolute mean difference is no larger than its half-width; use the table "
                  "to assess H2 rather than treating a higher sample mean as proof."]
    lines += ["", "## Shared-selector bandit control", "",
              "Same held-out listeners, epsilon=0.1, window=10; online updates remain enabled. "
              "One paired evaluation, not a training-seed CI. Neither baseline reads hidden state.",
              "", "| Agent | " + " | ".join(PROFILES) + " |", "|---|" + "---|" * len(PROFILES)]
    for name, scores in bandits.items():
        lines.append(f"| {name} | " + " | ".join(f"{scores[p]:.3f}" for p in PROFILES) + " |")
    lines += ["", "Do not compare the old uniform-within-cluster bandit to selector-based RL "
              "as if the low-level track selection were identical. This control isolates that difference.",
              "Gamma=0 is a myopic TD learner over macro-actions, not identical to the cluster bandit.",
              ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=20000)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--eval-seeds", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--output", type=Path, default=ROOT / "results" / "gamma_ablation")
    args = ap.parse_args()
    if min(args.episodes, args.runs, args.eval_seeds, args.jobs) < 1:
        ap.error("counts must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    meta = vars(args).copy()
    meta["output"] = str(args.output)
    meta["base_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    meta["working_tree_changes"] = subprocess.check_output(
        ["git", "status", "--short"], cwd=ROOT, text=True)
    (args.output / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    rows = []
    path = args.output / "returns.csv"
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "run", "gamma", "profile", "mean_return"])
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            jobs = [pool.submit(worker, method, run, gamma, args.episodes, args.eval_seeds)
                    for method in ("q_learning", "sarsa") for run in range(args.runs)
                    for gamma in (0.0, 0.5, 0.9)]
            for future in as_completed(jobs):
                method, run, gamma, scores = future.result()
                batch = [dict(method=method, run=run, gamma=gamma, profile=p, mean_return=scores[p])
                         for p in PROFILES]
                rows.extend(batch)
                writer.writerows(batch)
                f.flush()
                print(f"Finished {method} seed={run} gamma={gamma}", flush=True)
    cat = Catalog.load()
    envs = make_envs(cat, PROFILES)
    bandits = {name: evaluate(agent(cat), envs, args.eval_seeds)
               for name, agent in [("original bandit", BanditAgent),
                                   ("selector-based bandit", SelectorBanditAgent)]}
    (args.output / "bandits.json").write_text(json.dumps(bandits, indent=2) + "\n")
    (args.output / "summary.md").write_text(report(rows, bandits, args))
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
