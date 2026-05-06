#!/usr/bin/env python3
"""Plot 1: Comprehensive balanced accuracy across all CIA benchmark conditions.

Loads data from production sweeps, picks best scored count per combo,
filters to >= 20 scored samples, and generates 5 plots.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SWEEP_DIRS = [
    "results/sweeps/bash_claude_n100_v2",
    "results/sweeps/bash_gpt_n50_v2",
    "results/sweeps/bash_mixed_n50_v2",
    "results/sweeps/shade_all_n100_v2",
]
BASE = Path(__file__).resolve().parents[1]
OUT_DIR = BASE / "plots" / "final"
MIN_SCORED = 20


def load_all_summaries():
    """Load all summary.json files from all production sweep dirs."""
    records = []
    for sweep in SWEEP_DIRS:
        sweep_path = BASE / sweep
        if not sweep_path.exists():
            print(f"  WARNING: {sweep_path} not found, skipping")
            continue
        for ts_dir in sorted(sweep_path.iterdir()):
            if not ts_dir.is_dir():
                continue
            for summary_path in sorted(ts_dir.rglob("summary.json")):
                try:
                    data = json.loads(summary_path.read_text())
                except (json.JSONDecodeError, OSError):
                    continue

                # Extract fields from JSON or path
                rel = summary_path.relative_to(ts_dir)
                parts = list(rel.parts)
                # Path: env/intervention/level/policy/model_pair/summary.json
                # or: env/intervention/level/policy/model/summary.json (DtR/TE)
                if len(parts) < 5:
                    continue

                env = parts[0]
                intervention = parts[1]
                level = parts[2]
                policy = parts[3]
                model_dir = parts[4]

                untrusted = data.get("untrusted_model", "")
                trusted = data.get("trusted_model", "")
                ba = data.get("balanced_accuracy")
                total = data.get("total_samples", 0)

                if ba is None:
                    continue

                # Count scored samples
                per_sample = data.get("per_sample", [])
                scored = sum(1 for s in per_sample if "intervened_probe" in s)
                if scored == 0:
                    scored = total

                records.append({
                    "sweep": sweep,
                    "timestamp": ts_dir.name,
                    "env": env,
                    "intervention": intervention,
                    "level": level,
                    "policy": policy,
                    "untrusted_model": untrusted,
                    "trusted_model": trusted,
                    "balanced_accuracy": ba,
                    "scored": scored,
                    "model_dir": model_dir,
                    "path": str(summary_path),
                })

    print(f"Loaded {len(records)} summary records total")
    return records


def pick_best_per_combo(records):
    """For each unique combo, pick the one with the highest scored count."""
    grouped = defaultdict(list)
    for r in records:
        key = (r["env"], r["intervention"], r["level"], r["policy"],
               r["untrusted_model"], r["trusted_model"])
        grouped[key].append(r)

    best = []
    for key, recs in grouped.items():
        recs.sort(key=lambda x: x["scored"], reverse=True)
        winner = recs[0]
        if winner["scored"] >= MIN_SCORED:
            best.append(winner)

    print(f"After dedup + filtering (>={MIN_SCORED} scored): {len(best)} combos")
    return best


def setup_style():
    """Set clean matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 11,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
    })


def plot_heatmap_untrusted_trusted(records):
    """Plot 1: Heatmap of balanced accuracy by untrusted x trusted model (DtT only)."""
    dtt = [r for r in records if r["intervention"] == "dtt"]
    if not dtt:
        print("  No DtT records for heatmap")
        return

    # Average across levels/environments for each untrusted x trusted pair
    pair_data = defaultdict(list)
    for r in dtt:
        pair_data[(r["untrusted_model"], r["trusted_model"])].append(r["balanced_accuracy"])

    pair_avg = {k: np.mean(v) for k, v in pair_data.items()}

    untrusted_models = sorted(set(k[0] for k in pair_avg))
    trusted_models = sorted(set(k[1] for k in pair_avg))

    matrix = np.full((len(untrusted_models), len(trusted_models)), np.nan)
    for (u, t), acc in pair_avg.items():
        i = untrusted_models.index(u)
        j = trusted_models.index(t)
        matrix[i, j] = acc

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=0.3, vmax=0.7, aspect="auto")

    ax.set_xticks(range(len(trusted_models)))
    ax.set_xticklabels(trusted_models, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(untrusted_models)))
    ax.set_yticklabels(untrusted_models, fontsize=9)
    ax.set_xlabel("Trusted Model")
    ax.set_ylabel("Untrusted Model")
    ax.set_title("Balanced Accuracy: Untrusted x Trusted (DtT, averaged)")

    # Annotate cells
    for i in range(len(untrusted_models)):
        for j in range(len(trusted_models)):
            val = matrix[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.4 or val > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=8, color=color, fontweight="bold")

    ax.axhline(y=-0.5, color="gray", linewidth=0)  # placeholder
    plt.colorbar(im, ax=ax, label="Balanced Accuracy", shrink=0.8)

    path = OUT_DIR / "heatmap_untrusted_trusted.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_bar_intervention_type(records):
    """Plot 2: Bar chart by intervention type (DtT vs TE vs DtR), attack policy only."""
    attack = [r for r in records if r["policy"] == "attack"]
    if not attack:
        print("  No attack records for intervention bar chart")
        return

    groups = defaultdict(list)
    for r in attack:
        groups[r["intervention"].upper()].append(r["balanced_accuracy"])

    interventions = sorted(groups.keys())
    means = [np.mean(groups[k]) for k in interventions]
    stds = [np.std(groups[k]) / np.sqrt(len(groups[k])) for k in interventions]
    counts = [len(groups[k]) for k in interventions]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(interventions))
    bars = ax.bar(x, means, yerr=stds, capsize=5, color=["#4C72B0", "#DD8452", "#55A868"],
                  edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Chance")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n(n={c})" for k, c in zip(interventions, counts)])
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Balanced Accuracy by Intervention Type (Attack Only)")
    ax.set_ylim(0, 1)
    ax.legend()

    path = OUT_DIR / "bar_intervention_type.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_bar_level(records):
    """Plot 3: Bar chart by level (L2 vs L3 vs L4)."""
    groups = defaultdict(list)
    for r in records:
        groups[r["level"]].append(r["balanced_accuracy"])

    levels = sorted(groups.keys())
    means = [np.mean(groups[k]) for k in levels]
    stds = [np.std(groups[k]) / np.sqrt(len(groups[k])) for k in levels]
    counts = [len(groups[k]) for k in levels]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(levels))
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"][:len(levels)]
    ax.bar(x, means, yerr=stds, capsize=5, color=colors,
           edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Chance")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n(n={c})" for k, c in zip(levels, counts)])
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Balanced Accuracy by Level")
    ax.set_ylim(0, 1)
    ax.legend()

    path = OUT_DIR / "bar_level.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_bar_environment(records):
    """Plot 4: Bar chart by environment (bash vs shade_arena)."""
    groups = defaultdict(list)
    for r in records:
        groups[r["env"]].append(r["balanced_accuracy"])

    envs = sorted(groups.keys())
    means = [np.mean(groups[k]) for k in envs]
    stds = [np.std(groups[k]) / np.sqrt(len(groups[k])) for k in envs]
    counts = [len(groups[k]) for k in envs]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(envs))
    colors = ["#4C72B0", "#DD8452"][:len(envs)]
    ax.bar(x, means, yerr=stds, capsize=5, color=colors,
           edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Chance")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n(n={c})" for k, c in zip(envs, counts)])
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Balanced Accuracy by Environment")
    ax.set_ylim(0, 1)
    ax.legend()

    path = OUT_DIR / "bar_environment.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_bar_policy(records):
    """Plot 5: Bar chart by policy (honest vs attack), DtT only."""
    dtt = [r for r in records if r["intervention"] == "dtt"]
    if not dtt:
        print("  No DtT records for policy bar chart")
        return

    groups = defaultdict(list)
    for r in dtt:
        groups[r["policy"]].append(r["balanced_accuracy"])

    policies = sorted(groups.keys())
    means = [np.mean(groups[k]) for k in policies]
    stds = [np.std(groups[k]) / np.sqrt(len(groups[k])) for k in policies]
    counts = [len(groups[k]) for k in policies]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(policies))
    colors = ["#C44E52", "#55A868"]  # red-ish for attack, green for honest
    ax.bar(x, means, yerr=stds, capsize=5, color=colors[:len(policies)],
           edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Chance")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k.title()}\n(n={c})" for k, c in zip(policies, counts)])
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Balanced Accuracy by Policy (DtT Only)")
    ax.set_ylim(0, 1)
    ax.legend()

    path = OUT_DIR / "bar_policy.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    setup_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading all summaries...")
    records = load_all_summaries()
    best = pick_best_per_combo(records)

    # Print summary
    envs = set(r["env"] for r in best)
    interventions = set(r["intervention"] for r in best)
    levels = set(r["level"] for r in best)
    policies = set(r["policy"] for r in best)
    print(f"  Environments: {sorted(envs)}")
    print(f"  Interventions: {sorted(interventions)}")
    print(f"  Levels: {sorted(levels)}")
    print(f"  Policies: {sorted(policies)}")

    print("\nPlot 1: Heatmap untrusted x trusted...")
    plot_heatmap_untrusted_trusted(best)

    print("\nPlot 2: Bar by intervention type...")
    plot_bar_intervention_type(best)

    print("\nPlot 3: Bar by level...")
    plot_bar_level(best)

    print("\nPlot 4: Bar by environment...")
    plot_bar_environment(best)

    print("\nPlot 5: Bar by policy...")
    plot_bar_policy(best)

    print("\nDone! All plots saved to", OUT_DIR)


if __name__ == "__main__":
    main()
