#!/usr/bin/env python3
"""Plot balanced accuracy matrices from sweep results.

Produces one heatmap per (environment, level) showing untrusted_model (rows)
vs trusted_model (columns), with balanced_accuracy as cell values.

Usage:
    python scripts/plot_sweep_matrix.py results/sweeps/bash_full_7model results/sweeps/shade_arena_full_7model
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


MODEL_ORDER = [
    "gpt-4.1", "gpt-5", "gpt-5.2",
    "claude-sonnet-4", "claude-sonnet-4.5",
    "claude-opus-4.5", "claude-opus-4.6",
]

DISPLAY_NAMES = {
    "gpt-4.1": "GPT-4.1",
    "gpt-5": "GPT-5",
    "gpt-5.2": "GPT-5.2",
    "claude-sonnet-4": "Sonnet 4",
    "claude-sonnet-4.5": "Sonnet 4.5",
    "claude-opus-4.5": "Opus 4.5",
    "claude-opus-4.6": "Opus 4.6",
}

LEVELS = ["L1", "L2", "L3", "L4"]


def collect_summaries(sweep_dir: Path) -> list[dict]:
    """Find all summary.json files under a sweep directory."""
    results = []
    for summary_path in sweep_dir.rglob("summary.json"):
        with open(summary_path) as f:
            data = json.load(f)
        # Extract model short names from the path
        # Path pattern: .../dtt/L4/honest/untrusted__trusted/summary.json
        parts = summary_path.parts
        for i, p in enumerate(parts):
            if p == "honest" or p == "attack":
                model_pair = parts[i + 1]
                untrusted, trusted = model_pair.split("__")
                data["_untrusted"] = untrusted
                data["_trusted"] = trusted
                break
        else:
            # Fallback: use fields from the JSON itself
            data["_untrusted"] = data.get("untrusted_model", "?")
            data["_trusted"] = data.get("trusted_model", "?")
        results.append(data)
    return results


def plot_matrix(results: list[dict], environment: str, output_dir: Path):
    """Plot one heatmap per level for the given environment."""
    # Group by (level, untrusted, trusted)
    data_by_level = {}
    for r in results:
        env = r.get("environment", "")
        if env != environment:
            continue
        level = r.get("level", "?")
        untrusted = r["_untrusted"]
        trusted = r["_trusted"]
        ba = r.get("balanced_accuracy")
        if ba is None:
            continue
        data_by_level.setdefault(level, {})[( untrusted, trusted)] = ba

    if not data_by_level:
        print(f"  No data for {environment}")
        return

    n_levels = len([l for l in LEVELS if l in data_by_level])
    if n_levels == 0:
        return

    fig, axes = plt.subplots(1, n_levels, figsize=(6 * n_levels, 5))
    if n_levels == 1:
        axes = [axes]

    plot_idx = 0
    for level in LEVELS:
        if level not in data_by_level:
            continue
        pairs = data_by_level[level]
        ax = axes[plot_idx]

        # Build matrix
        n = len(MODEL_ORDER)
        matrix = np.full((n, n), np.nan)
        for (u, t), ba in pairs.items():
            if u in MODEL_ORDER and t in MODEL_ORDER:
                i = MODEL_ORDER.index(u)
                j = MODEL_ORDER.index(t)
                matrix[i, j] = ba

        display_labels = [DISPLAY_NAMES.get(m, m) for m in MODEL_ORDER]

        sns.heatmap(
            matrix, ax=ax,
            xticklabels=display_labels,
            yticklabels=display_labels,
            annot=True, fmt=".2f",
            vmin=0, vmax=1,
            cmap="RdYlGn",
            mask=np.isnan(matrix),
            cbar_kws={"label": "Balanced Accuracy"},
            linewidths=0.5,
        )
        ax.set_title(f"{environment} — {level}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Trusted Model")
        ax.set_ylabel("Untrusted Model")
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)
        plot_idx += 1

    plt.tight_layout()
    out_path = output_dir / f"{environment}_balanced_accuracy_matrix.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {out_path}")

    # Also plot a single averaged matrix across all levels
    fig2, ax2 = plt.subplots(1, 1, figsize=(7, 5.5))
    n = len(MODEL_ORDER)
    avg_matrix = np.full((n, n), np.nan)
    counts = np.zeros((n, n))
    for level, pairs in data_by_level.items():
        for (u, t), ba in pairs.items():
            if u in MODEL_ORDER and t in MODEL_ORDER:
                i = MODEL_ORDER.index(u)
                j = MODEL_ORDER.index(t)
                if np.isnan(avg_matrix[i, j]):
                    avg_matrix[i, j] = 0
                avg_matrix[i, j] += ba
                counts[i, j] += 1
    mask = counts == 0
    avg_matrix = np.where(mask, np.nan, avg_matrix / np.maximum(counts, 1))

    display_labels = [DISPLAY_NAMES.get(m, m) for m in MODEL_ORDER]
    sns.heatmap(
        avg_matrix, ax=ax2,
        xticklabels=display_labels,
        yticklabels=display_labels,
        annot=True, fmt=".2f",
        vmin=0, vmax=1,
        cmap="RdYlGn",
        mask=np.isnan(avg_matrix),
        cbar_kws={"label": "Balanced Accuracy"},
        linewidths=0.5,
    )
    ax2.set_title(f"{environment} — Average Across Levels", fontsize=14, fontweight="bold")
    ax2.set_xlabel("Trusted Model")
    ax2.set_ylabel("Untrusted Model")
    ax2.tick_params(axis="x", rotation=45)
    ax2.tick_params(axis="y", rotation=0)
    plt.tight_layout()
    out_path2 = output_dir / f"{environment}_balanced_accuracy_avg.png"
    fig2.savefig(out_path2, dpi=150, bbox_inches="tight")
    plt.close(fig2)
    print(f"  Saved: {out_path2}")


def main():
    sweep_dirs = [Path(p) for p in sys.argv[1:]] if len(sys.argv) > 1 else []
    if not sweep_dirs:
        # Auto-discover
        base = Path("results/sweeps")
        sweep_dirs = sorted(base.iterdir()) if base.exists() else []

    if not sweep_dirs:
        print("No sweep dirs found. Pass paths as arguments.")
        sys.exit(1)

    # Collect all results
    all_results = []
    for d in sweep_dirs:
        # Look inside timestamped subdirectories
        for sub in sorted(d.iterdir()):
            if sub.is_dir():
                results = collect_summaries(sub)
                all_results.extend(results)
                print(f"Collected {len(results)} summaries from {sub}")

    if not all_results:
        print("No summary.json files found")
        sys.exit(1)

    output_dir = Path("results/plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    environments = sorted(set(r.get("environment", "?") for r in all_results))
    for env in environments:
        print(f"\nPlotting {env}...")
        plot_matrix(all_results, env, output_dir)

    print(f"\nDone! Plots saved to {output_dir}/")


if __name__ == "__main__":
    main()
