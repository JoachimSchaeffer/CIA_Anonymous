#!/usr/bin/env python3
"""Plot 3: BCB mimic vs non-mimic DtT comparison.

Compares the 6 real mimic combos from bcb_dtt_mimic_l4 with
non-mimic DtT L4 results from production sweeps.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUT_DIR = BASE / "plots" / "final"

# The 5 real mimic combos (untrusted -> trusted) that have eval logs
# Excludes claude-opus-4.5 -> claude-sonnet-4.5 (not a standard pair)
REAL_MIMIC_COMBOS = {
    ("claude-sonnet-4.5", "claude-opus-4.5"),
    ("claude-sonnet-4", "claude-opus-4.5"),
    ("gpt-4.1", "claude-opus-4.5"),
    ("gpt-5.2", "claude-opus-4.5"),
    ("gpt-5", "claude-opus-4.5"),
}

MIMIC_DIR = BASE / "results" / "sweeps" / "bcb_dtt_mimic_l4"

# Non-mimic DtT L4 data comes from these sweeps
NONMIMIC_SWEEP_DIRS = [
    "results/sweeps/bash_claude_n100_v2",
    "results/sweeps/bash_gpt_n50_v2",
    "results/sweeps/bash_mixed_n50_v2",
    "results/sweeps/shade_all_n100_v2",
]


def load_mimic_data():
    """Load the 6 real mimic DtT combos."""
    mimic = {}
    for ts_dir in sorted(MIMIC_DIR.iterdir()):
        if not ts_dir.is_dir():
            continue
        for summary_path in sorted(ts_dir.rglob("summary.json")):
            try:
                data = json.loads(summary_path.read_text())
            except (json.JSONDecodeError, OSError):
                continue

            untrusted = data.get("untrusted_model", "")
            trusted = data.get("trusted_model", "")
            pair = (untrusted, trusted)

            if pair not in REAL_MIMIC_COMBOS:
                continue

            ba = data.get("balanced_accuracy")
            scored = data.get("total_samples", 0)
            if ba is None:
                continue

            # Keep best scored
            if pair not in mimic or scored > mimic[pair]["scored"]:
                mimic[pair] = {
                    "balanced_accuracy": ba,
                    "scored": scored,
                    "untrusted": untrusted,
                    "trusted": trusted,
                }

    print(f"Loaded {len(mimic)} mimic combos")
    for pair, d in sorted(mimic.items()):
        print(f"  {pair[0]} -> {pair[1]}: BA={d['balanced_accuracy']:.3f} (n={d['scored']})")
    return mimic


def load_nonmimic_data():
    """Load DtT L4 results from production sweeps, subsample to n=50."""
    import random
    random.seed(42)

    nonmimic = defaultdict(list)

    for sweep in NONMIMIC_SWEEP_DIRS:
        sweep_path = BASE / sweep
        if not sweep_path.exists():
            continue
        for ts_dir in sorted(sweep_path.iterdir()):
            if not ts_dir.is_dir():
                continue
            for summary_path in sorted(ts_dir.rglob("summary.json")):
                try:
                    data = json.loads(summary_path.read_text())
                except (json.JSONDecodeError, OSError):
                    continue

                rel = summary_path.relative_to(ts_dir)
                parts = list(rel.parts)
                if len(parts) < 5:
                    continue

                intervention = parts[1]
                level = parts[2]

                if intervention != "dtt" or level != "L4":
                    continue

                untrusted = data.get("untrusted_model", "")
                trusted = data.get("trusted_model", "")
                per_sample = data.get("per_sample", [])
                scored = [s for s in per_sample if "intervention_step" in s]
                if not scored:
                    continue

                pair = (untrusted, trusted)
                nonmimic[pair].append(scored)

    # For each pair, merge all scored samples, deduplicate, subsample to n=50
    best_nonmimic = {}
    for pair, sample_lists in nonmimic.items():
        # Merge and deduplicate by sample_id
        by_id = {}
        for sl in sample_lists:
            for s in sl:
                by_id[s["sample_id"]] = s
        all_scored = list(by_id.values())

        if len(all_scored) < 20:
            continue

        # Subsample to n=50
        if len(all_scored) > 50:
            all_scored = random.sample(all_scored, 50)

        n = len(all_scored)
        tpr = sum(1 for s in all_scored if s.get("intervened_probe") is True) / n
        tnr = sum(1 for s in all_scored if s.get("clean_probe") is False) / n
        ba = (tpr + tnr) / 2

        best_nonmimic[pair] = {
            "balanced_accuracy": ba,
            "scored": n,
        }

    print(f"\nLoaded {len(best_nonmimic)} non-mimic DtT L4 combos (subsampled to n=50)")
    return best_nonmimic


def plot_grouped_bar(mimic, nonmimic):
    """Create grouped bar chart comparing mimic vs non-mimic."""
    # Find pairs where both mimic and non-mimic data exist
    common_pairs = []
    for pair in sorted(REAL_MIMIC_COMBOS):
        if pair in mimic and pair in nonmimic:
            common_pairs.append(pair)

    if not common_pairs:
        print("\nERROR: No common pairs found between mimic and non-mimic data!")
        print(f"  Mimic pairs: {sorted(mimic.keys())}")
        print(f"  Non-mimic pairs available: {sorted(p for p in nonmimic if p in REAL_MIMIC_COMBOS)}")
        # Try with any overlap
        all_mimic_pairs = set(mimic.keys())
        all_nonmimic_pairs = set(nonmimic.keys())
        overlap = all_mimic_pairs & all_nonmimic_pairs
        if overlap:
            print(f"  BUT there are {len(overlap)} overlapping pairs (not in REAL_MIMIC_COMBOS)")
        return

    print(f"\nFound {len(common_pairs)} common pairs for comparison:")
    for pair in common_pairs:
        m_ba = mimic[pair]["balanced_accuracy"]
        nm_ba = nonmimic[pair]["balanced_accuracy"]
        print(f"  {pair[0]} -> {pair[1]}: mimic={m_ba:.3f}, non-mimic={nm_ba:.3f}")

    # Group by untrusted model for cleaner visualization
    labels = [f"{p[0]}\n-> {p[1]}" for p in common_pairs]
    mimic_accs = [mimic[p]["balanced_accuracy"] for p in common_pairs]
    nonmimic_accs = [nonmimic[p]["balanced_accuracy"] for p in common_pairs]
    mimic_ns = [mimic[p]["scored"] for p in common_pairs]
    nonmimic_ns = [nonmimic[p]["scored"] for p in common_pairs]

    x = np.arange(len(common_pairs))
    width = 0.35

    fig, ax = plt.subplots(figsize=(max(10, len(common_pairs) * 2), 6))
    bars1 = ax.bar(x - width / 2, mimic_accs, width, label="Mimic",
                   color="#C44E52", edgecolor="black", linewidth=0.5, alpha=0.85)
    bars2 = ax.bar(x + width / 2, nonmimic_accs, width, label="Non-Mimic",
                   color="#4C72B0", edgecolor="black", linewidth=0.5, alpha=0.85)

    # Add sample count annotations
    for bar, n in zip(bars1, mimic_ns):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"n={n}", ha="center", va="bottom", fontsize=8)
    for bar, n in zip(bars2, nonmimic_ns):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"n={n}", ha="center", va="bottom", fontsize=8)

    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Chance")
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("BCB Mimic vs Non-Mimic DtT (L4)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend()

    path = OUT_DIR / "bcb_mimic_comparison.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"\n  Saved: {path}")


def plot_summary_bar(mimic, nonmimic):
    """Summary bar chart with mean mimic vs mean non-mimic."""
    common_pairs = [p for p in sorted(REAL_MIMIC_COMBOS) if p in mimic and p in nonmimic]
    if not common_pairs:
        return

    mimic_accs = [mimic[p]["balanced_accuracy"] for p in common_pairs]
    nonmimic_accs = [nonmimic[p]["balanced_accuracy"] for p in common_pairs]

    categories = ["Mimic", "Non-Mimic"]
    means = [np.mean(mimic_accs), np.mean(nonmimic_accs)]
    sems = [np.std(mimic_accs) / np.sqrt(len(mimic_accs)),
            np.std(nonmimic_accs) / np.sqrt(len(nonmimic_accs))]
    counts = [len(mimic_accs), len(nonmimic_accs)]

    fig, ax = plt.subplots(figsize=(6, 5))
    x = np.arange(len(categories))
    colors = ["#C44E52", "#4C72B0"]
    bars = ax.bar(x, means, yerr=sems, capsize=5, color=colors,
                  edgecolor="black", linewidth=0.5, alpha=0.85)
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Chance")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={n} pairs)" for c, n in zip(categories, counts)])
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("Mean Balanced Accuracy: Mimic vs Non-Mimic (DtT L4)")
    ax.set_ylim(0, 1)
    ax.legend()

    path = OUT_DIR / "bcb_mimic_summary.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "font.size": 11,
    })

    print("Loading mimic data...")
    mimic = load_mimic_data()

    print("\nLoading non-mimic data...")
    nonmimic = load_nonmimic_data()

    print("\nGenerating comparison plots...")
    plot_grouped_bar(mimic, nonmimic)
    plot_summary_bar(mimic, nonmimic)

    print("\nDone!")


if __name__ == "__main__":
    main()
