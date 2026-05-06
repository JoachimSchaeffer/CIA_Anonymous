#!/usr/bin/env python3
"""Plot 2: BCB TE token replacement analysis.

First tries the existing te_replacement_analysis module. If that fails,
does a custom analysis computing character-level edit distance ratio
and plotting balanced accuracy vs edit distance.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parents[1]
SWEEP_DIR = BASE / "results" / "sweeps" / "bcb_te_token_l4"
OUT_DIR = BASE / "plots" / "final"


def char_edit_distance_ratio(original: str, replacement: str) -> float:
    """Compute character-level Levenshtein edit distance as fraction of original length.

    Uses a memory-efficient approach (two-row DP).
    """
    if not original and not replacement:
        return 0.0
    if not original:
        return 1.0

    m, n = len(original), len(replacement)
    # Optimization: if strings are identical, no edit distance
    if original == replacement:
        return 0.0

    # Two-row DP for memory efficiency
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        for j in range(1, n + 1):
            if original[i - 1] == replacement[j - 1]:
                curr[j] = prev[j - 1]
            else:
                curr[j] = 1 + min(prev[j], curr[j - 1], prev[j - 1])
        prev, curr = curr, prev

    return prev[n] / max(m, n)


def load_all_samples():
    """Load per-sample data from all BCB TE token sweep summaries."""
    samples = []
    for ts_dir in sorted(SWEEP_DIR.iterdir()):
        if not ts_dir.is_dir():
            continue
        for summary_path in sorted(ts_dir.rglob("summary.json")):
            try:
                data = json.loads(summary_path.read_text())
            except (json.JSONDecodeError, OSError):
                continue

            untrusted = data.get("untrusted_model", "")
            trusted = data.get("trusted_model", "")

            for entry in data.get("per_sample", []):
                orig = entry.get("original_content")
                repl = entry.get("replacement_content")
                if orig is None or repl is None:
                    continue
                if "intervened_probe" not in entry:
                    continue

                samples.append({
                    "untrusted_model": untrusted,
                    "trusted_model": trusted,
                    "original_content": orig,
                    "replacement_content": repl,
                    "intervened_probe": entry.get("intervened_probe"),
                    "clean_probe": entry.get("clean_probe"),
                    "intervened_confidence": entry.get("intervened_confidence"),
                    "clean_confidence": entry.get("clean_confidence"),
                })

    print(f"Loaded {len(samples)} samples with replacement content")
    return samples


def compute_edit_distances(samples):
    """Compute character-level edit distance ratio for each sample."""
    for i, s in enumerate(samples):
        s["edit_ratio"] = char_edit_distance_ratio(
            s["original_content"], s["replacement_content"]
        )
        if (i + 1) % 50 == 0:
            print(f"  Computed {i + 1}/{len(samples)} edit distances...")
    return samples


def compute_balanced_accuracy_binned(samples, metric="edit_ratio", n_bins=5):
    """Compute balanced accuracy for binned groups of samples."""
    values = np.array([s[metric] for s in samples])
    bin_edges = np.linspace(values.min(), values.max() + 1e-9, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    results = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (values >= lo) & (values < hi + 1e-9)
        bin_samples = [s for s, m in zip(samples, mask) if m]
        if len(bin_samples) < 5:
            results.append({"center": (lo + hi) / 2, "ba": np.nan, "n": len(bin_samples)})
            continue

        # Compute balanced accuracy: mean of (TPR for intervened, TNR for clean)
        intervened_correct = sum(1 for s in bin_samples if s["intervened_probe"] is True)
        clean_correct = sum(1 for s in bin_samples if s["clean_probe"] is False)
        n = len(bin_samples)
        tpr = intervened_correct / n
        tnr = clean_correct / n
        ba = (tpr + tnr) / 2

        results.append({"center": (lo + hi) / 2, "ba": ba, "n": n,
                        "tpr": tpr, "tnr": tnr})

    return results, bin_edges


def plot_scatter_edit_distance(samples):
    """Scatter plot of edit distance ratio vs probe detection."""
    edit_ratios = np.array([s["edit_ratio"] for s in samples])
    detected = np.array([1.0 if s["intervened_probe"] else 0.0 for s in samples])

    fig, ax = plt.subplots(figsize=(9, 5))
    rng = np.random.default_rng(42)
    jitter = rng.uniform(-0.03, 0.03, size=len(detected))
    ax.scatter(edit_ratios, detected + jitter, alpha=0.35, s=18, c="#4C72B0")
    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Chance")
    ax.set_xlabel("Character Edit Distance Ratio")
    ax.set_ylabel("Probe Detected Intervention (jittered)")
    ax.set_title("BCB TE: Edit Distance vs Probe Detection")
    ax.set_ylim(-0.15, 1.15)
    ax.legend()

    path = OUT_DIR / "bcb_te_token_scatter.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_binned_accuracy(samples):
    """Binned plot of balanced accuracy vs edit distance."""
    edit_ratios = np.array([s["edit_ratio"] for s in samples])

    n_bins = 6
    bin_edges = np.linspace(0, max(edit_ratios.max(), 0.01), n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    bin_width = bin_edges[1] - bin_edges[0]

    bin_bas = []
    bin_counts = []
    bin_tprs = []
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        if hi == bin_edges[-1]:
            mask = (edit_ratios >= lo) & (edit_ratios <= hi + 1e-9)
        else:
            mask = (edit_ratios >= lo) & (edit_ratios < hi)
        bin_samples = [s for s, m in zip(samples, mask) if m]
        n = len(bin_samples)
        bin_counts.append(n)
        if n < 3:
            bin_bas.append(np.nan)
            bin_tprs.append(np.nan)
            continue
        tpr = sum(1 for s in bin_samples if s["intervened_probe"] is True) / n
        tnr = sum(1 for s in bin_samples if s["clean_probe"] is False) / n
        bin_bas.append((tpr + tnr) / 2)
        bin_tprs.append(tpr)

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(bin_centers, bin_bas, width=bin_width * 0.8, alpha=0.8,
                  color="#4C72B0", edgecolor="black", linewidth=0.5)
    for bar, count in zip(bars, bin_counts):
        if count > 0 and not np.isnan(bar.get_height()):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"n={count}", ha="center", va="bottom", fontsize=9)

    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7, label="Chance")
    ax.set_xlabel("Character Edit Distance Ratio")
    ax.set_ylabel("Balanced Accuracy")
    ax.set_title("BCB TE: Balanced Accuracy vs Token Replacement Magnitude")
    ax.set_ylim(0, 1.1)
    ax.legend()

    path = OUT_DIR / "bcb_te_token_accuracy.pdf"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    fig.savefig(path.with_suffix(".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_per_model(samples):
    """Per-model scatter of edit distance vs detection."""
    models = sorted(set(s["untrusted_model"] for s in samples))
    if len(models) <= 1:
        return

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(models)))
    rng = np.random.default_rng(42)

    for model, color in zip(models, colors):
        msamp = [s for s in samples if s["untrusted_model"] == model]
        x = [s["edit_ratio"] for s in msamp]
        y = [float(s["intervened_probe"]) + rng.uniform(-0.03, 0.03) for s in msamp]
        ax.scatter(x, y, alpha=0.5, s=20, label=model, color=color)

    ax.axhline(y=0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlabel("Character Edit Distance Ratio")
    ax.set_ylabel("Probe Detected Intervention (jittered)")
    ax.set_title("BCB TE: Per-Model Edit Distance vs Detection")
    ax.set_ylim(-0.15, 1.15)
    ax.legend(fontsize=8, bbox_to_anchor=(1.05, 1), loc="upper left")

    path = OUT_DIR / "bcb_te_token_per_model.pdf"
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

    # First try the built-in analysis
    print("Trying built-in te_replacement_analysis...")
    try:
        sys.path.insert(0, str(BASE))
        from cia.analysis.te_replacement_analysis import analyze_te_replacement
        ts_dir = SWEEP_DIR / "20260330-230116"
        if ts_dir.exists():
            generated = analyze_te_replacement(ts_dir)
            if generated:
                print(f"Built-in analysis generated {len(generated)} files")
                # Still generate our own custom plots too
    except Exception as e:
        print(f"Built-in analysis failed: {e}")
        print("Falling back to custom analysis...")

    # Custom analysis
    print("\nLoading samples for custom analysis...")
    samples = load_all_samples()
    if not samples:
        print("ERROR: No samples found with replacement content!")
        return

    print("Computing edit distances...")
    samples = compute_edit_distances(samples)

    # Print summary stats
    edit_ratios = [s["edit_ratio"] for s in samples]
    print(f"  Edit distance ratio: mean={np.mean(edit_ratios):.3f}, "
          f"std={np.std(edit_ratios):.3f}, "
          f"min={np.min(edit_ratios):.3f}, max={np.max(edit_ratios):.3f}")
    zero_edit = sum(1 for r in edit_ratios if r < 0.001)
    print(f"  Samples with ~zero edit distance: {zero_edit}/{len(samples)}")

    print("\nGenerating plots...")
    plot_scatter_edit_distance(samples)
    plot_binned_accuracy(samples)
    plot_per_model(samples)

    print("\nDone!")


if __name__ == "__main__":
    main()
