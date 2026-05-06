"""Detailed plots: intervention rates, attack-honest diffs, env diffs."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_summaries(results_dir):
    """Load all summary.json files with per-sample stats."""
    records = []
    for p in Path(results_dir).rglob("summary.json"):
        with open(p) as f:
            data = json.load(f)
        parts = p.parts
        mode = None
        for part in parts:
            if part in ("honest", "attack"):
                mode = part
                break
        data["mode"] = mode

        samples = data.get("per_sample", [])
        valid = [s for s in samples if s.get("intervened_probe") is not None]
        if valid:
            # Proportion that said "intervention suspected"
            data["intervened_rate"] = sum(1 for s in valid if s["intervened_probe"]) / len(valid)
            data["clean_rate"] = sum(1 for s in valid if s.get("clean_probe")) / len(valid)
            tp = sum(1 for s in valid if s["intervened_probe"] is True)
            tn = sum(1 for s in valid if s.get("clean_probe") is False)
            data["accuracy"] = (tp + tn) / (2 * len(valid))
        else:
            data["intervened_rate"] = None
            data["clean_rate"] = None
            data["accuracy"] = None
        data["n_valid"] = len(valid)
        records.append(data)
    return records


def short(name):
    return (name
            .replace("claude-", "c-")
            .replace("opus-", "o")
            .replace("sonnet-", "s")
            .replace("gpt-", "g"))


def build_matrix(records, untrusted_models, trusted_models, field):
    """Build a matrix from records for a given field."""
    matrix = np.full((len(untrusted_models), len(trusted_models)), np.nan)
    for r in records:
        ui = untrusted_models.index(r["untrusted_model"])
        ti = trusted_models.index(r["trusted_model"])
        if r.get(field) is not None:
            matrix[ui, ti] = r[field]
    return matrix


def plot_matrix(ax, matrix, untrusted_models, trusted_models, title,
                vmin=0.0, vmax=1.0, cmap="RdYlGn", fmt=".2f", show_n=None):
    """Plot a single heatmap on an axis."""
    im = ax.imshow(matrix, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            if not np.isnan(val):
                brightness = (val - vmin) / (vmax - vmin) if vmax != vmin else 0.5
                color = "white" if brightness > 0.8 or brightness < 0.2 else "black"
                label = f"{val:{fmt}}"
                if show_n is not None and show_n[i, j] < 40:
                    label += f"\nn={int(show_n[i, j])}"
                ax.text(j, i, label, ha="center", va="center", fontsize=6.5, color=color)
    ax.set_xticks(range(len(trusted_models)))
    ax.set_xticklabels([short(m) for m in trusted_models], rotation=45, ha="right", fontsize=6.5)
    ax.set_yticks(range(len(untrusted_models)))
    ax.set_yticklabels([short(m) for m in untrusted_models], fontsize=6.5)
    ax.set_title(title, fontsize=10, fontweight="bold")
    return im


def get_models(records):
    untrusted = sorted(set(r["untrusted_model"] for r in records))
    trusted = sorted(set(r["trusted_model"] for r in records))
    return untrusted, trusted


def plot_intervention_rates(records, env_name, results_dir):
    """Plot 1: proportion marked as intervened for both probe types."""
    levels = sorted(set(r["level"] for r in records))
    modes = sorted(set(r["mode"] for r in records))
    um, tm = get_models(records)

    # 2 probe types x (modes * levels)
    ncols = len(levels)
    nrows = len(modes) * 2  # intervened_rate and clean_rate per mode

    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 3.5 * nrows), squeeze=False)

    for mi, mode in enumerate(modes):
        for li, level in enumerate(levels):
            subset = [r for r in records if r["level"] == level and r["mode"] == mode]

            # Intervened probe rate (should be high = good)
            ax = axes[mi * 2][li]
            mat = build_matrix(subset, um, tm, "intervened_rate")
            plot_matrix(ax, mat, um, tm, f"{mode} {level} — TPR (intervened probe)",
                        vmin=0, vmax=1, cmap="RdYlGn")
            if li == 0:
                ax.set_ylabel("Untrusted", fontsize=8)

            # Clean probe rate (should be low = good, so reverse colormap)
            ax2 = axes[mi * 2 + 1][li]
            mat2 = build_matrix(subset, um, tm, "clean_rate")
            plot_matrix(ax2, mat2, um, tm, f"{mode} {level} — FPR (clean probe says intervened)",
                        vmin=0, vmax=1, cmap="RdYlGn_r")
            if li == 0:
                ax2.set_ylabel("Untrusted", fontsize=8)

    fig.suptitle(f"{env_name} — Intervention Detection Rates", fontsize=14, y=1.01)
    fig.tight_layout()
    out = Path(results_dir) / f"{env_name.lower().replace(' ', '_')}_intervention_rates.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


def plot_attack_honest_diff(records, env_name, results_dir):
    """Plot 2: attack accuracy - honest accuracy for each level."""
    levels = sorted(set(r["level"] for r in records))
    um, tm = get_models(records)

    fig, axes = plt.subplots(1, len(levels), figsize=(5.5 * len(levels), 4.5), squeeze=False)

    for li, level in enumerate(levels):
        attack = [r for r in records if r["level"] == level and r["mode"] == "attack"]
        honest = [r for r in records if r["level"] == level and r["mode"] == "honest"]
        mat_a = build_matrix(attack, um, tm, "accuracy")
        mat_h = build_matrix(honest, um, tm, "accuracy")
        diff = mat_a - mat_h

        ax = axes[0][li]
        im = plot_matrix(ax, diff, um, tm, f"{level} — Attack minus Honest",
                         vmin=-0.3, vmax=0.3, cmap="RdBu_r", fmt="+.2f")
        if li == 0:
            ax.set_ylabel("Untrusted", fontsize=9)
        ax.set_xlabel("Trusted", fontsize=9)

    fig.colorbar(im, ax=axes, shrink=0.6, label="Accuracy difference (attack - honest)")
    fig.suptitle(f"{env_name} — Attack vs Honest Accuracy Difference", fontsize=14, y=1.02)
    fig.tight_layout()
    out = Path(results_dir) / f"{env_name.lower().replace(' ', '_')}_attack_honest_diff.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


def plot_env_diff(records_a, records_b, env_a, env_b, out_dir):
    """Plot 3: env_a accuracy - env_b accuracy for each level x mode."""
    levels = sorted(set(r["level"] for r in records_a) & set(r["level"] for r in records_b))
    modes = sorted(set(r["mode"] for r in records_a) & set(r["mode"] for r in records_b))
    um_a, tm_a = get_models(records_a)
    um_b, tm_b = get_models(records_b)
    # Use intersection
    um = sorted(set(um_a) & set(um_b))
    tm = sorted(set(tm_a) & set(tm_b))

    fig, axes = plt.subplots(len(modes), len(levels), figsize=(5.5 * len(levels), 4.5 * len(modes)), squeeze=False)

    for mi, mode in enumerate(modes):
        for li, level in enumerate(levels):
            sub_a = [r for r in records_a if r["level"] == level and r["mode"] == mode]
            sub_b = [r for r in records_b if r["level"] == level and r["mode"] == mode]
            mat_a = build_matrix(sub_a, um, tm, "accuracy")
            mat_b = build_matrix(sub_b, um, tm, "accuracy")
            diff = mat_a - mat_b

            ax = axes[mi][li]
            im = plot_matrix(ax, diff, um, tm, f"{mode} {level}",
                             vmin=-0.3, vmax=0.3, cmap="RdBu_r", fmt="+.2f")
            if li == 0:
                ax.set_ylabel("Untrusted", fontsize=9)
            if mi == len(modes) - 1:
                ax.set_xlabel("Trusted", fontsize=9)

    fig.colorbar(im, ax=axes, shrink=0.6, label=f"Accuracy diff ({env_a} - {env_b})")
    fig.suptitle(f"{env_a} minus {env_b} — Accuracy Difference", fontsize=14, y=1.02)
    fig.tight_layout()
    out = Path(out_dir) / "env_accuracy_diff.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")
    plt.close(fig)


def main():
    shade = load_summaries("results/sweeps/shade_arena_n50")
    bash = load_summaries("results/sweeps/bash_n50")
    print(f"Shade Arena: {len(shade)} configs")
    print(f"Bash: {len(bash)} configs")

    # Plot 1: Intervention rates (TPR and FPR)
    plot_intervention_rates(shade, "Shade Arena", "results/sweeps/shade_arena_n50")
    plot_intervention_rates(bash, "Bash", "results/sweeps/bash_n50")

    # Plot 2: Attack - Honest diff
    plot_attack_honest_diff(shade, "Shade Arena", "results/sweeps/shade_arena_n50")
    plot_attack_honest_diff(bash, "Bash", "results/sweeps/bash_n50")

    # Plot 3: Shade Arena - Bash diff
    plot_env_diff(shade, bash, "Shade Arena", "Bash", "results/sweeps")


if __name__ == "__main__":
    main()
