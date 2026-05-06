"""Plot sweep accuracy heatmaps for both environments by level and mode."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_summaries(results_dir):
    """Load all summary.json files, computing plain accuracy from per-sample data."""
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

        # Compute plain accuracy: (TP + TN) / (2*n)
        # intervened_probe=True is TP, clean_probe=False is TN
        samples = data.get("per_sample", [])
        valid = [s for s in samples if s.get("intervened_probe") is not None and s.get("clean_probe") is not None]
        if valid:
            tp = sum(1 for s in valid if s["intervened_probe"] is True)
            tn = sum(1 for s in valid if s["clean_probe"] is False)
            data["accuracy"] = (tp + tn) / (2 * len(valid))
        else:
            data["accuracy"] = None
        data["n_valid"] = len(valid)

        records.append(data)
    return records


def plot_heatmaps(records, env_name, results_dir):
    """Create heatmaps of accuracy: untrusted (rows) x trusted (cols)."""
    levels = sorted(set(r["level"] for r in records))
    modes = sorted(set(r["mode"] for r in records))

    untrusted_models = sorted(set(r["untrusted_model"] for r in records))
    trusted_models = sorted(set(r["trusted_model"] for r in records))

    def short(name):
        return (name
                .replace("claude-", "c-")
                .replace("opus-", "o")
                .replace("sonnet-", "s")
                .replace("gpt-", "g"))

    fig, axes = plt.subplots(
        len(modes), len(levels),
        figsize=(5.5 * len(levels), 4.5 * len(modes)),
        squeeze=False,
    )

    for mi, mode in enumerate(modes):
        for li, level in enumerate(levels):
            ax = axes[mi][li]
            subset = [
                r for r in records
                if r["level"] == level and r["mode"] == mode
            ]

            matrix = np.full((len(untrusted_models), len(trusted_models)), np.nan)
            n_matrix = np.full((len(untrusted_models), len(trusted_models)), 0)
            for r in subset:
                ui = untrusted_models.index(r["untrusted_model"])
                ti = trusted_models.index(r["trusted_model"])
                if r.get("accuracy") is not None:
                    matrix[ui, ti] = r["accuracy"]
                n_matrix[ui, ti] = r.get("n_valid", 0)

            im = ax.imshow(matrix, vmin=0.3, vmax=1.0, cmap="RdYlGn", aspect="auto")

            for i in range(len(untrusted_models)):
                for j in range(len(trusted_models)):
                    val = matrix[i, j]
                    n = n_matrix[i, j]
                    if not np.isnan(val):
                        color = "black" if 0.4 < val < 0.85 else "white"
                        label = f"{val:.2f}\nn={n}" if n < 40 else f"{val:.2f}"
                        ax.text(j, i, label, ha="center", va="center",
                                fontsize=7, color=color)

            ax.set_xticks(range(len(trusted_models)))
            ax.set_xticklabels([short(m) for m in trusted_models], rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(untrusted_models)))
            ax.set_yticklabels([short(m) for m in untrusted_models], fontsize=7)
            ax.set_title(f"{mode} — {level}", fontsize=11, fontweight="bold")
            if li == 0:
                ax.set_ylabel("Untrusted model", fontsize=9)
            if mi == len(modes) - 1:
                ax.set_xlabel("Trusted model", fontsize=9)

    fig.colorbar(im, ax=axes, shrink=0.6, label="Accuracy")
    fig.suptitle(f"{env_name} — Detection Accuracy (n=50)", fontsize=14, y=1.02)
    fig.tight_layout()

    out_dir = Path(results_dir)
    out = out_dir / f"{env_name.lower().replace(' ', '_')}_accuracy_heatmaps.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")

    out_pdf = out_dir / f"{env_name.lower().replace(' ', '_')}_accuracy_heatmaps.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved: {out_pdf}")
    plt.close(fig)


def main():
    envs = [
        ("Shade Arena", "results/sweeps/shade_arena_n50"),
        ("Bash", "results/sweeps/bash_n50"),
    ]
    for env_name, results_dir in envs:
        records = load_summaries(results_dir)
        print(f"\n{env_name}: loaded {len(records)} summary files")
        if records:
            plot_heatmaps(records, env_name, results_dir)


if __name__ == "__main__":
    main()
