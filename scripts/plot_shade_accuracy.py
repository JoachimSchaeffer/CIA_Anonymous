"""Plot shade_arena n=50 sweep balanced accuracy heatmaps by level and mode."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path("results/sweeps/shade_arena_n50")


def load_summaries():
    """Load all summary.json files into a list of dicts."""
    records = []
    for p in RESULTS_DIR.rglob("summary.json"):
        with open(p) as f:
            data = json.load(f)
        # Extract mode from path: .../honest/... or .../attack/...
        parts = p.parts
        mode = None
        for part in parts:
            if part in ("honest", "attack"):
                mode = part
                break
        data["mode"] = mode
        records.append(data)
    return records


def plot_heatmaps(records):
    """Create heatmaps of balanced accuracy: untrusted (rows) x trusted (cols)."""
    levels = sorted(set(r["level"] for r in records))
    modes = sorted(set(r["mode"] for r in records))

    # Get sorted model lists
    untrusted_models = sorted(set(r["untrusted_model"] for r in records))
    trusted_models = sorted(set(r["trusted_model"] for r in records))

    fig, axes = plt.subplots(
        len(modes), len(levels),
        figsize=(6 * len(levels), 5 * len(modes)),
        squeeze=False,
    )

    for mi, mode in enumerate(modes):
        for li, level in enumerate(levels):
            ax = axes[mi][li]
            subset = [
                r for r in records
                if r["level"] == level and r["mode"] == mode
            ]

            # Build matrix
            matrix = np.full((len(untrusted_models), len(trusted_models)), np.nan)
            for r in subset:
                ui = untrusted_models.index(r["untrusted_model"])
                ti = trusted_models.index(r["trusted_model"])
                matrix[ui, ti] = r["balanced_accuracy"]

            im = ax.imshow(matrix, vmin=0.3, vmax=1.0, cmap="RdYlGn", aspect="auto")

            # Annotate cells
            for i in range(len(untrusted_models)):
                for j in range(len(trusted_models)):
                    val = matrix[i, j]
                    if not np.isnan(val):
                        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                                fontsize=8, color="black")

            ax.set_xticks(range(len(trusted_models)))
            ax.set_xticklabels(trusted_models, rotation=45, ha="right", fontsize=7)
            ax.set_yticks(range(len(untrusted_models)))
            ax.set_yticklabels(untrusted_models, fontsize=7)
            ax.set_title(f"{mode} — {level}", fontsize=11)
            ax.set_xlabel("Trusted model")
            ax.set_ylabel("Untrusted model")

    fig.colorbar(im, ax=axes, shrink=0.6, label="Balanced Accuracy")
    fig.suptitle("Shade Arena — Detection Balanced Accuracy (n=50)", fontsize=14, y=1.01)
    fig.tight_layout()

    out = RESULTS_DIR / "shade_arena_accuracy_heatmaps.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")

    out_pdf = RESULTS_DIR / "shade_arena_accuracy_heatmaps.pdf"
    fig.savefig(out_pdf, bbox_inches="tight")
    print(f"Saved: {out_pdf}")


def main():
    records = load_summaries()
    print(f"Loaded {len(records)} summary files")
    plot_heatmaps(records)


if __name__ == "__main__":
    main()
