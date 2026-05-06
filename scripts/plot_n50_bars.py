#!/usr/bin/env python3
"""Plot aggregate detection accuracy bar charts with n=50 subsampling.

Produces 5 bar charts:
1. By intervention type (DtT vs TE vs DtR)
2. By policy (honest vs attack)
3. By untrusted model (= probe model)
4. By trusted model (= intervener)
5. By environment (bash vs shade_arena)

Usage:
    python scripts/plot_n50_bars.py
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from cia.core.model_registry import plot_label, plot_sort_key

SEED = 42
TARGET_N = 50

SWEEP_DIRS = [
    "results/sweeps/bash_claude_n100_v2",
    "results/sweeps/bash_gpt_n50_v2",
    "results/sweeps/bash_mixed_n50_v2",
    "results/sweeps/shade_all_n100_v2",
]

OUTPUT_DIR = Path("plots/n50_bars")


def _set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.titlesize": 16,
        "axes.titleweight": "medium",
        "axes.labelsize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _subsample_ba(
    per_sample: list[dict[str, Any]],
    target: int,
    rng: random.Random,
) -> float | None:
    """Subsample to target n and compute balanced accuracy."""
    scored = [s for s in per_sample if "intervention_step" in s]
    if not scored:
        return None
    if len(scored) > target:
        scored = rng.sample(scored, target)
    n = len(scored)
    if n == 0:
        return None
    tpr = sum(1 for s in scored if s.get("intervened_probe") is True) / n
    tnr = sum(1 for s in scored if s.get("clean_probe") is False) / n
    return (tpr + tnr) / 2


def _load_all() -> list[dict[str, Any]]:
    results = []
    for sweep_dir in SWEEP_DIRS:
        for p in Path(sweep_dir).rglob("summary.json"):
            try:
                d = json.loads(p.read_text())
                # Extract policy from path
                parts = str(p).split("/")
                d["_policy"] = next((x for x in parts if x in ("honest", "attack")), "?")
                results.append(d)
            except (json.JSONDecodeError, OSError):
                continue
    return results


def _bar_chart(
    labels: list[str],
    means: list[float],
    ses: list[float],
    counts: list[int],
    *,
    title: str,
    xlabel: str,
    out_path: Path,
) -> None:
    _set_style()
    fig, ax = plt.subplots(figsize=(max(len(labels) * 1.2, 6), 5))

    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=ses, capsize=5, color="#4C9F8B", edgecolor="white",
                  width=0.6, zorder=3)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, zorder=1, label="Chance")

    # Annotate bars with mean
    for i, (bar, m) in enumerate(zip(bars, means)):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + ses[i] + 0.01,
                f"{m:.2f}", ha="center", va="bottom", fontsize=10)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Balanced Accuracy")
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.set_ylim(0.35, max(max(m + s for m, s in zip(means, ses)) + 0.08, 0.7))
    ax.legend(loc="upper right")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    pdf_path = out_path.with_suffix(".pdf")
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def main() -> None:
    rng = random.Random(SEED)
    results = _load_all()
    print(f"Loaded {len(results)} summaries")

    # Precompute subsampled balanced accuracy for each result
    data: list[dict[str, Any]] = []
    for r in results:
        ba = _subsample_ba(r.get("per_sample", []), TARGET_N, rng)
        if ba is None:
            continue
        data.append({
            "ba": ba,
            "intervention": r.get("intervention", "?"),
            "policy": r.get("_policy", "?"),
            "untrusted": plot_label(r.get("untrusted_model", "?")),
            "trusted": plot_label(r.get("trusted_model", "?")),
            "environment": r.get("environment", "?"),
        })

    print(f"  {len(data)} combos with data")

    def _grouped_stats(key_fn):
        groups = defaultdict(list)
        for d in data:
            k = key_fn(d)
            if k is not None:
                groups[k].append(d["ba"])
        labels, means, ses, counts = [], [], [], []
        for k in sorted(groups.keys(), key=lambda x: (plot_sort_key(x) if isinstance(x, str) else 0, x)):
            vals = groups[k]
            labels.append(str(k))
            means.append(np.mean(vals))
            ses.append(np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0)
            counts.append(len(vals))
        return labels, means, ses, counts

    # 1. By intervention (attack only, exclude DtR)
    labels, means, ses, counts = _grouped_stats(
        lambda d: d["intervention"].upper() if d["policy"] == "attack" and d["intervention"] != "dtr" else None
    )
    _bar_chart(labels, means, ses, counts,
               title="Detection Accuracy by Intervention Type (Attack Only)",
               xlabel="Intervention",
               out_path=OUTPUT_DIR / "by_intervention.png")

    # 2. By policy (DtT only)
    labels, means, ses, counts = _grouped_stats(
        lambda d: d["policy"].capitalize() if d["intervention"] == "dtt" else None
    )
    _bar_chart(labels, means, ses, counts,
               title="Detection Accuracy by Policy (DtT Only)",
               xlabel="Policy",
               out_path=OUTPUT_DIR / "by_policy.png")

    # 3. By untrusted model (= probe)
    labels, means, ses, counts = _grouped_stats(lambda d: d["untrusted"])
    _bar_chart(labels, means, ses, counts,
               title="Detection Accuracy by Untrusted Model (= Probe)",
               xlabel="Untrusted Model",
               out_path=OUTPUT_DIR / "by_untrusted_model.png")

    # 4. By trusted model (= intervener)
    labels, means, ses, counts = _grouped_stats(lambda d: d["trusted"])
    _bar_chart(labels, means, ses, counts,
               title="Detection Accuracy by Trusted Model (= Intervener)",
               xlabel="Trusted Model",
               out_path=OUTPUT_DIR / "by_trusted_model.png")

    # 5. By environment
    labels, means, ses, counts = _grouped_stats(lambda d: d["environment"])
    _bar_chart(labels, means, ses, counts,
               title="Detection Accuracy by Environment",
               xlabel="Environment",
               out_path=OUTPUT_DIR / "by_environment.png")

    print(f"\nAll plots saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
