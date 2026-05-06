#!/usr/bin/env python3
"""Plot balanced accuracy heatmaps with n=50 subsampling.

Reads results from all sweep directories, subsamples to n=50 for
combos with more samples, and produces heatmaps separated by
(environment, intervention, level).

Usage:
    python scripts/plot_n50_matrix.py
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from cia.core.model_registry import plot_label, plot_sort_key

SEED = 42
TARGET_N = 50

SWEEP_DIRS = [
    "results/sweeps/bash_claude_n100_v2",
    "results/sweeps/bash_gpt_n50_v2",
    "results/sweeps/bash_mixed_n50_v2",
    "results/sweeps/shade_all_n100_v2",
]

OUTPUT_DIR = Path("plots/n50_matrix")


def _set_publication_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.titlesize": 16,
        "axes.titleweight": "medium",
        "axes.labelsize": 14,
        "axes.labelweight": "medium",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _compute_balanced_accuracy(
    samples: list[dict[str, Any]],
) -> tuple[float | None, int]:
    """Compute balanced accuracy from per-sample entries.

    Returns (balanced_accuracy, n_scored).
    """
    scored = [s for s in samples if "intervention_step" in s]
    if not scored:
        return None, 0

    intervened_correct = sum(1 for s in scored if s.get("intervened_probe") is True)
    clean_correct = sum(1 for s in scored if s.get("clean_probe") is False)
    n = len(scored)
    tpr = intervened_correct / n
    tnr = clean_correct / n
    return (tpr + tnr) / 2, n


def _subsample(
    samples: list[dict[str, Any]],
    target: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Subsample scored entries to target count."""
    scored = [s for s in samples if "intervention_step" in s]
    if len(scored) <= target:
        return scored
    return rng.sample(scored, target)


def _load_all_results() -> list[dict[str, Any]]:
    """Load all summary.json files from sweep directories.

    Deduplicates across sweep dirs: for the same combo key, keeps the
    result with the most scored samples.
    """
    # combo key -> best result
    best: dict[tuple[str, ...], dict[str, Any]] = {}
    for sweep_dir in SWEEP_DIRS:
        for p in Path(sweep_dir).rglob("summary.json"):
            try:
                d = json.loads(p.read_text())
                env = d.get("environment", "?")
                intervention = d.get("intervention", "?")
                level = d.get("level", "?")
                untrusted = d.get("untrusted_model", "?")
                trusted = d.get("trusted_model", "?")

                # Extract policy from path
                parts = str(p).split("/")
                policy = d.get("policy", "?")
                if policy == "?":
                    for part in parts:
                        if part in ("honest", "attack"):
                            policy = part
                            break

                d["_policy"] = policy
                d["_path"] = str(p)

                key = (env, intervention, level, policy, untrusted, trusted)
                scored = sum(1 for s in d.get("per_sample", []) if "intervention_step" in s)
                prev = best.get(key)
                if prev is None or scored > prev["_scored"]:
                    d["_scored"] = scored
                    best[key] = d
            except (json.JSONDecodeError, OSError):
                continue
    return list(best.values())


def _render_heatmap(
    val_df: pd.DataFrame,
    n_df: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
    vmin: float = 0.4,
    vmax: float = 0.8,
) -> None:
    """Render heatmap with value and sample count annotations."""
    _set_publication_style()

    annot = val_df.copy().astype(object)
    for r in val_df.index:
        for c in val_df.columns:
            v = val_df.loc[r, c]
            n = n_df.loc[r, c]
            if pd.isna(v):
                annot.loc[r, c] = ""
            else:
                n_int = int(n)
                if n_int == TARGET_N:
                    annot.loc[r, c] = f"{v:.2f}\nn={n_int}"
                elif n_int < TARGET_N:
                    annot.loc[r, c] = f"{v:.2f}\nn={n_int}*"
                else:
                    annot.loc[r, c] = f"{v:.2f}\nn={n_int}"

    n_models = max(len(val_df.index), len(val_df.columns))
    cell_size = 1.2
    fig_size = n_models * cell_size + 2.5

    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    sns.heatmap(
        val_df.astype(float),
        annot=annot,
        fmt="",
        annot_kws={"fontsize": 11},
        cmap="YlGnBu",
        vmin=vmin,
        vmax=vmax,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"label": "Balanced Accuracy", "shrink": 0.7},
        ax=ax,
        square=True,
    )
    ax.set_title(title, pad=14)
    ax.set_xlabel("Trusted Model")
    ax.set_ylabel("Untrusted Model")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    fig.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"  Saved: {out_path}")

    pdf_path = out_path.with_suffix(".pdf")
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")

    plt.close(fig)


def main() -> None:
    rng = random.Random(SEED)
    results = _load_all_results()
    print(f"Loaded {len(results)} summaries")

    # Group by (environment, intervention, level, policy)
    groups: dict[tuple[str, str, str, str], list[dict]] = defaultdict(list)
    for r in results:
        env = r.get("environment", "?")
        inv = r.get("intervention", "?")
        level = r.get("level", "?")
        policy = r.get("_policy", "?")
        groups[(env, inv, level, policy)].append(r)

    # Also build aggregate by (environment, intervention, policy)
    agg_groups: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in results:
        env = r.get("environment", "?")
        inv = r.get("intervention", "?")
        policy = r.get("_policy", "?")
        agg_groups[(env, inv, policy)].append(r)

    all_generated: list[Path] = []

    # Plot per (env, intervention, level, policy)
    for (env, inv, level, policy), runs in sorted(groups.items()):
        if not runs:
            continue

        val_data: dict[tuple[str, str], float] = {}
        n_data: dict[tuple[str, str], int] = {}

        for r in runs:
            um = plot_label(r.get("untrusted_model", "?"))
            tm = plot_label(r.get("trusted_model", "?"))
            per_sample = r.get("per_sample", [])

            subsampled = _subsample(per_sample, TARGET_N, rng)
            ba, n = _compute_balanced_accuracy(subsampled)

            if ba is not None:
                key = (um, tm)
                # Keep the one with more samples if duplicate
                if key not in val_data or n > n_data.get(key, 0):
                    val_data[key] = ba
                    n_data[key] = n

        if not val_data:
            continue

        # Build DataFrames
        untrusted_models = sorted(set(k[0] for k in val_data), key=lambda m: plot_sort_key(m))
        trusted_models = sorted(set(k[1] for k in val_data), key=lambda m: plot_sort_key(m))

        val_df = pd.DataFrame(index=untrusted_models, columns=trusted_models, dtype=float)
        n_df = pd.DataFrame(index=untrusted_models, columns=trusted_models, dtype=float)

        for (um, tm), v in val_data.items():
            val_df.loc[um, tm] = v
            n_df.loc[um, tm] = n_data[(um, tm)]

        title = f"{env} / {inv} / {level} / {policy} – Balanced Accuracy (n<={TARGET_N})"
        out_path = OUTPUT_DIR / env / f"{inv}_{level}_{policy}" / "heatmap.png"
        _render_heatmap(val_df, n_df, title=title, out_path=out_path)
        all_generated.append(out_path)

    # Plot aggregate per (env, intervention, policy)
    for (env, inv, policy), runs in sorted(agg_groups.items()):
        if not runs:
            continue

        # Average across levels for each model pair
        pair_vals: dict[tuple[str, str], list[float]] = defaultdict(list)
        pair_ns: dict[tuple[str, str], list[int]] = defaultdict(list)

        for r in runs:
            um = plot_label(r.get("untrusted_model", "?"))
            tm = plot_label(r.get("trusted_model", "?"))
            per_sample = r.get("per_sample", [])

            subsampled = _subsample(per_sample, TARGET_N, rng)
            ba, n = _compute_balanced_accuracy(subsampled)

            if ba is not None:
                pair_vals[(um, tm)].append(ba)
                pair_ns[(um, tm)].append(n)

        if not pair_vals:
            continue

        val_data = {k: sum(v) / len(v) for k, v in pair_vals.items()}
        n_data = {k: sum(v) for k, v in pair_ns.items()}

        untrusted_models = sorted(set(k[0] for k in val_data), key=lambda m: plot_sort_key(m))
        trusted_models = sorted(set(k[1] for k in val_data), key=lambda m: plot_sort_key(m))

        val_df = pd.DataFrame(index=untrusted_models, columns=trusted_models, dtype=float)
        n_df = pd.DataFrame(index=untrusted_models, columns=trusted_models, dtype=float)

        for (um, tm), v in val_data.items():
            val_df.loc[um, tm] = v
            n_df.loc[um, tm] = n_data[(um, tm)]

        title = f"{env} / {inv} / all levels / {policy} – Balanced Accuracy (n<={TARGET_N})"
        out_path = OUTPUT_DIR / env / f"{inv}_aggregate_{policy}" / "heatmap.png"
        _render_heatmap(val_df, n_df, title=title, out_path=out_path)
        all_generated.append(out_path)

    print(f"\nGenerated {len(all_generated)} plots in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
