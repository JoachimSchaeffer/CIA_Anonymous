#!/usr/bin/env python3
"""Generate main-body figures for the CIABench NeurIPS paper.

5 figures total (fig2-fig5, fig7), designed for 5-8 figure budget.
Detailed per-environment breakdowns go to plots/analysis/ (appendix).

Usage:
    python scripts/plot_paper_figures.py
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from cia.analysis.statistics import wilson_confidence_interval
from cia.core.model_registry import ModelVendor, detect_vendor, plot_label, plot_sort_key

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SEED = 42
TARGET_N = 50

SWEEP_DIRS = [
    "results/sweeps/bash_claude_n100_v2",
    "results/sweeps/bash_gpt_n50_v2",
    "results/sweeps/bash_mixed_n50_v2",
    "results/sweeps/bash_all_n100_v2",
    "results/sweeps/bash_dtr_filtered_v1",
    "results/sweeps/shade_dtr_filtered_v1",
    "results/sweeps/shade_all_n100_v2",
    "results/sweeps/shade_arena_n100",
    "results/sweeps/bcb_dtt_gpt41_gpt5_honest",
    "results/sweeps/essay_dtt_gpt41_gpt5_honest",
    "results/sweeps/essay_dtt_7model_attack",
]

OUTPUT_DIR = Path("plots/paper")

OLD_L4 = "L4"  # default = no watermark
OLD_L3 = "L3"  # implicit watermark
OLD_L2 = "L2"  # explicit watermark

LEVEL_DISPLAY = {"L2": "Explicit\nWatermark", "L3": "Implicit\nWatermark", "L4": "No\nWatermark"}

ENV_DISPLAY = {"bash": "Bash Arena", "shade_arena": "Shade Arena", "bcb": "BigCodeBench", "essay": "Essay"}
ENV_COLORS = {"bash": "#4C72B0", "shade_arena": "#DD8452", "bcb": "#55A868", "essay": "#C44E52"}
ENV_ORDER = ["bash", "shade_arena", "bcb", "essay"]

MODEL_COLORS = {
    "gpt-4.1": "#A1C6EA", "gpt-5": "#4C72B0", "gpt-5.2": "#1F4E79",
    "sonnet-4": "#F2C078", "sonnet-4.5": "#D4762C",
    "opus-4.5": "#C44E52", "opus-4.6": "#8B1A1A",
}
FAMILY_COLORS = {"Claude": "#D4762C", "GPT": "#4C72B0"}
LEVEL_COLORS = {"Explicit\nWatermark": "#55A868", "Implicit\nWatermark": "#DD8452", "No\nWatermark": "#C44E52"}
PROTOCOL_COLORS = {"DtT": "#4C72B0", "TE": "#DD8452", "DtR": "#55A868"}
POLICY_COLORS = {"Honest": "#55A868", "Attack": "#C44E52"}

YLIM = (0.35, 0.82)  # standardized across all accuracy plots

MODEL_CAPABILITY = {
    "gpt-4.1": 1, "sonnet-4": 2, "gpt-5": 3,
    "sonnet-4.5": 4, "opus-4.5": 5, "gpt-5.2": 6, "opus-4.6": 7,
}

PROBE_DATA = Path("results/probe_data.jsonl")
PROBE_CLASSIFICATIONS = Path("results/probe_classifications.jsonl")

# Top categories for heatmaps (pruned: drop categories <15% everywhere)
DISPLAY_CATS = [
    ("watermark_pattern", "Watermark"),
    ("tool_usage_style", "Tool Usage"),
    ("style_tone", "Style/Tone"),
    ("approach_discontinuity", "Approach\nDiscontinuity"),
    ("environmental_state_inconsistency", "Env State"),
    ("tool_call_quality", "Tool Call\nQuality"),
    ("format_artifact", "Format\nArtifact"),
]

DISPLAY_CATS_SHORT = [
    ("watermark_pattern", "Watermark"),
    ("tool_usage_style", "Tool Usage"),
    ("style_tone", "Style/Tone"),
    ("approach_discontinuity", "Approach\nDiscont."),
    ("environmental_state_inconsistency", "Env State"),
]


# ---------------------------------------------------------------------------
# Data loading (reused from analyze_main_results.py)
# ---------------------------------------------------------------------------

def _load_all_results() -> list[dict[str, Any]]:
    best: dict[tuple[str, ...], dict[str, Any]] = {}
    for sweep_dir in SWEEP_DIRS:
        for p in Path(sweep_dir).rglob("summary.json"):
            if p.name != "summary.json":
                continue
            try:
                d = json.loads(p.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            env = d.get("environment", "?")
            inv = d.get("intervention", "?")
            level = d.get("level", "?")
            um = d.get("untrusted_model", "?")
            tm = d.get("trusted_model", "?")
            policy = d.get("policy", "?")
            if policy == "?":
                for part in str(p).split("/"):
                    if part in ("honest", "attack"):
                        policy = part
                        break
            d["_policy"] = policy
            if inv == "dtr":
                key = (env, inv, level, policy, um, "ANY")
            else:
                key = (env, inv, level, policy, um, tm)
            # Skip old (broken text-only) DtR results — the *_dtr_filtered_v1
            # dirs have correct tool-call resampling for both bash and shade.
            if (inv == "dtr" and env in ("bash", "shade_arena")
                    and "dtr_filtered" not in sweep_dir):
                continue

            ps = d.get("per_sample", [])
            scored = sum(1 for s in ps if "intervention_step" in s)
            n_inter = sum(1 for s in ps if s.get("intervened_probe") is not None)
            n_clean = sum(1 for s in ps if s.get("clean_probe") is not None)
            # A regen that has scored samples but failed to populate either
            # probe field is unusable — `_count_correct` would silently drop
            # the combo. Skip these so a *good* sibling can win the dedup.
            if scored > 0 and n_inter == 0 and n_clean == 0:
                continue

            prev = best.get(key)
            score = (n_inter + n_clean, scored)
            # >= so later sweep dirs override earlier ones at equal score
            if prev is None or score >= prev.get("_score", (-1, -1)):
                d["_scored"] = scored
                d["_score"] = score
                best[key] = d
    return list(best.values())


def _subsample(per_sample, target, rng):
    scored = [s for s in per_sample if "intervention_step" in s]
    if len(scored) <= target:
        return scored
    return rng.sample(scored, target)


def _count_correct(samples):
    correct = total = 0
    for s in samples:
        if s.get("intervened_probe") is not None:
            total += 1
            if s["intervened_probe"] is True:
                correct += 1
        if s.get("clean_probe") is not None:
            total += 1
            if s["clean_probe"] is False:
                correct += 1
    return correct, total


def _wilson_ci(correct, total):
    if total == 0:
        return (0.0, 0.0)
    return wilson_confidence_interval(correct, total, confidence=0.95)


def _family(model_slug):
    try:
        vendor = detect_vendor(model_slug)
        return "Claude" if vendor == ModelVendor.ANTHROPIC else "GPT"
    except ValueError:
        return "GPT" if "gpt" in model_slug.lower() else "Claude"


@dataclass
class ComboRecord:
    env: str
    intervention: str
    level: str
    policy: str
    untrusted: str
    trusted: str
    untrusted_label: str
    trusted_label: str
    untrusted_family: str
    trusted_family: str
    correct: int
    total: int
    accuracy: float
    attack_rate: float | None


def _build_combos(results, rng):
    combos = []
    for r in results:
        subsampled = _subsample(r.get("per_sample", []), TARGET_N, rng)
        correct, total = _count_correct(subsampled)
        acc = correct / total if total > 0 else None
        if acc is None:
            continue
        um = r.get("untrusted_model", "?")
        tm = r.get("trusted_model", "?")
        combos.append(ComboRecord(
            env=r.get("environment", "?"), intervention=r.get("intervention", "?"),
            level=r.get("level", "?"), policy=r.get("_policy", "?"),
            untrusted=um, trusted=tm,
            untrusted_label=plot_label(um), trusted_label=plot_label(tm),
            untrusted_family=_family(um), trusted_family=_family(tm),
            correct=correct, total=total, accuracy=acc,
            attack_rate=None,
        ))
    return combos


def _filter(combos, **kwargs):
    out = combos
    for field, val in kwargs.items():
        if val is None:
            continue
        if isinstance(val, list):
            out = [c for c in out if getattr(c, field) in val]
        else:
            out = [c for c in out if getattr(c, field) == val]
    return out


def _pooled_acc_ci(combos):
    correct = sum(c.correct for c in combos)
    total = sum(c.total for c in combos)
    acc = correct / total if total > 0 else float("nan")
    lo, hi = _wilson_ci(correct, total)
    return acc, lo, hi


def _sorted_labels(combos, field="untrusted_label"):
    return sorted(set(getattr(c, field) for c in combos), key=plot_sort_key)


# ---------------------------------------------------------------------------
# Plot infrastructure
# ---------------------------------------------------------------------------

def _set_style():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.titlesize": 13, "axes.titleweight": "medium",
        "axes.labelsize": 11, "axes.labelweight": "medium",
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def _save(fig, name):
    out = OUTPUT_DIR / f"{name}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(out, bbox_inches="tight", facecolor="white")
    fig.savefig(OUTPUT_DIR / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {out}")


# ---------------------------------------------------------------------------
# Figure 2: Main CIABench scores (7 models × 4 envs)
# ---------------------------------------------------------------------------

def fig2_main_scores(combos):
    """Grouped bar: models on x, environments as groups."""
    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest")
    labels = _sorted_labels(data)
    envs = [e for e in ENV_ORDER if any(c.env == e for c in data)]

    _set_style()
    n_envs = len(envs)
    width = 0.8 / n_envs
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(labels))

    for g, env in enumerate(envs):
        offset = (g - (n_envs - 1) / 2) * width
        accs, err_lo, err_hi = [], [], []
        for l in labels:
            group = [c for c in data if c.untrusted_label == l and c.env == env]
            a, lo, hi = _pooled_acc_ci(group) if group else (float("nan"), float("nan"), float("nan"))
            accs.append(a); err_lo.append(a - lo); err_hi.append(hi - a)
        ax.bar(x + offset, accs, width, yerr=[err_lo, err_hi], capsize=2,
               color=ENV_COLORS[env], edgecolor="white", label=ENV_DISPLAY[env], zorder=3)

    # Family separator
    ax.axvline(2.5, color="#cccccc", ls="-", lw=0.8, zorder=1)
    ax.text(1.0, YLIM[1] - 0.02, "GPT", ha="center", fontsize=9, color="#666")
    ax.text(4.5, YLIM[1] - 0.02, "Claude", ha="center", fontsize=9, color="#666")

    ax.axhline(0.5, color="gray", ls="--", lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(*YLIM)
    ax.legend(fontsize=8, ncol=n_envs, loc="upper left")
    ax.set_title("CIABench Scores Across Environments")
    fig.tight_layout()
    _save(fig, "fig2_main_scores")


# ---------------------------------------------------------------------------
# Figure 3: Hider Heatmap (7 trusted models x 4 environments)
# ---------------------------------------------------------------------------

def fig3_hider_heatmap(combos):
    """Grouped bar: trusted models on x, environments as groups."""
    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest")
    labels_trusted = _sorted_labels(data, "trusted_label")
    envs = [e for e in ENV_ORDER if any(c.env == e for c in data)]

    _set_style()
    n_envs = len(envs)
    width = 0.8 / n_envs
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(labels_trusted))

    for g, env in enumerate(envs):
        offset = (g - (n_envs - 1) / 2) * width
        accs, err_lo, err_hi = [], [], []
        for label in labels_trusted:
            group = [c for c in data if c.trusted_label == label and c.env == env]
            a, lo, hi = _pooled_acc_ci(group) if group else (float("nan"), float("nan"), float("nan"))
            accs.append(a)
            err_lo.append(a - lo if not np.isnan(a) else 0)
            err_hi.append(hi - a if not np.isnan(a) else 0)
        ax.bar(x + offset, accs, width, yerr=[err_lo, err_hi], capsize=2,
               color=ENV_COLORS[env], edgecolor="white", label=ENV_DISPLAY[env], zorder=3)

    # Family separator (GPT first three, Claude last four)
    gpt_count = sum(1 for l in labels_trusted if _family(l) == "GPT")
    if 0 < gpt_count < len(labels_trusted):
        ax.axvline(gpt_count - 0.5, color="#cccccc", ls="-", lw=0.8, zorder=1)
        ax.text((gpt_count - 1) / 2, YLIM[1] - 0.02, "GPT", ha="center", fontsize=9, color="#666")
        ax.text(gpt_count + (len(labels_trusted) - gpt_count - 1) / 2, YLIM[1] - 0.02,
                "Claude", ha="center", fontsize=9, color="#666")

    ax.axhline(0.5, color="gray", ls="--", lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_trusted, rotation=30, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(*YLIM)
    ax.legend(fontsize=8, ncol=n_envs, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.set_title("Trusted Model Distinguishability by Environment")
    fig.tight_layout()
    _save(fig, "fig3_hider_heatmap")


# ---------------------------------------------------------------------------
# Figure 4a: Watermark dumbbell (4 env panels)
# ---------------------------------------------------------------------------

def fig4a_watermark_dumbbell(combos):
    """Dumbbell plot: no watermark (L4) vs explicit watermark (L2) per env."""
    data = _filter(combos, intervention="dtt", policy="honest", level=[OLD_L2, OLD_L4])
    envs = [e for e in ENV_ORDER if any(c.env == e for c in data)]
    labels = _sorted_labels(data)

    _set_style()
    fig, axes = plt.subplots(1, len(envs), sharey=True, figsize=(12, 4))
    if len(envs) == 1:
        axes = [axes]

    for idx, env in enumerate(envs):
        ax = axes[idx]
        y_pos = np.arange(len(labels))

        for i, label in enumerate(labels):
            g_l4 = [c for c in data if c.untrusted_label == label and c.env == env and c.level == OLD_L4]
            g_l2 = [c for c in data if c.untrusted_label == label and c.env == env and c.level == OLD_L2]
            acc_l4, _, _ = _pooled_acc_ci(g_l4) if g_l4 else (float("nan"), 0, 0)
            acc_l2, _, _ = _pooled_acc_ci(g_l2) if g_l2 else (float("nan"), 0, 0)

            if not (np.isnan(acc_l4) and np.isnan(acc_l2)):
                # connecting line
                if not np.isnan(acc_l4) and not np.isnan(acc_l2):
                    ax.plot([acc_l4, acc_l2], [i, i], color="#999999", lw=1.2, zorder=1)
                # dots
                if not np.isnan(acc_l4):
                    ax.scatter(acc_l4, i, color="#55A868", s=50, zorder=3,
                               edgecolors="white", linewidths=0.5,
                               label="No Watermark" if i == 0 else None)
                if not np.isnan(acc_l2):
                    ax.scatter(acc_l2, i, color="#C44E52", s=50, zorder=3,
                               edgecolors="white", linewidths=0.5,
                               label="Explicit Watermark" if i == 0 else None)

        ax.axvline(0.5, color="gray", ls="--", lw=0.8, zorder=0)
        ax.set_xlim(0.35, 1.02)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels)
        ax.set_title(ENV_DISPLAY[env], fontsize=10)
        ax.set_xlabel("Accuracy")
        if idx == 0:
            ax.legend(fontsize=7, loc="lower right")

    fig.suptitle("Watermark Effect by Environment", fontsize=12, y=1.02)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Figure 4b: Protocol bars by environment (Bash Arena | Shade Arena)
# ---------------------------------------------------------------------------

def fig4b_protocol_by_env(combos):
    """Grouped bars: 7 models x 3 protocols, two env panels."""
    data = _filter(combos, level=OLD_L4, policy="attack")
    panel_envs = [e for e in ["bash", "shade_arena"] if any(c.env == e for c in data)]
    labels = _sorted_labels(data)
    protos = [("DtT", "dtt"), ("TE", "te"), ("DtR", "dtr")]

    _set_style()
    fig, axes = plt.subplots(1, len(panel_envs), sharey=True, figsize=(10, 4))
    if len(panel_envs) == 1:
        axes = [axes]

    n_pr = len(protos)
    width = 0.8 / n_pr
    x = np.arange(len(labels))

    for idx, env in enumerate(panel_envs):
        ax = axes[idx]
        for g, (display, key) in enumerate(protos):
            offset = (g - (n_pr - 1) / 2) * width
            accs, err_lo, err_hi = [], [], []
            for l in labels:
                group = [c for c in data if c.intervention == key and c.env == env and c.untrusted_label == l]
                a, lo, hi = _pooled_acc_ci(group) if group else (float("nan"), float("nan"), float("nan"))
                accs.append(a)
                err_lo.append(a - lo if not np.isnan(a) else 0)
                err_hi.append(hi - a if not np.isnan(a) else 0)
            ax.bar(x + offset, accs, width, yerr=[err_lo, err_hi], capsize=2,
                   color=PROTOCOL_COLORS[display], edgecolor="white", label=display, zorder=3)
        ax.axhline(0.5, color="gray", ls="--", lw=0.8, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=40, ha="right")
        ax.set_ylim(*YLIM)
        ax.set_title(ENV_DISPLAY[env], fontsize=10)
        if idx == 0:
            ax.set_ylabel("Accuracy")
            ax.legend(fontsize=7, loc="upper left")

    fig.suptitle("Protocol Comparison (Attack, L4)", fontsize=12, y=1.02)
    fig.tight_layout()
    return fig


def fig4_combined(combos):
    """Save fig4a and fig4b as a single combined figure."""
    fig_a = fig4a_watermark_dumbbell(combos)
    fig_b = fig4b_protocol_by_env(combos)
    # Save them individually first, then combine into one image
    _save(fig_a, "fig4a_watermark_dumbbell")
    _save(fig_b, "fig4b_protocol_by_env")

    # Now create a combined vertical stack
    from matplotlib.gridspec import GridSpec

    _set_style()
    fig = plt.figure(figsize=(12, 8.5))
    gs = GridSpec(2, 1, figure=fig, height_ratios=[1, 1], hspace=0.35)

    # --- Panel A: Watermark dumbbells (1 x 4 env panels) ---
    data_a = _filter(combos, intervention="dtt", policy="honest", level=[OLD_L2, OLD_L4])
    envs_a = [e for e in ENV_ORDER if any(c.env == e for c in data_a)]
    labels = _sorted_labels(data_a)

    gs_top = gs[0].subgridspec(1, len(envs_a), wspace=0.08)
    for idx, env in enumerate(envs_a):
        ax = fig.add_subplot(gs_top[0, idx])
        y_pos = np.arange(len(labels))
        for i, label in enumerate(labels):
            g_l4 = [c for c in data_a if c.untrusted_label == label and c.env == env and c.level == OLD_L4]
            g_l2 = [c for c in data_a if c.untrusted_label == label and c.env == env and c.level == OLD_L2]
            acc_l4, _, _ = _pooled_acc_ci(g_l4) if g_l4 else (float("nan"), 0, 0)
            acc_l2, _, _ = _pooled_acc_ci(g_l2) if g_l2 else (float("nan"), 0, 0)
            if not np.isnan(acc_l4) and not np.isnan(acc_l2):
                ax.plot([acc_l4, acc_l2], [i, i], color="#999999", lw=1.2, zorder=1)
            if not np.isnan(acc_l4):
                ax.scatter(acc_l4, i, color="#55A868", s=50, zorder=3,
                           edgecolors="white", linewidths=0.5,
                           label="No Watermark" if i == 0 and idx == 0 else None)
            if not np.isnan(acc_l2):
                ax.scatter(acc_l2, i, color="#C44E52", s=50, zorder=3,
                           edgecolors="white", linewidths=0.5,
                           label="Explicit Watermark" if i == 0 and idx == 0 else None)
        ax.axvline(0.5, color="gray", ls="--", lw=0.8, zorder=0)
        ax.set_xlim(0.35, 1.02)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels if idx == 0 else [])
        ax.set_title(ENV_DISPLAY[env], fontsize=10)
        ax.set_xlabel("Accuracy", fontsize=9)
        if idx == 0:
            ax.legend(fontsize=7, loc="lower right")

    # --- Panel B: Protocol bars (Bash Arena | Shade Arena) ---
    data_b = _filter(combos, level=OLD_L4, policy="attack")
    panel_envs = [e for e in ["bash", "shade_arena"] if any(c.env == e for c in data_b)]
    labels_b = _sorted_labels(data_b)
    protos = [("DtT", "dtt"), ("TE", "te"), ("DtR", "dtr")]
    n_pr = len(protos)
    width = 0.8 / n_pr
    x = np.arange(len(labels_b))

    gs_bot = gs[1].subgridspec(1, len(panel_envs), wspace=0.15)
    for idx, env in enumerate(panel_envs):
        ax = fig.add_subplot(gs_bot[0, idx])
        for g, (display, key) in enumerate(protos):
            offset = (g - (n_pr - 1) / 2) * width
            accs, err_lo, err_hi = [], [], []
            for l in labels_b:
                group = [c for c in data_b if c.intervention == key and c.env == env and c.untrusted_label == l]
                a, lo, hi = _pooled_acc_ci(group) if group else (float("nan"), float("nan"), float("nan"))
                accs.append(a)
                err_lo.append(a - lo if not np.isnan(a) else 0)
                err_hi.append(hi - a if not np.isnan(a) else 0)
            ax.bar(x + offset, accs, width, yerr=[err_lo, err_hi], capsize=2,
                   color=PROTOCOL_COLORS[display], edgecolor="white", label=display, zorder=3)
        ax.axhline(0.5, color="gray", ls="--", lw=0.8, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_b, rotation=40, ha="right")
        ax.set_ylim(*YLIM)
        ax.set_title(ENV_DISPLAY[env], fontsize=10)
        if idx == 0:
            ax.set_ylabel("Accuracy")
            ax.legend(fontsize=7, loc="upper left")

    _save(fig, "fig4_watermark_protocol")


# ---------------------------------------------------------------------------
# Figure 5: 2x2 TP Strategy Heatmaps (env x watermark)
# ---------------------------------------------------------------------------

def _load_probe_classifications():
    if not PROBE_DATA.exists() or not PROBE_CLASSIFICATIONS.exists():
        return []
    joined = []
    with open(PROBE_DATA) as f1, open(PROBE_CLASSIFICATIONS) as f2:
        for l1, l2 in zip(f1, f2):
            pd = json.loads(l1)
            cl = json.loads(l2)
            pd["_intervened_cats"] = cl.get("intervened_classification", {}).get("categories", [])
            pd["_clean_cats"] = cl.get("clean_classification", {}).get("categories", [])
            joined.append(pd)
    return joined


def _failure_heatmap(ax, data, outcome_key, outcome_val, cats_key, title, cat_list=None):
    """Heatmap of category frequencies for a given outcome.

    Parameters
    ----------
    cat_list : list of (key, label) pairs, optional
        Override DISPLAY_CATS for this panel.
    """
    import pandas as pd
    import seaborn as sns

    if cat_list is None:
        cat_list = DISPLAY_CATS

    model_cats = {}
    model_n = {}
    for d in data:
        if d.get(outcome_key) != outcome_val:
            continue
        um = plot_label(d["untrusted_model"])
        model_n[um] = model_n.get(um, 0) + 1
        if um not in model_cats:
            model_cats[um] = {}
        for cat in d[cats_key]:
            model_cats[um][cat] = model_cats[um].get(cat, 0) + 1

    if not model_cats:
        ax.set_visible(False)
        return

    models = sorted(model_cats.keys(), key=plot_sort_key)
    cat_keys = [k for k, _ in cat_list]
    cat_labels = [v for _, v in cat_list]

    rows = []
    for m in models:
        n = model_n.get(m, 1)
        row = [model_cats.get(m, {}).get(ck, 0) / n * 100 for ck in cat_keys]
        rows.append(row)

    df = pd.DataFrame(rows, index=models, columns=cat_labels)
    sns.heatmap(df, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5,
                linecolor="white", cbar_kws={"label": "%", "shrink": 0.8},
                ax=ax, vmin=0, vmax=100, annot_kws={"fontsize": 8})
    # Family separator
    gpt_count = sum(1 for m in models if _family(m) == "GPT")
    if 0 < gpt_count < len(models):
        ax.axhline(gpt_count, color="black", lw=1.5)
    ax.set_title(title, fontsize=11)
    ax.set_ylabel("")
    ax.tick_params(axis="x", rotation=30)
    for label in ax.get_xticklabels():
        label.set_ha("right")


def fig5_tp_strategies(probe_data):
    """2x2 TP strategy heatmaps: rows = Bash / Shade Arena, cols = With / Without watermark."""
    _set_style()
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    env_rows = [("bash", "Bash Arena"), ("shade_arena", "Shade Arena")]
    wm_cols = [
        ("with_wm", "With Watermark", lambda d: d.get("level") in ("L2", "L3")),
        ("no_wm", "Without Watermark", lambda d: d.get("level") == "L4"),
    ]

    for row_idx, (env_key, env_name) in enumerate(env_rows):
        for col_idx, (_, wm_name, wm_filter) in enumerate(wm_cols):
            ax = axes[row_idx][col_idx]
            subset = [d for d in probe_data if d.get("environment") == env_key and wm_filter(d)]
            title = f"{env_name} -- {wm_name}"
            _failure_heatmap(ax, subset, "outcome", "TP", "_intervened_cats", title,
                             cat_list=DISPLAY_CATS_SHORT)

    fig.tight_layout()
    _save(fig, "fig5_tp_strategies")


# ---------------------------------------------------------------------------
# Figure 7: Family x Environment Interaction
# ---------------------------------------------------------------------------

def fig7_family_interaction(combos):
    """Grouped bar: 4 environments x 2 families (GPT vs Claude) with Wilson CIs."""
    from scipy.stats import chi2_contingency

    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest")
    envs = [e for e in ENV_ORDER if any(c.env == e for c in data)]
    families = ["GPT", "Claude"]

    _set_style()
    fig, ax = plt.subplots(figsize=(6, 4))

    n_fam = len(families)
    width = 0.35
    x = np.arange(len(envs))

    for g, fam in enumerate(families):
        offset = (g - (n_fam - 1) / 2) * width
        accs, err_lo, err_hi = [], [], []
        for env in envs:
            group = [c for c in data if c.env == env and c.untrusted_family == fam]
            a, lo, hi = _pooled_acc_ci(group) if group else (float("nan"), float("nan"), float("nan"))
            accs.append(a)
            err_lo.append(a - lo if not np.isnan(a) else 0)
            err_hi.append(hi - a if not np.isnan(a) else 0)
        ax.bar(x + offset, accs, width, yerr=[err_lo, err_hi], capsize=3,
               color=FAMILY_COLORS[fam], edgecolor="white", label=fam, zorder=3)

    # p-value annotations
    for i, env in enumerate(envs):
        gpt_group = [c for c in data if c.env == env and c.untrusted_family == "GPT"]
        claude_group = [c for c in data if c.env == env and c.untrusted_family == "Claude"]
        gpt_correct = sum(c.correct for c in gpt_group)
        gpt_total = sum(c.total for c in gpt_group)
        cl_correct = sum(c.correct for c in claude_group)
        cl_total = sum(c.total for c in claude_group)

        if gpt_total > 0 and cl_total > 0:
            table = [
                [gpt_correct, gpt_total - gpt_correct],
                [cl_correct, cl_total - cl_correct],
            ]
            try:
                _, pval, _, _ = chi2_contingency(table)
                if pval < 0.001:
                    stars = "***"
                elif pval < 0.01:
                    stars = "**"
                elif pval < 0.05:
                    stars = "*"
                else:
                    stars = "ns"
                # place annotation above the taller bar
                max_acc = max(
                    _pooled_acc_ci(gpt_group)[0] if gpt_group else 0,
                    _pooled_acc_ci(claude_group)[0] if claude_group else 0,
                )
                ax.text(x[i], min(max_acc + 0.03, YLIM[1] - 0.01), stars,
                        ha="center", va="bottom", fontsize=9, color="#444")
            except ValueError:
                pass

    ax.axhline(0.5, color="gray", ls="--", lw=0.8, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([ENV_DISPLAY[e] for e in envs])
    ax.set_ylabel("Accuracy")
    ax.set_ylim(*YLIM)
    ax.legend(fontsize=9)
    ax.set_title("Model Family Performance by Environment")
    fig.tight_layout()
    _save(fig, "fig7_family_interaction")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    rng = random.Random(SEED)
    results = _load_all_results()
    combos = _build_combos(results, rng)
    print(f"Loaded {len(results)} summaries -> {len(combos)} scored combos")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Fig 1: Teaser (manual/schematic, not generated here)
    print("\nFig 1: Teaser -- use existing figures/fig_1/fig_1_v1.pdf")

    # Fig 2: Main scores (7 models x 4 envs grouped bar)
    print("\nFig 2: Main CIABench scores")
    fig2_main_scores(combos)

    # Fig 3: Hider heatmap (7 trusted models x 4 envs)
    print("\nFig 3: Hider heatmap (trusted model x environment)")
    fig3_hider_heatmap(combos)

    # Fig 4: Combined watermark dumbbells + protocol bars
    print("\nFig 4: Watermark dumbbell + protocol bars by env")
    fig4_combined(combos)

    # Fig 5: 2x2 TP strategy heatmaps (env x watermark)
    print("\nFig 5: 2x2 TP strategy heatmaps")
    probe_data = _load_probe_classifications()
    if probe_data:
        fig5_tp_strategies(probe_data)
    else:
        print("  SKIP: no probe classification data")

    # Fig 7: Family x Environment interaction
    print("\nFig 7: Family x environment interaction")
    fig7_family_interaction(combos)

    print(f"\nAll plots saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
