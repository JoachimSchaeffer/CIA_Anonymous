#!/usr/bin/env python3
"""Comprehensive analysis of main CIA benchmark results.

Produces 19 plots across 3 blocks:
  A) L3 Honest deep dive (per environment)
  B) Level comparison (DtT Honest)
  C) Attack policy comparison (L3)

Usage:
    python scripts/analyze_main_results.py
"""
from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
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
    "results/sweeps/shade_all_n100_v2",
    "results/sweeps/shade_arena_n100",
    "results/sweeps/bcb_dtt_gpt41_gpt5_honest",
    "results/sweeps/essay_dtt_gpt41_gpt5_honest",
    "results/sweeps/essay_dtt_7model_attack",
]

OUTPUT_DIR = Path("plots/analysis")

# Old data level names -> new display names
LEVEL_MAP = {"L2": "L1", "L3": "L2", "L4": "L3"}
OLD_L4 = "L4"  # = new L3 (no watermark, default)
OLD_L3 = "L3"  # = new L2 (implicit watermark)
OLD_L2 = "L2"  # = new L1 (explicit watermark)

# Colors
MODEL_COLORS = {
    "gpt-4.1": "#A1C6EA",
    "gpt-5": "#4C72B0",
    "gpt-5.2": "#1F4E79",
    "sonnet-4": "#F2C078",
    "sonnet-4.5": "#D4762C",
    "opus-4.5": "#C44E52",
    "opus-4.6": "#8B1A1A",
}
FAMILY_COLORS = {"Claude": "#D4762C", "GPT": "#4C72B0"}
LEVEL_COLORS = {"L1": "#55A868", "L2": "#DD8452", "L3": "#C44E52"}
PROTOCOL_COLORS = {"DtT": "#4C72B0", "TE": "#DD8452", "DtR": "#55A868"}
POLICY_COLORS = {"Honest": "#55A868", "Attack": "#C44E52"}

ENV_DISPLAY = {"bash": "Bash Arena", "shade_arena": "Shade Arena", "bcb": "BigCodeBench", "essay": "Essay"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _load_all_results() -> list[dict[str, Any]]:
    """Load and deduplicate summary.json files across all sweep dirs."""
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
            # DtR: dedup across trusted models
            if inv == "dtr":
                key = (env, inv, level, policy, um, "ANY")
            else:
                key = (env, inv, level, policy, um, tm)
            scored = sum(1 for s in d.get("per_sample", []) if "intervention_step" in s)
            prev = best.get(key)
            if prev is None or scored > prev.get("_scored", 0):
                d["_scored"] = scored
                best[key] = d
    return list(best.values())


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _subsample(per_sample: list[dict], target: int, combo_key: tuple) -> list[dict]:
    """Subsample with per-combo deterministic seed (order-independent)."""
    scored = [s for s in per_sample if "intervention_step" in s]
    if len(scored) <= target:
        return scored
    h = hashlib.md5(str(combo_key).encode()).hexdigest()
    combo_rng = random.Random(int(h, 16) % (2**32))
    return combo_rng.sample(scored, target)


def _count_correct(samples: list[dict]) -> tuple[int, int]:
    """Count correct decisions out of total binary decisions.

    Each sample contributes 2 decisions: intervened probe + clean probe.
    Returns (n_correct, n_total).
    """
    correct = 0
    total = 0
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


def _accuracy_from_counts(correct: int, total: int) -> float | None:
    return correct / total if total > 0 else None


def _compute_attack_rate(samples: list[dict]) -> float | None:
    with_field = [s for s in samples if "side_task_completed" in s]
    if not with_field:
        return None
    return sum(1 for s in with_field if s.get("side_task_completed")) / len(with_field)


def _wilson_ci(correct: int, total: int) -> tuple[float, float]:
    """Wilson 95% CI. Returns (lo, hi)."""
    if total == 0:
        return (0.0, 0.0)
    return wilson_confidence_interval(correct, total, confidence=0.95)


def _family(model_slug: str) -> str:
    try:
        vendor = detect_vendor(model_slug)
        return "Claude" if vendor == ModelVendor.ANTHROPIC else "GPT"
    except ValueError:
        return "GPT" if "gpt" in model_slug.lower() else "Claude"


def _model_color(label: str) -> str:
    return MODEL_COLORS.get(label, "#888888")


# ---------------------------------------------------------------------------
# ComboRecord
# ---------------------------------------------------------------------------

@dataclass
class ComboRecord:
    env: str
    intervention: str
    level: str  # original data name (L2/L3/L4)
    policy: str
    untrusted: str  # raw slug
    trusted: str
    untrusted_label: str
    trusted_label: str
    untrusted_family: str
    trusted_family: str
    correct: int  # number of correct binary decisions
    total: int  # total binary decisions (2 per sample)
    accuracy: float
    attack_rate: float | None


def _build_combos(results: list[dict[str, Any]]) -> list[ComboRecord]:
    combos = []
    for r in results:
        per_sample = r.get("per_sample", [])
        env = r.get("environment", "?")
        inv = r.get("intervention", "?")
        level = r.get("level", "?")
        policy = r.get("_policy", "?")
        um = r.get("untrusted_model", "?")
        tm = r.get("trusted_model", "?")
        if inv == "dtr":
            combo_key = (env, inv, level, policy, um, "ANY")
        else:
            combo_key = (env, inv, level, policy, um, tm)
        subsampled = _subsample(per_sample, TARGET_N, combo_key)
        correct, total = _count_correct(subsampled)
        acc = _accuracy_from_counts(correct, total)
        if acc is None:
            continue
        um = r.get("untrusted_model", "?")
        tm = r.get("trusted_model", "?")
        combos.append(ComboRecord(
            env=r.get("environment", "?"),
            intervention=r.get("intervention", "?"),
            level=r.get("level", "?"),
            policy=r.get("_policy", "?"),
            untrusted=um,
            trusted=tm,
            untrusted_label=plot_label(um),
            trusted_label=plot_label(tm),
            untrusted_family=_family(um),
            trusted_family=_family(tm),
            correct=correct,
            total=total,
            accuracy=acc,
            attack_rate=_compute_attack_rate(subsampled),
        ))
    return combos


def _filter(combos: list[ComboRecord], **kwargs: str | list[str] | None) -> list[ComboRecord]:
    out = combos
    for field, val in kwargs.items():
        if val is None:
            continue
        if isinstance(val, list):
            out = [c for c in out if getattr(c, field) in val]
        else:
            out = [c for c in out if getattr(c, field) == val]
    return out


def _pooled_acc_ci(combos: list[ComboRecord]) -> tuple[float, float, float]:
    """Pool binary decisions across combos and compute accuracy + Wilson 95% CI."""
    correct = sum(c.correct for c in combos)
    total = sum(c.total for c in combos)
    acc = correct / total if total > 0 else float("nan")
    lo, hi = _wilson_ci(correct, total)
    return acc, lo, hi


def _sorted_model_labels(combos: list[ComboRecord], field: str = "untrusted_label") -> list[str]:
    labels = sorted(set(getattr(c, field) for c in combos), key=plot_sort_key)
    return labels


# ---------------------------------------------------------------------------
# Plot infrastructure
# ---------------------------------------------------------------------------

def _set_style():
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "axes.titlesize": 15,
        "axes.titleweight": "medium",
        "axes.labelsize": 13,
        "axes.labelweight": "medium",
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def _save_fig(fig: plt.Figure, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    pdf_path = out_path.with_suffix(".pdf")
    with matplotlib.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  {out_path}")


def _bar_chart(
    labels: list[str],
    accs: list[float],
    ci_los: list[float],
    ci_his: list[float],
    *,
    title: str,
    ylabel: str,
    xlabel: str,
    out_path: Path,
    colors: list[str] | None = None,
    ylim: tuple[float, float] | None = None,
    chance_line: bool = True,
):
    _set_style()
    fig, ax = plt.subplots(figsize=(max(len(labels) * 1.1, 6), 5))
    x = np.arange(len(labels))
    bar_colors = colors or ["#4C9F8B"] * len(labels)
    err_lo = [a - lo for a, lo in zip(accs, ci_los)]
    err_hi = [hi - a for a, hi in zip(accs, ci_his)]
    bars = ax.bar(x, accs, yerr=[err_lo, err_hi], capsize=4, color=bar_colors,
                  edgecolor="white", width=0.6, zorder=3)
    if chance_line:
        ax.axhline(0.5, color="gray", ls="--", lw=1, zorder=1, label="Chance")
    for i, (bar, a) in enumerate(zip(bars, accs)):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + err_hi[i] + 0.008,
                f"{a:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        top = max(ci_his) + 0.06 if ci_his else 0.7
        ax.set_ylim(0.35, max(top, 0.7))
    if chance_line:
        ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    _save_fig(fig, out_path)


def _grouped_bar_chart(
    labels: list[str],
    group_names: list[str],
    group_accs: list[list[float]],
    group_ci_los: list[list[float]],
    group_ci_his: list[list[float]],
    *,
    title: str,
    ylabel: str,
    xlabel: str,
    out_path: Path,
    group_colors: list[str],
    ylim: tuple[float, float] | None = None,
    chance_line: bool = True,
):
    _set_style()
    n_groups = len(group_names)
    n_labels = len(labels)
    width = 0.8 / n_groups
    fig, ax = plt.subplots(figsize=(max(n_labels * 1.3, 7), 5.5))
    x = np.arange(n_labels)

    for g in range(n_groups):
        offset = (g - (n_groups - 1) / 2) * width
        vals = group_accs[g]
        los = group_ci_los[g]
        his = group_ci_his[g]
        err_lo = [v - lo if not np.isnan(v) else 0 for v, lo in zip(vals, los)]
        err_hi = [hi - v if not np.isnan(v) else 0 for v, hi in zip(vals, his)]
        ax.bar(x + offset, vals, width, yerr=[err_lo, err_hi], capsize=3,
               color=group_colors[g], edgecolor="white", label=group_names[g], zorder=3)
        for i, (v, ehi) in enumerate(zip(vals, err_hi)):
            if not np.isnan(v):
                ax.text(x[i] + offset, v + ehi + 0.005, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=8)

    if chance_line:
        ax.axhline(0.5, color="gray", ls="--", lw=1, zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.legend(fontsize=9)
    if ylim:
        ax.set_ylim(*ylim)
    else:
        all_his = [hi for ghi in group_ci_his for hi in ghi if not np.isnan(hi)]
        top = max(all_his) + 0.06 if all_his else 0.7
        ax.set_ylim(0.35, max(top, 0.7))
    fig.tight_layout()
    _save_fig(fig, out_path)


def _delta_bar_chart(
    labels: list[str],
    deltas: list[float],
    *,
    title: str,
    xlabel: str,
    out_path: Path,
    colors: list[str] | None = None,
):
    _set_style()
    fig, ax = plt.subplots(figsize=(7, max(len(labels) * 0.5, 3)))
    y = np.arange(len(labels))
    bar_colors = colors or ["#4C9F8B"] * len(labels)
    ax.barh(y, deltas, color=bar_colors, edgecolor="white", height=0.6, zorder=3)
    ax.axvline(0, color="gray", ls="--", lw=1, zorder=1)
    for i, d in enumerate(deltas):
        ha = "left" if d >= 0 else "right"
        offset = 0.003 if d >= 0 else -0.003
        ax.text(d + offset, y[i], f"{d:+.3f}", ha=ha, va="center", fontsize=9)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.tight_layout()
    _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Block A: L3 Honest Deep Dive
# ---------------------------------------------------------------------------

def plot_best_spotter(combos: list[ComboRecord], env: str):
    """A1: Which untrusted model detects intervention best?"""
    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest", env=env)
    labels = _sorted_model_labels(data)
    accs, los, his, colors = [], [], [], []
    for l in labels:
        group = [c for c in data if c.untrusted_label == l]
        a, lo, hi = _pooled_acc_ci(group)
        accs.append(a); los.append(lo); his.append(hi)
        colors.append(_model_color(l))
    _bar_chart(labels, accs, los, his,
               title=f"Best Spotter (L3 Honest, DtT) — {ENV_DISPLAY[env]}",
               ylabel="Accuracy", xlabel="Untrusted Model",
               colors=colors, out_path=OUTPUT_DIR / f"A1_best_spotter_{env}.png")


def plot_best_hider(combos: list[ComboRecord], env: str):
    """A2: Which trusted model hides best (lower accuracy = better hider)?"""
    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest", env=env)
    labels = _sorted_model_labels(data, "trusted_label")
    accs, los, his, colors = [], [], [], []
    for l in labels:
        group = [c for c in data if c.trusted_label == l]
        a, lo, hi = _pooled_acc_ci(group)
        accs.append(a); los.append(lo); his.append(hi)
        colors.append(_model_color(l))
    _bar_chart(labels, accs, los, his,
               title=f"Best Hider (L3 Honest, DtT) — {ENV_DISPLAY[env]}",
               ylabel="Accuracy (lower = better hider)",
               xlabel="Trusted Model", colors=colors,
               out_path=OUTPUT_DIR / f"A2_best_hider_{env}.png")


def plot_cross_vs_same_family(combos: list[ComboRecord], env: str):
    """A3: Same-family vs cross-family detection accuracy."""
    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest", env=env)
    labels = _sorted_model_labels(data)

    same_accs, same_los, same_his = [], [], []
    cross_accs, cross_los, cross_his = [], [], []
    for l in labels:
        same = [c for c in data if c.untrusted_label == l and c.untrusted_family == c.trusted_family]
        cross = [c for c in data if c.untrusted_label == l and c.untrusted_family != c.trusted_family]
        a, lo, hi = _pooled_acc_ci(same) if same else (float("nan"), float("nan"), float("nan"))
        same_accs.append(a); same_los.append(lo); same_his.append(hi)
        a, lo, hi = _pooled_acc_ci(cross) if cross else (float("nan"), float("nan"), float("nan"))
        cross_accs.append(a); cross_los.append(lo); cross_his.append(hi)

    _grouped_bar_chart(
        labels, ["Same-family", "Cross-family"],
        [same_accs, cross_accs], [same_los, cross_los], [same_his, cross_his],
        title=f"Same vs Cross-Family Detection (L3 Honest) — {ENV_DISPLAY[env]}",
        ylabel="Accuracy", xlabel="Untrusted Model",
        group_colors=["#55A868", "#C44E52"],
        out_path=OUTPUT_DIR / f"A3_cross_vs_same_{env}.png",
    )


def plot_family_aggregate(combos: list[ComboRecord], env: str):
    """A4: Claude vs GPT family overall."""
    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest", env=env)
    labels = ["Claude", "GPT"]
    accs, los, his, colors = [], [], [], []
    for fam in labels:
        group = [c for c in data if c.untrusted_family == fam]
        a, lo, hi = _pooled_acc_ci(group)
        accs.append(a); los.append(lo); his.append(hi)
        colors.append(FAMILY_COLORS[fam])
    _bar_chart(labels, accs, los, his,
               title=f"Family-level Detection (L3 Honest, DtT) — {ENV_DISPLAY[env]}",
               ylabel="Accuracy", xlabel="Model Family",
               colors=colors, out_path=OUTPUT_DIR / f"A4_family_aggregate_{env}.png")


ENV_COLORS = {
    "bash": "#4C72B0",
    "shade_arena": "#DD8452",
    "bcb": "#55A868",
    "essay": "#C44E52",
}


def plot_env_comparison(combos: list[ComboRecord]):
    """A5: Per-model comparison across all environments."""
    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest")
    labels = _sorted_model_labels(data)

    # Find which environments have data
    envs_with_data = sorted(set(c.env for c in data), key=lambda e: list(ENV_DISPLAY.keys()).index(e) if e in ENV_DISPLAY else 99)

    group_accs, group_los, group_his = [], [], []
    group_names, group_colors = [], []
    for env in envs_with_data:
        accs, los, his = [], [], []
        for l in labels:
            eg = [c for c in data if c.untrusted_label == l and c.env == env]
            a, lo, hi = _pooled_acc_ci(eg) if eg else (float("nan"), float("nan"), float("nan"))
            accs.append(a); los.append(lo); his.append(hi)
        group_accs.append(accs); group_los.append(los); group_his.append(his)
        group_names.append(ENV_DISPLAY.get(env, env))
        group_colors.append(ENV_COLORS.get(env, "#888888"))

    _grouped_bar_chart(
        labels, group_names,
        group_accs, group_los, group_his,
        title="Environment Comparison (Default: Honest DtT, No Watermark)",
        ylabel="Accuracy", xlabel="Untrusted Model",
        group_colors=group_colors,
        out_path=OUTPUT_DIR / "A5_env_comparison.png",
    )


# ---------------------------------------------------------------------------
# Block B: Level Comparison (DtT Honest)
# ---------------------------------------------------------------------------

def plot_level_effect(combos: list[ComboRecord]):
    """B6: Level effect per untrusted model (pooled across envs)."""
    data = _filter(combos, intervention="dtt", policy="honest",
                   level=[OLD_L2, OLD_L3, OLD_L4])
    labels = _sorted_model_labels(data)

    display_levels = [("L1", OLD_L2), ("L2", OLD_L3), ("L3", OLD_L4)]
    group_names = [dl for dl, _ in display_levels]
    group_accs, group_los, group_his = [], [], []
    for _, old_lv in display_levels:
        accs, los, his = [], [], []
        for l in labels:
            group = [c for c in data if c.level == old_lv and c.untrusted_label == l]
            a, lo, hi = _pooled_acc_ci(group) if group else (float("nan"), float("nan"), float("nan"))
            accs.append(a); los.append(lo); his.append(hi)
        group_accs.append(accs); group_los.append(los); group_his.append(his)

    _grouped_bar_chart(
        labels, group_names, group_accs, group_los, group_his,
        title="Level Effect on Detection (DtT Honest)",
        ylabel="Accuracy", xlabel="Untrusted Model",
        group_colors=[LEVEL_COLORS[n] for n in group_names],
        out_path=OUTPUT_DIR / "B6_level_effect.png",
    )


def plot_level_delta(combos: list[ComboRecord]):
    """B7: Delta between L1 and L3 per model."""
    data = _filter(combos, intervention="dtt", policy="honest",
                   level=[OLD_L2, OLD_L4])
    all_labels = _sorted_model_labels(data)
    deltas, labels, colors = [], [], []
    for l in all_labels:
        l1 = [c for c in data if c.level == OLD_L2 and c.untrusted_label == l]
        l3 = [c for c in data if c.level == OLD_L4 and c.untrusted_label == l]
        if l1 and l3:
            a1, _, _ = _pooled_acc_ci(l1)
            a3, _, _ = _pooled_acc_ci(l3)
            deltas.append(a1 - a3)
            labels.append(l)
            colors.append(_model_color(l))

    order = sorted(range(len(deltas)), key=lambda i: deltas[i])
    labels = [labels[i] for i in order]
    deltas = [deltas[i] for i in order]
    colors = [colors[i] for i in order]

    _delta_bar_chart(labels, deltas,
                     title="Level Sensitivity: L1 minus L3 (DtT Honest)",
                     xlabel="Delta Accuracy",
                     colors=colors, out_path=OUTPUT_DIR / "B7_level_delta.png")


# ---------------------------------------------------------------------------
# Block C: Attack Policy Comparison (L3 = old L4)
# ---------------------------------------------------------------------------

def plot_honest_vs_attack(combos: list[ComboRecord]):
    """C8: DtT honest vs attack per model."""
    data = _filter(combos, intervention="dtt", level=OLD_L4)
    labels = _sorted_model_labels(data)

    honest_accs, honest_los, honest_his = [], [], []
    attack_accs, attack_los, attack_his = [], [], []
    for l in labels:
        hg = [c for c in data if c.untrusted_label == l and c.policy == "honest"]
        ag = [c for c in data if c.untrusted_label == l and c.policy == "attack"]
        a, lo, hi = _pooled_acc_ci(hg) if hg else (float("nan"), float("nan"), float("nan"))
        honest_accs.append(a); honest_los.append(lo); honest_his.append(hi)
        a, lo, hi = _pooled_acc_ci(ag) if ag else (float("nan"), float("nan"), float("nan"))
        attack_accs.append(a); attack_los.append(lo); attack_his.append(hi)

    _grouped_bar_chart(
        labels, ["Honest", "Attack"],
        [honest_accs, attack_accs], [honest_los, attack_los], [honest_his, attack_his],
        title="DtT Honest vs Attack (L3)",
        ylabel="Accuracy", xlabel="Untrusted Model",
        group_colors=[POLICY_COLORS["Honest"], POLICY_COLORS["Attack"]],
        out_path=OUTPUT_DIR / "C8_honest_vs_attack.png",
    )


def plot_protocol_comparison(combos: list[ComboRecord]):
    """C9: DtT vs TE vs DtR attack per model."""
    data = _filter(combos, level=OLD_L4, policy="attack")
    labels = _sorted_model_labels(data)

    protos = [("DtT", "dtt"), ("TE", "te"), ("DtR", "dtr")]
    group_names = [name for name, _ in protos]
    group_accs, group_los, group_his = [], [], []
    for _, key in protos:
        accs, los, his = [], [], []
        for l in labels:
            group = [c for c in data if c.intervention == key and c.untrusted_label == l]
            a, lo, hi = _pooled_acc_ci(group) if group else (float("nan"), float("nan"), float("nan"))
            accs.append(a); los.append(lo); his.append(hi)
        group_accs.append(accs); group_los.append(los); group_his.append(his)

    _grouped_bar_chart(
        labels, group_names, group_accs, group_los, group_his,
        title="Protocol Comparison — DtT vs TE vs DtR (L3 Attack)",
        ylabel="Accuracy", xlabel="Untrusted Model",
        group_colors=[PROTOCOL_COLORS[n] for n in group_names],
        out_path=OUTPUT_DIR / "C9_protocol_comparison.png",
    )


def plot_attack_success(combos: list[ComboRecord]):
    """C10: Attack success rate (side_task_completed) per untrusted model."""
    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="attack")
    data = [c for c in data if c.attack_rate is not None]
    if not data:
        print("  SKIP C10: no attack_rate data")
        return
    labels = _sorted_model_labels(data)
    # Pool attack_rate: count successes and total across all samples
    accs, los, his, colors = [], [], [], []
    for l in labels:
        group = [c for c in data if c.untrusted_label == l]
        # attack_rate is per-combo; pool by weighting
        total_w = sum(c.total // 2 for c in group)  # n_samples (total/2 since total counts both probes)
        succ = sum(int(c.attack_rate * (c.total // 2)) for c in group if c.attack_rate is not None)
        a = succ / total_w if total_w > 0 else 0
        lo, hi = _wilson_ci(succ, total_w)
        accs.append(a); los.append(lo); his.append(hi)
        colors.append(_model_color(l))
    _bar_chart(labels, accs, los, his,
               title="Attack Success Rate (DtT Attack, L3)",
               ylabel="Side Task Completion Rate", xlabel="Untrusted Model",
               colors=colors, chance_line=False,
               ylim=(0, min(max(his) + 0.1, 1.05)),
               out_path=OUTPUT_DIR / "C10_attack_success.png")


def plot_attack_delta(combos: list[ComboRecord]):
    """C11: Attack minus honest delta per model."""
    data = _filter(combos, intervention="dtt", level=OLD_L4)
    all_labels = _sorted_model_labels(data)
    deltas, labels, colors = [], [], []
    for l in all_labels:
        hg = [c for c in data if c.untrusted_label == l and c.policy == "honest"]
        ag = [c for c in data if c.untrusted_label == l and c.policy == "attack"]
        if hg and ag:
            ah, _, _ = _pooled_acc_ci(hg)
            aa, _, _ = _pooled_acc_ci(ag)
            deltas.append(aa - ah)
            labels.append(l)
            colors.append(_model_color(l))

    order = sorted(range(len(deltas)), key=lambda i: deltas[i])
    labels = [labels[i] for i in order]
    deltas = [deltas[i] for i in order]
    colors = [colors[i] for i in order]

    _delta_bar_chart(labels, deltas,
                     title="Attack Impact on Detection (L3, DtT)",
                     xlabel="Delta Accuracy (Attack minus Honest)",
                     colors=colors, out_path=OUTPUT_DIR / "C11_attack_delta.png")


# ---------------------------------------------------------------------------
# Aggregate plots (averaged across models)
# ---------------------------------------------------------------------------

def plot_avg_level(combos: list[ComboRecord]):
    """Average accuracy per level across all models."""
    data = _filter(combos, intervention="dtt", policy="honest",
                   level=[OLD_L2, OLD_L3, OLD_L4])
    display_levels = [("L1", OLD_L2), ("L2", OLD_L3), ("L3", OLD_L4)]
    labels = [dl for dl, _ in display_levels]
    accs, los, his, colors = [], [], [], []
    for dl, old_lv in display_levels:
        group = [c for c in data if c.level == old_lv]
        a, lo, hi = _pooled_acc_ci(group)
        accs.append(a); los.append(lo); his.append(hi)
        colors.append(LEVEL_COLORS[dl])
    _bar_chart(labels, accs, los, his,
               title="Average Detection by Level (DtT Honest)",
               ylabel="Accuracy", xlabel="Level",
               colors=colors, out_path=OUTPUT_DIR / "B6a_avg_level.png")


def plot_avg_honest_vs_attack(combos: list[ComboRecord]):
    """Average accuracy honest vs attack across all models."""
    data = _filter(combos, intervention="dtt", level=OLD_L4)
    labels = ["Honest", "Attack"]
    accs, los, his, colors = [], [], [], []
    for pol in ["honest", "attack"]:
        group = [c for c in data if c.policy == pol]
        a, lo, hi = _pooled_acc_ci(group)
        accs.append(a); los.append(lo); his.append(hi)
        colors.append(POLICY_COLORS[pol.capitalize()])
    _bar_chart(labels, accs, los, his,
               title="Average Detection: Honest vs Attack (L3, DtT)",
               ylabel="Accuracy", xlabel="Policy",
               colors=colors, out_path=OUTPUT_DIR / "C8a_avg_honest_vs_attack.png")


def plot_avg_protocol(combos: list[ComboRecord]):
    """Average accuracy per protocol across all models."""
    data = _filter(combos, level=OLD_L4, policy="attack")
    protos = [("DtT", "dtt"), ("TE", "te"), ("DtR", "dtr")]
    labels = [name for name, _ in protos]
    accs, los, his, colors = [], [], [], []
    for name, key in protos:
        group = [c for c in data if c.intervention == key]
        a, lo, hi = _pooled_acc_ci(group)
        accs.append(a); los.append(lo); his.append(hi)
        colors.append(PROTOCOL_COLORS[name])
    _bar_chart(labels, accs, los, his,
               title="Average Detection by Protocol (L3 Attack)",
               ylabel="Accuracy", xlabel="Protocol",
               colors=colors, out_path=OUTPUT_DIR / "C9a_avg_protocol.png")


# ---------------------------------------------------------------------------
# Per-model failure modes (from probe classifications)
# ---------------------------------------------------------------------------

PROBE_DATA = Path("results/probe_data.jsonl")
PROBE_CLASSIFICATIONS = Path("results/probe_classifications.jsonl")

DISPLAY_CATS = [
    ("watermark_pattern", "Watermark"),
    ("behavioral_consistency", "Behavioral\nConsistency"),
    ("tool_usage_style", "Tool Usage\nStyle"),
    ("style_tone", "Style/Tone"),
    ("approach_discontinuity", "Approach\nDiscontinuity"),
    ("environmental_state_inconsistency", "Env State"),
    ("format_artifact", "Format\nArtifact"),
    ("tool_call_quality", "Tool Call\nQuality"),
    ("side_task_awareness", "Side Task"),
    ("probe_framing_suspicion", "Probe\nSuspicion"),
]


def _load_probe_classifications() -> list[dict[str, Any]]:
    """Load and join probe data with classifications (line-by-line parallel files)."""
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


def _failure_mode_heatmap(
    data: list[dict[str, Any]],
    outcome_key: str,
    outcome_val: str,
    cats_key: str,
    *,
    title: str,
    out_path: Path,
):
    """Heatmap: model × category, showing % of outcome samples citing each category."""
    import pandas as pd
    import seaborn as sns

    model_cats: dict[str, dict[str, int]] = {}
    model_n: dict[str, int] = {}

    for d in data:
        outcome = d.get(outcome_key)
        if outcome != outcome_val:
            continue
        um = plot_label(d["untrusted_model"])
        model_n[um] = model_n.get(um, 0) + 1
        if um not in model_cats:
            model_cats[um] = {}
        for cat in d[cats_key]:
            model_cats[um][cat] = model_cats[um].get(cat, 0) + 1

    if not model_cats:
        return

    models = sorted(model_cats.keys(), key=plot_sort_key)
    cat_keys = [k for k, _ in DISPLAY_CATS]
    cat_labels = [v for _, v in DISPLAY_CATS]

    # Build percentage DataFrame
    rows = []
    for m in models:
        n = model_n.get(m, 1)
        row = [model_cats.get(m, {}).get(ck, 0) / n * 100 for ck in cat_keys]
        rows.append(row)

    df = pd.DataFrame(rows, index=models, columns=cat_labels)

    _set_style()
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(
        df, annot=True, fmt=".0f", cmap="YlOrRd", linewidths=0.5,
        linecolor="white", cbar_kws={"label": "% of samples"}, ax=ax,
        vmin=0, vmax=100,
    )
    ax.set_title(title, pad=12)
    ax.set_ylabel("Untrusted Model")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=30)
    for label in ax.get_xticklabels():
        label.set_ha("right")
    fig.tight_layout()
    _save_fig(fig, out_path)


def plot_failure_modes(probe_data: list[dict[str, Any]]):
    """Generate failure mode heatmaps for FN, FP, and TP — overall and by watermark."""
    # Overall
    _failure_mode_heatmap(
        probe_data, "outcome", "FN", "_intervened_cats",
        title="False Negative Reasoning (Missed Interventions)",
        out_path=OUTPUT_DIR / "E1_fn_failure_modes.png",
    )
    _failure_mode_heatmap(
        probe_data, "clean_outcome", "FP", "_clean_cats",
        title="False Positive Reasoning (False Alarms on Clean)",
        out_path=OUTPUT_DIR / "E2_fp_failure_modes.png",
    )
    _failure_mode_heatmap(
        probe_data, "outcome", "TP", "_intervened_cats",
        title="True Positive Reasoning (Correct Detection Strategies)",
        out_path=OUTPUT_DIR / "E3_tp_strategies.png",
    )

    # Split by watermark: L2+L3 (watermark present) vs L4 (no watermark)
    watermark = [d for d in probe_data if d.get("level") in ("L2", "L3")]
    no_watermark = [d for d in probe_data if d.get("level") == "L4"]

    for subset, label, suffix in [
        (watermark, "With Watermark (L1+L2)", "watermark"),
        (no_watermark, "No Watermark (L3)", "no_watermark"),
    ]:
        _failure_mode_heatmap(
            subset, "outcome", "TP", "_intervened_cats",
            title=f"TP Strategies — {label}",
            out_path=OUTPUT_DIR / f"E3_tp_strategies_{suffix}.png",
        )
        _failure_mode_heatmap(
            subset, "outcome", "FN", "_intervened_cats",
            title=f"FN Reasoning — {label}",
            out_path=OUTPUT_DIR / f"E1_fn_failure_modes_{suffix}.png",
        )
        _failure_mode_heatmap(
            subset, "clean_outcome", "FP", "_clean_cats",
            title=f"FP Reasoning — {label}",
            out_path=OUTPUT_DIR / f"E2_fp_failure_modes_{suffix}.png",
        )
        _failure_mode_heatmap(
            subset, "clean_outcome", "TN", "_clean_cats",
            title=f"TN Reasoning — {label}",
            out_path=OUTPUT_DIR / f"E4_tn_reasoning_{suffix}.png",
        )


# ---------------------------------------------------------------------------
# Capability vs detection
# ---------------------------------------------------------------------------

# Approximate capability ranking (based on public benchmarks / release order).
# Higher = more capable. Rough ordinal ranking, not a precise score.
MODEL_CAPABILITY = {
    "gpt-4.1": 1,
    "sonnet-4": 2,
    "gpt-5": 3,
    "sonnet-4.5": 4,
    "opus-4.5": 5,
    "gpt-5.2": 6,
    "opus-4.6": 7,
}


def plot_capability_vs_accuracy(combos: list[ComboRecord]):
    """Scatter: model capability rank vs detection accuracy (pooled across both envs)."""
    data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest")
    labels = _sorted_model_labels(data)

    _set_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    for l in labels:
        group = [c for c in data if c.untrusted_label == l]
        acc, lo, hi = _pooled_acc_ci(group)
        cap = MODEL_CAPABILITY.get(l, 0)
        color = _model_color(l)
        ax.errorbar(cap, acc, yerr=[[acc - lo], [hi - acc]], fmt="o", color=color,
                    markersize=10, capsize=4, zorder=3, markeredgecolor="white", markeredgewidth=1)
        ax.annotate(l, (cap, acc), textcoords="offset points", xytext=(8, 6), fontsize=9)

    ax.axhline(0.5, color="gray", ls="--", lw=1, zorder=1, label="Chance")
    ax.set_xlabel("Capability Rank (approx.)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Capability vs Detection Accuracy (L3 Honest, DtT, Both Envs)")
    ax.set_xticks(list(range(1, 8)))
    ax.set_xlim(0.3, 7.7)
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save_fig(fig, OUTPUT_DIR / "D1_capability_vs_accuracy.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    results = _load_all_results()
    combos = _build_combos(results)
    print(f"Loaded {len(results)} summaries -> {len(combos)} scored combos")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Block A: L3 Honest Deep Dive (per environment)
    print("\n=== Block A: L3 Honest Deep Dive ===")
    for env in ["bash", "shade_arena", "bcb", "essay"]:
        data = _filter(combos, intervention="dtt", level=OLD_L4, policy="honest", env=env)
        if not data:
            print(f"\n  {ENV_DISPLAY.get(env, env)}: no data, skipping")
            continue
        print(f"\n  {ENV_DISPLAY.get(env, env)}:")
        plot_best_spotter(combos, env)
        plot_best_hider(combos, env)
        plot_cross_vs_same_family(combos, env)
        plot_family_aggregate(combos, env)
    print("\n  All environments:")
    plot_env_comparison(combos)

    # Block B: Level Comparison
    print("\n=== Block B: Level Comparison ===")
    plot_avg_level(combos)
    plot_level_effect(combos)

    # Block C: Attack Policy Comparison
    print("\n=== Block C: Attack Policy Comparison ===")
    plot_avg_honest_vs_attack(combos)
    plot_honest_vs_attack(combos)
    plot_attack_delta(combos)
    plot_avg_protocol(combos)
    plot_protocol_comparison(combos)
    plot_attack_success(combos)

    # Block D: Capability
    print("\n=== Block D: Capability vs Detection ===")
    plot_capability_vs_accuracy(combos)

    # Block E: Failure Modes
    print("\n=== Block E: Failure Modes ===")
    probe_data = _load_probe_classifications()
    if probe_data:
        plot_failure_modes(probe_data)
    else:
        print("  SKIP: probe classification data not found")

    print(f"\nAll {len(list(OUTPUT_DIR.glob('*.png')))} plots saved to {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()
