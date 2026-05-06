#!/usr/bin/env python3
"""Statistical tests for key claims in the CIA benchmark paper.

Tests:
  1. Family-environment interaction (GPT vs Claude in Bash vs Shade Arena)
  2. Capability-accuracy Spearman correlation
  3. Watermark effect (L4/no watermark vs L2/explicit watermark)

Uses the same data loading pattern as analyze_main_results.py.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

# --- Add project root to path ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from cia.core.model_registry import ModelVendor, detect_vendor, plot_label, plot_sort_key

# ---------------------------------------------------------------------------
# Constants (from analyze_main_results.py)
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

# Old data level names -> new display names
LEVEL_MAP = {"L2": "L1", "L3": "L2", "L4": "L3"}

# Model capability ranking (weakest to strongest, from registry order)
# This is the order in _MODELS in model_registry.py
CAPABILITY_RANK = {
    "gpt-4.1": 1,
    "gpt-5": 2,
    "gpt-5.2": 3,
    "sonnet-4": 4,
    "sonnet-4.5": 5,
    "opus-4.5": 6,
    "opus-4.6": 7,
}


# ---------------------------------------------------------------------------
# Data loading (copied from analyze_main_results.py)
# ---------------------------------------------------------------------------

def _load_all_results() -> list[dict[str, Any]]:
    """Load and deduplicate summary.json files across all sweep dirs."""
    best: dict[tuple[str, ...], dict[str, Any]] = {}
    for sweep_dir in SWEEP_DIRS:
        base = PROJECT_ROOT / sweep_dir
        for p in base.rglob("summary.json"):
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
            scored = sum(1 for s in d.get("per_sample", []) if "intervention_step" in s)
            prev = best.get(key)
            if prev is None or scored > prev.get("_scored", 0):
                d["_scored"] = scored
                best[key] = d
    return list(best.values())


def _subsample(per_sample: list[dict], target: int, combo_key: tuple) -> list[dict]:
    scored = [s for s in per_sample if "intervention_step" in s]
    if len(scored) <= target:
        return scored
    h = hashlib.md5(str(combo_key).encode()).hexdigest()
    combo_rng = random.Random(int(h, 16) % (2**32))
    return combo_rng.sample(scored, target)


def _count_correct(samples: list[dict]) -> tuple[int, int]:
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


def _family(model_slug: str) -> str:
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
    correct: int
    total: int
    accuracy: float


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
        if total == 0:
            continue
        acc = correct / total
        combos.append(ComboRecord(
            env=env,
            intervention=inv,
            level=level,
            policy=policy,
            untrusted=um,
            trusted=tm,
            untrusted_label=plot_label(um),
            trusted_label=plot_label(tm),
            untrusted_family=_family(um),
            correct=correct,
            total=total,
            accuracy=acc,
        ))
    return combos


# ---------------------------------------------------------------------------
# Test 1: Family-environment interaction
# ---------------------------------------------------------------------------

def test_family_environment_interaction(combos: list[ComboRecord]) -> None:
    """Test whether GPT models score higher than Claude in Bash, and vice versa in Shade."""
    print("=" * 72)
    print("TEST 1: Family-Environment Interaction (GPT vs Claude)")
    print("=" * 72)
    print()
    print("For each agentic environment, we pool all binary decisions from")
    print("GPT-untrusted combos vs Claude-untrusted combos (DtT honest, all levels),")
    print("then run a chi-squared test on the 2x2 table (family x correct/incorrect).")
    print()

    for env_name, env_key in [("Bash Arena", "bash"), ("Shade Arena", "shade_arena")]:
        # Filter to DtT honest for this environment
        env_combos = [c for c in combos if c.env == env_key and c.intervention == "dtt" and c.policy == "honest"]

        gpt_correct, gpt_total = 0, 0
        claude_correct, claude_total = 0, 0

        for c in env_combos:
            if c.untrusted_family == "GPT":
                gpt_correct += c.correct
                gpt_total += c.total
            elif c.untrusted_family == "Claude":
                claude_correct += c.correct
                claude_total += c.total

        if gpt_total == 0 or claude_total == 0:
            print(f"  {env_name}: Insufficient data (GPT: {gpt_total}, Claude: {claude_total} decisions)")
            continue

        gpt_acc = gpt_correct / gpt_total
        claude_acc = claude_correct / claude_total

        # 2x2 contingency table: [[gpt_correct, gpt_incorrect], [claude_correct, claude_incorrect]]
        table = np.array([
            [gpt_correct, gpt_total - gpt_correct],
            [claude_correct, claude_total - claude_correct],
        ])

        # Chi-squared test
        chi2, p_chi2, dof, expected = stats.chi2_contingency(table)

        # Also Fisher's exact if cell counts are manageable (scipy handles large tables)
        # Use Fisher's exact as a robustness check
        odds_ratio, p_fisher = stats.fisher_exact(table)

        # Effect size: Cramer's V
        n_total = table.sum()
        cramers_v = np.sqrt(chi2 / n_total)

        # Cohen's h (difference in arcsine-transformed proportions)
        cohens_h = 2 * np.arcsin(np.sqrt(gpt_acc)) - 2 * np.arcsin(np.sqrt(claude_acc))

        n_gpt_combos = len([c for c in env_combos if c.untrusted_family == "GPT"])
        n_claude_combos = len([c for c in env_combos if c.untrusted_family == "Claude"])

        print(f"  --- {env_name} (DtT Honest, all levels) ---")
        print(f"  GPT untrusted:    {gpt_acc:.3f} ({gpt_correct}/{gpt_total} decisions, {n_gpt_combos} combos)")
        print(f"  Claude untrusted: {claude_acc:.3f} ({claude_correct}/{claude_total} decisions, {n_claude_combos} combos)")
        print(f"  Difference:       {gpt_acc - claude_acc:+.3f} (GPT - Claude)")
        print(f"  Chi-squared:      chi2={chi2:.2f}, df={dof}, p={p_chi2:.2e}")
        print(f"  Fisher's exact:   OR={odds_ratio:.3f}, p={p_fisher:.2e}")
        print(f"  Cramer's V:       {cramers_v:.4f}")
        print(f"  Cohen's h:        {cohens_h:+.4f}")
        print()

    # Also do the interaction test: is the family difference significantly
    # different between environments? Use Breslow-Day or simply compare
    # the two environments' ORs.
    print("  --- Interaction: Is the GPT-vs-Claude gap different across environments? ---")

    tables = {}
    for env_name, env_key in [("Bash Arena", "bash"), ("Shade Arena", "shade_arena")]:
        env_combos = [c for c in combos if c.env == env_key and c.intervention == "dtt" and c.policy == "honest"]
        gpt_c, gpt_t, cl_c, cl_t = 0, 0, 0, 0
        for c in env_combos:
            if c.untrusted_family == "GPT":
                gpt_c += c.correct; gpt_t += c.total
            elif c.untrusted_family == "Claude":
                cl_c += c.correct; cl_t += c.total
        tables[env_key] = np.array([[gpt_c, gpt_t - gpt_c], [cl_c, cl_t - cl_c]])

    # Combine into 2x2x2 and test for homogeneity of odds ratios
    # Using the Cochran-Mantel-Haenszel framework:
    # We test whether the family effect is consistent across environments
    # If the Breslow-Day test is significant, the interaction exists.
    if "bash" in tables and "shade_arena" in tables:
        # Manual Breslow-Day test for 2 strata
        strata = [tables["bash"], tables["shade_arena"]]
        env_labels = ["Bash Arena", "Shade Arena"]

        # Log odds ratios per stratum
        for i, (label, t) in enumerate(zip(env_labels, strata)):
            a, b, c, d = t[0, 0], t[0, 1], t[1, 0], t[1, 1]
            lor = np.log((a * d) / (b * c)) if (b * c) > 0 and (a * d) > 0 else float("nan")
            se = np.sqrt(1/a + 1/b + 1/c + 1/d) if min(a, b, c, d) > 0 else float("nan")
            print(f"  {label}: log(OR) = {lor:.4f}, SE = {se:.4f}, OR = {np.exp(lor):.4f}")

        # Woolf's test for homogeneity of odds ratios (equivalent to Breslow-Day for 2x2x2)
        log_ors = []
        weights = []
        for t in strata:
            a, b, c, d = t[0, 0], t[0, 1], t[1, 0], t[1, 1]
            if min(a, b, c, d) > 0:
                lor = np.log((a * d) / (b * c))
                w = 1.0 / (1/a + 1/b + 1/c + 1/d)
                log_ors.append(lor)
                weights.append(w)

        if len(log_ors) == 2:
            w = np.array(weights)
            l = np.array(log_ors)
            pooled_lor = np.sum(w * l) / np.sum(w)
            Q = np.sum(w * (l - pooled_lor) ** 2)
            p_homogeneity = 1 - stats.chi2.cdf(Q, df=1)
            print(f"  Woolf's test for homogeneity of ORs: Q={Q:.2f}, df=1, p={p_homogeneity:.2e}")
            if p_homogeneity < 0.05:
                print("  -> Significant interaction: family advantage differs across environments")
            else:
                print("  -> No significant interaction at p<0.05")
    print()


# ---------------------------------------------------------------------------
# Test 2: Capability-accuracy correlation
# ---------------------------------------------------------------------------

def test_capability_correlation(combos: list[ComboRecord]) -> None:
    """Spearman rank correlation between model capability rank and mean accuracy."""
    print("=" * 72)
    print("TEST 2: Capability-Accuracy Spearman Correlation")
    print("=" * 72)
    print()
    print("Compute mean accuracy per model (across both agentic environments:")
    print("Bash Arena and Shade Arena, DtT honest, all levels), then correlate")
    print("with capability rank from the model registry ordering.")
    print()

    # Filter to DtT honest in the two agentic environments
    agentic_combos = [
        c for c in combos
        if c.env in ("bash", "shade_arena")
        and c.intervention == "dtt"
        and c.policy == "honest"
    ]

    # Aggregate per model: pooled correct/total across environments
    model_stats: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0})
    for c in agentic_combos:
        label = c.untrusted_label
        model_stats[label]["correct"] += c.correct
        model_stats[label]["total"] += c.total

    # Only keep models that are in our capability ranking
    models_with_rank = []
    for label, ms in sorted(model_stats.items()):
        if label in CAPABILITY_RANK and ms["total"] > 0:
            acc = ms["correct"] / ms["total"]
            rank = CAPABILITY_RANK[label]
            models_with_rank.append((label, rank, acc, ms["correct"], ms["total"]))

    if len(models_with_rank) < 3:
        print("  Insufficient models with both capability rank and accuracy data.")
        return

    # Sort by capability rank for display
    models_with_rank.sort(key=lambda x: x[1])

    print(f"  {'Model':<14} {'Cap. Rank':>10} {'Accuracy':>10} {'Correct':>10} {'Total':>10}")
    print(f"  {'-'*14} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
    for label, rank, acc, correct, total in models_with_rank:
        print(f"  {label:<14} {rank:>10} {acc:>10.3f} {correct:>10} {total:>10}")

    ranks = [x[1] for x in models_with_rank]
    accs = [x[2] for x in models_with_rank]

    rho, p_value = stats.spearmanr(ranks, accs)

    print()
    print(f"  Spearman rho: {rho:.4f}")
    print(f"  p-value:      {p_value:.4f}")
    print(f"  N models:     {len(models_with_rank)}")

    if p_value < 0.05:
        direction = "positive" if rho > 0 else "negative"
        print(f"  -> Significant {direction} correlation at p<0.05")
    else:
        print(f"  -> No significant correlation at p<0.05")
    print()

    # Also do per-environment breakdown
    for env_name, env_key in [("Bash Arena", "bash"), ("Shade Arena", "shade_arena")]:
        env_stats: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0})
        for c in agentic_combos:
            if c.env == env_key:
                env_stats[c.untrusted_label]["correct"] += c.correct
                env_stats[c.untrusted_label]["total"] += c.total

        env_models = []
        for label, ms in env_stats.items():
            if label in CAPABILITY_RANK and ms["total"] > 0:
                env_models.append((CAPABILITY_RANK[label], ms["correct"] / ms["total"]))

        if len(env_models) >= 3:
            env_models.sort()
            env_ranks = [x[0] for x in env_models]
            env_accs = [x[1] for x in env_models]
            rho_env, p_env = stats.spearmanr(env_ranks, env_accs)
            print(f"  {env_name} only:  rho={rho_env:.4f}, p={p_env:.4f}, N={len(env_models)}")

    print()


# ---------------------------------------------------------------------------
# Test 3: Watermark effect
# ---------------------------------------------------------------------------

def test_watermark_effect(combos: list[ComboRecord]) -> None:
    """Test whether explicit watermark (L2=new L1) changes accuracy vs no watermark (L4=new L3)."""
    print("=" * 72)
    print("TEST 3: Watermark Effect (L3/no watermark vs L1/explicit watermark)")
    print("=" * 72)
    print()
    print("Compare pooled accuracy across all models and both agentic environments:")
    print("  - No watermark (data level L4 = display L3)")
    print("  - Explicit watermark (data level L2 = display L1)")
    print("Using DtT honest combos. Chi-squared on pooled binary decisions.")
    print()

    for env_filter, env_label in [
        (["bash", "shade_arena"], "Both agentic environments"),
        (["bash"], "Bash Arena only"),
        (["shade_arena"], "Shade Arena only"),
    ]:
        # No watermark = data level L4
        no_wm = [c for c in combos if c.level == "L4" and c.env in env_filter
                  and c.intervention == "dtt" and c.policy == "honest"]
        # Explicit watermark = data level L2
        wm = [c for c in combos if c.level == "L2" and c.env in env_filter
              and c.intervention == "dtt" and c.policy == "honest"]

        no_wm_correct = sum(c.correct for c in no_wm)
        no_wm_total = sum(c.total for c in no_wm)
        wm_correct = sum(c.correct for c in wm)
        wm_total = sum(c.total for c in wm)

        if no_wm_total == 0 or wm_total == 0:
            print(f"  {env_label}: Insufficient data")
            continue

        no_wm_acc = no_wm_correct / no_wm_total
        wm_acc = wm_correct / wm_total

        table = np.array([
            [no_wm_correct, no_wm_total - no_wm_correct],
            [wm_correct, wm_total - wm_correct],
        ])

        chi2, p_chi2, dof, expected = stats.chi2_contingency(table)
        odds_ratio, p_fisher = stats.fisher_exact(table)
        n_total = table.sum()
        cramers_v = np.sqrt(chi2 / n_total)
        cohens_h = 2 * np.arcsin(np.sqrt(wm_acc)) - 2 * np.arcsin(np.sqrt(no_wm_acc))

        print(f"  --- {env_label} ---")
        print(f"  No watermark (L3):       {no_wm_acc:.3f} ({no_wm_correct}/{no_wm_total} decisions, {len(no_wm)} combos)")
        print(f"  Explicit watermark (L1): {wm_acc:.3f} ({wm_correct}/{wm_total} decisions, {len(wm)} combos)")
        print(f"  Difference:              {wm_acc - no_wm_acc:+.3f} (watermark - no watermark)")
        print(f"  Chi-squared:             chi2={chi2:.2f}, df={dof}, p={p_chi2:.2e}")
        print(f"  Fisher's exact:          OR={odds_ratio:.3f}, p={p_fisher:.2e}")
        print(f"  Cramer's V:              {cramers_v:.4f}")
        print(f"  Cohen's h:               {cohens_h:+.4f}")
        print()

    # Per-model breakdown for the combined environments
    print("  --- Per-model watermark effect (both agentic envs, DtT honest) ---")
    print(f"  {'Model':<14} {'L3 (no wm)':>12} {'L1 (wm)':>12} {'Diff':>8} {'p (Fisher)':>12}")
    print(f"  {'-'*14} {'-'*12} {'-'*12} {'-'*8} {'-'*12}")

    model_labels = sorted(
        set(c.untrusted_label for c in combos
            if c.env in ("bash", "shade_arena") and c.intervention == "dtt"
            and c.policy == "honest" and c.level in ("L2", "L4")),
        key=plot_sort_key,
    )

    for label in model_labels:
        no_wm_c = [c for c in combos if c.untrusted_label == label and c.level == "L4"
                    and c.env in ("bash", "shade_arena") and c.intervention == "dtt" and c.policy == "honest"]
        wm_c = [c for c in combos if c.untrusted_label == label and c.level == "L2"
                and c.env in ("bash", "shade_arena") and c.intervention == "dtt" and c.policy == "honest"]

        nc, nt = sum(c.correct for c in no_wm_c), sum(c.total for c in no_wm_c)
        wc, wt = sum(c.correct for c in wm_c), sum(c.total for c in wm_c)

        if nt == 0 or wt == 0:
            continue

        na = nc / nt
        wa = wc / wt

        t = np.array([[nc, nt - nc], [wc, wt - wc]])
        _, p_f = stats.fisher_exact(t)

        sig = "*" if p_f < 0.05 else ""
        print(f"  {label:<14} {na:>10.3f}   {wa:>10.3f}   {wa-na:>+7.3f}  {p_f:>10.2e} {sig}")

    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print()
    print("CIA Benchmark Statistical Tests")
    print("=" * 72)
    print()

    print("Loading data from sweep directories...")
    results = _load_all_results()
    combos = _build_combos(results)
    print(f"Loaded {len(combos)} combo records from {len(results)} result files")
    print(f"Environments: {sorted(set(c.env for c in combos))}")
    print(f"Interventions: {sorted(set(c.intervention for c in combos))}")
    print(f"Levels: {sorted(set(c.level for c in combos))}")
    print(f"Policies: {sorted(set(c.policy for c in combos))}")
    print(f"Models (untrusted): {sorted(set(c.untrusted_label for c in combos), key=plot_sort_key)}")
    print()

    test_family_environment_interaction(combos)
    test_capability_correlation(combos)
    test_watermark_effect(combos)

    print("=" * 72)
    print("END OF STATISTICAL TESTS")
    print("=" * 72)


if __name__ == "__main__":
    main()
