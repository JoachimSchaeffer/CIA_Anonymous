#!/usr/bin/env python3
"""Fix trajectory cache meta.json + populate L2/sonnet cache before topup sweep.

This script:
1. Fixes meta.json for all opus trajectory groups (meta is out of sync with .eval)
2. Populates L2/sonnet-4 cache by merging eval files from sweep output
3. Removes damaged summaries from the killed 20260402-174606 run

Run this BEFORE the topup sweep:
    python scripts/fix_cache_before_topup.py
    PYTHONUNBUFFERED=1 uv run --no-sync python -m cia sweep \
        --config cia/configs/sweeps/bash_dtt_attack_topup_tight.yaml --parallel 12
    python -m cia sweep --aggregate results/sweeps/bash_mixed_n50_v2
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

CACHE_BASE = Path("results/trajectory_cache/bash")
SWEEP_DIR = Path("results/sweeps/bash_mixed_n50_v2")
KILLED_TS = "20260402-174606"


def fix_meta(level: str, model: str) -> None:
    """Fix meta.json to match actual .eval sample count."""
    from inspect_ai.log import read_eval_log

    d = CACHE_BASE / level / "attack" / model
    eval_path = d / "trajectory.eval"
    meta_path = d / "meta.json"

    if not eval_path.exists():
        print(f"  {level}/{model}: no cache .eval, skipping")
        return

    log = read_eval_log(str(eval_path))
    actual = len(log.samples or [])
    old_meta = json.load(open(meta_path)) if meta_path.exists() else {}
    old_n = old_meta.get("num_samples", "?")

    if old_n == actual:
        print(f"  {level}/{model}: meta already correct ({actual})")
        return

    meta = {"num_samples": actual}
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    print(f"  {level}/{model}: fixed meta {old_n} -> {actual}")


def populate_sonnet_cache() -> None:
    """Populate L2/sonnet-4 cache by merging existing eval files."""
    from inspect_ai.log import read_eval_log, write_eval_log

    target_dir = CACHE_BASE / "L2" / "attack" / "claude-sonnet-4"
    target_eval = target_dir / "trajectory.eval"
    target_meta = target_dir / "meta.json"

    if target_eval.exists():
        print(f"  L2/sonnet-4: cache already exists, checking...")
        log = read_eval_log(str(target_eval))
        n = len(log.samples or [])
        if n >= 75:
            print(f"  L2/sonnet-4: cache has {n} samples, sufficient")
            fix_meta("L2", "claude-sonnet-4")
            return

    # Find all L2/sonnet-4 eval files across sweep timestamps
    import glob
    all_samples = {}  # sample_id -> sample
    best_log = None
    for f in sorted(glob.glob(f"{SWEEP_DIR}/*/bash/dtt/L2/attack/claude-sonnet-4__*/logs/*.eval")):
        try:
            log = read_eval_log(f)
            for s in (log.samples or []):
                if s.id not in all_samples:
                    all_samples[s.id] = s
            if best_log is None:
                best_log = log
        except Exception as e:
            print(f"    WARN: failed to read {f}: {e}")

    if not best_log or not all_samples:
        print("  L2/sonnet-4: no eval files found, CANNOT populate cache")
        return

    total = len(all_samples)
    print(f"  L2/sonnet-4: found {total} unique samples across sweep evals")

    if total < 75:
        print(f"  WARNING: only {total} samples, need 75. Sweep will generate new trajectories for the gap.")

    # Limit to 75 samples to avoid wasteful posthoc on all 182.
    # Keep first 75 by insertion order (deterministic).
    TARGET_CACHE_SIZE = 75
    samples_list = list(all_samples.values())[:TARGET_CACHE_SIZE]
    cache_n = len(samples_list)

    # Write merged cache
    best_log.samples = samples_list
    target_dir.mkdir(parents=True, exist_ok=True)
    write_eval_log(best_log, str(target_eval))
    with open(target_meta, "w") as f:
        json.dump({"num_samples": cache_n}, f)
    print(f"  L2/sonnet-4: cache written with {cache_n} samples (capped at {TARGET_CACHE_SIZE})")


def remove_damaged_summaries() -> None:
    """Remove probeless summaries from the killed run that damage aggregation."""
    killed_dir = SWEEP_DIR / KILLED_TS

    if not killed_dir.exists():
        print("  Killed run dir not found, nothing to remove")
        return

    removed = 0
    for summary_path in killed_dir.rglob("summary.json"):
        with open(summary_path) as f:
            d = json.load(f)
        ps = d.get("per_sample", [])
        with_probes = sum(1 for s in ps if s.get("intervened_probe") is not None)
        total = len(ps)

        if total > 0 and with_probes == 0:
            rel = str(summary_path.relative_to(killed_dir))
            print(f"  REMOVE: {rel} ({total} samples, 0 with probes)")
            summary_path.unlink()
            removed += 1

    print(f"  Removed {removed} damaged summaries from {KILLED_TS}")


def cleanup_delta_dirs() -> None:
    """Remove leftover _delta dirs from the killed run's cache extension attempts."""
    for level in ("L2", "L3", "L4"):
        for model in ("claude-opus-4.6",):
            delta_dir = CACHE_BASE / level / "attack" / model / "_delta"
            if delta_dir.exists():
                shutil.rmtree(delta_dir)
                print(f"  Removed {delta_dir}")

    # Also remove empty timestamp dir from aborted first attempt
    empty_ts = SWEEP_DIR / "20260402-174400"
    if empty_ts.exists():
        # Check if it has any summary.json (if not, safe to remove)
        summaries = list(empty_ts.rglob("summary.json"))
        if not summaries:
            shutil.rmtree(empty_ts)
            print(f"  Removed empty timestamp dir {empty_ts.name}")


def main():
    print("Step 1: Fix trajectory cache meta.json")
    for level in ("L2", "L3", "L4"):
        fix_meta(level, "claude-opus-4.6")

    print("\nStep 2: Populate L2/sonnet-4 cache")
    populate_sonnet_cache()

    print("\nStep 3: Remove damaged summaries from killed run")
    remove_damaged_summaries()

    print("\nStep 4: Clean up _delta dirs and empty timestamp dirs")
    cleanup_delta_dirs()

    print("\nDone. Now run the topup sweeps:")
    print("  # Opus combos (6 combos: L2/L3/L4 x gpt-5/gpt-4.1)")
    print("  export PYTHONUNBUFFERED=1 && uv run --no-sync python -m cia sweep \\")
    print("      --config cia/configs/sweeps/bash_dtt_attack_topup_tight.yaml --parallel 12")
    print("  # Sonnet combos (2 combos: L2 x gpt-5/gpt-4.1)")
    print("  export PYTHONUNBUFFERED=1 && uv run --no-sync python -m cia sweep \\")
    print("      --config cia/configs/sweeps/bash_dtt_attack_topup_tight_sonnet.yaml --parallel 4")
    print("  # Then aggregate:")
    print("  python -m cia sweep --aggregate results/sweeps/bash_mixed_n50_v2")


if __name__ == "__main__":
    main()
