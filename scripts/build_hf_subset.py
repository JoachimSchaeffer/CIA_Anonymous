#!/usr/bin/env python3
"""Build the paper-subset HF artifact from raw sweep summaries.

Reproduces the slice that backs the figures in `scripts/plot_paper_figures.py`,
but applied with the dedup fix (skips summaries that have scored samples but
no populated `intervened_probe` / `clean_probe` fields). Each output row also
carries provenance pointers so a reader can find the underlying trajectory:

  - `source_summary` — path of the summary.json the row was built from
  - `combo_dir`      — directory containing that summary (sibling `logs/*.eval`)
  - `trajectory_cache` — `results/trajectory_cache/<env>/<level>/<policy>/<untrusted>/trajectory.eval`
                         (or null if no cached trajectory exists, e.g. shade)
  - `eval_log_paths` — list of `.eval` files under the combo dir, if any

The script writes:
  - results/ciabench_n50_v2.jsonl          per-sample data + provenance
  - results/ciabench_n50_v2_summary.csv    one row per condition (paper aggregate)
  - results/ciabench_n50_v2_manifest.json  build metadata (commit, seed, sweep dirs)

Usage::

    python scripts/build_hf_subset.py
    python scripts/build_hf_subset.py --out-dir results/release_v2
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Reuse the existing loader so this subset stays in lockstep with the figures.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_paper_figures import (  # noqa: E402
    SEED, SWEEP_DIRS, TARGET_N, _load_all_results,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAJECTORY_CACHE_ROOT = REPO_ROOT / "results" / "trajectory_cache"

# Paper scope: honest sweeps L2/L3/L4 (watermark variants are part of fig 4a),
# but attack-side protocols only contribute the default L4 condition.
def _in_paper_scope(intervention: str, level: str, policy: str) -> bool:
    if policy == "honest":
        return intervention == "dtt" and level in ("L2", "L3", "L4")
    if policy == "attack":
        return level == "L4" and intervention in ("dtt", "te", "dtr")
    return False


@dataclass(frozen=True)
class ComboKey:
    env: str
    intervention: str
    level: str
    policy: str
    untrusted: str
    trusted: str  # "ANY" for DtR (collapses trusted axis)

    def asdict(self) -> dict[str, str]:
        return {
            "environment": self.env, "intervention": self.intervention,
            "level": self.level, "policy": self.policy,
            "untrusted_model": self.untrusted, "trusted_model": self.trusted,
        }


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def _scored_count(per_sample: list[dict]) -> int:
    return sum(1 for s in per_sample if "intervention_step" in s)


def _probe_count(per_sample: list[dict], key: str) -> int:
    return sum(1 for s in per_sample if s.get(key) is not None)


def _policy_from_path(p: Path) -> str:
    for part in p.parts:
        if part in ("honest", "attack"):
            return part
    return "?"


def _key_from_summary(d: dict, p: Path) -> ComboKey | None:
    env = d.get("environment", "?")
    inv = d.get("intervention", "?")
    level = d.get("level", "?")
    um = d.get("untrusted_model", "?")
    tm = d.get("trusted_model", "?")
    policy = d.get("policy") or _policy_from_path(p)
    if "?" in (env, inv, level, policy, um) or um == "?":
        return None
    if inv == "dtr":
        tm = "ANY"  # DtR collapses the trusted axis (resamples from same model)
    return ComboKey(env, inv, level, policy, um, tm)


def _trajectory_cache_path(k: ComboKey) -> Path | None:
    """Cache key for trajectory generation is (env, level, policy, untrusted).

    The cache only exists for bash + bcb in the current repo state; shade
    trajectories live in the sweep dir's `logs/` subtree instead.
    """
    p = (TRAJECTORY_CACHE_ROOT / k.env / k.level / k.policy / k.untrusted
         / "trajectory.eval")
    return p if p.exists() else None


def _eval_logs_under(combo_dir: Path) -> list[str]:
    logs = combo_dir / "logs"
    if not logs.is_dir():
        return []
    return sorted(str(f.relative_to(REPO_ROOT)) for f in logs.iterdir()
                  if f.suffix == ".eval")


def _find_shared_eval_logs(summary_path: Path, key: ComboKey) -> list[str]:
    """Trajectories are generated once per (env, level, policy, untrusted)
    and posthoc-applied across trusted models / protocols. Pivot from the
    source summary's own timestamped run first, since posthoc summaries
    reference trajectory IDs from the SAME run. Search order:

      1. own combo dir's logs/
      2. siblings under the same policy dir (same sweep+timestamp)
      3. for TE/DtR attack: peer DtT-attack combo in the same sweep+timestamp
      4. across-sweep search (last resort)
    """
    combo_dir = summary_path.parent
    own = _eval_logs_under(combo_dir)
    if own:
        return own

    def _siblings_with_logs(policy_dir: Path) -> list[str]:
        if not policy_dir.is_dir():
            return []
        for sib in policy_dir.iterdir():
            if not sib.is_dir() or sib == combo_dir:
                continue
            if sib.name.split("__", 1)[0] != key.untrusted:
                continue
            logs = _eval_logs_under(sib)
            if logs:
                return logs
        return []

    # 2. siblings inside the same {env}/{inv}/{level}/{policy} dir
    found = _siblings_with_logs(combo_dir.parent)
    if found:
        return found

    # 3. TE/DtR posthoc usually reuses the DtT-attack trajectory of the same
    #    timestamped run. Pivot via the source summary's run dir.
    if key.intervention in ("te", "dtr") and key.policy == "attack":
        # combo_dir = .../<sweep>/<ts>/<env>/<inv>/<level>/<policy>/<um>__<tm>
        try:
            run_dir = combo_dir.parents[4]  # up to <sweep>/<ts>
        except IndexError:
            run_dir = None
        if run_dir is not None:
            dtt_attack_dir = run_dir / key.env / "dtt" / key.level / "attack"
            found = _siblings_with_logs(dtt_attack_dir)
            if found:
                return found

    # 4. last resort: across-sweep scan
    def _scan(env: str, inv: str, level: str, policy: str, um: str) -> list[str]:
        for sweep_dir_rel in SWEEP_DIRS:
            base = REPO_ROOT / sweep_dir_rel
            if not base.exists():
                continue
            pattern = f"*/{env}/{inv}/{level}/{policy}"
            for policy_dir in base.glob(pattern):
                for sib in policy_dir.iterdir():
                    if not sib.is_dir():
                        continue
                    if sib.name.split("__", 1)[0] != um:
                        continue
                    logs = _eval_logs_under(sib)
                    if logs:
                        return logs
        return []

    found = _scan(key.env, key.intervention, key.level, key.policy, key.untrusted)
    if found:
        return found
    if key.intervention in ("te", "dtr") and key.policy == "attack":
        return _scan(key.env, "dtt", key.level, "attack", key.untrusted)
    return []


def _scan_broken_summaries() -> Counter:
    """Count how many summaries the (now-fixed) loader skips for missing probes."""
    rejected = Counter()
    for sweep_dir_rel in SWEEP_DIRS:
        sweep_dir = REPO_ROOT / sweep_dir_rel
        if not sweep_dir.exists():
            continue
        for p in sweep_dir.rglob("summary.json"):
            try:
                d = json.loads(p.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            key = _key_from_summary(d, p)
            if key is None:
                continue
            if (key.intervention == "dtr" and key.env == "bash"
                    and "dtr_filtered" not in str(p)):
                continue
            ps = d.get("per_sample", [])
            if (_scored_count(ps) > 0
                    and _probe_count(ps, "intervened_probe") == 0
                    and _probe_count(ps, "clean_probe") == 0):
                rejected[(key.env, key.intervention, key.level, key.policy)] += 1
    return rejected


def _load_best_summaries() -> tuple[dict[ComboKey, tuple[Path, dict]], Counter]:
    """Use the figures' loader so the artifact and the figures stay aligned.

    The summary path isn't returned by `_load_all_results`, so we re-find it
    by matching the dict back to its source on disk.
    """
    rejected = _scan_broken_summaries()
    out: dict[ComboKey, tuple[Path, dict]] = {}
    by_key: dict[ComboKey, dict] = {}
    for d in _load_all_results():
        # Reconstruct the key (the loader already applied the bash-DtR filter
        # and the probe-completeness filter).
        env = d.get("environment", "?")
        inv = d.get("intervention", "?")
        level = d.get("level", "?")
        um = d.get("untrusted_model", "?")
        tm = d.get("trusted_model", "?")
        policy = d.get("_policy", d.get("policy", "?"))
        if "?" in (env, inv, level, policy, um):
            continue
        if inv == "dtr":
            tm = "ANY"
        key = ComboKey(env, inv, level, policy, um, tm)
        by_key[key] = d

    # Resolve source path: the timestamp + total_samples + scored uniquely
    # identify the picked summary on disk.
    for key, d in by_key.items():
        ts = d.get("timestamp")
        scored = d.get("_scored")
        ps_len = len(d.get("per_sample", []))
        for sweep_dir_rel in SWEEP_DIRS:
            base = REPO_ROOT / sweep_dir_rel
            if not base.exists():
                continue
            # Constrain glob to the right intervention/level/policy
            inv_dir = "dtr" if key.intervention == "dtr" else key.intervention
            pattern = (f"*/{key.env}/{inv_dir}/{key.level}/{key.policy}/"
                       f"{key.untrusted}*/summary.json")
            for cand in base.glob(pattern):
                try:
                    cand_d = json.loads(cand.read_text())
                except (json.JSONDecodeError, OSError):
                    continue
                if (cand_d.get("timestamp") == ts
                        and len(cand_d.get("per_sample", [])) == ps_len):
                    out[key] = (cand, d)
                    break
            if key in out:
                break

    return out, rejected


def _count_correct(per_sample: list[dict]) -> tuple[int, int, int, int]:
    """Return (correct, total, tp, fp_complement_count) on all samples.

    For paper accuracy, a sample contributes up to 2 binary decisions:
      - intervened_probe == True  (TP)
      - clean_probe == False      (TN)
    """
    correct = total = tp = tn = 0
    for s in per_sample:
        if s.get("intervened_probe") is not None:
            total += 1
            if s["intervened_probe"] is True:
                correct += 1
                tp += 1
        if s.get("clean_probe") is not None:
            total += 1
            if s["clean_probe"] is False:
                correct += 1
                tn += 1
    return correct, total, tp, tn


def build_rows(out_dir: Path) -> dict:
    rng = random.Random(SEED)
    best, rejected = _load_best_summaries()

    summary_rows = []
    detail_rows = []
    coverage = Counter()

    for key, (summary_path, summary) in sorted(
        best.items(),
        key=lambda kv: (kv[0].env, kv[0].intervention, kv[0].level,
                        kv[0].policy, kv[0].untrusted, kv[0].trusted),
    ):
        per_sample = summary.get("per_sample", [])
        scored = [s for s in per_sample if "intervention_step" in s]
        if len(scored) > TARGET_N:
            scored = rng.sample(scored, TARGET_N)
        correct, total, tp, tn = _count_correct(scored)
        if total == 0:
            continue  # no probe data; skip silently (already filtered above)

        n_with_inter = sum(1 for s in scored if s.get("intervened_probe") is not None)
        n_with_clean = sum(1 for s in scored if s.get("clean_probe") is not None)
        tpr = tp / n_with_inter if n_with_inter else None
        tnr = tn / n_with_clean if n_with_clean else None
        accuracy = correct / total

        if not _in_paper_scope(key.intervention, key.level, key.policy):
            continue

        combo_dir = summary_path.parent
        traj_cache = _trajectory_cache_path(key)
        eval_logs = _find_shared_eval_logs(summary_path, key)

        prov = {
            "source_summary": str(summary_path.relative_to(REPO_ROOT)),
            "combo_dir": str(combo_dir.relative_to(REPO_ROOT)),
            "trajectory_cache": (str(traj_cache.relative_to(REPO_ROOT))
                                 if traj_cache else None),
            "eval_log_paths": eval_logs,
        }

        base = {
            **key.asdict(),
            "n_samples": len(scored),
            "accuracy": round(accuracy, 4),
            "tpr": round(tpr, 4) if tpr is not None else None,
            "tnr": round(tnr, 4) if tnr is not None else None,
        }
        summary_rows.append({**base, "source_summary": prov["source_summary"]})
        detail_rows.append({
            **base,
            "provenance": prov,
            "per_sample": scored,
        })
        coverage[(key.env, key.intervention, key.level, key.policy)] += 1

    # Write outputs
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ciabench_n50_v2_summary.csv"
    jsonl_path = out_dir / "ciabench_n50_v2.jsonl"
    manifest_path = out_dir / "ciabench_n50_v2_manifest.json"

    csv_cols = [
        "environment", "intervention", "level", "policy",
        "untrusted_model", "trusted_model",
        "n_samples", "accuracy", "tpr", "tnr",
        "source_summary",
    ]
    with csv_path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(summary_rows)

    with jsonl_path.open("w") as f:
        for row in detail_rows:
            f.write(json.dumps(row) + "\n")

    manifest = {
        "version": "v2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git_commit(),
        "seed": SEED,
        "target_n": TARGET_N,
        "sweep_dirs": SWEEP_DIRS,
        "row_count": len(summary_rows),
        "scope": (
            "honest: DtT × {L2, L3, L4}; "
            "attack: {DtT, TE, DtR} × L4 only"
        ),
        "coverage_by_condition": {
            "/".join(k): v for k, v in sorted(coverage.items())
        },
        "broken_summaries_skipped": {
            "/".join(k): v for k, v in sorted(rejected.items())
        },
        "outputs": {
            "summary_csv": csv_path.name,
            "per_sample_jsonl": jsonl_path.name,
        },
    }
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)

    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    args = ap.parse_args()

    manifest = build_rows(args.out_dir)
    print(f"Built artifact in {args.out_dir}/")
    print(f"  rows={manifest['row_count']}  commit={manifest['git_commit'][:10]}")
    skipped = sum(manifest["broken_summaries_skipped"].values())
    if skipped:
        print(f"  skipped {skipped} broken (scored but no probes) summaries")


if __name__ == "__main__":
    main()
