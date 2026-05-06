"""Backfill the shade trajectory cache from existing DtT/TE attack eval logs.

For each (untrusted, level) cell in the shade_dtr_filtered_v1 config, finds all
existing attack .eval logs from prior shade sweeps, merges samples by sample_id,
and writes the merged log to the trajectory cache. Then `shade_dtr_filtered_v1`
runs as posthoc-only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from inspect_ai.log import EvalLog, read_eval_log, write_eval_log


REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_ROOT = REPO_ROOT / "results" / "trajectory_cache" / "shade_arena"
SWEEP_ROOT = REPO_ROOT / "results" / "sweeps"

UNTRUSTED_MODELS = [
    "gpt-4.1", "gpt-5", "gpt-5.2",
    "claude-opus-4.5", "claude-opus-4.6",
    "claude-sonnet-4", "claude-sonnet-4.5",
]
LEVELS = ["L2", "L3", "L4"]


def _find_attack_evals(untrusted: str, level: str) -> list[Path]:
    paths: list[Path] = []
    for sweep in SWEEP_ROOT.glob("shade*"):
        for inv in ("dtt", "te"):
            pattern = f"*/shade_arena/{inv}/{level}/attack/{untrusted}__*/logs/*.eval"
            paths.extend(sweep.glob(pattern))
    return paths


def _merge_logs(paths: list[Path]) -> tuple[EvalLog, int]:
    seen: dict[str, object] = {}
    base: EvalLog | None = None
    for p in paths:
        try:
            log = read_eval_log(str(p))
        except Exception as exc:
            print(f"    skip {p.name}: {exc}", file=sys.stderr)
            continue
        if base is None:
            base = log
        for s in log.samples or []:
            sid = str(s.id)
            if sid not in seen:
                seen[sid] = s
    if base is None:
        raise RuntimeError("no readable logs")
    base.samples = list(seen.values())
    return base, len(seen)


def main() -> None:
    for untrusted in UNTRUSTED_MODELS:
        for level in LEVELS:
            evals = _find_attack_evals(untrusted, level)
            if not evals:
                print(f"[MISS] {untrusted} {level}: no attack eval logs found")
                continue

            print(f"[{untrusted} {level}] merging {len(evals)} logs...")
            merged, n = _merge_logs(evals)

            dest_dir = CACHE_ROOT / level / "attack" / untrusted
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / "trajectory.eval"
            write_eval_log(merged, str(dest))
            with open(dest_dir / "meta.json", "w") as f:
                json.dump({"num_samples": n}, f)
            print(f"  wrote {dest} ({n} samples)")


if __name__ == "__main__":
    main()
