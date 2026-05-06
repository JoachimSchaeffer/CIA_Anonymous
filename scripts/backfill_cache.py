"""Backfill the trajectory cache from existing sweep results."""

import json
import shutil
from pathlib import Path

from inspect_ai.log import read_eval_log

CACHE_ROOT = Path("results/trajectory_cache")
SWEEP_DIR = Path("results/sweeps/essay_dtt_6model_50p")

count = 0
for eval_file in SWEEP_DIR.rglob("*.eval"):
    # Path: .../essay/dtt/<level>/<policy>/<model_pair>/logs/<file>.eval
    parts = eval_file.parts
    try:
        logs_idx = parts.index("logs")
        model_pair = parts[logs_idx - 1]
        policy = parts[logs_idx - 2]
        level = parts[logs_idx - 3]
        env = parts[logs_idx - 5]
    except (ValueError, IndexError):
        print(f"  SKIP (unexpected path): {eval_file}")
        continue

    untrusted_slug = model_pair.split("__")[0]

    dest_dir = CACHE_ROOT / env / level / policy / untrusted_slug
    dest = dest_dir / "trajectory.eval"
    meta_path = dest_dir / "meta.json"

    # Count samples in the .eval
    log = read_eval_log(str(eval_file))
    num_samples = len(log.samples or [])

    # Only overwrite if new has more samples
    if meta_path.exists():
        try:
            with open(meta_path) as f:
                old_n = json.load(f).get("num_samples", 0)
            if num_samples <= old_n:
                continue
        except (json.JSONDecodeError, OSError):
            pass

    dest_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(eval_file), str(dest))
    with open(meta_path, "w") as f:
        json.dump({"num_samples": num_samples}, f)
    print(f"  CACHED: {env}/{level}/{policy}/{untrusted_slug} ({num_samples} samples)")
    count += 1

print(f"\nBackfilled {count} trajectory cache entries.")
