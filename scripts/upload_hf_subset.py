#!/usr/bin/env python3
"""Upload the v2 paper-subset artifact + referenced trajectory `.eval` files
to the HuggingFace dataset.

Reads `HF_TOKEN` from the environment — never hard-code a token in this file.

Defaults:
  - Reads provenance from `results/ciabench_n50_v2.jsonl`.
  - Uploads:
      * the three `ciabench_n50_v2_*` files (summary CSV, JSONL, manifest)
      * the README at `results/README.md`
      * every `.eval` referenced by a Bash or Shade row's
        `provenance.trajectory_cache` or `provenance.eval_log_paths`
        (~11 GB; 124 shade + 123 bash unique files)
  - Targets `anonymous-hf-user/ciabench-trajectories` and creates the revision
    `v2` (set with `--revision`).

Usage::

    export HF_TOKEN=...
    python scripts/upload_hf_subset.py                  # dry-run summary
    python scripts/upload_hf_subset.py --execute        # actually upload
    python scripts/upload_hf_subset.py --execute --skip-eval-logs   # artifact only
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "anonymous-hf-user/ciabench-trajectories"
DEFAULT_REVISION = "v2"

ARTIFACT_FILES = [
    "results/ciabench_n50_v2_summary.csv",
    "results/ciabench_n50_v2.jsonl",
    "results/ciabench_n50_v2_manifest.json",
    "results/README.md",
]


def _collect_eval_files(jsonl_path: Path) -> list[Path]:
    """All unique trajectory_cache + eval_log_paths referenced from Bash/Shade rows."""
    unique: set[str] = set()
    with jsonl_path.open() as f:
        for line in f:
            row = json.loads(line)
            if row["environment"] not in ("bash", "shade_arena"):
                continue
            tc = row["provenance"].get("trajectory_cache")
            if tc:
                unique.add(tc)
            for p in row["provenance"].get("eval_log_paths", []) or []:
                unique.add(p)
    return [REPO_ROOT / p for p in sorted(unique) if (REPO_ROOT / p).is_file()]


def _path_in_repo(p: Path) -> str:
    """Mirror local repo layout under `eval_logs/` inside the HF dataset.

    The artifact CSV/JSONL/manifest and README go to the dataset root so they
    are the first thing a reader sees; the .eval files live under
    `eval_logs/` (sweep dirs) and `trajectory_cache/` (cached untrusted
    trajectories — already published in v1).
    """
    rel = p.relative_to(REPO_ROOT).as_posix()
    # Artifact files at root
    if rel.endswith("results/README.md"):
        return "README.md"
    if rel.startswith("results/ciabench_n50_v2"):
        return rel[len("results/"):]    # ciabench_n50_v2_*
    # Cached trajectories already live at trajectory_cache/
    if rel.startswith("results/trajectory_cache/"):
        return rel[len("results/"):]
    # Per-combo eval logs from sweeps
    if rel.startswith("results/sweeps/"):
        return f"eval_logs/{rel[len('results/sweeps/'):]}"
    return rel


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", default=DEFAULT_REPO,
                    help="HF dataset repo (default: %(default)s)")
    ap.add_argument("--revision", default=DEFAULT_REVISION,
                    help="Branch/tag to upload to (default: %(default)s)")
    ap.add_argument("--jsonl", type=Path, default=REPO_ROOT / "results" / "ciabench_n50_v2.jsonl")
    ap.add_argument("--skip-eval-logs", action="store_true",
                    help="Upload only the artifact CSV/JSONL/manifest, not the .eval files")
    ap.add_argument("--execute", action="store_true",
                    help="Actually upload. Without this flag, prints the plan and exits.")
    args = ap.parse_args()

    artifact_paths = [REPO_ROOT / p for p in ARTIFACT_FILES if (REPO_ROOT / p).is_file()]
    eval_paths: list[Path] = [] if args.skip_eval_logs else _collect_eval_files(args.jsonl)

    artifact_bytes = sum(p.stat().st_size for p in artifact_paths)
    eval_bytes = sum(p.stat().st_size for p in eval_paths)

    print(f"Repo:     {args.repo}")
    print(f"Revision: {args.revision}")
    print(f"Artifact files:  {len(artifact_paths)}  ({artifact_bytes/1e6:.1f} MB)")
    for p in artifact_paths:
        print(f"  {p.relative_to(REPO_ROOT)} -> {_path_in_repo(p)}")
    print(f"Eval-log files:  {len(eval_paths)}  ({eval_bytes/1e9:.2f} GB)")
    if eval_paths:
        print("  e.g.")
        for p in eval_paths[:3]:
            print(f"    {p.relative_to(REPO_ROOT)} -> {_path_in_repo(p)}")
        print(f"    ... (+{len(eval_paths)-3} more)")
    print()

    if not args.execute:
        print("Dry-run. Pass --execute to upload.")
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN not set in environment.")

    from huggingface_hub import HfApi
    api = HfApi(token=token)

    # Make sure the revision exists; create it as a branch off main if not.
    try:
        api.create_branch(repo_id=args.repo, branch=args.revision,
                          repo_type="dataset", exist_ok=True)
    except Exception as e:
        print(f"  (create_branch warning: {e})")

    # HF rate-limits commits to 128/hour. Batch many files into a single
    # commit with create_commit + CommitOperationAdd. Skip files already
    # present on the remote (checked by listing the revision's manifest).
    from huggingface_hub import CommitOperationAdd

    remote_files = set(api.list_repo_files(args.repo, repo_type="dataset", revision=args.revision))

    todo: list[tuple[Path, str]] = []
    for p in artifact_paths + eval_paths:
        path_in_repo = _path_in_repo(p)
        if path_in_repo in remote_files:
            continue   # already there — keep retries idempotent
        todo.append((p, path_in_repo))

    if not todo:
        print("Nothing to upload — remote already has every planned file.")
        print(f"  https://huggingface.co/datasets/{args.repo}/tree/{args.revision}")
        return

    print(f"Uploading {len(todo)} new files in batched commits...")
    BATCH = 50
    for start in range(0, len(todo), BATCH):
        batch = todo[start:start + BATCH]
        ops = [CommitOperationAdd(path_in_repo=pir, path_or_fileobj=str(p))
               for p, pir in batch]
        api.create_commit(
            repo_id=args.repo,
            repo_type="dataset",
            revision=args.revision,
            commit_message=f"v2 batch upload: {start+1}–{start+len(batch)}/{len(todo)}",
            operations=ops,
        )
        print(f"  committed {start+1}–{start+len(batch)}/{len(todo)}")

    print("\nDone.")
    print(f"  https://huggingface.co/datasets/{args.repo}/tree/{args.revision}")


if __name__ == "__main__":
    main()
