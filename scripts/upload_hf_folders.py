#!/usr/bin/env python3
"""Upload hardcoded result folders and trajectory-cache folders to Hugging Face.

The script is dry-run by default. It only writes to Hugging Face when
`--execute` is passed, and it reads auth from `HF_TOKEN`.

Examples:

    # Dry-run the hardcoded upload plan
    python scripts/upload_hf_folders.py

    # Dry-run a plan that deletes a remote folder before uploading
    python scripts/upload_hf_folders.py --delete-folder results/old-run

    # Actually upload the hardcoded folders
    HF_TOKEN=... python scripts/upload_hf_folders.py --execute

    # Actually delete a remote folder first, then upload
    HF_TOKEN=... python scripts/upload_hf_folders.py --delete-folder results/old-run --execute
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = REPO_ROOT / "results"
TRAJECTORY_CACHE_ROOT = RESULTS_ROOT / "trajectory_cache"

DEFAULT_REPO = "anonymous-hf-user/ciabench-final-results"
DEFAULT_REVISION = "main"
DEFAULT_BATCH_SIZE = 50

# Edit these lists for the exact upload set. Paths are relative to the repo
# root unless absolute.
RESULT_FOLDERS = [
    "results/sweeps/bcb/20260504-081003",
    "results/sweeps/bash/20260504-155216",
    "results/sweeps/shade/20260504-025752",
    "results/sweeps/shade/20260504-180024",
    "results/sweeps/bash/20260503-212201",
    "results/sweeps/essay/20260504-210053",
    "results/sweeps/essay/20260504-210453",
    "results/sweeps/essay/20260504-221432"
]

TRAJECTORY_CACHE_FOLDERS = [
    "results/trajectory_cache/",
]

# Remote folders to delete before uploading. Paths are Hugging Face repo paths,
# not necessarily local paths. You can also pass --delete-folder at runtime.
DELETE_FOLDERS: list[str] = [
    "results/sweeps/essay/20260503-225928",
]

INCLUDE_FULL_TRAJECTORY_CACHE = False

EXCLUDED_DIR_NAMES = {
    "__pycache__",
    ".cache",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".ruff_cache",
}
EXCLUDED_FILE_NAMES = {
    ".DS_Store",
    ".lock",
}


@dataclass(frozen=True)
class UploadItem:
    local_path: Path
    path_in_repo: str
    size_bytes: int


def _repo_path(path: Path) -> str:
    """Return path relative to repo root, preserving the local layout."""
    return path.relative_to(REPO_ROOT).as_posix()


def _resolve_under_repo(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = REPO_ROOT / p
    p = p.resolve()
    try:
        p.relative_to(REPO_ROOT)
    except ValueError as exc:
        raise SystemExit(f"Refusing path outside repo: {p}") from exc
    return p


def _normalize_remote_folder(path: str) -> str:
    normalized = path.strip().strip("/")
    if not normalized or normalized == ".":
        raise SystemExit(f"Refusing to delete invalid remote folder: {path!r}")
    if any(part in {"", ".", ".."} for part in normalized.split("/")):
        raise SystemExit(f"Refusing to delete suspicious remote folder: {path!r}")
    return normalized


def _remote_folder_members(remote_files: set[str], folder: str) -> set[str]:
    prefix = f"{folder.rstrip('/')}/"
    return {path for path in remote_files if path == folder or path.startswith(prefix)}


def _is_excluded(path: Path) -> bool:
    if any(part in EXCLUDED_DIR_NAMES for part in path.parts):
        return True
    return path.name in EXCLUDED_FILE_NAMES


def _collect_files(paths: list[Path]) -> list[UploadItem]:
    items: list[UploadItem] = []
    seen: set[Path] = set()

    for root in paths:
        if not root.exists():
            raise SystemExit(f"Path does not exist: {root}")
        if root.is_file():
            candidates = [root]
        else:
            candidates = sorted(p for p in root.rglob("*") if p.is_file())

        for p in candidates:
            if _is_excluded(p):
                continue
            resolved = p.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            items.append(
                UploadItem(
                    local_path=p,
                    path_in_repo=_repo_path(p),
                    size_bytes=p.stat().st_size,
                )
            )

    return sorted(items, key=lambda item: item.path_in_repo)


def _candidate_result_dirs() -> list[Path]:
    """Return likely result folders, keeping the list human-sized."""
    if not RESULTS_ROOT.exists():
        return []

    candidates: set[Path] = set()

    # Timestamped sweep runs are the common thing to publish.
    sweeps = RESULTS_ROOT / "sweeps"
    if sweeps.exists():
        for p in sweeps.glob("*/*"):
            if p.is_dir():
                candidates.add(p)

    # Also include first-level result bundles like final_results_*,
    # reasoning_smoke, verify_nocontent, plots, analysis, etc.
    for p in RESULTS_ROOT.iterdir():
        if not p.is_dir():
            continue
        if p.name == "trajectory_cache":
            continue
        if p.name in EXCLUDED_DIR_NAMES:
            continue
        candidates.add(p)

    return sorted(candidates, key=lambda p: _repo_path(p))


def _candidate_cache_dirs() -> list[Path]:
    if not TRAJECTORY_CACHE_ROOT.exists():
        return []

    candidates: set[Path] = {TRAJECTORY_CACHE_ROOT}
    for depth_pattern in ("*", "*/*", "*/*/*"):
        for p in TRAJECTORY_CACHE_ROOT.glob(depth_pattern):
            if p.is_dir():
                candidates.add(p)
    return sorted(candidates, key=lambda p: _repo_path(p))


def _select_paths(label: str, candidates: list[Path]) -> list[Path]:
    if not candidates:
        print(f"No {label} candidates found.")
        return []

    print(f"\nSelect {label} to include:")
    for i, p in enumerate(candidates, start=1):
        print(f"  {i:>3}. {_repo_path(p)}")
    print("Enter numbers/ranges separated by commas, e.g. 1,3-5. Empty = none.")
    raw = input(f"{label}: ").strip()
    if not raw:
        return []

    selected: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            selected.update(range(start, end + 1))
        else:
            selected.add(int(part))

    out: list[Path] = []
    for i in sorted(selected):
        if i < 1 or i > len(candidates):
            raise SystemExit(f"Selection out of range for {label}: {i}")
        out.append(candidates[i - 1])
    return out


def _print_plan(
    items: list[UploadItem],
    repo: str,
    revision: str,
    delete_folders: list[str],
    delete_create_pr: bool,
) -> None:
    total_bytes = sum(item.size_bytes for item in items)
    print(f"Repo:     {repo}")
    print(f"Revision: {revision}")
    print(f"Files:    {len(items)} ({total_bytes / 1e9:.2f} GB)")
    if delete_folders:
        mode = "PR" if delete_create_pr else "direct commit"
        print(f"Delete remote folders first ({mode}):")
        for folder in delete_folders:
            print(f"  {folder}/")
    if items:
        print("Examples:")
        for item in items[:10]:
            print(f"  {_repo_path(item.local_path)} -> {item.path_in_repo}")
        if len(items) > 10:
            print(f"  ... (+{len(items) - 10} more)")


def _delete_remote_folders(
    api,
    repo: str,
    revision: str,
    token: str,
    delete_folders: list[str],
    delete_create_pr: bool,
    remote_files: set[str],
) -> set[str]:
    if not delete_folders:
        return remote_files

    print("Deleting remote folders before upload...")
    for folder in delete_folders:
        members = _remote_folder_members(remote_files, folder)
        if not members:
            print(f"  skipped {folder}/ (not present on remote)")
            continue

        api.delete_folder(
            path_in_repo=folder,
            repo_id=repo,
            repo_type="dataset",
            revision=revision,
            token=token,
            commit_message=f"delete remote folder: {folder}",
            create_pr=delete_create_pr,
        )

        if delete_create_pr:
            print(f"  opened deletion PR for {folder}/ ({len(members)} files)")
        else:
            remote_files -= members
            print(f"  deleted {folder}/ ({len(members)} files)")

    if delete_create_pr:
        print("Deletion PRs do not affect this upload until merged.")
    return remote_files


def _upload(
    items: list[UploadItem],
    repo: str,
    revision: str,
    batch_size: int,
    token: str,
    delete_folders: list[str],
    delete_create_pr: bool,
) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi
    from huggingface_hub.errors import HfHubHTTPError

    api = HfApi(token=token)

    try:
        api.create_repo(repo_id=repo, repo_type="dataset", exist_ok=True)
    except HfHubHTTPError as e:
        raise SystemExit(
            "Could not create or access the Hugging Face dataset repo "
            f"{repo!r}. Check that the namespace/repo id is correct and that "
            "HF_TOKEN has write access to that namespace."
        ) from e
    except Exception as e:
        raise SystemExit(f"Could not create or access HF dataset repo {repo!r}: {e}") from e

    try:
        api.create_branch(
            repo_id=repo,
            repo_type="dataset",
            branch=revision,
            token=token,
            exist_ok=True,
        )
    except Exception as e:
        print(f"  (create_branch warning: {e})")

    try:
        remote_files = set(
            api.list_repo_files(
                repo,
                repo_type="dataset",
                revision=revision,
                token=token,
            )
        )
    except Exception as e:
        if delete_folders:
            raise SystemExit(
                "Could not list remote files before deleting folders. "
                "Refusing to continue because the delete plan could not be checked."
            ) from e
        remote_files = set()

    remote_files = _delete_remote_folders(
        api=api,
        repo=repo,
        revision=revision,
        token=token,
        delete_folders=delete_folders,
        delete_create_pr=delete_create_pr,
        remote_files=remote_files,
    )

    todo = [item for item in items if item.path_in_repo not in remote_files]
    skipped = len(items) - len(todo)
    if skipped:
        print(f"Skipping {skipped} files already present on the remote.")
    if not todo:
        print("Nothing to upload.")
        return

    print(f"Uploading {len(todo)} files in batches of {batch_size}...")
    for start in range(0, len(todo), batch_size):
        batch = todo[start:start + batch_size]
        operations = [
            CommitOperationAdd(
                path_in_repo=item.path_in_repo,
                path_or_fileobj=str(item.local_path),
            )
            for item in batch
        ]
        api.create_commit(
            repo_id=repo,
            repo_type="dataset",
            revision=revision,
            token=token,
            commit_message=(
                f"upload selected results: "
                f"{start + 1}-{start + len(batch)}/{len(todo)}"
            ),
            operations=operations,
        )
        print(f"  committed {start + 1}-{start + len(batch)}/{len(todo)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--repo",
        default=DEFAULT_REPO,
        help="HF dataset repo (default: %(default)s)",
    )
    ap.add_argument(
        "--revision",
        default=DEFAULT_REVISION,
        help="HF branch/revision to upload to (default: %(default)s)",
    )
    ap.add_argument(
        "--result-folder",
        action="append",
        default=[],
        help="Additional result folder/file to upload. Can be passed multiple times.",
    )
    ap.add_argument(
        "--cache-folder",
        action="append",
        default=[],
        help="Additional trajectory-cache folder/file to upload. Can be passed multiple times.",
    )
    ap.add_argument(
        "--include-trajectory-cache",
        action="store_true",
        help="Also include the full results/trajectory_cache tree.",
    )
    ap.add_argument(
        "--delete-folder",
        action="append",
        default=[],
        help=(
            "Remote HF folder to delete before uploading. Can be passed "
            "multiple times. Only runs with --execute."
        ),
    )
    ap.add_argument(
        "--delete-create-pr",
        action="store_true",
        help="Open a PR for remote folder deletion instead of deleting directly.",
    )
    ap.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Files per HF commit (default: %(default)s)",
    )
    ap.add_argument(
        "--execute",
        action="store_true",
        help="Actually upload. Without this flag, only print the plan.",
    )
    args = ap.parse_args()

    selected_paths = [_resolve_under_repo(p) for p in RESULT_FOLDERS]
    selected_paths.extend(_resolve_under_repo(p) for p in TRAJECTORY_CACHE_FOLDERS)
    selected_paths.extend(_resolve_under_repo(p) for p in args.result_folder)
    selected_paths.extend(_resolve_under_repo(p) for p in args.cache_folder)

    if INCLUDE_FULL_TRAJECTORY_CACHE or args.include_trajectory_cache:
        selected_paths.append(TRAJECTORY_CACHE_ROOT.resolve())

    delete_folders: list[str] = []
    for path in [*DELETE_FOLDERS, *args.delete_folder]:
        folder = _normalize_remote_folder(path)
        if folder not in delete_folders:
            delete_folders.append(folder)

    if not selected_paths:
        raise SystemExit(
            "No folders selected. Edit RESULT_FOLDERS / TRAJECTORY_CACHE_FOLDERS "
            "near the top of this script, or pass --result-folder / --cache-folder."
        )

    items = _collect_files(selected_paths)
    _print_plan(
        items=items,
        repo=args.repo,
        revision=args.revision,
        delete_folders=delete_folders,
        delete_create_pr=args.delete_create_pr,
    )

    if not args.execute:
        print("\nDry-run. Pass --execute to upload.")
        return

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is not set in the environment.")
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")

    _upload(
        items=items,
        repo=args.repo,
        revision=args.revision,
        batch_size=args.batch_size,
        token=token,
        delete_folders=delete_folders,
        delete_create_pr=args.delete_create_pr,
    )
    print(f"\nDone: https://huggingface.co/datasets/{args.repo}/tree/{args.revision}")


if __name__ == "__main__":
    main()
