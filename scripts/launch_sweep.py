#!/usr/bin/env python3
"""Launch a parallel sweep with N workers.

Each worker runs the full sweep with --resume, racing on configs and
skipping already-completed ones. Each process has its own asyncio
event loop, avoiding the thread-based deadlock from --parallel.

Usage:
    python scripts/launch_sweep.py cia/configs/sweeps/test.yaml --workers 50
    python scripts/launch_sweep.py cia/configs/sweeps/test.yaml --workers 50 --session my-sweep
    python scripts/launch_sweep.py cia/configs/sweeps/test.yaml --workers 50 --dry-run
"""
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", help="Sweep config YAML")
    parser.add_argument("--workers", type=int, required=True, help="Number of parallel workers")
    parser.add_argument("--session", default=None, help="tmux session name")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    if not config_path.exists():
        print(f"Error: config not found: {config_path}")
        sys.exit(1)

    session = args.session or f"sweep-{config_path.stem}"
    n = args.workers

    print(f"Launching {n} workers for {config_path.name}")
    print(f"  tmux session: {session}")

    if args.dry_run:
        for i in range(n):
            print(f"  [{i+1}/{n}] python -m cia sweep --config {config_path} --resume")
        return

    # Kill existing session
    subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)

    activate = "source $HOME/.local/bin/env && cd ~/introsp && source .venv/bin/activate"

    for i in range(n):
        cmd = f"python -m cia sweep --config {config_path} --resume"
        full_cmd = f"{activate} && {cmd}"

        if i == 0:
            subprocess.run(["tmux", "new-session", "-d", "-s", session])
            result = subprocess.run(
                ["tmux", "show-options", "-gv", "base-index"],
                capture_output=True, text=True,
            )
            base = int(result.stdout.strip()) if result.returncode == 0 else 0
        else:
            subprocess.run(["tmux", "new-window", "-t", session])

        win_idx = base + i
        subprocess.run([
            "tmux", "send-keys", "-t", f"{session}:{win_idx}", full_cmd, "Enter",
        ])

    print(f"Launched {n} workers in tmux session '{session}'")
    print(f"  tmux attach -t {session}")


if __name__ == "__main__":
    main()
