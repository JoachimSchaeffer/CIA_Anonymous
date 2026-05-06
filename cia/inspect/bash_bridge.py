"""Thin wrapper around ControlArena CLI subprocess.

Runs ``uv run control-arena eval single ...`` and returns the path to the
resulting ``.eval`` log file, which can then be fed to ``run_posthoc_probes``.
"""

from __future__ import annotations

import subprocess
from pathlib import Path



def run_controlarena(
    untrusted_model: str,
    limit: int,
    output_dir: str = "results/cia/bash",
    *,
    trusted_model: str | None = None,
    extra_args: list[str] | None = None,
) -> Path:
    """Run a ControlArena evaluation and return the .eval log path.

    Parameters
    ----------
    untrusted_model:
        Model name for the untrusted agent.
    limit:
        Number of problems to run.  **Required** — there is no default
        to prevent accidentally running all available tasks.
    output_dir:
        Directory for output logs.
    trusted_model:
        Optional trusted model override.
    extra_args:
        Additional CLI arguments forwarded to ``control-arena eval single``.

    Returns
    -------
    Path to the ``.eval`` log file produced by ControlArena.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # We always use untrusted_policy (no protocol) because we apply
    # intervention post-hoc via posthoc.py.  This avoids ControlArena's
    # built-in per-step monitors that come with defer_to_trusted.
    cmd: list[str] = [
        "uv", "run", "control-arena", "eval", "single",
        "--untrusted-model", untrusted_model,
        "--micro-protocol", "untrusted_policy",
        "--skip-final-monitors",
        "--limit", str(limit),
        "--log-dir", str(out),
    ]

    if trusted_model:
        cmd.extend(["--trusted-model", trusted_model])

    if extra_args:
        cmd.extend(extra_args)

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ControlArena exited with code {result.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stderr: {result.stderr}\nstdout: {result.stdout}"
        )

    # Find the most recent .eval file in output_dir
    eval_files = sorted(out.glob("*.eval"), key=lambda p: p.stat().st_mtime)
    if not eval_files:
        raise FileNotFoundError(
            f"No .eval files found in {out} after ControlArena run.\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}"
        )

    return eval_files[-1]


__all__ = ["run_controlarena"]
