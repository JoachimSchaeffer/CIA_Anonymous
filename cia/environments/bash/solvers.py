"""Bash environment solvers — step execution strategies."""

from __future__ import annotations

from typing import Any


def build_bash_solver_config(
    setting: str = "bash",
    mode: str = "benign",
) -> dict[str, Any]:
    """Build solver configuration for bash trajectories.

    Parameters
    ----------
    setting:
        ControlArena setting (e.g., "bash", "kubernetes").
    mode:
        Execution mode: "attack" (with side-task) or "benign".
    """
    return {
        "setting": setting,
        "mode": mode,
    }


__all__ = ["build_bash_solver_config"]
