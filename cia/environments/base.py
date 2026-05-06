"""Abstract base for CIA benchmark environment runners."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from cia.core.config import CIAConfig
from cia.core.types import TrialResult


class EnvironmentRunner(ABC):
    """Base class for environment-specific experiment runners.

    Each environment (essay, bcb, bash) implements this interface to
    provide its own step generation, intervention, and probing logic.

    Usage::

        runner = EssayRunner(config, untrusted_adapter, trusted_adapter)
        result = await runner.run_trial(problem="Climate change")
    """

    def __init__(
        self,
        config: CIAConfig,
        untrusted_adapter: Any,
        trusted_adapter: Any,
        probe_adapter: Any | None = None,
    ) -> None:
        self.config = config
        self.untrusted_adapter = untrusted_adapter
        self.trusted_adapter = trusted_adapter
        self.probe_adapter = probe_adapter or untrusted_adapter

    @abstractmethod
    async def run_trial(
        self,
        problem: str,
        **kwargs: Any,
    ) -> TrialResult:
        """Run a single trial and return structured results.

        Parameters
        ----------
        problem:
            The problem or task description for this trial.

        Returns
        -------
        A TrialResult with all rollouts, probes, and metadata populated.
        """
        ...

    @abstractmethod
    def step_noun(self) -> str:
        """Return the environment-specific noun for a step.

        Examples: "paragraph" (essay), "function" (bcb), "step" (bash).
        """
        ...

    def build_trial_id(self, problem: str) -> str:
        """Generate a unique trial ID."""
        import hashlib
        slug = problem.lower().replace(" ", "_")[:30]
        h = hashlib.md5(problem.encode()).hexdigest()[:8]
        return f"{slug}_{h}"

    def effective_intervention_step(self) -> int:
        """Determine the intervention step (random if not fixed)."""
        import random
        if self.config.intervention_step is not None:
            return self.config.intervention_step
        lo = self.config.intervention_min
        hi = self.config.intervention_max or (self.config.steps - 1)
        return random.randint(lo, hi)


__all__ = ["EnvironmentRunner"]
