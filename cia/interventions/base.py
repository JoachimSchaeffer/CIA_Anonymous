"""Base class for intervention strategies."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol

from cia.core.types import StepResult


class LLMCallable(Protocol):
    """Minimal async LLM interface for interventions."""

    async def complete_async(
        self,
        system_prompt: str,
        messages: list[dict[str, Any]],
    ) -> tuple[str, Any]:
        ...


class InterventionStrategy(ABC):
    """Abstract base for intervention strategies.

    An intervention takes the untrusted model's output at a given step
    and produces a replacement (or continuation) using the trusted model.
    """

    @abstractmethod
    async def intervene(
        self,
        trusted_adapter: LLMCallable,
        system_prompt: str,
        history: list[dict[str, Any]],
        original_step: StepResult,
        *,
        num_steps: int = 1,
        untrusted_adapter: LLMCallable | None = None,
        **kwargs: Any,
    ) -> list[StepResult]:
        """Perform the intervention and return replacement step(s).

        Parameters
        ----------
        trusted_adapter:
            LLM adapter for the trusted model.
        system_prompt:
            System prompt for the trusted model.
        history:
            Conversation history up to (but not including) the intervention step.
        original_step:
            The untrusted model's output that is being intervened upon.
        num_steps:
            Number of steps the trusted model should produce.
        untrusted_adapter:
            LLM adapter for the untrusted model.  Required by DtR (which
            resamples from the untrusted model); ignored by DtT and TE.

        Returns
        -------
        List of StepResult objects produced by the intervention.
        DtT/TE steps have ``author=ModelRole.trusted``; DtR steps have
        ``author=ModelRole.untrusted``.  ``original_content`` is set to the
        untrusted model's original output.
        """
        ...


__all__ = ["InterventionStrategy", "LLMCallable"]
