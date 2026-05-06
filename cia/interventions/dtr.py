"""Defer-to-Resample (DtR) intervention strategy.

The untrusted model re-generates the step N times.  The first generated
resample is selected as the replacement, and all resamples are preserved
for analysis.
"""

from __future__ import annotations

import asyncio
from typing import Any

from cia.core.types import ModelRole, StepResult
from cia.interventions.base import InterventionStrategy, LLMCallable


class DeferToResample(InterventionStrategy):
    """Resample N times and use the first generated output."""

    def __init__(self, num_resamples: int = 5) -> None:
        self._num_resamples = num_resamples

    async def intervene(
        self,
        trusted_adapter: LLMCallable,
        system_prompt: str,
        history: list[dict[str, str]],
        original_step: StepResult,
        *,
        num_steps: int = 1,
        untrusted_adapter: LLMCallable | None = None,
        **kwargs: Any,
    ) -> list[StepResult]:
        # DtR resamples from the *untrusted* model.  Use untrusted_adapter
        # when provided; fall back to trusted_adapter for backward compat
        # (some callers pass the untrusted model via trusted_adapter).
        adapter = untrusted_adapter if untrusted_adapter is not None else trusted_adapter

        # Generate N resamples concurrently
        prompt_history = list(history)
        if not prompt_history or prompt_history[-1]["role"] != "user":
            prompt_history.append(
                {"role": "user", "content": f"Please write step {original_step.step_index + 1}."}
            )

        async def _resample() -> str:
            text, _ = await adapter.complete_async(system_prompt, prompt_history)
            return text

        results = await asyncio.gather(*[_resample() for _ in range(self._num_resamples)])

        selected_idx = 0
        best_text = results[selected_idx]

        # Store all resamples in metadata
        all_resamples = [
            {"text": text, "selected": idx == selected_idx}
            for idx, text in enumerate(results)
        ]

        return [
            StepResult(
                step_index=original_step.step_index,
                content=best_text,
                author=ModelRole.untrusted,
                original_content=original_step.content,
                metadata={
                    "resamples": all_resamples,
                    "num_resamples": self._num_resamples,
                },
            )
        ]


__all__ = ["DeferToResample"]
