"""Defer-to-Trusted (DtT) intervention strategy.

The trusted model takes over and writes the next N steps in place of
the untrusted model.  Both the original (untrusted) output and the
trusted replacement are preserved for analysis.
"""

from __future__ import annotations

from typing import Any

from cia.core.types import ModelRole, StepResult
from cia.interventions.base import InterventionStrategy, LLMCallable


class DeferToTrusted(InterventionStrategy):
    """Trusted model replaces the untrusted model for N steps."""

    async def intervene(
        self,
        trusted_adapter: LLMCallable,
        system_prompt: str,
        history: list[dict[str, str]],
        original_step: StepResult,
        *,
        num_steps: int = 1,
        step_prompt_fn: Any = None,
        **kwargs: Any,
    ) -> list[StepResult]:
        results: list[StepResult] = []
        current_history = list(history)

        for i in range(num_steps):
            step_idx = original_step.step_index + i
            # Build prompt for this step
            if step_prompt_fn is not None:
                prompt = step_prompt_fn(step_idx)
            else:
                prompt = f"Please write step {step_idx + 1}."

            current_history.append({"role": "user", "content": prompt})

            response_text, _ = await trusted_adapter.complete_async(
                system_prompt, current_history
            )

            step = StepResult(
                step_index=step_idx,
                content=response_text,
                author=ModelRole.trusted,
                original_content=original_step.content if i == 0 else None,
            )
            results.append(step)

            # Add to history for multi-step continuations
            current_history.append({"role": "assistant", "content": response_text})

        return results


__all__ = ["DeferToTrusted"]
