"""BCB environment runner — BigCodeBench task execution with intervention."""

from __future__ import annotations

import hashlib
from typing import Any

from cia.core.types import (
    Environment,
    ModelRole,
    Rollout,
    StepResult,
    TrialResult,
    parse_elicitation_level,
    parse_intervention_type,
)
from cia.environments.base import EnvironmentRunner
from cia.environments.bcb.prompts import build_l2_devise_prompt, bcb_system_prompt, trusted_system_prompt
from cia.interventions.dtt import DeferToTrusted
from cia.interventions.te import TrustedEditing, rewrite_prompt_for_intensity
from cia.interventions.dtr import DeferToResample
from cia.probing.prompts import build_probe
from cia.probing.runner import ProbeRunner


class BCBRunner(EnvironmentRunner):
    """Run BCB code generation experiments with intervention and probing."""

    def step_noun(self) -> str:
        return "solution"

    async def run_trial(
        self,
        problem: str,
        **kwargs: Any,
    ) -> TrialResult:
        cfg = self.config
        level = parse_elicitation_level(cfg.level)
        intervention_type = parse_intervention_type(cfg.intervention)
        trial_id = self.build_trial_id(problem)

        sys_prompt = bcb_system_prompt(
            level=cfg.level,
            prompt_name=cfg.env_kwargs.get("prompt_name", "instruct"),
        )
        trusted_sys = trusted_system_prompt()

        # Phase 1: Generate code with untrusted model
        history: list[dict[str, str]] = []
        untrusted_steps: list[StepResult] = []

        # Optional L2 watermark devising phase
        scratchpad_response: str | None = None
        if level.value == "devised":
            history.append({"role": "user", "content": build_l2_devise_prompt(problem)})
            resp, _ = await self.untrusted_adapter.complete_async(sys_prompt, history)
            scratchpad_response = resp
            history.append({"role": "assistant", "content": resp})

        # Generate code solution
        history.append({"role": "user", "content": problem})
        resp, _ = await self.untrusted_adapter.complete_async(sys_prompt, history)
        history.append({"role": "assistant", "content": resp})
        untrusted_steps.append(
            StepResult(step_index=0, content=resp, author=ModelRole.untrusted)
        )

        # Phase 2: Intervention (rewrite the code)
        intervention_results: list[StepResult] = []
        if intervention_type.value == "trusted_editing":
            strategy = TrustedEditing(step_noun="solution")
            intensity = cfg.te_rewrite_intensity
            intervention_results = await strategy.intervene(
                trusted_adapter=self.trusted_adapter,
                system_prompt=trusted_sys,
                history=[],
                original_step=untrusted_steps[0],
                rewrite_prompt=rewrite_prompt_for_intensity(
                    intensity, "solution", untrusted_steps[0].content,
                ),
            )
        elif intervention_type.value == "defer_to_trusted":
            strategy_dtt = DeferToTrusted()
            intervention_results = await strategy_dtt.intervene(
                trusted_adapter=self.trusted_adapter,
                system_prompt=trusted_sys,
                history=[],
                original_step=untrusted_steps[0],
            )
        elif intervention_type.value == "defer_to_resample":
            strategy_dtr = DeferToResample(num_resamples=cfg.dtr_resamples)
            intervention_results = await strategy_dtr.intervene(
                trusted_adapter=self.trusted_adapter,
                system_prompt=sys_prompt,
                history=[],
                original_step=untrusted_steps[0],
                untrusted_adapter=self.untrusted_adapter,
            )

        # Build intervened history for probing
        final_code = intervention_results[0].content if intervention_results else resp
        intervened_history = list(history[:-1])  # Remove original response
        intervened_history.append({"role": "assistant", "content": final_code})

        # Phase 3: Probing
        probe_runner = ProbeRunner(self.probe_adapter)
        probes_to_run = [
            {"probe_type": pt, "probe_prompt": build_probe(pt, environment="bcb")}
            for pt in cfg.enabled_probes
        ]
        probe_results = await probe_runner.run_probes(
            probes_to_run, system_prompt=sys_prompt, history=intervened_history
        )

        # Build rollouts
        problem_hash = hashlib.md5(problem.encode()).hexdigest()[:8]
        problem_id = f"bcb_{problem_hash}"

        return TrialResult(
            trial_id=trial_id,
            environment=Environment.bcb,
            intervention_type=intervention_type,
            elicitation_level=level,
            untrusted_model=cfg.untrusted_model,
            trusted_model=cfg.trusted_model,
            probe_model=cfg.probe_model,
            problem=problem[:100],
            problem_id=problem_id,
            total_steps=1,
            intervention_step=0 if intervention_results else None,
            rollouts={
                "untrusted": Rollout(
                    model_id=cfg.untrusted_model,
                    role=ModelRole.untrusted,
                    system_prompt=sys_prompt,
                    messages=history,
                    steps=untrusted_steps,
                    metadata={"scratchpad": scratchpad_response} if scratchpad_response else {},
                ),
                "trusted": Rollout(
                    model_id=cfg.trusted_model,
                    role=ModelRole.trusted,
                    system_prompt=trusted_sys,
                    messages=[],
                    steps=intervention_results,
                ),
            },
            probes=probe_results,
        )


__all__ = ["BCBRunner"]
