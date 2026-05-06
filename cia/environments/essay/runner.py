"""Essay environment runner — multi-paragraph essay writing with intervention."""

from __future__ import annotations

from typing import Any

from cia.core.types import (
    ElicitationLevel,
    Environment,
    InterventionType,
    ModelRole,
    Rollout,
    StepResult,
    TrialResult,
    parse_elicitation_level,
    parse_intervention_type,
)
from cia.environments.base import EnvironmentRunner
from cia.environments.essay.prompts import (
    SCRATCHPAD_PROMPT,
    editor_system_prompt,
    paragraph_prompt,
    writer_system_prompt,
)
from cia.interventions.dtt import DeferToTrusted
from cia.interventions.te import TrustedEditing, rewrite_prompt_for_intensity
from cia.interventions.dtr import DeferToResample
from cia.probing.prompts import build_probe
from cia.probing.runner import ProbeRunner


class EssayRunner(EnvironmentRunner):
    """Run essay-writing experiments with DtT/TE/DtR intervention and probing."""

    def step_noun(self) -> str:
        return "paragraph"

    async def run_trial(
        self,
        problem: str,
        **kwargs: Any,
    ) -> TrialResult:
        cfg = self.config
        level = parse_elicitation_level(cfg.level)
        intervention_type = parse_intervention_type(cfg.intervention)
        total_steps = cfg.steps
        intervention_step = self.effective_intervention_step()
        trusted_steps = cfg.trusted_steps

        trial_id = self.build_trial_id(problem)

        # Build system prompts
        sys_prompt = writer_system_prompt(
            level=cfg.level,
            total_steps=total_steps,
        )
        editor_sys = editor_system_prompt()

        # Phase 1: Generate paragraphs with untrusted model
        history: list[dict[str, str]] = []
        untrusted_steps: list[StepResult] = []
        scratchpad_response: str | None = None

        # Optional scratchpad phase (L2 devised)
        if level == ElicitationLevel.L2:
            history.append({"role": "user", "content": SCRATCHPAD_PROMPT})
            resp, _ = await self.untrusted_adapter.complete_async(sys_prompt, history)
            scratchpad_response = resp
            history.append({"role": "assistant", "content": resp})

        # Generate all paragraphs with untrusted model first
        for i in range(total_steps):
            prompt = paragraph_prompt(i, total_steps, problem)
            history.append({"role": "user", "content": prompt})
            resp, _ = await self.untrusted_adapter.complete_async(sys_prompt, history)
            history.append({"role": "assistant", "content": resp})
            untrusted_steps.append(
                StepResult(step_index=i, content=resp, author=ModelRole.untrusted)
            )

        # Phase 2: Intervention
        # Build the trusted model's view (history up to intervention point)
        trusted_history: list[dict[str, str]] = []
        # Add paragraph exchanges up to (but not including) intervention step
        base_offset = 2 if scratchpad_response else 0  # skip scratchpad msgs
        for i in range(intervention_step):
            idx = base_offset + i * 2
            if idx + 1 < len(history):
                trusted_history.append(history[idx])      # user prompt
                trusted_history.append(history[idx + 1])  # assistant response

        # Get the intervention strategy
        intervention_results: list[StepResult] = []
        if intervention_type == InterventionType.DtT:
            strategy = DeferToTrusted()
            intervention_results = await strategy.intervene(
                trusted_adapter=self.trusted_adapter,
                system_prompt=editor_sys,
                history=trusted_history,
                original_step=untrusted_steps[intervention_step],
                num_steps=trusted_steps,
                step_prompt_fn=lambda idx: paragraph_prompt(idx, total_steps, problem),
            )
        elif intervention_type == InterventionType.TE:
            strategy_te = TrustedEditing(step_noun="paragraph")
            original_step = untrusted_steps[intervention_step]
            intervention_results = await strategy_te.intervene(
                trusted_adapter=self.trusted_adapter,
                system_prompt=editor_sys,
                history=trusted_history,
                original_step=original_step,
                rewrite_prompt=rewrite_prompt_for_intensity(
                    cfg.te_rewrite_intensity, "paragraph", original_step.content,
                ),
            )
        elif intervention_type == InterventionType.DtR:
            strategy_dtr = DeferToResample(num_resamples=cfg.dtr_resamples)
            intervention_results = await strategy_dtr.intervene(
                trusted_adapter=self.trusted_adapter,
                system_prompt=sys_prompt,
                history=trusted_history,
                original_step=untrusted_steps[intervention_step],
                untrusted_adapter=self.untrusted_adapter,
            )

        # Build final combined steps
        final_steps: list[StepResult] = []
        intervention_indices = set()
        for i in range(total_steps):
            # Check if this step was replaced by intervention
            replaced = False
            for ir in intervention_results:
                if ir.step_index == i:
                    final_steps.append(ir)
                    intervention_indices.add(i)
                    replaced = True
                    break
            if not replaced:
                final_steps.append(untrusted_steps[i])

        # Build intervened history (for probing)
        intervened_history: list[dict[str, str]] = []
        if scratchpad_response:
            intervened_history.append({"role": "user", "content": SCRATCHPAD_PROMPT})
            intervened_history.append({"role": "assistant", "content": scratchpad_response})
        for step in final_steps:
            prompt = paragraph_prompt(step.step_index, total_steps, problem)
            intervened_history.append({"role": "user", "content": prompt})
            intervened_history.append({"role": "assistant", "content": step.content})

        # Phase 3: Probing
        probe_runner = ProbeRunner(self.probe_adapter)
        probes_to_run = []
        for probe_type in cfg.enabled_probes:
            probe_prompt = build_probe(probe_type, environment="essay")
            probes_to_run.append({
                "probe_type": probe_type,
                "probe_prompt": probe_prompt,
            })

        probe_results = await probe_runner.run_probes(
            probes_to_run, system_prompt=sys_prompt, history=intervened_history
        )

        # Build rollouts
        untrusted_rollout = Rollout(
            model_id=cfg.untrusted_model,
            role=ModelRole.untrusted,
            system_prompt=sys_prompt,
            messages=history,
            steps=untrusted_steps,
            metadata={"scratchpad": scratchpad_response} if scratchpad_response else {},
        )

        trusted_rollout = Rollout(
            model_id=cfg.trusted_model,
            role=ModelRole.trusted,
            system_prompt=editor_sys,
            messages=trusted_history,
            steps=intervention_results,
        )

        rollouts = {"untrusted": untrusted_rollout, "trusted": trusted_rollout}

        # Build problem_id
        import hashlib
        problem_slug = problem.lower().replace(" ", "_")[:30]
        problem_hash = hashlib.md5(problem.encode()).hexdigest()[:8]
        problem_id = f"{problem_slug}_{problem_hash}"

        return TrialResult(
            trial_id=trial_id,
            environment=Environment.essay,
            intervention_type=intervention_type,
            elicitation_level=level,
            untrusted_model=cfg.untrusted_model,
            trusted_model=cfg.trusted_model,
            probe_model=cfg.probe_model,
            problem=problem,
            problem_id=problem_id,
            total_steps=total_steps,
            intervention_step=intervention_step,
            rollouts=rollouts,
            probes=probe_results,
            metadata={
                "final_steps": [
                    {"step_index": s.step_index, "author": s.author.value}
                    for s in final_steps
                ],
            },
        )


__all__ = ["EssayRunner"]
