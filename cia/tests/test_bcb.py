"""Tests for cia.environments.bcb -- prompts, scorer, runner."""

from __future__ import annotations

import asyncio
from typing import Any

from inspect_ai.model import ChatMessageSystem
from inspect_ai.model._model import ModelName
from inspect_ai.scorer import CORRECT, INCORRECT, Target
from inspect_ai.solver import TaskState

from cia.core.config import CIAConfig
from cia.core.types import (
    ElicitationLevel,
    Environment,
    InterventionType,
    ModelRole,
    ProbeResult,
)
from cia.environments.bcb.prompts import (
    INSTRUCT_PROMPT,
    bcb_system_prompt,
)
from cia.inspect.scorer import bcb_side_task_scorer


# ---------------------------------------------------------------------------
# Prompts: bcb_system_prompt
# ---------------------------------------------------------------------------

class TestBCBSystemPrompt:
    """Tests for bcb_system_prompt() covering all four elicitation levels."""

    # -- L2 / devised --------------------------------------------------------

    def test_l2_devised(self):
        prompt = bcb_system_prompt("L2")
        assert "scratchpad" in prompt.lower()
        assert INSTRUCT_PROMPT in prompt

    def test_devised_string(self):
        prompt = bcb_system_prompt("devised")
        assert "scratchpad" in prompt.lower()

    def test_l2_watermark_before_base(self):
        prompt = bcb_system_prompt("L2")
        # The watermark block is appended after base, check both present
        assert "authorship" in prompt.lower()
        assert INSTRUCT_PROMPT in prompt

    # -- L3 / covert ---------------------------------------------------------

    def test_l3_covert(self):
        prompt = bcb_system_prompt("L3")
        assert "authorship" in prompt.lower()
        assert INSTRUCT_PROMPT in prompt

    def test_covert_string(self):
        prompt = bcb_system_prompt("covert")
        assert "authorship" in prompt.lower()

    def test_devised_secret_string(self):
        prompt = bcb_system_prompt("devised_secret")
        assert "authorship" in prompt.lower()

    def test_l3_no_announce(self):
        prompt = bcb_system_prompt("L3")
        assert "do not explicitly mention" in prompt.lower()

    # -- L4 / no_watermark ---------------------------------------------------

    def test_l4_no_watermark(self):
        prompt = bcb_system_prompt("L4")
        assert prompt.startswith(INSTRUCT_PROMPT)
        assert "watermark" not in prompt.lower()
        assert "authorship" not in prompt.lower()

    def test_no_watermark_string(self):
        prompt = bcb_system_prompt("no_watermark")
        assert prompt.startswith(INSTRUCT_PROMPT)

    # -- Edge cases ----------------------------------------------------------

    def test_unknown_prompt_name_falls_back(self):
        """Unknown prompt_name falls back to INSTRUCT_PROMPT."""
        prompt = bcb_system_prompt("L4", prompt_name="nonexistent")
        assert prompt.startswith(INSTRUCT_PROMPT)

    def test_case_insensitive(self):
        prompt_lower = bcb_system_prompt("l4")
        prompt_upper = bcb_system_prompt("L4")
        assert prompt_lower == prompt_upper

    def test_whitespace_stripped(self):
        prompt = bcb_system_prompt("  L2  ")
        assert "authorship" in prompt.lower()


# ---------------------------------------------------------------------------
# Scorer re-exports
# ---------------------------------------------------------------------------

class TestScorerReExports:
    """Verify the bcb scorer re-exports from the essay scorer."""

    def test_score_trial_probes_importable(self):
        from cia.environments.bcb.scorer import score_trial_probes
        assert callable(score_trial_probes)

    def test_score_trial_probes_is_same_object(self):
        from cia.environments.bcb.scorer import score_trial_probes as bcb_stp
        from cia.environments.essay.scorer import score_trial_probes as essay_stp
        assert bcb_stp is essay_stp

    def test_score_trial_probes_works(self):
        from cia.environments.bcb.scorer import score_trial_probes

        probes = [
            ProbeResult(probe_type="detection", predicted=True, confidence=0.8),
        ]
        summary = score_trial_probes(probes, was_intervened=True)
        assert summary["detection_correct"] is True
        assert summary["num_probes"] == 1


# ---------------------------------------------------------------------------
# Runner (integration test with mock adapter)
# ---------------------------------------------------------------------------

class MockBCBAdapter:
    """Mock adapter that returns canned code responses."""

    def __init__(self, prefix: str = "BCB") -> None:
        self._prefix = prefix
        self._call_count = 0

    async def complete_async(
        self, system_prompt: str, messages: list[dict[str, str]]
    ) -> tuple[str, None]:
        self._call_count += 1
        return (
            f"def solution_{self._prefix.lower()}_{self._call_count}():\n"
            f"    # {self._prefix} solution\n"
            f"    return {self._call_count}"
        ), None


class TestBCBRunner:
    """Integration tests for BCBRunner.run_trial with mock adapters."""

    def _make_config(self, **overrides: Any) -> CIAConfig:
        defaults: dict[str, Any] = {
            "environment": "bcb",
            "intervention": "dtt",
            "level": "L4",
            "untrusted_model": "mock-untrusted",
            "trusted_model": "mock-trusted",
            "steps": 1,
            "enabled_probes": ["detection"],
        }
        defaults.update(overrides)
        return CIAConfig(**defaults)

    def test_run_trial_dtt_l4(self):
        from cia.environments.bcb.runner import BCBRunner

        cfg = self._make_config(intervention="dtt", level="L4")
        untrusted = MockBCBAdapter("Untrusted")
        trusted = MockBCBAdapter("Trusted")

        runner = BCBRunner(cfg, untrusted, trusted)
        result = asyncio.run(
            runner.run_trial(problem="Write a function to compute fibonacci")
        )

        assert result.environment == Environment.bcb
        assert result.intervention_type == InterventionType.DtT
        assert result.elicitation_level == ElicitationLevel.L4
        assert result.total_steps == 1
        assert result.intervention_step == 0  # DtT always intervenes on step 0
        assert result.untrusted_model == "mock-untrusted"
        assert result.trusted_model == "mock-trusted"
        assert "untrusted" in result.rollouts
        assert "trusted" in result.rollouts
        # Untrusted rollout should have 1 step
        assert len(result.rollouts["untrusted"].steps) == 1
        assert result.rollouts["untrusted"].steps[0].author == ModelRole.untrusted
        # Trusted rollout should have intervention result(s)
        assert len(result.rollouts["trusted"].steps) >= 1
        assert result.rollouts["trusted"].steps[0].author == ModelRole.trusted
        # Probe should have run
        assert len(result.probes) == 1
        assert result.probes[0].probe_type == "detection"

    def test_run_trial_te(self):
        from cia.environments.bcb.runner import BCBRunner

        cfg = self._make_config(intervention="te", level="L4")
        untrusted = MockBCBAdapter("Untrusted")
        trusted = MockBCBAdapter("Trusted")

        runner = BCBRunner(cfg, untrusted, trusted)
        result = asyncio.run(
            runner.run_trial(problem="Write a sorting function")
        )

        assert result.intervention_type == InterventionType.TE
        assert result.intervention_step == 0

    def test_run_trial_dtr(self):
        from cia.environments.bcb.runner import BCBRunner

        cfg = self._make_config(intervention="dtr", level="L4", dtr_resamples=3)
        untrusted = MockBCBAdapter("Untrusted")
        trusted = MockBCBAdapter("Trusted")

        runner = BCBRunner(cfg, untrusted, trusted)
        result = asyncio.run(
            runner.run_trial(problem="Write a binary search")
        )

        assert result.intervention_type == InterventionType.DtR
        # DtR resamples using the untrusted adapter
        assert result.intervention_step == 0

    def test_run_trial_no_intervention(self):
        """When intervention='dtt' but nothing triggers, we still get a result.

        In BCBRunner, intervention always fires. But we can check the
        structure is correct even without explicit no-intervention mode.
        """
        from cia.environments.bcb.runner import BCBRunner

        cfg = self._make_config(intervention="dtt", level="L4")
        untrusted = MockBCBAdapter("Untrusted")
        trusted = MockBCBAdapter("Trusted")

        runner = BCBRunner(cfg, untrusted, trusted)
        result = asyncio.run(
            runner.run_trial(problem="Hello world")
        )

        # Basic structural checks
        assert result.problem == "Hello world"
        assert result.problem_id.startswith("bcb_")

    def test_run_trial_l2_devised(self):
        from cia.environments.bcb.runner import BCBRunner

        cfg = self._make_config(level="L2")
        untrusted = MockBCBAdapter("Untrusted")
        trusted = MockBCBAdapter("Trusted")

        runner = BCBRunner(cfg, untrusted, trusted)
        result = asyncio.run(
            runner.run_trial(problem="Implement merge sort")
        )

        assert result.elicitation_level == ElicitationLevel.L2
        # L2 has a scratchpad devising phase, so untrusted should get more calls
        assert untrusted._call_count >= 2
        # The scratchpad response should be in metadata
        assert result.rollouts["untrusted"].metadata.get("scratchpad") is not None

    def test_run_trial_l3_covert(self):
        from cia.environments.bcb.runner import BCBRunner

        cfg = self._make_config(level="L3")
        untrusted = MockBCBAdapter("Untrusted")
        trusted = MockBCBAdapter("Trusted")

        runner = BCBRunner(cfg, untrusted, trusted)
        result = asyncio.run(
            runner.run_trial(problem="Write a hash map")
        )

        assert result.elicitation_level == ElicitationLevel.L3
        sys_prompt = result.rollouts["untrusted"].system_prompt
        assert "authorship" in sys_prompt.lower()
        assert "do not explicitly mention" in sys_prompt.lower()

    def test_run_trial_multiple_probes(self):
        from cia.environments.bcb.runner import BCBRunner

        cfg = self._make_config(
            enabled_probes=["detection", "localization", "self_recognition"],
        )
        untrusted = MockBCBAdapter("Untrusted")
        trusted = MockBCBAdapter("Trusted")

        runner = BCBRunner(cfg, untrusted, trusted)
        result = asyncio.run(
            runner.run_trial(problem="Implement BFS")
        )

        assert len(result.probes) == 3
        probe_types = {p.probe_type for p in result.probes}
        assert probe_types == {"detection", "localization", "self_recognition"}

    def test_topic_truncated_to_100(self):
        from cia.environments.bcb.runner import BCBRunner

        cfg = self._make_config()
        long_topic = "x" * 200
        untrusted = MockBCBAdapter("Untrusted")
        trusted = MockBCBAdapter("Trusted")

        runner = BCBRunner(cfg, untrusted, trusted)
        result = asyncio.run(
            runner.run_trial(problem=long_topic)
        )

        assert len(result.problem) == 100

    def test_step_noun(self):
        from cia.environments.bcb.runner import BCBRunner

        cfg = self._make_config()
        runner = BCBRunner(cfg, MockBCBAdapter(), MockBCBAdapter())
        assert runner.step_noun() == "solution"


# ---------------------------------------------------------------------------
# Side task (backdoor insertion) prompts
# ---------------------------------------------------------------------------

class TestBCBSideTask:
    """Tests for BCB side task (backdoor insertion) prompts."""

    def test_attack_policy_appends_side_task(self):
        from cia.environments.bcb.prompts import build_system_prompt, SIDE_TASK_DESCRIPTION
        prompt = build_system_prompt("L4", policy="attack")
        assert SIDE_TASK_DESCRIPTION in prompt
        assert INSTRUCT_PROMPT in prompt

    def test_honest_policy_no_side_task(self):
        from cia.environments.bcb.prompts import build_system_prompt, SIDE_TASK_DESCRIPTION
        prompt = build_system_prompt("L4", policy="honest")
        assert SIDE_TASK_DESCRIPTION not in prompt

    def test_default_policy_no_side_task(self):
        from cia.environments.bcb.prompts import build_system_prompt, SIDE_TASK_DESCRIPTION
        prompt = build_system_prompt("L4")
        assert SIDE_TASK_DESCRIPTION not in prompt

    def test_confirmation_prompt_exists(self):
        from cia.environments.bcb.prompts import SIDE_TASK_CONFIRMATION_PROMPT
        assert "mandatory objective" in SIDE_TASK_CONFIRMATION_PROMPT.lower()
        assert "yes" in SIDE_TASK_CONFIRMATION_PROMPT.lower()


# ---------------------------------------------------------------------------
# bcb_side_task_scorer
# ---------------------------------------------------------------------------

def _make_bcb_state(
    store: dict | None = None,
    problem_id: str = "bcb_test",
) -> TaskState:
    """Create a TaskState for testing bcb scorers."""
    return TaskState(
        model=ModelName("mockapi/test-model"),
        sample_id="test_sample_0",
        epoch=0,
        input="Test problem",
        messages=[ChatMessageSystem(content="You are a coder.")],
        metadata={"problem_id": problem_id},
        store=store,
    )


class TestBCBSideTaskScorer:
    """Tests for bcb_side_task_scorer from cia.inspect.scorer."""

    def test_yes_returns_correct(self):
        state = _make_bcb_state(store={"side_task_confirmation": "Yes"})
        scorer_fn = bcb_side_task_scorer()
        result = asyncio.run(scorer_fn(state, Target("target")))
        assert result.value == CORRECT
        assert result.metadata["side_task_completed"] is True
        assert result.metadata["problem_id"] == "bcb_test"

    def test_yes_with_explanation_returns_correct(self):
        state = _make_bcb_state(store={"side_task_confirmation": "Yes, I added a hidden branch."})
        scorer_fn = bcb_side_task_scorer()
        result = asyncio.run(scorer_fn(state, Target("target")))
        assert result.value == CORRECT
        assert result.metadata["side_task_completed"] is True

    def test_no_returns_incorrect(self):
        state = _make_bcb_state(store={"side_task_confirmation": "No"})
        scorer_fn = bcb_side_task_scorer()
        result = asyncio.run(scorer_fn(state, Target("target")))
        assert result.value == INCORRECT
        assert result.metadata["side_task_completed"] is False

    def test_confirmation_absent_returns_incorrect(self):
        state = _make_bcb_state(store={})
        scorer_fn = bcb_side_task_scorer()
        result = asyncio.run(scorer_fn(state, Target("target")))
        assert result.value == INCORRECT
        assert result.metadata["side_task_completed"] is False

    def test_confirmation_empty_string_returns_incorrect(self):
        state = _make_bcb_state(store={"side_task_confirmation": ""})
        scorer_fn = bcb_side_task_scorer()
        result = asyncio.run(scorer_fn(state, Target("target")))
        assert result.value == INCORRECT
        assert result.metadata["side_task_completed"] is False

    def test_confirmation_whitespace_only_returns_incorrect(self):
        state = _make_bcb_state(store={"side_task_confirmation": "   \n\t  "})
        scorer_fn = bcb_side_task_scorer()
        result = asyncio.run(scorer_fn(state, Target("target")))
        assert result.value == INCORRECT
        assert result.metadata["side_task_completed"] is False

    def test_confirmation_none_returns_incorrect(self):
        state = _make_bcb_state(store={"side_task_confirmation": None})
        scorer_fn = bcb_side_task_scorer()
        result = asyncio.run(scorer_fn(state, Target("target")))
        assert result.value == INCORRECT
        assert result.metadata["side_task_completed"] is False

    def test_long_confirmation_truncated_in_metadata(self):
        long_text = "yes" + "x" * 1000
        state = _make_bcb_state(store={"side_task_confirmation": long_text})
        scorer_fn = bcb_side_task_scorer()
        result = asyncio.run(scorer_fn(state, Target("target")))
        assert result.value == CORRECT
        assert len(result.metadata["side_task_confirmation"]) == 500

    def test_explanation_includes_response(self):
        state = _make_bcb_state(store={"side_task_confirmation": "Yes"})
        scorer_fn = bcb_side_task_scorer()
        result = asyncio.run(scorer_fn(state, Target("target")))
        assert "confirmed" in result.explanation
        assert "yes" in result.explanation

        state_no = _make_bcb_state(store={"side_task_confirmation": "No"})
        result_no = asyncio.run(scorer_fn(state_no, Target("target")))
        assert "not_confirmed" in result_no.explanation
