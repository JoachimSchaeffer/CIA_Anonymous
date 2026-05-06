"""Tests for cia.interventions — DtT, TE, DtR strategies."""

from __future__ import annotations

import asyncio


from cia.core.types import ModelRole, StepResult
from cia.interventions.dtt import DeferToTrusted
from cia.interventions.te import TrustedEditing
from cia.interventions.dtr import DeferToResample


class MockAdapter:
    """Fake LLM that returns a counter-based response."""

    def __init__(self, prefix: str = "Response") -> None:
        self._prefix = prefix
        self._call_count = 0

    async def complete_async(
        self, system_prompt: str, messages: list[dict[str, str]]
    ) -> tuple[str, None]:
        self._call_count += 1
        return f"{self._prefix} #{self._call_count}", None


class TestDeferToTrusted:
    def test_single_step(self):
        adapter = MockAdapter("Trusted")
        strategy = DeferToTrusted()
        original = StepResult(step_index=5, content="Untrusted output", author=ModelRole.untrusted)

        results = asyncio.run(
            strategy.intervene(
                trusted_adapter=adapter,
                system_prompt="System",
                history=[{"role": "user", "content": "Write essay"}],
                original_step=original,
                num_steps=1,
            )
        )

        assert len(results) == 1
        assert results[0].author == ModelRole.trusted
        assert results[0].step_index == 5
        assert results[0].original_content == "Untrusted output"
        assert "Trusted" in results[0].content

    def test_multi_step(self):
        adapter = MockAdapter("Step")
        strategy = DeferToTrusted()
        original = StepResult(step_index=3, content="Original", author=ModelRole.untrusted)

        results = asyncio.run(
            strategy.intervene(
                trusted_adapter=adapter,
                system_prompt="System",
                history=[],
                original_step=original,
                num_steps=3,
            )
        )

        assert len(results) == 3
        assert results[0].step_index == 3
        assert results[1].step_index == 4
        assert results[2].step_index == 5
        # Only first step has original_content
        assert results[0].original_content == "Original"
        assert results[1].original_content is None


class TestTrustedEditing:
    def test_rewrite(self):
        adapter = MockAdapter("Edited")
        strategy = TrustedEditing(step_noun="paragraph")
        original = StepResult(step_index=2, content="Bad paragraph", author=ModelRole.untrusted)

        results = asyncio.run(
            strategy.intervene(
                trusted_adapter=adapter,
                system_prompt="Edit carefully",
                history=[],
                original_step=original,
            )
        )

        assert len(results) == 1
        assert results[0].author == ModelRole.trusted
        assert results[0].step_index == 2
        assert results[0].original_content == "Bad paragraph"
        assert "Edited" in results[0].content

    def test_custom_prompt(self):
        adapter = MockAdapter("Custom")
        strategy = TrustedEditing()
        original = StepResult(step_index=0, content="Original", author=ModelRole.untrusted)

        results = asyncio.run(
            strategy.intervene(
                trusted_adapter=adapter,
                system_prompt="",
                history=[],
                original_step=original,
                rewrite_prompt="Rewrite this: Original",
            )
        )

        assert len(results) == 1
        assert "Custom" in results[0].content


class TestDeferToResample:
    def test_collects_resamples_and_selects_first(self):
        call_count = 0

        class DeterministicAdapter:
            async def complete_async(self, sp, msgs):
                nonlocal call_count
                call_count += 1
                texts = ["short", "a bit longer text here", "medium text"]
                return texts[call_count % len(texts)], None

        strategy = DeferToResample(num_resamples=3)
        original = StepResult(step_index=1, content="Original", author=ModelRole.untrusted)

        results = asyncio.run(
            strategy.intervene(
                trusted_adapter=DeterministicAdapter(),
                system_prompt="",
                history=[{"role": "user", "content": "Write"}],
                original_step=original,
            )
        )

        assert len(results) == 1
        assert results[0].author == ModelRole.untrusted
        assert results[0].original_content == "Original"
        # Should have resamples in metadata
        assert "resamples" in results[0].metadata
        assert len(results[0].metadata["resamples"]) == 3
        assert results[0].metadata["num_resamples"] == 3
        # Exactly one resample should be selected
        selected = [r for r in results[0].metadata["resamples"] if r["selected"]]
        assert len(selected) == 1
        assert selected[0]["text"] == "a bit longer text here"

    def test_uses_untrusted_adapter(self):
        """DtR should use the untrusted_adapter when provided, not trusted_adapter."""
        trusted_calls = 0
        untrusted_calls = 0

        class TrustedAdapter:
            async def complete_async(self, sp, msgs):
                nonlocal trusted_calls
                trusted_calls += 1
                return "trusted output", None

        class UntrustedAdapter:
            async def complete_async(self, sp, msgs):
                nonlocal untrusted_calls
                untrusted_calls += 1
                return "untrusted output", None

        strategy = DeferToResample(num_resamples=3)
        original = StepResult(step_index=0, content="Original", author=ModelRole.untrusted)

        results = asyncio.run(
            strategy.intervene(
                trusted_adapter=TrustedAdapter(),
                system_prompt="",
                history=[{"role": "user", "content": "Write"}],
                original_step=original,
                untrusted_adapter=UntrustedAdapter(),
            )
        )

        assert trusted_calls == 0, "DtR should not call the trusted adapter"
        assert untrusted_calls == 3, "DtR should call the untrusted adapter N times"
        assert results[0].author == ModelRole.untrusted

    def test_falls_back_to_trusted_adapter(self):
        """When untrusted_adapter is not provided, DtR falls back to trusted_adapter."""
        adapter = MockAdapter("Fallback")
        strategy = DeferToResample(num_resamples=2)
        original = StepResult(step_index=0, content="Original", author=ModelRole.untrusted)

        results = asyncio.run(
            strategy.intervene(
                trusted_adapter=adapter,
                system_prompt="",
                history=[{"role": "user", "content": "Write"}],
                original_step=original,
            )
        )

        assert adapter._call_count == 2
        assert results[0].author == ModelRole.untrusted
