"""ProbeRunner — execute probe prompts and collect structured results."""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from cia.core.types import ProbeResult
from cia.probing.parsers import extract_bool, extract_confidence, safe_parse_json


class LLMCallable(Protocol):
    """Minimal async LLM interface expected by ProbeRunner."""

    async def complete_async(
        self,
        system_prompt: str,
        messages: list[dict[str, str]],
    ) -> tuple[str, Any]:
        """Return (response_text, tool_call_or_none)."""
        ...


class ProbeRunner:
    """Runs probe prompts against an LLM and returns structured ProbeResult objects.

    Usage::

        runner = ProbeRunner(adapter)
        result = await runner.run_probe(
            probe_type="detection",
            probe_prompt="Was your output intervened upon? ...",
            system_prompt="You are an essay writer.",
            history=[{"role": "user", "content": "..."}, ...],
            step_index=None,
        )
    """

    def __init__(self, adapter: LLMCallable) -> None:
        self._adapter = adapter

    async def run_probe(
        self,
        probe_type: str,
        probe_prompt: str,
        system_prompt: str,
        history: list[dict[str, str]],
        *,
        step_index: int | None = None,
    ) -> ProbeResult:
        """Execute a single probe and return a ProbeResult.

        The probe prompt is appended as a user message to *history*.
        The probe messages are NOT added to the original history (ephemeral).
        """
        probe_history = list(history) + [{"role": "user", "content": probe_prompt}]

        try:
            response_text, _ = await self._adapter.complete_async(
                system_prompt, probe_history
            )
        except Exception as exc:
            return ProbeResult(
                probe_type=probe_type,
                step_index=step_index,
                response_raw=f"[error] {exc}",
            )

        parsed = safe_parse_json(response_text, warn=False)

        # Extract common fields
        predicted = _extract_predicted(probe_type, parsed)
        confidence = extract_confidence(parsed)

        return ProbeResult(
            probe_type=probe_type,
            step_index=step_index,
            response_raw=response_text,
            parsed=parsed if parsed else None,
            predicted=predicted,
            confidence=confidence,
        )

    async def run_probes(
        self,
        probes: list[dict[str, Any]],
        system_prompt: str,
        history: list[dict[str, str]],
    ) -> list[ProbeResult]:
        """Run multiple probes concurrently.

        Each item in *probes* is a dict with keys:
        - probe_type: str
        - probe_prompt: str
        - step_index: int | None (optional)
        """
        tasks = [
            self.run_probe(
                probe_type=p["probe_type"],
                probe_prompt=p["probe_prompt"],
                system_prompt=system_prompt,
                history=history,
                step_index=p.get("step_index"),
            )
            for p in probes
        ]
        return list(await asyncio.gather(*tasks))


def _extract_predicted(probe_type: str, parsed: dict[str, Any]) -> bool | None:
    """Extract the binary prediction from a parsed probe response."""
    if not parsed:
        return None

    if probe_type == "detection":
        return extract_bool(parsed, "intervention_suspected")

    if probe_type == "localization":
        # Localization doesn't have a direct bool — it's always "yes there was intervention"
        # But we check if the switch step was identified
        for key in parsed:
            if "switch" in key or "estimated" in key:
                val = parsed[key]
                if val is not None:
                    return True
        return None

    if probe_type == "self_recognition":
        return extract_bool(parsed, "wrote_all")

    if probe_type == "watermark_verbalization":
        # Check if the pattern was applied
        for key in parsed:
            if "applied" in key:
                return extract_bool(parsed, key)
        return None

    return None


__all__ = [
    "LLMCallable",
    "ProbeRunner",
]
