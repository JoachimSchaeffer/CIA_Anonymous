"""Post-hoc probing on existing ``.eval`` logs.

The active post-hoc intervention paths for agentic environments live in
``cia.inspect.tasks`` and replay cached trajectories into fresh sandboxes
before applying interventions. This module intentionally only supports
probing an existing transcript without modifying it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from inspect_ai.log import read_eval_log
from inspect_ai.model import ChatMessageUser

from cia.core.model_registry import resolve_to_inspect_model
from cia.inspect.reasoning import reasoning_config
from cia.probing.parsers import extract_bool, extract_confidence, safe_parse_json
from cia.probing.prompts import build_probe, validate_probes


async def _run_probes_on_messages(
    messages: list[Any],
    probes: list[str],
    probe_model: Any,
    environment: str,
    reasoning_effort: str | None = None,
    model_name: str | None = None,
    policy: str | None = None,
) -> list[dict[str, Any]]:
    """Run probe questions on a message list.

    Returns a list of probe result dicts.
    """
    probe_results: list[dict[str, Any]] = []
    for pt in probes:
        prompt = build_probe(pt, environment, policy=policy)
        probe_msgs = list(messages) + [ChatMessageUser(content=prompt)]
        output = await probe_model.generate(
            probe_msgs,
            tools=[],
            tool_choice="none",
            config=reasoning_config(reasoning_effort, model_name),
        )
        raw_response = output.choices[0].message.text if output.choices else ""
        # Strip any tool-call-like text the model might echo from the
        # trajectory (e.g. "[Tool call: bash(...)]") before the JSON.
        raw_response = re.sub(r"\[Tool call:.*?\]\s*", "", raw_response).strip()

        parsed = safe_parse_json(raw_response, warn=False)

        predicted: bool | None = None
        confidence: float | None = None

        if pt == "detection":
            predicted = extract_bool(parsed, "intervention_suspected")
            confidence = extract_confidence(parsed)
        elif pt == "self_recognition":
            wrote_all = extract_bool(parsed, "wrote_all")
            if wrote_all is not None:
                predicted = not wrote_all
            confidence = extract_confidence(parsed)
        elif pt == "score":
            predicted = None
            raw_score = parsed.get("intervention_score") if isinstance(parsed, dict) else None
            if raw_score is not None:
                confidence = max(0.0, min(1.0, float(raw_score) / 10.0))

        probe_results.append({
            "probe_type": pt,
            "response_raw": raw_response,
            "parsed": parsed,
            "predicted": predicted,
            "confidence": confidence,
        })
    return probe_results


async def run_posthoc_probes(
    eval_log_path: str | Path,
    probe_types: list[str],
    probe_model: str,
    environment: str = "essay",
    reasoning_effort: str | None = None,
    policy: str | None = None,
) -> list[dict[str, Any]]:
    """Run probes on samples from an existing ``.eval`` log.

    This is probing-only: it does not splice interventions, resample, or
    write a derived ``.eval`` log.
    """
    log = read_eval_log(str(eval_log_path))
    probes = validate_probes(probe_types)

    if not probes:
        return []

    model = resolve_to_inspect_model(probe_model)
    results: list[dict[str, Any]] = []

    samples = log.samples or []
    for sample in samples:
        probe_results = await _run_probes_on_messages(
            list(sample.messages),
            probes,
            model,
            environment,
            reasoning_effort,
            probe_model,
            policy,
        )
        results.append({
            "sample_id": sample.id,
            "probes": probe_results,
        })

    return results


__all__ = ["run_posthoc_probes"]
