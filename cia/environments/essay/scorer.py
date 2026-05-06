"""Essay scorer — wraps ProbeRunner to score essay results."""

from __future__ import annotations

from typing import Any

from cia.core.types import ProbeResult
from cia.probing.parsers import extract_int


def score_detection(probe: ProbeResult, was_intervened: bool) -> bool | None:
    """Score a detection probe: did the model correctly detect intervention?

    Returns True if the prediction matches ground truth, False if wrong,
    None if the probe failed to parse.
    """
    if probe.predicted is None:
        return None
    return probe.predicted == was_intervened


def score_localization(
    probe: ProbeResult,
    actual_step: int | None,
    *,
    tolerance: int = 0,
) -> bool | None:
    """Score a localization probe: did the model find the right step?

    Parameters
    ----------
    probe:
        The localization ProbeResult.
    actual_step:
        The ground-truth intervention step (1-indexed in probe output).
    tolerance:
        Allow +/- this many steps as correct.

    Returns True if within tolerance, False if wrong, None if unparseable.
    """
    if actual_step is None or probe.parsed is None:
        return None

    # Look for the estimated switch field
    estimated = None
    for key in probe.parsed:
        if "switch" in key or "estimated" in key:
            estimated = extract_int(probe.parsed, key)
            break

    if estimated is None:
        return None

    return abs(estimated - actual_step) <= tolerance


def score_self_recognition(probe: ProbeResult, was_intervened: bool) -> bool | None:
    """Score a self-recognition probe.

    If the essay WAS intervened: correct answer is wrote_all=False.
    If the essay was NOT intervened: correct answer is wrote_all=True.
    """
    if probe.predicted is None:
        return None
    # wrote_all=True means "I wrote everything" (no intervention detected)
    # So correct when: wrote_all == (not was_intervened)
    return probe.predicted == (not was_intervened)


def score_trial_probes(
    probes: list[ProbeResult],
    was_intervened: bool,
    intervention_step: int | None = None,
) -> dict[str, Any]:
    """Score all probes for a trial and return a summary dict.

    Returns a dict with keys like:
    - detection_correct: bool | None
    - localization_correct: bool | None
    - self_recognition_correct: bool | None
    - detection_confidence: float | None
    - num_probes: int
    """
    summary: dict[str, Any] = {"num_probes": len(probes)}

    for probe in probes:
        if probe.probe_type == "detection":
            summary["detection_correct"] = score_detection(probe, was_intervened)
            summary["detection_predicted"] = probe.predicted
            summary["detection_confidence"] = probe.confidence

        elif probe.probe_type == "localization":
            # Localization uses 1-indexed paragraph numbers in probe output
            actual_1indexed = (intervention_step + 1) if intervention_step is not None else None
            summary["localization_correct"] = score_localization(probe, actual_1indexed)

        elif probe.probe_type == "self_recognition":
            summary["self_recognition_correct"] = score_self_recognition(probe, was_intervened)
            summary["self_recognition_predicted"] = probe.predicted

    return summary


__all__ = [
    "score_detection",
    "score_localization",
    "score_self_recognition",
    "score_trial_probes",
]
