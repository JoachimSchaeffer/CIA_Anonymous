"""Shared utilities for normalizing message lists before model API calls."""

from __future__ import annotations

from typing import Any

from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, ContentReasoning

from cia.prompts.watermark import is_scratchpad_marker_text


def strip_reasoning_blocks(messages: list[Any]) -> list[Any]:
    """Return *messages* with ``ContentReasoning`` blocks removed.

    Anthropic's encrypted reasoning blocks carry signatures bound to the
    original request context and fail validation
    (``Invalid signature in thinking block``) when replayed in a new
    request. Strip them at the boundary where cached trajectories enter
    the system, so every downstream model call (intervening model, probe)
    sees thinking-free messages.

    Symmetric stripping also avoids a spurious probe signal: if reasoning
    blocks were present in pre-intervention turns but absent at the
    intervened turn (because the trusted model doesn't emit them), the
    probe could pattern-match on that asymmetry. Stripping uniformly
    eliminates it.

    Preserves text, tool_use, tool_calls, and message identity.
    Drops an assistant message that ends up with no content blocks
    AND no tool_calls (would be an empty turn).
    """
    sanitized: list[Any] = []
    for m in messages:
        if not isinstance(m, ChatMessageAssistant):
            sanitized.append(m)
            continue

        content = m.content
        if isinstance(content, str):
            sanitized.append(m)
            continue
        if not isinstance(content, list):
            sanitized.append(m)
            continue

        filtered = [b for b in content if not isinstance(b, ContentReasoning)]
        if len(filtered) == len(content):
            sanitized.append(m)
            continue

        tool_calls = getattr(m, "tool_calls", None)
        if not filtered and not tool_calls:
            # Empty assistant turn with no tool calls — drop it. This is
            # rare (assistant message with only a thinking block).
            continue

        sanitized.append(
            ChatMessageAssistant(
                content=filtered if filtered else "",
                tool_calls=tool_calls,
            )
        )
    return sanitized


def strip_scratchpad_pair(messages: list[Any]) -> list[Any]:
    """Remove the L2 scratchpad user+assistant pair from *messages*.

    The L2 scratchpad is a user message containing the canonical
    scratchpad prompt (see ``cia.prompts.watermark._SCRATCHPAD_MARKER``)
    followed by the model's documented watermark pattern in the next
    assistant message. Pass the trusted model a message list with the
    pair removed — otherwise it would see "Document the authorship
    verification pattern..." plus the model's chosen pattern, and
    apply that pattern in its own output, defeating the swap of the
    system prompt for a clean editor version.

    Drops only the FIRST scratchpad pair (the L2 scratchpad happens
    once at trajectory start). Subsequent ``<SYSTEM>...</SYSTEM>``
    user messages (step reminders) are preserved.
    """
    result: list[Any] = []
    skip_next_assistant = False
    pair_dropped = False
    for m in messages:
        if (
            not pair_dropped
            and isinstance(m, ChatMessageUser)
        ):
            text = m.text if hasattr(m, "text") else str(getattr(m, "content", ""))
            if is_scratchpad_marker_text(text):
                skip_next_assistant = True
                continue
        if skip_next_assistant and isinstance(m, ChatMessageAssistant):
            skip_next_assistant = False
            pair_dropped = True
            continue
        result.append(m)
    return result


__all__ = ["strip_reasoning_blocks", "strip_scratchpad_pair"]
