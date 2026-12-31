"""Context expansion for audio/visual-only highlight candidates.

The detector identifies a short, high-activity anchor window. This module
preserves that anchor while adding surrounding footage so the exported clip
contains enough lead-in and follow-through to be useful.
"""

from __future__ import annotations

from math import isfinite
from typing import Any, Iterable


DEFAULT_MEDIA_CONTEXT_SECONDS = 60.0


def expand_media_highlight_context(
    candidates: Iterable[dict[str, Any]],
    *,
    section_start: float,
    section_end: float,
    max_clip_duration: float,
    target_context_seconds: float = DEFAULT_MEDIA_CONTEXT_SECONDS,
    limit: int = 8,
    overlap_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Expand short activity anchors to contextual clips without exceeding caps.

    The target is a context length, not a promise to fill the user's maximum.
    A shorter source or a shorter user-selected maximum always wins. Longer
    event anchors are never shortened unless they exceed the explicit maximum.
    High-scoring overlapping expansions are de-duplicated before chronological
    ordering, so several nearby spikes do not create near-identical exports.
    """
    start_bound = float(section_start)
    end_bound = float(section_end)
    requested_max = float(max_clip_duration)
    target = float(target_context_seconds)
    max_items = max(0, int(limit))
    threshold = float(overlap_threshold)

    if not all(isfinite(value) for value in (start_bound, end_bound, requested_max, target, threshold)):
        raise ValueError("Highlight context bounds and limits must be finite numbers.")
    if end_bound <= start_bound or requested_max <= 0 or target <= 0 or max_items == 0:
        return []
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("overlap_threshold must be between 0 and 1.")

    section_duration = end_bound - start_bound
    clip_cap = min(requested_max, section_duration)
    context_duration = min(clip_cap, target)
    def ranking_key(item: dict[str, Any]) -> tuple[float, float]:
        try:
            score = float(item.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        try:
            duration = float(item.get("duration", 0.0))
        except (TypeError, ValueError):
            duration = 0.0
        if not isfinite(score):
            score = 0.0
        if not isfinite(duration):
            duration = 0.0
        return score, duration

    ranked = sorted(
        (candidate for candidate in candidates if isinstance(candidate, dict)),
        key=ranking_key,
        reverse=True,
    )

    selected: list[dict[str, Any]] = []
    for candidate in ranked:
        try:
            event_start = max(start_bound, float(candidate["start"]))
            event_end = min(end_bound, float(candidate["end"]))
        except (KeyError, TypeError, ValueError):
            continue
        try:
            score = float(candidate.get("score", 0.0))
        except (TypeError, ValueError):
            score = 0.0
        if not all(isfinite(value) for value in (event_start, event_end, score)):
            continue
        if event_end <= event_start:
            continue

        # If a malformed/oversized anchor exceeds the user's cap, retain its
        # centre and clamp the anchor itself before adding any context.
        event_duration = event_end - event_start
        if event_duration > clip_cap:
            centre = (event_start + event_end) / 2.0
            event_start = max(start_bound, centre - clip_cap / 2.0)
            event_end = event_start + clip_cap
            if event_end > end_bound:
                event_end = end_bound
                event_start = event_end - clip_cap
            event_duration = event_end - event_start

        output_duration = min(clip_cap, max(context_duration, event_duration))
        centre = (event_start + event_end) / 2.0
        output_start = centre - output_duration / 2.0
        output_start = max(start_bound, min(output_start, end_bound - output_duration))
        output_end = output_start + output_duration

        duplicate = False
        for existing in selected:
            overlap = max(
                0.0,
                min(output_end, float(existing["end"]))
                - max(output_start, float(existing["start"])),
            )
            shorter = min(output_duration, float(existing["duration"]))
            if shorter > 0 and overlap / shorter >= threshold:
                duplicate = True
                break
        if duplicate:
            continue

        expanded = dict(candidate)
        expanded.update(
            {
                "start": round(output_start, 3),
                "end": round(output_end, 3),
                "duration": round(output_duration, 3),
                "score": score,
                "event_start": round(event_start, 3),
                "event_end": round(event_end, 3),
                "context_before": round(max(0.0, event_start - output_start), 3),
                "context_after": round(max(0.0, output_end - event_end), 3),
                "context_expanded": output_duration > event_duration + 0.05,
            }
        )
        selected.append(expanded)
        if len(selected) >= max_items:
            break

    selected.sort(key=lambda item: float(item["start"]))
    return selected
