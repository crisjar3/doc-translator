from __future__ import annotations

from dataclasses import dataclass

from .models import Segment


@dataclass(slots=True)
class BatchLimits:
    max_chars: int = 6500
    max_segments: int = 40


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def build_batches(segments: list[Segment], limits: BatchLimits) -> list[list[Segment]]:
    batches: list[list[Segment]] = []
    current: list[Segment] = []
    current_chars = 0

    for segment in segments:
        text_len = len(segment.text)
        would_exceed_chars = current and current_chars + text_len > limits.max_chars
        would_exceed_count = current and len(current) >= limits.max_segments
        if would_exceed_chars or would_exceed_count:
            batches.append(current)
            current = []
            current_chars = 0

        current.append(segment)
        current_chars += text_len

    if current:
        batches.append(current)
    return batches

