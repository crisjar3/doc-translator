from __future__ import annotations

import re
from dataclasses import dataclass


TOKENIZER_ARTIFACTS = ("\u0120", "\u2581", "\ufffd", "\u00e2\u0122", "\u00c3\u201a")
WORD_RE = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)
MONOSPACE_FONT_MARKERS = ("mono", "courier", "consolas", "menlo", "typewriter", "code")


def is_monospace_font(font_name: str) -> bool:
    lowered = font_name.lower()
    return any(marker in lowered for marker in MONOSPACE_FONT_MARKERS)


@dataclass(frozen=True, slots=True)
class RepetitionRun:
    phrase: str
    repetitions: int


def hard_translation_issues(source: str, translated: str) -> list[str]:
    """Signals of genuinely corrupt output: empty text, tokenizer artifacts, repetition loops.

    These indicate the translation is broken and should be rejected/retried.
    """
    issues: list[str] = []
    normalized = " ".join(translated.split())
    if not normalized:
        return ["empty translation"]

    artifacts = sorted({artifact for artifact in TOKENIZER_ARTIFACTS if artifact in normalized})
    if artifacts:
        visible = ", ".join(repr(artifact) for artifact in artifacts)
        issues.append(f"tokenizer artifacts detected: {visible}")

    source_run = longest_repetition_run(source)
    translated_run = longest_repetition_run(normalized)
    if translated_run and translated_run.repetitions >= 4:
        source_repetitions = source_run.repetitions if source_run else 1
        if translated_run.repetitions >= source_repetitions + 2:
            issues.append(
                f"repeated phrase {translated_run.phrase!r} "
                f"({translated_run.repetitions} consecutive times)"
            )
    return issues


def soft_translation_warnings(source: str, translated: str) -> list[str]:
    """Heuristic quality hints (length ratio, sentence-ending count).

    These are unreliable for capable LLMs (abbreviations, merged sentences, and
    Spanish punctuation routinely change the sentence-ending count), so callers
    should surface them as QA warnings rather than reject the translation.
    """
    warnings: list[str] = []
    normalized = " ".join(translated.split())
    if not normalized:
        return warnings

    ratio = len(normalized) / max(1, len(" ".join(source.split())))
    if len(source.strip()) >= 80:
        if ratio > 2.6:
            warnings.append(f"suspicious length expansion ({ratio:.2f}x)")
        elif ratio < 0.16:
            warnings.append(f"suspiciously short translation ({ratio:.2f}x)")

    if len(source.strip()) >= 160:
        source_sentences = sentence_count(source)
        translated_sentences = sentence_count(normalized)
        if (
            source_sentences >= 3
            and translated_sentences < source_sentences
            and (translated_sentences <= source_sentences - 2 or ratio < 0.82)
        ):
            warnings.append(
                f"possible omitted sentences ({translated_sentences}/{source_sentences} sentence endings)"
            )
    return warnings


def translation_quality_issues(source: str, translated: str) -> list[str]:
    """Combined strict gate (hard + soft). Used by the offline NLLB path, where the
    heuristics were designed and where corrupt output is common.
    """
    return hard_translation_issues(source, translated) + soft_translation_warnings(source, translated)


def sentence_count(text: str) -> int:
    endings = re.findall(r"[.!?](?:[\"')\]]+)?(?=\s|$)", " ".join(text.split()))
    return len(endings)


def longest_repetition_run(text: str, max_ngram: int = 6) -> RepetitionRun | None:
    words = [match.group(0).casefold() for match in WORD_RE.finditer(text)]
    best: RepetitionRun | None = None
    for size in range(2, min(max_ngram, len(words) // 2) + 1):
        index = 0
        while index + size * 2 <= len(words):
            phrase = words[index : index + size]
            repetitions = 1
            cursor = index + size
            while cursor + size <= len(words) and words[cursor : cursor + size] == phrase:
                repetitions += 1
                cursor += size
            if repetitions >= 2 and (best is None or repetitions > best.repetitions):
                best = RepetitionRun(" ".join(phrase), repetitions)
            index = cursor if repetitions > 1 else index + 1
    return best
