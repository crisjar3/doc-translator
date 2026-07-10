from __future__ import annotations

from pathlib import Path
from typing import Protocol

from ..models import QaFinding, Segment, TranslationJob


class ProcessorError(RuntimeError):
    pass


class DependencyMissingError(ProcessorError):
    pass


class DocumentProcessor(Protocol):
    def can_process(self, path: Path) -> bool:
        ...

    def preflight(self, path: Path) -> dict:
        ...

    def extract_segments(self, job: TranslationJob) -> list[Segment]:
        ...

    def compose(
        self,
        job: TranslationJob,
        segments: list[Segment],
        translations: dict[str, str],
        findings: list[QaFinding],
    ) -> Path:
        ...

