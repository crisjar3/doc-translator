from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal


JobStatus = Literal[
    "imported",
    "preflighted",
    "segmented",
    "queued",
    "translating",
    "composing",
    "qa",
    "exported",
    "needs_review",
    "paused",
    "stale",
    "failed_retryable",
    "failed_final",
    "archived",
]


def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def new_job_id() -> str:
    return uuid.uuid4().hex


@dataclass(slots=True)
class TranslationJob:
    input_path: Path
    output_dir: Path
    provider_mode: str = "deepseek"
    provider_model: str = ""
    target_language: str = "es"
    quality_profile: str = "layout"
    input_fingerprint: str = ""
    config_fingerprint: str = ""
    id: str = field(default_factory=new_job_id)
    status: JobStatus = "imported"
    output_path: Path | None = None
    workspace_dir: Path | None = None


@dataclass(slots=True)
class Segment:
    id: str
    job_id: str
    text: str
    location: str
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    order: int = 0
    kind: str = "body"
    context: str = ""
    source_hash: str = ""

    def __post_init__(self) -> None:
        if not self.source_hash:
            self.source_hash = stable_hash(self.text)


@dataclass(slots=True)
class Batch:
    id: str
    job_id: str
    segment_ids: list[str]
    provider: str
    model: str
    prompt_version: str = "v1"
    retries: int = 0
    status: str = "queued"


@dataclass(slots=True)
class TranslationResult:
    segment_id: str
    translated_text: str
    warnings: list[str] = field(default_factory=list)
    provider_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QaFinding:
    severity: str
    message: str
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    kind: str = "general"
    action: str = ""


@dataclass(slots=True)
class JobResult:
    job_id: str
    status: JobStatus
    output_path: Path | None
    qa_report_path: Path | None
    warnings: list[str] = field(default_factory=list)
    page_count: int | None = None
    segments_translated: int = 0


@dataclass(slots=True)
class ProgressSnapshot:
    job_id: str
    phase: str = "imported"
    current_step: str = ""
    percent_global: float = 0.0
    percent_phase: float = 0.0
    segments_done: int = 0
    segments_total: int = 0
    segments_pending: int = 0
    segments_failed: int = 0
    batches_done: int = 0
    batches_total: int = 0
    batches_pending: int = 0
    batches_failed: int = 0
    batch_current: int = 0
    cache_hits: int = 0
    api_calls: int = 0
    retry_count: int = 0
    elapsed_seconds: float = 0.0
    eta_seconds: float | None = None
    last_error: str = ""
    last_retry_reason: str = ""
    next_retry_at: str = ""
    updated_at: str = ""


def to_jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "__dataclass_fields__"):
        return {k: to_jsonable(v) for k, v in asdict(value).items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    return value


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(value), indent=2, ensure_ascii=False), encoding="utf-8")
