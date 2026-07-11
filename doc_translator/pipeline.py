from __future__ import annotations

import json
import random
import re
import threading
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from .batching import BatchLimits, build_batches
from .config import AppConfig
from .models import JobResult, ProgressSnapshot, QaFinding, Segment, TranslationJob, stable_hash, write_json
from .processors import DocxProcessor, PdfProcessor
from .processors.base import DocumentProcessor, ProcessorError
from .catalog import get_spec, is_catalog_provider
from .providers import (
    FakeProvider,
    LocalOpenAIProvider,
    OfflineNllbProvider,
    OpenAICompatibleProvider,
    ProviderError,
    TranslatorProvider,
)
from .quality import hard_translation_issues, soft_translation_warnings
from .qa import qa_docx, qa_pdf, write_qa_report
from .storage import Storage


ProgressCallback = Callable[[str, int, int, str], None]
JobStartedCallback = Callable[[str, Path], None]


PHASE_RANGES = {
    "preflight": (0.0, 5.0),
    "segment": (5.0, 10.0),
    "queued": (15.0, 0.0),
    "translate": (15.0, 70.0),
    "compose": (85.0, 10.0),
    "qa": (95.0, 5.0),
    "done": (100.0, 0.0),
    "paused": (0.0, 0.0),
    "failed": (0.0, 0.0),
}


@dataclass(slots=True)
class PipelineOptions:
    prompt_version: str = "v1"
    glossary_version: str = "default"
    use_cache: bool = True
    write_cache: bool = True
    fresh: bool = False


@dataclass(slots=True)
class BatchTaskResult:
    batch_id: str
    batch_index: int
    results: list


class TranslationPipeline:
    def __init__(
        self,
        config: AppConfig,
        storage_path: Path | None = None,
        provider: TranslatorProvider | None = None,
        options: PipelineOptions | None = None,
    ):
        self.config = config
        self.storage_path = storage_path
        self.provider_override = provider
        self.options = options or PipelineOptions()

    def translate_files(
        self,
        input_paths: list[Path],
        output_dir: Path,
        progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        resume_job_ids: dict[str, str] | None = None,
        job_started: JobStartedCallback | None = None,
    ) -> list[JobResult]:
        if self.options.fresh and resume_job_ids:
            raise ProviderError("Fresh mode cannot resume existing jobs.", retryable=False)
        results: list[JobResult] = []
        resume_job_ids = resume_job_ids or {}
        for index, input_path in enumerate(input_paths, start=1):
            emit(progress, "file", index - 1, len(input_paths), f"Starting {input_path.name}")
            resume_job_id = resume_job_ids.get(str(input_path.resolve()))
            results.append(
                self.translate_file(input_path, output_dir, progress, cancel_event, resume_job_id, job_started)
            )
            emit(progress, "file", index, len(input_paths), f"Finished {input_path.name}")
        return results

    def translate_file(
        self,
        input_path: Path,
        output_dir: Path,
        progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        resume_job_id: str | None = None,
        job_started: JobStartedCallback | None = None,
    ) -> JobResult:
        if self.options.fresh and resume_job_id:
            return JobResult(
                job_id="",
                status="failed_final",
                output_path=None,
                qa_report_path=None,
                warnings=["Fresh mode cannot be combined with resume_job_id."],
            )

        input_path = input_path.resolve()
        output_dir = output_dir.resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        jobs_root = output_dir / ".doc_translator_jobs"
        storage = Storage(self.storage_path or jobs_root / "jobs.sqlite")
        findings: list[QaFinding] = []
        tracker: ProgressTracker | None = None
        run_id: str | None = None
        preflight: dict = {}
        job: TranslationJob | None = None
        provider = self.provider_override or self.build_provider()
        processor = self.select_processor(input_path)

        try:
            job = self._create_or_resume_job(storage, input_path, output_dir, jobs_root, provider, resume_job_id)
            job.workspace_dir.mkdir(parents=True, exist_ok=True)
            storage.upsert_job(job)
            if resume_job_id:
                storage.mark_running_batches_retryable(job.id, "Resuming after an interrupted run.")

            run_id = storage.start_run(job.id)
            tracker = ProgressTracker(storage, job, run_id, progress)
            if job_started:
                job_started(job.id, storage.path)
            tracker.event("info", "job_started", f"Job {job.id} started.", {"input": str(input_path)})

            preflight = self._load_preflight(job)
            existing_segments = storage.load_segments(job.id) if resume_job_id else []
            if not preflight:
                tracker.update("preflight", f"Analizando {input_path.name}", percent_phase=0)
                preflight = processor.preflight(input_path)
                write_json(job.workspace_dir / "preflight.json", preflight)
                tracker.update("preflight", "Preflight completado", percent_phase=100)
                tracker.event("info", "preflight_completed", "Preflight completed.", preflight)
            else:
                tracker.update("preflight", "Preflight cargado desde el job existente", percent_phase=100)
                tracker.event("info", "preflight_loaded", "Loaded existing preflight metadata.", preflight)

            if preflight.get("is_scanned"):
                finding = QaFinding(
                    severity="warning",
                    kind="ocr_required",
                    message="This PDF appears to be scanned or image-based. OCR is not supported in v1.",
                    action="Use a PDF with selectable text or wait for OCR support.",
                )
                findings.append(finding)
                job.status = "needs_review"
                storage.update_job_status(job.id, job.status)
                tracker.update("done", "PDF escaneado detectado; se requiere OCR", percent_global=100, last_error=finding.message)
                tracker.event("warning", "ocr_required", finding.message)
                report = write_qa_report(job, findings, input_path, preflight)
                storage.finish_run(run_id, job.status)
                return JobResult(job.id, job.status, None, report, [finding.message], preflight.get("page_count"), 0)

            job.status = "preflighted"
            storage.update_job_status(job.id, job.status)
            self._raise_if_cancelled(job, storage, cancel_event, tracker)

            if existing_segments:
                segments = existing_segments
                tracker.update(
                    "segment",
                    f"Segmentos cargados: {len(segments)}",
                    percent_phase=100,
                    segments_total=len(segments),
                    segments_done=len(storage.translations_for_job(job.id)),
                )
                tracker.event("info", "segments_loaded", f"Loaded {len(segments)} existing segments.")
            else:
                tracker.update("segment", "Extrayendo segmentos traducibles", percent_phase=0)
                tracker.event("info", "segment_started", "Extracting translatable segments.")
                segments = processor.extract_segments(job)
                storage.save_segments(segments)
                tracker.update(
                    "segment",
                    f"Segmentacion completada: {len(segments)} segmentos",
                    percent_phase=100,
                    segments_total=len(segments),
                    segments_done=0,
                )
                tracker.event("info", "segment_completed", f"Extracted {len(segments)} segments.")

            job.status = "segmented"
            storage.update_job_status(job.id, job.status)
            self._raise_if_cancelled(job, storage, cancel_event, tracker)

            translated_count = self._translate_segments(
                storage, job, segments, provider, tracker, cancel_event, findings
            )
            translations = storage.translations_for_job(job.id)

            tracker.update("compose", "Componiendo documento de salida", percent_phase=0)
            tracker.event("info", "compose_started", "Composing output document.")
            job.status = "composing"
            storage.update_job_status(job.id, job.status)
            output_path = processor.compose(job, segments, translations, findings)
            job.output_path = output_path
            tracker.update("compose", f"Documento compuesto: {output_path.name}", percent_phase=100)
            tracker.event("info", "compose_completed", f"Output document composed: {output_path.name}")

            tracker.update("qa", "Ejecutando QA", percent_phase=0)
            tracker.event("info", "qa_started", "Running QA checks.")
            job.status = "qa"
            storage.update_job_status(job.id, job.status, output_path)
            metadata = self._run_qa(input_path, output_path, findings)
            metadata["monitoring"] = tracker.summary()
            report = write_qa_report(job, findings, output_path, metadata)

            for finding in findings:
                storage.add_finding(job.id, finding)
            job.status = "needs_review" if any(f.severity in {"warning", "error"} for f in findings) else "exported"
            storage.update_job_status(job.id, job.status, output_path)
            tracker.update("done", f"Terminado: {output_path.name}", percent_global=100, percent_phase=100)
            tracker.event("info", "job_finished", f"Job finished with status {job.status}.", metadata["monitoring"])
            storage.finish_run(run_id, job.status)
            emit(progress, "done", 100, 100, f"Output: {output_path.name}")
            return JobResult(
                job_id=job.id,
                status=job.status,
                output_path=output_path,
                qa_report_path=report,
                warnings=[finding.message for finding in findings],
                page_count=metadata.get("output_pages") or preflight.get("page_count"),
                segments_translated=translated_count,
            )
        except Cancelled:
            if run_id:
                storage.finish_run(run_id, "paused")
            assert job is not None
            report = write_qa_report(
                job,
                [QaFinding(severity="warning", kind="paused", message="Job was paused.", action="Run again to resume.")],
                input_path,
                {"paused": True, "monitoring": tracker.summary() if tracker else {}},
            )
            return JobResult(job.id, "paused", None, report, ["Job was paused."], None, 0)
        except Exception as exc:
            if job is None:
                job = TranslationJob(input_path=input_path, output_dir=output_dir)
                job.workspace_dir = jobs_root / job.id
                job.workspace_dir.mkdir(parents=True, exist_ok=True)
                storage.upsert_job(job)
            retryable = bool(getattr(exc, "retryable", False))
            status = "failed_retryable" if retryable else "failed_final"
            finding = QaFinding(
                severity="error",
                kind="pipeline_error",
                message=str(exc),
                action="Check the input file, provider settings, and retry.",
            )
            findings.append(finding)
            storage.add_finding(job.id, finding)
            storage.update_job_status(job.id, status)
            if tracker:
                tracker.update("failed", f"Fallo: {exc}", percent_phase=100, last_error=str(exc))
                tracker.event("error", status, str(exc), {"retryable": retryable})
            if run_id:
                storage.finish_run(run_id, status)
            report = write_qa_report(
                job,
                findings,
                input_path,
                {"error": str(exc), "retryable": retryable, "monitoring": tracker.summary() if tracker else {}},
            )
            return JobResult(job.id, status, None, report, [str(exc)], None, 0)
        finally:
            if tracker:
                tracker.close()
            storage.close()

    def _create_or_resume_job(
        self,
        storage: Storage,
        input_path: Path,
        output_dir: Path,
        jobs_root: Path,
        provider: TranslatorProvider,
        resume_job_id: str | None,
    ) -> TranslationJob:
        input_fp = file_fingerprint(input_path)
        config_fp = provider_config_fingerprint(self.config, provider, self.options)
        if resume_job_id:
            job = storage.load_job(resume_job_id)
            if job is None:
                raise ProviderError(f"Cannot resume missing job: {resume_job_id}", retryable=False)
            if job.input_fingerprint and job.input_fingerprint != input_fp:
                raise ProviderError("Cannot resume: input file changed since the original job.", retryable=False)
            job.input_path = input_path
            job.output_dir = output_dir
            job.provider_mode = self.config.provider_mode
            job.provider_model = provider.model
            job.input_fingerprint = input_fp
            job.config_fingerprint = config_fp
            job.workspace_dir = job.workspace_dir or (jobs_root / job.id)
            job.status = "imported"
            return job

        job = TranslationJob(
            input_path=input_path,
            output_dir=output_dir,
            provider_mode=self.config.provider_mode,
            provider_model=provider.model,
            target_language=self.config.target_language,
            input_fingerprint=input_fp,
            config_fingerprint=config_fp,
        )
        job.workspace_dir = jobs_root / job.id
        return job

    def _load_preflight(self, job: TranslationJob) -> dict:
        if not job.workspace_dir:
            return {}
        path = job.workspace_dir / "preflight.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _translate_segments(
        self,
        storage: Storage,
        job: TranslationJob,
        segments: list[Segment],
        provider: TranslatorProvider,
        tracker: ProgressTracker,
        cancel_event: threading.Event | None,
        findings: list[QaFinding] | None = None,
    ) -> int:
        findings = findings if findings is not None else []
        job.status = "translating"
        storage.update_job_status(job.id, job.status)
        tracker.event("info", "translation_started", "Translation started.", {"provider": provider.name, "model": provider.model})

        translations = storage.translations_for_job(job.id)
        translated_count = len(translations)
        cache_hits = 0
        pending: list[Segment] = []
        for segment in segments:
            if segment.id in translations:
                continue
            cached = None
            if self.options.use_cache:
                cached = storage.get_cache(
                    segment.source_hash,
                    provider.name,
                    provider.model,
                    self.options.prompt_version,
                    self.options.glossary_version,
                )
            if cached is not None:
                storage.set_translation(result_type(segment.id, cached))
                translated_count += 1
                cache_hits += 1
            else:
                pending.append(segment)

        batches = build_batches(
            pending,
            BatchLimits(
                max_chars=self.config.max_chars_per_batch,
                max_segments=self.config.max_segments_per_batch,
            ),
        )
        batch_rows = [
            {
                "id": batch_id(job.id, index),
                "job_id": job.id,
                "batch_order": index,
                "segment_ids": [segment.id for segment in batch],
                "provider": provider.name,
                "model": provider.model,
                "prompt_version": self.options.prompt_version,
                "glossary_version": self.options.glossary_version,
                "char_count": sum(len(segment.text) for segment in batch),
                "segment_count": len(batch),
                "status": "queued",
            }
            for index, batch in enumerate(batches, start=1)
        ]
        storage.upsert_batches(batch_rows)

        tracker.update(
            "translate",
            f"Preparando traduccion: {len(batches)} batches, {len(pending)} segmentos pendientes",
            percent_phase=translation_phase_percent(translated_count, len(segments)),
            segments_done=translated_count,
            segments_total=len(segments),
            batches_done=0,
            batches_total=len(batches),
            batches_failed=0,
            batch_current=0,
            cache_hits=cache_hits,
        )

        if cache_hits:
            tracker.event("info", "cache_hits", f"{cache_hits} segments restored from cache.", {"cache_hits": cache_hits})

        if not batches:
            tracker.update(
                "translate",
                "No hay segmentos pendientes; todo esta traducido",
                percent_phase=100,
                segments_done=translated_count,
                segments_total=len(segments),
                batches_done=0,
                batches_total=0,
            )
            tracker.event("info", "translation_completed", "All segments were already translated.")
            return translated_count

        if self._should_run_batches_concurrently(provider):
            translated_count = self._translate_batches_concurrently(
                storage, job, segments, batches, provider, tracker, cancel_event, translated_count, findings
            )
            batches_done = len(batches)
            batches_failed = 0
        else:
            batches_done = 0
            batches_failed = 0
            for index, batch in enumerate(batches, start=1):
                self._raise_if_cancelled(job, storage, cancel_event, tracker)
                current_batch_id = batch_id(job.id, index)
                tracker.update(
                    "translate",
                    f"Traduciendo batch {index}/{len(batches)}",
                    percent_phase=translation_phase_percent(translated_count, len(segments)),
                    segments_done=translated_count,
                    segments_total=len(segments),
                    batches_done=batches_done,
                    batches_total=len(batches),
                    batches_failed=batches_failed,
                    batch_current=index,
                )
                tracker.event(
                    "info",
                    "batch_started",
                    f"Batch {index}/{len(batches)} started.",
                    {"batch_id": current_batch_id, "segments": len(batch), "chars": sum(len(s.text) for s in batch)},
                )
                results = self._translate_batch_with_retries(
                    storage, job, current_batch_id, index, len(batches), batch, provider, tracker, cancel_event
                )
                for result in results:
                    segment = next(s for s in batch if s.id == result.segment_id)
                    storage.set_translation(result)
                    record_translation_warnings(result, findings)
                    if self.options.write_cache:
                        storage.put_cache(
                            segment.source_hash,
                            provider.name,
                            provider.model,
                            result.translated_text,
                            self.options.prompt_version,
                            self.options.glossary_version,
                        )
                    translated_count += 1
                batches_done += 1
                storage.update_batch_status(current_batch_id, "translated")
                tracker.update(
                    "translate",
                    f"Batch {index}/{len(batches)} completado",
                    percent_phase=translation_phase_percent(translated_count, len(segments)),
                    segments_done=translated_count,
                    segments_total=len(segments),
                    batches_done=batches_done,
                    batches_total=len(batches),
                    batches_failed=batches_failed,
                    batch_current=index,
                )
                tracker.event(
                    "info",
                    "batch_completed",
                    f"Batch {index}/{len(batches)} completed.",
                    {"batch_id": current_batch_id, "segments_done": translated_count, "segments_total": len(segments)},
                )

        tracker.update(
            "translate",
            "Traduccion completada",
            percent_phase=100,
            segments_done=translated_count,
            segments_total=len(segments),
            batches_done=batches_done,
            batches_total=len(batches),
            batches_failed=batches_failed,
        )
        tracker.event("info", "translation_completed", "Translation completed.")
        return translated_count

    def _should_run_batches_concurrently(self, provider: TranslatorProvider) -> bool:
        # Any cloud catalog provider (deepseek, glm, qwen, nvidia, ...) plus local/fake are
        # stateless per call and safe to run in parallel. offline_mt keeps its single-model path.
        parallelizable = is_catalog_provider(provider.name) or provider.name in {"local", "fake"}
        return parallelizable and max(1, int(self.config.cloud_concurrency)) > 1

    def _translate_batches_concurrently(
        self,
        storage: Storage,
        job: TranslationJob,
        segments: list[Segment],
        batches: list[list[Segment]],
        provider: TranslatorProvider,
        tracker: ProgressTracker,
        cancel_event: threading.Event | None,
        translated_count: int,
        findings: list[QaFinding] | None = None,
    ) -> int:
        findings = findings if findings is not None else []
        max_workers = max(1, int(self.config.cloud_concurrency))
        max_workers = min(max_workers, len(batches))
        tracker.event(
            "info",
            "parallel_translation_started",
            f"Running cloud translation with concurrency {max_workers}.",
            {"concurrency": max_workers, "batches": len(batches)},
        )
        batches_done = 0
        batches_failed = 0
        segment_by_id = {segment.id: segment for segment in segments}

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_map: dict[Future, tuple[int, list[Segment]]] = {}
            for index, batch in enumerate(batches, start=1):
                self._raise_if_cancelled(job, storage, cancel_event, tracker)
                current_batch_id = batch_id(job.id, index)
                storage.update_batch_status(current_batch_id, "queued", next_retry_at="")
                future = executor.submit(
                    self._translate_batch_worker,
                    storage.path,
                    job.id,
                    current_batch_id,
                    index,
                    len(batches),
                    batch,
                    provider,
                    cancel_event,
                )
                future_map[future] = (index, batch)

            pending = set(future_map)
            while pending:
                self._raise_if_cancelled(job, storage, cancel_event, tracker)
                done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                stats = storage.provider_attempt_stats(job.id)
                if not done:
                    tracker.update(
                        "translate",
                        f"Traduciendo en paralelo: {len(pending)} batches pendientes, {max_workers} workers",
                        percent_phase=translation_phase_percent(translated_count, len(segments)),
                        segments_done=translated_count,
                        segments_total=len(segments),
                        batches_done=batches_done,
                        batches_total=len(batches),
                        batches_failed=batches_failed,
                        api_calls=stats["api_calls"],
                        retry_count=stats["retry_count"],
                    )
                    continue

                for future in done:
                    index, batch = future_map[future]
                    try:
                        task_result: BatchTaskResult = future.result()
                    except Exception:
                        for queued in pending:
                            queued.cancel()
                        raise

                    for result in task_result.results:
                        segment = segment_by_id[result.segment_id]
                        storage.set_translation(result)
                        record_translation_warnings(result, findings)
                        if self.options.write_cache:
                            storage.put_cache(
                                segment.source_hash,
                                provider.name,
                                provider.model,
                                result.translated_text,
                                self.options.prompt_version,
                                self.options.glossary_version,
                            )
                        translated_count += 1
                    batches_done += 1
                    storage.update_batch_status(task_result.batch_id, "translated")
                    stats = storage.provider_attempt_stats(job.id)
                    tracker.update(
                        "translate",
                        f"Batch {task_result.batch_index}/{len(batches)} completado en paralelo",
                        percent_phase=translation_phase_percent(translated_count, len(segments)),
                        segments_done=translated_count,
                        segments_total=len(segments),
                        batches_done=batches_done,
                        batches_total=len(batches),
                        batches_failed=batches_failed,
                        batch_current=task_result.batch_index,
                        api_calls=stats["api_calls"],
                        retry_count=stats["retry_count"],
                    )
                    tracker.event(
                        "info",
                        "batch_completed",
                        f"Batch {task_result.batch_index}/{len(batches)} completed.",
                        {
                            "batch_id": task_result.batch_id,
                            "segments_done": translated_count,
                            "segments_total": len(segments),
                            "parallel": True,
                        },
                    )
        return translated_count

    def _translate_batch_worker(
        self,
        storage_path: Path,
        job_id: str,
        current_batch_id: str,
        batch_index: int,
        total_batches: int,
        batch: list[Segment],
        provider: TranslatorProvider,
        cancel_event: threading.Event | None,
    ) -> BatchTaskResult:
        worker_storage = Storage(storage_path)
        try:
            worker_storage.record_event(
                job_id,
                "translate",
                "info",
                "batch_started",
                f"Batch {batch_index}/{total_batches} started.",
                {
                    "batch_id": current_batch_id,
                    "segments": len(batch),
                    "chars": sum(len(segment.text) for segment in batch),
                    "parallel": True,
                },
            )
            max_attempts = max(1, self.config.max_batch_retries)
            last_error = ""
            for attempt in range(1, max_attempts + 1):
                if cancel_event and cancel_event.is_set():
                    raise Cancelled()
                worker_storage.update_batch_status(current_batch_id, "running", retries=attempt - 1, next_retry_at="")
                worker_storage.record_event(
                    job_id,
                    "translate",
                    "info",
                    "provider_attempt_started",
                    f"Provider attempt {attempt}/{max_attempts} for batch {batch_index}/{total_batches}.",
                    {"batch_id": current_batch_id, "attempt": attempt, "parallel": True},
                )
                started = time.monotonic()
                try:
                    results = provider.translate_segments(batch)
                    validate_translation_batch(batch, results, provider)
                    duration_ms = int((time.monotonic() - started) * 1000)
                    worker_storage.record_provider_attempt(
                        job_id,
                        current_batch_id,
                        attempt,
                        provider.name,
                        provider.model,
                        "success",
                        duration_ms=duration_ms,
                    )
                    worker_storage.record_event(
                        job_id,
                        "translate",
                        "info",
                        "provider_attempt_succeeded",
                        f"Provider attempt {attempt} succeeded in {duration_ms} ms.",
                        {
                            "batch_id": current_batch_id,
                            "attempt": attempt,
                            "duration_ms": duration_ms,
                            "parallel": True,
                        },
                    )
                    return BatchTaskResult(current_batch_id, batch_index, results)
                except Exception as exc:
                    duration_ms = int((time.monotonic() - started) * 1000)
                    last_error = str(exc)
                    retryable = is_retryable_provider_error(exc, provider)
                    can_retry = retryable and attempt < max_attempts
                    wait_seconds = self._retry_wait_seconds(attempt) if can_retry else 0.0
                    worker_storage.record_provider_attempt(
                        job_id,
                        current_batch_id,
                        attempt,
                        provider.name,
                        provider.model,
                        "failed",
                        error=last_error,
                        retryable=retryable,
                        duration_ms=duration_ms,
                        wait_seconds=wait_seconds,
                    )
                    worker_storage.record_event(
                        job_id,
                        "translate",
                        "warning" if can_retry else "error",
                        "provider_attempt_failed",
                        f"Provider attempt {attempt}/{max_attempts} failed: {last_error}",
                        {
                            "batch_id": current_batch_id,
                            "attempt": attempt,
                            "retryable": retryable,
                            "wait_seconds": wait_seconds,
                            "parallel": True,
                        },
                    )
                    if not can_retry:
                        status = "failed_retryable" if retryable else "failed_final"
                        worker_storage.update_batch_status(
                            current_batch_id,
                            status,
                            retries=attempt,
                            last_error=last_error,
                        )
                        raise ProviderError(
                            f"Batch {batch_index}/{total_batches} failed after {attempt} attempt(s): {last_error}",
                            retryable=retryable,
                        ) from exc

                    retry_at = datetime.now(timezone.utc) + timedelta(seconds=wait_seconds)
                    worker_storage.update_batch_status(
                        current_batch_id,
                        "retry_wait",
                        retries=attempt,
                        last_error=last_error,
                        next_retry_at=retry_at.isoformat(timespec="seconds"),
                    )
                    self._sleep_for_retry(wait_seconds, TranslationJob(Path("."), Path("."), id=job_id), worker_storage, cancel_event, None)

            raise ProviderError(f"Batch {batch_index}/{total_batches} failed: {last_error}", retryable=True)
        finally:
            worker_storage.close()

    def _translate_batch_with_retries(
        self,
        storage: Storage,
        job: TranslationJob,
        current_batch_id: str,
        batch_index: int,
        total_batches: int,
        batch: list[Segment],
        provider: TranslatorProvider,
        tracker: ProgressTracker,
        cancel_event: threading.Event | None,
    ):
        max_attempts = max(1, self.config.max_batch_retries)
        last_error = ""
        for attempt in range(1, max_attempts + 1):
            self._raise_if_cancelled(job, storage, cancel_event, tracker)
            storage.update_batch_status(current_batch_id, "running", retries=attempt - 1, next_retry_at="")
            tracker.api_calls += 1
            tracker.update(
                "translate",
                f"Batch {batch_index}/{total_batches}, intento {attempt}/{max_attempts}",
                batch_current=batch_index,
                api_calls=tracker.api_calls,
            )
            tracker.event(
                "info",
                "provider_attempt_started",
                f"Provider attempt {attempt}/{max_attempts} for batch {batch_index}/{total_batches}.",
                {"batch_id": current_batch_id, "attempt": attempt},
            )
            started = time.monotonic()
            try:
                results = provider.translate_segments(batch)
                validate_translation_batch(batch, results, provider)
                duration_ms = int((time.monotonic() - started) * 1000)
                storage.record_provider_attempt(
                    job.id,
                    current_batch_id,
                    attempt,
                    provider.name,
                    provider.model,
                    "success",
                    duration_ms=duration_ms,
                )
                tracker.event(
                    "info",
                    "provider_attempt_succeeded",
                    f"Provider attempt {attempt} succeeded in {duration_ms} ms.",
                    {"batch_id": current_batch_id, "attempt": attempt, "duration_ms": duration_ms},
                )
                return results
            except Exception as exc:
                duration_ms = int((time.monotonic() - started) * 1000)
                last_error = str(exc)
                retryable = is_retryable_provider_error(exc, provider)
                can_retry = retryable and attempt < max_attempts
                wait_seconds = self._retry_wait_seconds(attempt) if can_retry else 0.0
                storage.record_provider_attempt(
                    job.id,
                    current_batch_id,
                    attempt,
                    provider.name,
                    provider.model,
                    "failed",
                    error=last_error,
                    retryable=retryable,
                    duration_ms=duration_ms,
                    wait_seconds=wait_seconds,
                )
                tracker.event(
                    "warning" if can_retry else "error",
                    "provider_attempt_failed",
                    f"Provider attempt {attempt}/{max_attempts} failed: {last_error}",
                    {
                        "batch_id": current_batch_id,
                        "attempt": attempt,
                        "retryable": retryable,
                        "wait_seconds": wait_seconds,
                    },
                )
                if not can_retry:
                    status = "failed_retryable" if retryable else "failed_final"
                    storage.update_batch_status(current_batch_id, status, retries=attempt, last_error=last_error)
                    raise ProviderError(
                        f"Batch {batch_index}/{total_batches} failed after {attempt} attempt(s): {last_error}",
                        retryable=retryable,
                    ) from exc

                retry_at = datetime.now(timezone.utc) + timedelta(seconds=wait_seconds)
                next_retry_at = retry_at.isoformat(timespec="seconds")
                tracker.retry_count += 1
                storage.update_batch_status(
                    current_batch_id,
                    "retry_wait",
                    retries=attempt,
                    last_error=last_error,
                    next_retry_at=next_retry_at,
                )
                tracker.update(
                    "translate",
                    f"Reintentando batch {batch_index}/{total_batches} en {format_duration(wait_seconds)}",
                    last_error=last_error,
                    last_retry_reason=last_error,
                    next_retry_at=next_retry_at,
                    retry_count=tracker.retry_count,
                )
                self._sleep_for_retry(wait_seconds, job, storage, cancel_event, tracker)

        raise ProviderError(f"Batch {batch_index}/{total_batches} failed: {last_error}", retryable=True)

    def _retry_wait_seconds(self, attempt: int) -> float:
        base = max(0.0, float(self.config.retry_base_seconds))
        max_wait = max(0.0, float(self.config.retry_max_seconds))
        jitter = max(0.0, float(self.config.retry_jitter_seconds))
        wait = min(max_wait, base * (2 ** max(0, attempt - 1)))
        if jitter:
            wait += random.uniform(0, jitter)
        return wait

    def _sleep_for_retry(
        self,
        wait_seconds: float,
        job: TranslationJob,
        storage: Storage,
        cancel_event: threading.Event | None,
        tracker: ProgressTracker | None,
    ) -> None:
        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            self._raise_if_cancelled(job, storage, cancel_event, tracker)
            time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))

    def select_processor(self, input_path: Path) -> DocumentProcessor:
        processors: list[DocumentProcessor] = [PdfProcessor(self.config), DocxProcessor(self.config)]
        for processor in processors:
            if processor.can_process(input_path):
                return processor
        raise ProcessorError(f"Unsupported file type: {input_path.suffix}. V1 supports PDF and DOCX.")

    def build_provider(self) -> TranslatorProvider:
        mode = self.config.provider_mode.lower()
        if mode == "fake":
            return FakeProvider()
        if mode == "local":
            return LocalOpenAIProvider(self.config.local_base_url, self.config.local_model)
        if mode == "offline_mt":
            return OfflineNllbProvider(
                model_dir=self.config.offline_model_dir,
                tokenizer_name=self.config.offline_tokenizer,
                source_language=self.config.source_language,
                target_language=self.config.offline_target_language,
                device=self.config.offline_device,
                compute_type=self.config.offline_compute_type,
            )
        if mode == "auto":
            mode = "deepseek" if self._resolve_api_key("deepseek") else "local"
            if mode == "local":
                return LocalOpenAIProvider(self.config.local_base_url, self.config.local_model)
        return self._build_cloud_provider(mode)

    def _build_cloud_provider(self, mode: str) -> TranslatorProvider:
        spec = get_spec(mode)
        if spec is None:
            raise ProviderError(f"Unknown provider mode: {self.config.provider_mode}", retryable=False)
        api_key = self._resolve_api_key(mode)
        if not api_key:
            raise ProviderError(
                f"{spec.label} requires an API key. Set it with: "
                f"doc-translator set-key --provider {mode} --api-key <key>",
                retryable=False,
            )
        base_url = self.config.base_url_overrides.get(mode) or spec.base_url
        model = self.config.model_overrides.get(mode) or spec.default_model
        return OpenAICompatibleProvider(name=mode, base_url=base_url, api_key=api_key, model=model)

    def _resolve_api_key(self, mode: str) -> str:
        key = self.config.api_keys.get(mode, "")
        if not key and mode == "deepseek":
            key = self.config.deepseek_api_key
        return key

    def _run_qa(self, input_path: Path, output_path: Path, findings: list[QaFinding]) -> dict:
        if output_path.suffix.lower() == ".pdf":
            return qa_pdf(
                input_path,
                output_path,
                findings,
                allow_page_growth=self.config.pdf_layout_mode == "reflow",
            )
        if output_path.suffix.lower() == ".docx":
            return qa_docx(output_path, findings, self.config.enable_word_qa)
        return {"qa": "skipped"}

    def _raise_if_cancelled(
        self,
        job: TranslationJob,
        storage: Storage,
        cancel_event: threading.Event | None,
        tracker: ProgressTracker | None = None,
    ) -> None:
        if cancel_event and cancel_event.is_set():
            job.status = "paused"
            storage.update_job_status(job.id, job.status)
            if tracker:
                tracker.update("paused", "Pausado despues del lote actual", last_error="")
                tracker.event("warning", "job_paused", "Job was paused by the user.")
            raise Cancelled()


class ProgressTracker:
    def __init__(self, storage: Storage, job: TranslationJob, run_id: str, progress: ProgressCallback | None):
        self.storage = storage
        self.job = job
        self.run_id = run_id
        self.progress = progress
        self.started_at = time.monotonic()
        self.phase = "imported"
        self.current_step = ""
        self.percent_global = 0.0
        self.percent_phase = 0.0
        self.segments_done = 0
        self.segments_total = 0
        self.segments_failed = 0
        self.batches_done = 0
        self.batches_total = 0
        self.batches_failed = 0
        self.batch_current = 0
        self.cache_hits = 0
        self.api_calls = 0
        self.retry_count = 0
        self.last_error = ""
        self.last_retry_reason = ""
        self.next_retry_at = ""
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._heartbeat_thread.start()

    def update(
        self,
        phase: str | None = None,
        current_step: str | None = None,
        percent_phase: float | None = None,
        percent_global: float | None = None,
        segments_done: int | None = None,
        segments_total: int | None = None,
        segments_failed: int | None = None,
        batches_done: int | None = None,
        batches_total: int | None = None,
        batches_failed: int | None = None,
        batch_current: int | None = None,
        cache_hits: int | None = None,
        api_calls: int | None = None,
        retry_count: int | None = None,
        last_error: str | None = None,
        last_retry_reason: str | None = None,
        next_retry_at: str | None = None,
    ) -> None:
        if phase is not None:
            self.phase = phase
        if current_step is not None:
            self.current_step = current_step
        if percent_phase is not None:
            self.percent_phase = clamp(percent_phase, 0, 100)
        if segments_done is not None:
            self.segments_done = segments_done
        if segments_total is not None:
            self.segments_total = segments_total
        if segments_failed is not None:
            self.segments_failed = segments_failed
        if batches_done is not None:
            self.batches_done = batches_done
        if batches_total is not None:
            self.batches_total = batches_total
        if batches_failed is not None:
            self.batches_failed = batches_failed
        if batch_current is not None:
            self.batch_current = batch_current
        if cache_hits is not None:
            self.cache_hits = cache_hits
        if api_calls is not None:
            self.api_calls = api_calls
        if retry_count is not None:
            self.retry_count = retry_count
        if last_error is not None:
            self.last_error = last_error
        if last_retry_reason is not None:
            self.last_retry_reason = last_retry_reason
        if next_retry_at is not None:
            self.next_retry_at = next_retry_at

        if percent_global is not None:
            self.percent_global = clamp(percent_global, 0, 100)
        else:
            self.percent_global = global_percent(self.phase, self.percent_phase, self.percent_global)

        elapsed = time.monotonic() - self.started_at
        eta = None
        if 0 < self.percent_global < 100:
            eta = elapsed * ((100 - self.percent_global) / self.percent_global)

        snapshot = ProgressSnapshot(
            job_id=self.job.id,
            phase=self.phase,
            current_step=self.current_step,
            percent_global=self.percent_global,
            percent_phase=self.percent_phase,
            segments_done=self.segments_done,
            segments_total=self.segments_total,
            segments_pending=max(0, self.segments_total - self.segments_done - self.segments_failed),
            segments_failed=self.segments_failed,
            batches_done=self.batches_done,
            batches_total=self.batches_total,
            batches_pending=max(0, self.batches_total - self.batches_done - self.batches_failed),
            batches_failed=self.batches_failed,
            batch_current=self.batch_current,
            cache_hits=self.cache_hits,
            api_calls=self.api_calls,
            retry_count=self.retry_count,
            elapsed_seconds=elapsed,
            eta_seconds=eta,
            last_error=self.last_error,
            last_retry_reason=self.last_retry_reason,
            next_retry_at=self.next_retry_at,
        )
        self.storage.upsert_progress(snapshot)
        self.storage.heartbeat_run(self.run_id)
        emit(self.progress, self.phase, int(round(self.percent_global)), 100, self.progress_line(snapshot))

    def event(self, level: str, event_type: str, message: str, data: dict | None = None) -> None:
        self.storage.record_event(self.job.id, self.phase, level, event_type, message, data, self.run_id)

    def summary(self) -> dict:
        return {
            "phase": self.phase,
            "percent_global": round(self.percent_global, 2),
            "segments_done": self.segments_done,
            "segments_total": self.segments_total,
            "segments_pending": max(0, self.segments_total - self.segments_done - self.segments_failed),
            "batches_done": self.batches_done,
            "batches_total": self.batches_total,
            "cache_hits": self.cache_hits,
            "api_calls": self.api_calls,
            "retry_count": self.retry_count,
            "elapsed_seconds": round(time.monotonic() - self.started_at, 2),
            "last_error": self.last_error,
        }

    def close(self) -> None:
        self._heartbeat_stop.set()
        self._heartbeat_thread.join(timeout=2)

    def _heartbeat_loop(self) -> None:
        while not self._heartbeat_stop.wait(5):
            try:
                with_storage = Storage(self.storage.path)
                try:
                    with_storage.heartbeat_run(self.run_id)
                    with_storage.touch_progress(self.job.id)
                finally:
                    with_storage.close()
            except Exception:
                return

    def progress_line(self, snapshot: ProgressSnapshot) -> str:
        parts = [
            f"{snapshot.current_step}",
            f"{snapshot.percent_global:.0f}%",
            f"fase {snapshot.phase}",
        ]
        if snapshot.segments_total:
            parts.append(
                f"segmentos {snapshot.segments_done}/{snapshot.segments_total} "
                f"(faltan {snapshot.segments_pending})"
            )
        if snapshot.batches_total:
            parts.append(
                f"batches {snapshot.batch_current or snapshot.batches_done}/{snapshot.batches_total} "
                f"(hechos {snapshot.batches_done}, faltan {snapshot.batches_pending})"
            )
        if snapshot.retry_count:
            parts.append(f"reintentos {snapshot.retry_count}")
        if snapshot.eta_seconds is not None:
            parts.append(f"ETA {format_duration(snapshot.eta_seconds)}")
        if snapshot.last_error:
            parts.append(f"ultimo error: {snapshot.last_error}")
        return " | ".join(parts)


class Cancelled(Exception):
    pass


def emit(progress: ProgressCallback | None, phase: str, current: int, total: int, message: str) -> None:
    if progress:
        progress(phase, current, total, message)


def result_type(segment_id: str, translated_text: str):
    from .models import TranslationResult

    return TranslationResult(segment_id=segment_id, translated_text=translated_text)


def batch_id(job_id: str, index: int) -> str:
    return f"{job_id}:batch:{index:06d}"


def translation_phase_percent(done: int, total: int) -> float:
    if total <= 0:
        return 100.0
    return clamp((done / total) * 100, 0, 100)


def global_percent(phase: str, phase_percent: float, previous: float) -> float:
    if phase == "done":
        return 100.0
    if phase in {"paused", "failed"}:
        return previous
    start, width = PHASE_RANGES.get(phase, (previous, 0.0))
    return clamp(start + (width * (phase_percent / 100)), 0, 100)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def format_duration(seconds: float | int | None) -> str:
    if seconds is None:
        return "?"
    seconds = max(0, int(seconds))
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {sec}s"
    return f"{sec}s"


def file_fingerprint(path: Path) -> str:
    resolved = path.resolve()
    stat = resolved.stat()
    sample_size = 65536
    with resolved.open("rb") as handle:
        head = handle.read(sample_size)
        if stat.st_size > sample_size:
            handle.seek(max(0, stat.st_size - sample_size))
            tail = handle.read(sample_size)
        else:
            tail = b""
    payload = {
        "path": str(resolved),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "sample_hash": stable_hash((head + tail).hex()),
    }
    return stable_hash(json.dumps(payload, sort_keys=True))


def provider_config_fingerprint(config: AppConfig, provider: TranslatorProvider, options: PipelineOptions) -> str:
    payload = {
        "provider_mode": config.provider_mode,
        "provider": provider.name,
        "model": provider.model,
        "target_language": config.target_language,
        "source_language": config.source_language,
        "offline_target_language": config.offline_target_language,
        "max_chars_per_batch": config.max_chars_per_batch,
        "max_segments_per_batch": config.max_segments_per_batch,
        "prompt_version": options.prompt_version,
        "glossary_version": options.glossary_version,
        "use_cache": options.use_cache,
        "write_cache": options.write_cache,
        "fresh": options.fresh,
        "pdf_layout_mode": config.pdf_layout_mode,
    }
    return stable_hash(json.dumps(payload, sort_keys=True))


def fresh_output_dir(base_output_dir: Path, input_paths: list[Path]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if len(input_paths) == 1:
        stem = slug_for_path(input_paths[0].stem)
    else:
        stem = "batch"
    base = base_output_dir.resolve()
    candidate = base / f"{stem}-fresh-{stamp}"
    counter = 2
    while candidate.exists():
        candidate = base / f"{stem}-fresh-{stamp}-{counter}"
        counter += 1
    return candidate


def slug_for_path(value: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-").lower()
    return slug[:80] or "document"


def validate_translation_batch(batch: list[Segment], results: list, provider: TranslatorProvider) -> None:
    source_by_id = {segment.id: segment.text for segment in batch}
    result_ids = {result.segment_id for result in results}
    missing = set(source_by_id) - result_ids
    if missing:
        raise ProviderError(
            f"Provider quality gate found {len(missing)} missing translation result(s).",
            retryable=provider.name != "offline_mt",
        )
    strict = provider.name == "offline_mt"
    for result in results:
        source = source_by_id.get(result.segment_id)
        if source is None:
            raise ProviderError(
                f"Provider returned unexpected segment id: {result.segment_id}",
                retryable=provider.name != "offline_mt",
            )
        hard = hard_translation_issues(source, result.translated_text)
        if hard:
            raise ProviderError(
                f"Translation quality gate rejected segment {result.segment_id}: "
                + "; ".join(hard),
                retryable=provider.name != "offline_mt",
            )
        soft = soft_translation_warnings(source, result.translated_text)
        if not soft:
            continue
        if strict:
            # The offline NLLB path keeps the strict gate the heuristics were designed for.
            raise ProviderError(
                f"Translation quality gate rejected segment {result.segment_id}: "
                + "; ".join(soft),
                retryable=False,
            )
        # Cloud LLMs are trusted: keep the translation, surface heuristics as QA warnings.
        result.warnings.extend(soft)


def record_translation_warnings(result, findings: list[QaFinding]) -> None:
    """Turn soft, non-fatal quality hints attached to a result into QA warnings."""
    for warning in getattr(result, "warnings", None) or []:
        findings.append(
            QaFinding(
                severity="warning",
                kind="translation_quality_soft",
                message=f"Segment {result.segment_id}: {warning}",
                action="Heuristic flag only; the translation is usually fine. Review if needed.",
            )
        )


def is_retryable_provider_error(exc: Exception, provider: TranslatorProvider) -> bool:
    if isinstance(exc, ProviderError):
        return exc.retryable
    if provider.name == "offline_mt":
        return False
    return True
