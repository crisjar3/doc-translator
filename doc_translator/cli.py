from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

from .catalog import PROVIDER_CATALOG, all_provider_modes
from .config import load_config, save_config
from .models import QaFinding
from .pipeline import PipelineOptions, TranslationPipeline, format_duration, fresh_output_dir
from .processors.pdf import PdfProcessor
from .qa import qa_pdf, write_qa_report
from .storage import Storage


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="doc-translator")
    sub = parser.add_subparsers(dest="command", required=True)

    translate = sub.add_parser("translate", help="Translate PDF/DOCX files to Spanish.")
    translate.add_argument("files", nargs="+", type=Path)
    translate.add_argument("--out", type=Path, required=True, help="Output directory.")
    add_provider_args(translate)
    translate.add_argument("--resume-job-id", default=None, help="Resume a specific job id for the first file.")
    translate.add_argument("--fresh", action="store_true", help="Start a new isolated run and never resume.")
    translate.add_argument("--no-cache", action="store_true", help="Do not read translation_cache before calling provider.")

    resume = sub.add_parser("resume", help="Resume an incomplete job from an output directory.")
    resume.add_argument("--out", type=Path, required=True, help="Output directory containing .doc_translator_jobs.")
    resume.add_argument("--job-id", required=True)
    add_provider_args(resume)
    resume.add_argument("--no-cache", action="store_true", help="Do not read translation_cache while resuming.")

    repair = sub.add_parser("repair-pdf", help="Recompose a translated PDF from saved SQLite translations.")
    repair.add_argument("--out", type=Path, required=True, help="Output directory containing .doc_translator_jobs.")
    repair.add_argument("--job-id", required=True)
    repair.add_argument("--output", type=Path, default=None, help="Optional repaired PDF path.")

    status = sub.add_parser("status", help="Show live status for a job.")
    status.add_argument("--out", type=Path, required=True, help="Output directory containing .doc_translator_jobs.")
    status.add_argument("--job-id", default=None)

    logs = sub.add_parser("logs", help="Show recent structured events for a job.")
    logs.add_argument("--out", type=Path, required=True, help="Output directory containing .doc_translator_jobs.")
    logs.add_argument("--job-id", default=None)
    logs.add_argument("--tail", type=int, default=50)

    configure = sub.add_parser("config", help="Save default app configuration.")
    add_provider_args(configure)

    setkey = sub.add_parser("set-key", help="Save an API key for a provider into the unified key store.")
    setkey.add_argument("--provider", required=True, choices=list(PROVIDER_CATALOG))
    setkey.add_argument("--api-key", required=True)

    sub.add_parser("keys", help="List which providers have an API key configured (masked).")

    models = sub.add_parser("models", help="List available models per cloud provider.")
    models.add_argument("--provider", choices=list(PROVIDER_CATALOG), default=None)

    args = parser.parse_args(argv)
    cfg = load_config()

    if args.command == "config":
        apply_args(cfg, args)
        path = save_config(cfg)
        print(f"Config saved: {path}")
        return 0

    if args.command == "set-key":
        return set_key(cfg, args.provider, args.api_key)

    if args.command == "keys":
        return list_keys(cfg)

    if args.command == "models":
        return list_models(args.provider)

    if args.command == "status":
        return print_status(args.out, args.job_id)

    if args.command == "logs":
        return print_logs(args.out, args.job_id, args.tail)

    if args.command == "repair-pdf":
        return repair_pdf(args.out, args.job_id, args.output, cfg)

    apply_args(cfg, args)
    cancel_event = threading.Event()

    if args.command == "resume":
        storage_path = jobs_db_path(args.out)
        if not storage_path.exists():
            print(f"No job database found: {storage_path}")
            return 1
        db = Storage(storage_path)
        try:
            job = db.load_job(args.job_id)
        finally:
            db.close()
        if job is None:
            print(f"Job not found: {args.job_id}")
            return 1
        if getattr(args, "provider", None) is None:
            cfg.provider_mode = job.provider_mode
        pipeline = TranslationPipeline(
            cfg,
            storage_path=storage_path,
            options=PipelineOptions(use_cache=not getattr(args, "no_cache", False)),
        )
        results = [
            pipeline.translate_file(
                job.input_path,
                job.output_dir,
                progress=console_progress,
                cancel_event=cancel_event,
                resume_job_id=job.id,
                job_started=console_job_started,
            )
        ]
        return print_results(results)

    if args.command == "translate" and args.fresh and args.resume_job_id:
        print("--fresh cannot be combined with --resume-job-id.")
        return 2

    pipeline_options = PipelineOptions(
        use_cache=not (getattr(args, "no_cache", False) or getattr(args, "fresh", False)),
        write_cache=True,
        fresh=bool(getattr(args, "fresh", False)),
    )
    pipeline = TranslationPipeline(cfg, options=pipeline_options)
    output_dir = args.out
    if args.command == "translate" and args.fresh:
        output_dir = fresh_output_dir(args.out, args.files)
        print(f"Fresh output directory: {output_dir}")
    resume_job_ids = {}
    if args.resume_job_id:
        resume_job_ids[str(args.files[0].resolve())] = args.resume_job_id
    results = pipeline.translate_files(
        args.files,
        output_dir,
        progress=console_progress,
        cancel_event=cancel_event,
        resume_job_ids=resume_job_ids,
        job_started=console_job_started,
    )
    return print_results(results)


def add_provider_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--provider", choices=all_provider_modes(), default=None)
    parser.add_argument("--api-key", default=None, help="API key for the selected cloud provider.")
    parser.add_argument("--model", default=None, help="Provider model name.")
    parser.add_argument("--base-url", default=None, help="Override the base URL for the selected cloud provider.")
    parser.add_argument("--local-base-url", default=None)
    parser.add_argument("--offline-model-dir", default=None)
    parser.add_argument("--offline-tokenizer", default=None)
    parser.add_argument("--source-language", default=None)
    parser.add_argument("--offline-target-language", default=None)
    parser.add_argument("--offline-device", choices=["auto", "cuda", "cpu"], default=None)
    parser.add_argument("--offline-compute-type", default=None)
    parser.add_argument("--max-batch-retries", type=int, default=None)
    parser.add_argument("--max-chars-per-batch", type=int, default=None)
    parser.add_argument("--max-segments-per-batch", type=int, default=None)
    parser.add_argument("--cloud-concurrency", type=int, default=None)
    parser.add_argument("--pdf-layout", choices=["reflow", "fixed"], default=None)


def console_job_started(job_id: str, storage_path: Path) -> None:
    print(f"Job started: {job_id}")
    print(f"Monitor DB: {storage_path}")


def console_progress(_phase: str, _current: int, _total: int, message: str) -> None:
    print(message, flush=True)


def print_results(results: list) -> int:
    exit_code = 0
    for result in results:
        print(f"Job {result.job_id}: {result.status}")
        if result.output_path:
            print(f"  output: {result.output_path}")
        if result.qa_report_path:
            print(f"  qa: {result.qa_report_path}")
        print_warnings(result.warnings)
        if result.status in {"failed_final", "failed_retryable"}:
            exit_code = 1
    return exit_code


def print_warnings(warnings: list[str], max_distinct: int = 20) -> None:
    grouped: dict[str, int] = {}
    for warning in warnings:
        grouped[warning] = grouped.get(warning, 0) + 1
    for index, (message, count) in enumerate(grouped.items()):
        if index >= max_distinct:
            remaining = len(grouped) - max_distinct
            print(f"  ... {remaining} more distinct warning(s); see the QA report for details")
            break
        label = f"warning (x{count})" if count > 1 else "warning"
        print(f"  {label}: {message}")


def print_status(output_dir: Path, job_id: str | None) -> int:
    storage_path = jobs_db_path(output_dir)
    if not storage_path.exists():
        print(f"No job database found: {storage_path}")
        return 1
    db = Storage(storage_path)
    try:
        db.mark_stale_jobs()
        selected_job_id = job_id or db.latest_job_id()
        if not selected_job_id:
            print("No jobs found.")
            return 1
        job = db.load_job(selected_job_id)
        progress = db.load_progress(selected_job_id)
        if not job:
            print(f"Job not found: {selected_job_id}")
            return 1
        print(f"Job: {job.id}")
        print(f"Status: {job.status}")
        print(f"Input: {job.input_path}")
        if job.output_path:
            print(f"Output: {job.output_path}")
        if not progress:
            print("Progress: no live progress snapshot yet.")
            return 0
        print(f"Phase: {progress['phase']}")
        print(f"Step: {progress['current_step']}")
        print(f"Global: {progress['percent_global']:.1f}% | Phase: {progress['percent_phase']:.1f}%")
        print(
            "Segments: "
            f"{progress['segments_done']}/{progress['segments_total']} "
            f"(faltan {progress['segments_pending']}, fallidos {progress['segments_failed']})"
        )
        print(
            "Batches: "
            f"{progress['batches_done']}/{progress['batches_total']} "
            f"(actual {progress['batch_current']}, faltan {progress['batches_pending']}, "
            f"fallidos {progress['batches_failed']})"
        )
        print(
            f"Cache hits: {progress['cache_hits']} | API calls: {progress['api_calls']} | "
            f"Retries: {progress['retry_count']}"
        )
        print(
            f"Elapsed: {format_duration(progress['elapsed_seconds'])} | "
            f"ETA: {format_duration(progress['eta_seconds']) if progress['eta_seconds'] is not None else '?'}"
        )
        if progress["last_error"]:
            print(f"Last error: {progress['last_error']}")
        if progress["next_retry_at"]:
            print(f"Next retry: {progress['next_retry_at']}")
        print(f"Updated: {progress['updated_at']}")
        return 0
    finally:
        db.close()


def print_logs(output_dir: Path, job_id: str | None, tail: int) -> int:
    storage_path = jobs_db_path(output_dir)
    if not storage_path.exists():
        print(f"No job database found: {storage_path}")
        return 1
    db = Storage(storage_path)
    try:
        selected_job_id = job_id or db.latest_job_id()
        if not selected_job_id:
            print("No jobs found.")
            return 1
        for event in db.load_events(selected_job_id, limit=tail):
            print(
                f"{event['id']:>5} {event['created_at']} "
                f"{event['level'].upper():<7} {event['phase']:<10} "
                f"{event['event_type']:<28} {event['message']}"
            )
        return 0
    finally:
        db.close()


def repair_pdf(output_dir: Path, job_id: str, output_path: Path | None, cfg) -> int:
    storage_path = jobs_db_path(output_dir)
    if not storage_path.exists():
        print(f"No job database found: {storage_path}")
        return 1
    db = Storage(storage_path)
    try:
        job = db.load_job(job_id)
        if job is None:
            print(f"Job not found: {job_id}")
            return 1
        if job.input_path.suffix.lower() != ".pdf":
            print(f"Job input is not a PDF: {job.input_path}")
            return 1
        segments = db.load_segments(job.id)
        translations = db.translations_for_job(job.id)
        if not segments:
            print(f"Job has no saved segments: {job.id}")
            return 1
        if not translations:
            print(f"Job has no saved translations: {job.id}")
            return 1

        target = output_path.resolve() if output_path else job.output_dir / f"{job.input_path.stem}.layout-v2.es.pdf"
        findings: list[QaFinding] = []
        print(f"Repairing PDF from saved translations: {job.id}")
        print(f"Segments: {len(segments)} | translations: {len(translations)}")
        print(f"Output: {target}")
        processor = PdfProcessor(cfg)
        repaired = processor.compose(job, segments, translations, findings, output_path=target)
        metadata = qa_pdf(
            job.input_path,
            repaired,
            findings,
            allow_page_growth=cfg.pdf_layout_mode == "reflow",
        )
        metadata["repair"] = {
            "source_job_id": job.id,
            "segments": len(segments),
            "translations": len(translations),
            "composer": "htmlbox-v2",
        }
        report = write_qa_report(job, findings, repaired, metadata, repaired.with_suffix(".qa.json"))
        status = "needs_review" if any(f.severity in {"warning", "error"} for f in findings) else "exported"
        db.update_job_status(job.id, status, repaired)
        print(f"Repair status: {status}")
        print(f"QA: {report}")
        if findings:
            for finding in findings[:20]:
                page = f" page {finding.page}" if finding.page else ""
                print(f"  {finding.severity}: {finding.kind}{page} - {finding.message}")
            if len(findings) > 20:
                print(f"  ... {len(findings) - 20} more finding(s)")
        return 0 if status != "failed_final" else 1
    finally:
        db.close()


def jobs_db_path(output_dir: Path) -> Path:
    return output_dir.resolve() / ".doc_translator_jobs" / "jobs.sqlite"


def mask_key(key: str) -> str:
    if not key:
        return "(not set)"
    if len(key) <= 10:
        return "*" * len(key)
    return f"{key[:6]}...{key[-4:]}"


def _set_provider_api_key(cfg, provider: str, api_key: str) -> None:
    if provider in PROVIDER_CATALOG:
        cfg.api_keys[provider] = api_key
        if provider == "deepseek":
            cfg.deepseek_api_key = api_key
    else:
        cfg.deepseek_api_key = api_key


def resolved_provider_key(cfg, provider: str) -> str:
    key = cfg.api_keys.get(provider, "")
    if not key and provider == "deepseek":
        key = cfg.deepseek_api_key
    return key


def set_key(cfg, provider: str, api_key: str) -> int:
    _set_provider_api_key(cfg, provider, api_key)
    path = save_config(cfg)
    print(f"API key for {provider} saved: {mask_key(api_key)}")
    print(f"Config: {path}")
    return 0


def list_keys(cfg) -> int:
    print("Configured API keys:")
    for key, spec in PROVIDER_CATALOG.items():
        print(f"  {key:<10} {mask_key(resolved_provider_key(cfg, key)):<16} ({spec.label})")
    return 0


def list_models(provider: str | None = None) -> int:
    if provider is not None and provider not in PROVIDER_CATALOG:
        print(f"Unknown provider: {provider}. Choices: {', '.join(PROVIDER_CATALOG)}")
        return 2
    selected = [provider] if provider else list(PROVIDER_CATALOG)
    for key in selected:
        spec = PROVIDER_CATALOG[key]
        print(f"{key} ({spec.label}):")
        models = spec.available_models or (spec.default_model,)
        for model in models:
            marker = "*" if model == spec.default_model else " "
            print(f"  {marker} {model}")
        print(f"    default: {spec.default_model}")
    return 0


def apply_args(cfg, args) -> None:
    if getattr(args, "provider", None):
        cfg.provider_mode = args.provider
    target = getattr(args, "provider", None) or cfg.provider_mode
    if getattr(args, "api_key", None):
        _set_provider_api_key(cfg, target, args.api_key)
    if getattr(args, "model", None):
        if target in PROVIDER_CATALOG:
            cfg.model_overrides[target] = args.model
            if target == "deepseek":
                cfg.deepseek_model = args.model
        elif target == "local":
            cfg.local_model = args.model
        else:
            cfg.deepseek_model = args.model
    if getattr(args, "base_url", None) and target in PROVIDER_CATALOG:
        cfg.base_url_overrides[target] = args.base_url
    if getattr(args, "local_base_url", None):
        cfg.local_base_url = args.local_base_url
    if getattr(args, "offline_model_dir", None):
        cfg.offline_model_dir = args.offline_model_dir
    if getattr(args, "offline_tokenizer", None):
        cfg.offline_tokenizer = args.offline_tokenizer
    if getattr(args, "source_language", None):
        cfg.source_language = args.source_language
    if getattr(args, "offline_target_language", None):
        cfg.offline_target_language = args.offline_target_language
    if getattr(args, "offline_device", None):
        cfg.offline_device = args.offline_device
    if getattr(args, "offline_compute_type", None):
        cfg.offline_compute_type = args.offline_compute_type
    if getattr(args, "max_batch_retries", None) is not None:
        cfg.max_batch_retries = args.max_batch_retries
    if getattr(args, "max_chars_per_batch", None) is not None:
        cfg.max_chars_per_batch = args.max_chars_per_batch
    if getattr(args, "max_segments_per_batch", None) is not None:
        cfg.max_segments_per_batch = args.max_segments_per_batch
    if getattr(args, "cloud_concurrency", None) is not None:
        cfg.cloud_concurrency = args.cloud_concurrency
    if getattr(args, "pdf_layout", None):
        cfg.pdf_layout_mode = args.pdf_layout


if __name__ == "__main__":
    sys.exit(main())
