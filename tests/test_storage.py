from doc_translator.models import ProgressSnapshot, Segment, TranslationJob, TranslationResult
from doc_translator.storage import Storage


def test_storage_persists_segments_translations_and_cache(tmp_path):
    db = Storage(tmp_path / "jobs.sqlite")
    job = TranslationJob(input_path=tmp_path / "in.pdf", output_dir=tmp_path)
    segment = Segment(id=f"{job.id}:s1", job_id=job.id, text="Hello", location="p1", order=1)

    db.upsert_job(job)
    db.save_segments([segment])
    db.set_translation(TranslationResult(segment_id=segment.id, translated_text="Hola"))
    db.put_cache(segment.source_hash, "fake", "fake-model", "Hola")

    assert db.load_segments(job.id)[0].text == "Hello"
    assert db.translations_for_job(job.id)[segment.id] == "Hola"
    assert db.get_cache(segment.source_hash, "fake", "fake-model") == "Hola"
    db.close()


def test_storage_persists_progress_events_batches_and_attempts(tmp_path):
    db = Storage(tmp_path / "jobs.sqlite")
    job = TranslationJob(input_path=tmp_path / "in.pdf", output_dir=tmp_path)
    db.upsert_job(job)

    db.upsert_progress(
        ProgressSnapshot(
            job_id=job.id,
            phase="translate",
            current_step="Traduciendo batch 1/2",
            percent_global=42.0,
            percent_phase=50.0,
            segments_done=10,
            segments_total=20,
            segments_pending=10,
            batches_done=0,
            batches_total=2,
            batches_pending=2,
            batch_current=1,
            eta_seconds=60,
        )
    )
    db.record_event(job.id, "translate", "warning", "provider_attempt_failed", "HTTP 429")
    db.upsert_batches(
        [
            {
                "id": f"{job.id}:batch:000001",
                "job_id": job.id,
                "batch_order": 1,
                "segment_ids": ["s1"],
                "provider": "fake",
                "model": "fake-model",
                "prompt_version": "v1",
                "glossary_version": "default",
                "char_count": 5,
                "segment_count": 1,
            }
        ]
    )
    db.record_provider_attempt(
        job.id,
        f"{job.id}:batch:000001",
        1,
        "fake",
        "fake-model",
        "failed",
        error="HTTP 429",
        retryable=True,
        duration_ms=10,
        wait_seconds=2,
    )

    progress = db.load_progress(job.id)
    events = db.load_events(job.id)

    assert progress["segments_pending"] == 10
    assert progress["batches_total"] == 2
    assert events[-1]["event_type"] == "provider_attempt_failed"
    db.close()
