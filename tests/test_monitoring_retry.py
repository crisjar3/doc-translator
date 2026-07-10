import sqlite3

from docx import Document

from doc_translator.config import AppConfig
from doc_translator.models import TranslationResult
from doc_translator.pipeline import TranslationPipeline
from doc_translator.providers import ProviderError
from doc_translator.storage import Storage


class FlakyProvider:
    name = "flaky"
    model = "flaky-model"

    def __init__(self):
        self.calls = 0

    def translate_segments(self, segments):
        self.calls += 1
        if self.calls == 1:
            raise ProviderError("temporary rate limit", retryable=True)
        return [TranslationResult(segment.id, f"ES: {segment.text}") for segment in segments]


def create_docx(path):
    doc = Document()
    doc.add_paragraph("Hello retry")
    doc.save(path)


def test_pipeline_records_retry_progress_and_attempts(tmp_path):
    source = tmp_path / "sample.docx"
    output = tmp_path / "out"
    storage_path = tmp_path / "jobs.sqlite"
    create_docx(source)
    provider = FlakyProvider()
    cfg = AppConfig(
        provider_mode="fake",
        enable_word_qa=False,
        max_batch_retries=2,
        retry_base_seconds=0,
        retry_max_seconds=0,
        retry_jitter_seconds=0,
    )

    result = TranslationPipeline(cfg, storage_path=storage_path, provider=provider).translate_file(source, output)

    assert result.status == "exported"
    assert provider.calls == 2

    db = Storage(storage_path)
    progress = db.load_progress(result.job_id)
    events = db.load_events(result.job_id)
    db.close()

    assert progress["retry_count"] == 1
    assert progress["api_calls"] == 2
    assert any(event["event_type"] == "provider_attempt_failed" for event in events)

    conn = sqlite3.connect(storage_path)
    try:
        attempts = conn.execute("SELECT status, retryable FROM provider_attempts ORDER BY id").fetchall()
    finally:
        conn.close()
    assert attempts == [("failed", 1), ("success", 0)]
