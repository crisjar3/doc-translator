from docx import Document

from doc_translator.config import AppConfig
from doc_translator.models import TranslationResult
from doc_translator.pipeline import PipelineOptions, TranslationPipeline
from doc_translator.providers import OfflineNllbProvider
from doc_translator.cli import main as cli_main


class CountingProvider:
    name = "counting"
    model = "counting-model"

    def __init__(self):
        self.calls = 0

    def translate_segments(self, segments):
        self.calls += 1
        return [TranslationResult(segment.id, f"ES: {segment.text}") for segment in segments]


def create_docx(path):
    doc = Document()
    doc.add_paragraph("Hello cache")
    doc.save(path)


def test_pipeline_uses_translation_cache_across_jobs(tmp_path):
    source = tmp_path / "sample.docx"
    create_docx(source)
    provider = CountingProvider()
    storage_path = tmp_path / "jobs.sqlite"

    first = TranslationPipeline(
        AppConfig(provider_mode="fake", enable_word_qa=False),
        storage_path=storage_path,
        provider=provider,
    )
    first.translate_file(source, tmp_path / "out1")

    second = TranslationPipeline(
        AppConfig(provider_mode="fake", enable_word_qa=False),
        storage_path=storage_path,
        provider=provider,
    )
    second.translate_file(source, tmp_path / "out2")

    assert provider.calls == 1


def test_fresh_no_cache_ignores_existing_translation_cache(tmp_path):
    source = tmp_path / "sample.docx"
    create_docx(source)
    provider = CountingProvider()
    storage_path = tmp_path / "jobs.sqlite"

    first = TranslationPipeline(
        AppConfig(provider_mode="fake", enable_word_qa=False),
        storage_path=storage_path,
        provider=provider,
    )
    first.translate_file(source, tmp_path / "out1")

    fresh = TranslationPipeline(
        AppConfig(provider_mode="fake", enable_word_qa=False),
        storage_path=storage_path,
        provider=provider,
        options=PipelineOptions(use_cache=False, write_cache=True, fresh=True),
    )
    result = fresh.translate_file(source, tmp_path / "out2")

    assert provider.calls == 2
    assert result.segments_translated == 1


def test_fresh_mode_rejects_resume_job_id(tmp_path):
    source = tmp_path / "sample.docx"
    create_docx(source)
    provider = CountingProvider()
    storage_path = tmp_path / "jobs.sqlite"

    first = TranslationPipeline(
        AppConfig(provider_mode="fake", enable_word_qa=False),
        storage_path=storage_path,
        provider=provider,
    )
    result = first.translate_file(source, tmp_path / "out1")

    fresh = TranslationPipeline(
        AppConfig(provider_mode="fake", enable_word_qa=False),
        storage_path=storage_path,
        provider=provider,
        options=PipelineOptions(use_cache=False, fresh=True),
    )
    blocked = fresh.translate_file(source, tmp_path / "out2", resume_job_id=result.job_id)

    assert blocked.status == "failed_final"
    assert "Fresh mode cannot be combined" in blocked.warnings[0]


def test_cli_fresh_rejects_resume_job_id(tmp_path):
    source = tmp_path / "sample.docx"
    create_docx(source)

    exit_code = cli_main(
        [
            "translate",
            str(source),
            "--out",
            str(tmp_path / "out"),
            "--provider",
            "fake",
            "--fresh",
            "--resume-job-id",
            "existing",
        ]
    )

    assert exit_code == 2


def test_offline_provider_can_be_selected_by_pipeline(tmp_path):
    cfg = AppConfig(
        provider_mode="offline_mt",
        offline_model_dir=str(tmp_path / "model"),
        offline_tokenizer="tok",
        source_language="eng_Latn",
        offline_target_language="spa_Latn",
        offline_device="cpu",
        offline_compute_type="int8",
    )

    provider = TranslationPipeline(cfg).build_provider()

    assert isinstance(provider, OfflineNllbProvider)
    assert provider.name == "offline_mt"
