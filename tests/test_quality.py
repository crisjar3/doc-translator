import pytest

from doc_translator.models import Segment, TranslationResult
from doc_translator.pipeline import record_translation_warnings, validate_translation_batch
from doc_translator.providers import ProviderError
from doc_translator.quality import (
    hard_translation_issues,
    longest_repetition_run,
    soft_translation_warnings,
    translation_quality_issues,
)


SOFT_SOURCE = (
    "The first sentence establishes context. The second sentence adds an important constraint. "
    "The third sentence describes the implementation. The fourth sentence states the result."
)
SOFT_TRANSLATED = "La primera oración establece el contexto. La segunda oración indica el resultado."


class _StubProvider:
    def __init__(self, name: str):
        self.name = name
        self.model = "stub"


def _segment(text: str) -> Segment:
    return Segment(id="s1", job_id="job", text=text, location="p1", order=1)


def test_translation_quality_detects_repeated_phrase_and_expansion():
    source = "This is a normal technical paragraph with enough words to validate its translated output safely."
    translated = "La informacion sobre " * 20

    issues = translation_quality_issues(source, translated)

    assert any("repeated phrase" in issue for issue in issues)
    assert any("length expansion" in issue for issue in issues)


def test_translation_quality_detects_tokenizer_artifacts():
    issues = translation_quality_issues("Chapter 6 Tenant routing", "Capitulo\u01206\u0120Tenant")

    assert any("tokenizer artifacts" in issue for issue in issues)


def test_repetition_detector_ignores_normal_reuse():
    run = longest_repetition_run("Los datos cambian y los datos se almacenan de manera segura.")

    assert run is None or run.repetitions < 4


def test_translation_quality_detects_probable_omitted_sentences():
    issues = translation_quality_issues(SOFT_SOURCE, SOFT_TRANSLATED)

    assert any("omitted sentences" in issue for issue in issues)


def test_hard_and_soft_split():
    # Omitted-sentences and length ratios are soft; artifacts/empty/repetition are hard.
    assert any("omitted sentences" in w for w in soft_translation_warnings(SOFT_SOURCE, SOFT_TRANSLATED))
    assert hard_translation_issues(SOFT_SOURCE, SOFT_TRANSLATED) == []

    assert hard_translation_issues("Chapter 6 Tenant routing", "CapituloĠ6ĠTenant")
    assert soft_translation_warnings("Chapter 6 Tenant routing", "CapituloĠ6ĠTenant") == []


def test_cloud_soft_issue_becomes_warning_not_error():
    result = TranslationResult(segment_id="s1", translated_text=SOFT_TRANSLATED)
    # Must not raise for a cloud provider.
    validate_translation_batch([_segment(SOFT_SOURCE)], [result], _StubProvider("nvidia"))
    assert any("omitted sentences" in w for w in result.warnings)


def test_offline_soft_issue_still_rejected():
    result = TranslationResult(segment_id="s1", translated_text=SOFT_TRANSLATED)
    with pytest.raises(ProviderError):
        validate_translation_batch([_segment(SOFT_SOURCE)], [result], _StubProvider("offline_mt"))


def test_hard_issue_rejected_for_cloud():
    result = TranslationResult(segment_id="s1", translated_text="")
    with pytest.raises(ProviderError):
        validate_translation_batch([_segment(SOFT_SOURCE)], [result], _StubProvider("nvidia"))


def test_record_translation_warnings_builds_qa_findings():
    result = TranslationResult(
        segment_id="s1", translated_text="x", warnings=["possible omitted sentences (2/4)"]
    )
    findings: list = []
    record_translation_warnings(result, findings)
    assert len(findings) == 1
    assert findings[0].severity == "warning"
    assert findings[0].kind == "translation_quality_soft"
