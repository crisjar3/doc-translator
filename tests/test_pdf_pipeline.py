import pytest

from doc_translator.config import AppConfig
from doc_translator.models import TranslationResult
from doc_translator.pipeline import TranslationPipeline
from doc_translator.processors.pdf import split_bullet, split_toc_line, text_to_html
from doc_translator.providers import FakeProvider
from doc_translator.qa import suspicious_question_glyph


fitz = pytest.importorskip("fitz")


def create_pdf(path, text: str) -> None:
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    rect = fitz.Rect(72, 72, 540, 260)
    page.insert_textbox(rect, text, fontsize=11, fontname="helv")
    doc.save(path)
    doc.close()


def test_pdf_pipeline_translates_and_keeps_page_count(tmp_path):
    source = tmp_path / "sample.pdf"
    output_dir = tmp_path / "out"
    create_pdf(source, "Hello world. This document has enough room for translated text.")

    pipeline = TranslationPipeline(
        AppConfig(provider_mode="fake"),
        storage_path=tmp_path / "jobs.sqlite",
        provider=FakeProvider(prefix="ES: "),
    )
    result = pipeline.translate_file(source, output_dir)

    assert result.output_path is not None
    assert result.output_path.exists()
    assert result.status in {"exported", "needs_review"}

    original = fitz.open(source)
    translated = fitz.open(result.output_path)
    try:
        assert translated.page_count == original.page_count
        assert "ES:" in translated[0].get_text()
    finally:
        original.close()
        translated.close()


def test_pdf_scanned_detection_returns_qa_warning(tmp_path):
    source = tmp_path / "blank.pdf"
    output_dir = tmp_path / "out"
    doc = fitz.open()
    doc.new_page(width=612, height=792)
    doc.save(source)
    doc.close()

    pipeline = TranslationPipeline(
        AppConfig(provider_mode="fake"),
        storage_path=tmp_path / "jobs.sqlite",
        provider=FakeProvider(prefix="ES: "),
    )
    result = pipeline.translate_file(source, output_dir)

    assert result.status == "needs_review"
    assert result.output_path is None
    assert any("OCR" in warning for warning in result.warnings)


class UnicodeProvider:
    name = "unicode-test"
    model = "unicode-test-model"

    def translate_segments(self, segments):
        return [
            TranslationResult(
                segment_id=segment.id,
                translated_text="\u2022 \u00bf\u00c1rboles LSM? \u00edndices y espa\u00f1ol t\u00e9cnico.",
            )
            for segment in segments
        ]


def test_pdf_composer_renders_unicode_without_question_mark_glyphs(tmp_path):
    source = tmp_path / "unicode.pdf"
    output_dir = tmp_path / "out"
    create_pdf(source, "This source block has enough room for a short translated paragraph.")

    pipeline = TranslationPipeline(
        AppConfig(provider_mode="fake"),
        storage_path=tmp_path / "jobs.sqlite",
        provider=UnicodeProvider(),
    )
    result = pipeline.translate_file(source, output_dir)

    assert result.output_path is not None
    translated = fitz.open(result.output_path)
    try:
        text = translated[0].get_text()
        assert "\u2022" in text
        assert "\u00bf\u00c1rboles" in text
        assert "\u00edndices" in text
        assert "?rboles" not in text
        assert "?ndices" not in text
    finally:
        translated.close()


def test_pdf_layout_helpers_preserve_toc_and_bullet_structure():
    title, page, leaders = split_toc_line(
        "3. Storage and Retrieval. . . . . . . . . . . . . . . . . . . . . . 69"
    )
    assert title == "3. Storage and Retrieval"
    assert page == "69"
    assert leaders is True

    marker, body = split_bullet("\u2022 Empresas de internet")
    assert marker == "\u2022"
    assert body == "Empresas de internet"

    escaped = text_to_html("\u2022 \u00bf\u00c1rboles?")
    assert "&#8226;" in escaped
    assert "&#191;" in escaped
    assert "&#193;" in escaped


def test_unicode_qa_ignores_urls_and_sparql_variables():
    assert suspicious_question_glyph("? Empresas de internet") is True
    assert suspicious_question_glyph("See http://example.com/path?isbn=123") is False
    assert suspicious_question_glyph("SELECT ?personName WHERE { ?person :name ?personName }") is False
