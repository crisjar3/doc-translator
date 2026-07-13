import pytest

from doc_translator.config import AppConfig
from doc_translator.models import TranslationJob, TranslationResult
from doc_translator.pipeline import TranslationPipeline
from doc_translator.processors.pdf import (
    PdfBlockMeta,
    PdfProcessor,
    next_block_y,
    normalize_translation,
    preserve_footer_page_label,
    split_bullet,
    split_heading_translation,
    split_toc_line,
    text_to_html,
)
from doc_translator.providers import FakeProvider
from doc_translator.qa import suspicious_question_glyph
from doc_translator.qa import extract_page_text_metrics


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


def test_pdf_font_metrics_exclude_running_footer(tmp_path):
    source = tmp_path / "footer-metrics.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(
        fitz.Rect(72, 100, 540, 500),
        "Body text with consistent typography. " * 30,
        fontsize=10,
        fontname="tiro",
    )
    page.insert_text((72, 760), "138 | Running footer", fontsize=6, fontname="helv")
    doc.save(source)
    doc.close()

    rendered = fitz.open(source)
    try:
        sizes, _lines = extract_page_text_metrics(rendered[0])
        assert 6.0 not in sizes
        assert 10.0 in sizes
    finally:
        rendered.close()


def test_heading_translation_keeps_chapter_label_separate():
    lines = split_heading_translation(
        ["CHAPTER 6", "Tenant Authentication and Routing"],
        "Capitulo 6 Autenticacion y enrutamiento de los inquilinos",
    )

    assert lines == ["Capitulo 6", "Autenticacion y enrutamiento de los inquilinos"]


def test_translation_normalization_repairs_missing_sentence_space():
    assert normalize_translation("inquilino.Como funciona") == "inquilino. Como funciona"
    assert normalize_translation("U.S. systems and Node.js") == "U.S. systems and Node.js"


def test_footer_keeps_original_page_number_when_provider_drops_it():
    result = preserve_footer_page_label(
        "138 | Chapter 6: Tenant Authentication and Routing",
        "Capitulo 6: Autenticacion y enrutamiento de los inquilinos",
    )

    assert result.startswith("138 | Capitulo 6")


def test_pdf_reflow_adds_continuation_pages_without_shrinking_body(tmp_path):
    source = tmp_path / "reflow-source.pdf"
    output = tmp_path / "reflow-output.pdf"
    doc = fitz.open()
    page = doc.new_page(width=360, height=300)
    page.insert_textbox(fitz.Rect(54, 52, 306, 84), "Section heading", fontsize=14, fontname="helv")
    page.insert_textbox(
        fitz.Rect(54, 96, 306, 145),
        "First source paragraph with enough words to create a body block.",
        fontsize=10,
        fontname="tiro",
    )
    page.insert_textbox(
        fitz.Rect(54, 150, 306, 202),
        "Second source paragraph that follows the first paragraph.",
        fontsize=10,
        fontname="tiro",
    )
    doc.save(source)
    doc.close()

    processor = PdfProcessor(AppConfig(provider_mode="fake", pdf_layout_mode="reflow"))
    job = TranslationJob(input_path=source, output_dir=tmp_path, provider_mode="fake")
    job.workspace_dir = tmp_path / "workspace"
    segments = processor.extract_segments(job)
    long_text = " ".join(f"contenido{i}" for i in range(420))
    translations = {
        segment.id: (long_text if "First source" in segment.text else f"ES {segment.text}")
        for segment in segments
    }
    findings = []

    processor.compose(job, segments, translations, findings, output_path=output)

    translated = fitz.open(output)
    try:
        combined = " ".join(page.get_text("text") for page in translated)
        assert translated.page_count > 1
        assert "contenido0" in combined
        assert "contenido419" in combined
        assert not any(finding.kind == "layout_overflow" for finding in findings)
    finally:
        translated.close()


def test_pdf_reflow_carries_overflow_into_following_source_page(tmp_path):
    source = tmp_path / "sequence-source.pdf"
    output = tmp_path / "sequence-output.pdf"
    doc = fitz.open()
    for page_number in (1, 2):
        page = doc.new_page(width=504, height=648)
        page.insert_textbox(
            fitz.Rect(72, 96, 432, 570),
            f"Source body for page {page_number} with a complete sentence.",
            fontsize=10.5,
            fontname="tiro",
        )
    doc.set_toc([[1, "Sequence", 1], [2, "Second source page", 2]])
    doc.save(source)
    doc.close()

    processor = PdfProcessor(AppConfig(provider_mode="fake", pdf_layout_mode="reflow"))
    job = TranslationJob(input_path=source, output_dir=tmp_path, provider_mode="fake")
    job.workspace_dir = tmp_path / "sequence-workspace"
    segments = processor.extract_segments(job)
    translations = {}
    for segment in segments:
        if segment.page == 1:
            translations[segment.id] = " ".join(f"contenido{i}" for i in range(200))
        else:
            translations[segment.id] = "Segundo bloque traducido que debe seguir en la misma secuencia."

    processor.compose(job, segments, translations, [], output_path=output)

    translated = fitz.open(output)
    try:
        second_page = translated[1].get_text("text")
        normalized_second_page = " ".join(second_page.split())
        assert translated.page_count == 2
        assert "contenido199" in second_page
        assert "Segundo bloque" in normalized_second_page
        assert [item[2] for item in translated.get_toc()] == [1, 2]
    finally:
        translated.close()


def _block_meta(number: int, bbox: tuple, page_width: float = 612, page_height: float = 792) -> PdfBlockMeta:
    return PdfBlockMeta(
        number=number,
        bbox=bbox,
        text="x",
        lines=[],
        font_size=10.0,
        line_height=12.0,
        color=0,
        page_width=page_width,
        page_height=page_height,
    )


def test_next_block_y_clamps_at_low_horizontal_overlap_neighbor():
    meta = _block_meta(0, (72, 100, 300, 150))
    slight_overlap = _block_meta(1, (285, 200, 540, 240))

    assert next_block_y(meta, [meta, slight_overlap]) == 200


def test_pdf_reflow_keeps_footnote_area_clear(tmp_path):
    source = tmp_path / "footnote-source.pdf"
    output = tmp_path / "footnote-output.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(
        fitz.Rect(72, 72, 540, 360),
        "Body paragraph one with plenty of words to become a body block on this page. "
        "It keeps going with a second sentence so the block is clearly prose.",
        fontsize=10,
        fontname="tiro",
    )
    page.insert_textbox(
        fitz.Rect(72, 620, 540, 660),
        "i. A footnote about impedance mismatch that explains the borrowed term.",
        fontsize=7,
        fontname="tiro",
    )
    page.insert_textbox(fitz.Rect(72, 730, 540, 744), "30 | Chapter 2", fontsize=8, fontname="tiro")
    doc.save(source)
    doc.close()

    processor = PdfProcessor(AppConfig(provider_mode="fake", pdf_layout_mode="reflow"))
    job = TranslationJob(input_path=source, output_dir=tmp_path, provider_mode="fake")
    job.workspace_dir = tmp_path / "footnote-workspace"
    segments = processor.extract_segments(job)
    long_text = " ".join(f"contenido{i}" for i in range(320))
    translations = {}
    for segment in segments:
        if "footnote" in segment.text:
            translations[segment.id] = "i. Nota corta."
        elif "Chapter" in segment.text:
            translations[segment.id] = "30 | Capitulo 2"
        else:
            translations[segment.id] = long_text

    processor.compose(job, segments, translations, [], output_path=output)

    translated = fitz.open(output)
    try:
        first = translated[0]
        blocks = [
            fitz.Rect(block["bbox"])
            for block in first.get_text("dict").get("blocks", [])
            if block.get("type") == 0
        ]
        for i in range(len(blocks)):
            for j in range(i + 1, len(blocks)):
                inter = blocks[i] & blocks[j]
                area = max(0.0, inter.width) * max(0.0, inter.height)
                assert area < 4.0, f"text blocks overlap: {blocks[i]} vs {blocks[j]}"
        page_text = first.get_text().replace("\xa0", " ")
        assert "Nota corta" in page_text
        assert "contenido0" in page_text
    finally:
        translated.close()


def test_pdf_reflow_keeps_mid_page_caption_in_flow(tmp_path):
    source = tmp_path / "midblock-source.pdf"
    output = tmp_path / "midblock-output.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(
        fitz.Rect(72, 72, 540, 260),
        "Body paragraph one with plenty of words to become a body block for the plan.",
        fontsize=10,
        fontname="tiro",
    )
    page.insert_textbox(
        fitz.Rect(72, 300, 540, 336),
        "Figure 1-1. A small caption sitting in the middle of the page.",
        fontsize=7,
        fontname="tiro",
    )
    page.insert_textbox(
        fitz.Rect(72, 380, 540, 560),
        "Body paragraph two with plenty of words so the flow continues below the caption.",
        fontsize=10,
        fontname="tiro",
    )
    doc.save(source)
    doc.close()

    processor = PdfProcessor(AppConfig(provider_mode="fake", pdf_layout_mode="reflow"))
    job = TranslationJob(input_path=source, output_dir=tmp_path, provider_mode="fake")
    job.workspace_dir = tmp_path / "midblock-workspace"
    segments = processor.extract_segments(job)
    translations = {segment.id: f"ES {segment.text}" for segment in segments}

    processor.compose(job, segments, translations, [], output_path=output)

    import json

    page_map = json.loads((job.workspace_dir / "reflow_page_map.json").read_text(encoding="utf-8"))
    assert page_map[0]["mode"].startswith("reflow")
    translated = fitz.open(output)
    try:
        page_text = translated[0].get_text().replace("\xa0", " ").replace("\xad", "-")
        assert "ES Figure 1-1" in page_text
        assert "ES Body paragraph two" in page_text
    finally:
        translated.close()


def test_pdf_reflow_fills_page_past_code_block_without_gap(tmp_path):
    source = tmp_path / "code-source.pdf"
    output = tmp_path / "code-output.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(
        fitz.Rect(72, 72, 540, 200),
        "Intro paragraph before the listing with plenty of prose to reflow naturally.",
        fontsize=10,
        fontname="tiro",
    )
    page.insert_textbox(
        fitz.Rect(72, 220, 540, 300),
        "SELECT * FROM animals\nWHERE family = 'Sharks';",
        fontsize=9,
        fontname="cour",
    )
    page.insert_textbox(
        fitz.Rect(72, 320, 540, 640),
        "Closing paragraph after the listing that keeps flowing to the bottom of the page. "
        "It has several sentences so the flow clearly continues past the code block area.",
        fontsize=10,
        fontname="tiro",
    )
    doc.save(source)
    doc.close()

    processor = PdfProcessor(AppConfig(provider_mode="fake", pdf_layout_mode="reflow"))
    job = TranslationJob(input_path=source, output_dir=tmp_path, provider_mode="fake")
    job.workspace_dir = tmp_path / "code-workspace"
    segments = processor.extract_segments(job)
    translations = {}
    for segment in segments:
        if "SELECT" in segment.text:
            translations[segment.id] = segment.text
        else:
            translations[segment.id] = " ".join(f"palabra{i}" for i in range(150))

    processor.compose(job, segments, translations, [], output_path=output)

    import json

    page_map = json.loads((job.workspace_dir / "reflow_page_map.json").read_text(encoding="utf-8"))
    assert page_map[0]["mode"].startswith("reflow")
    translated = fitz.open(output)
    try:
        first = translated[0]
        page_text = first.get_text().replace("\xa0", " ")
        assert "SELECT * FROM animals" in page_text
        blocks = [
            fitz.Rect(block["bbox"])
            for block in first.get_text("dict").get("blocks", [])
            if block.get("type") == 0
        ]
        deepest = max(block.y1 for block in blocks)
        assert deepest > 400, f"page stops filling too early (deepest text at y={deepest:.0f})"
    finally:
        translated.close()


def test_flow_story_merges_callout_markers():
    from doc_translator.processors.pdf import flow_story_html, is_callout_marker

    assert is_callout_marker("❶")
    assert is_callout_marker("①")
    assert not is_callout_marker("A1")
    assert not is_callout_marker("- item")

    meta = _block_meta(0, (72, 100, 540, 120))
    from doc_translator.models import Segment as Seg
    from doc_translator.processors.pdf import RenderCandidate

    def candidate(text: str, style: str, order: int) -> RenderCandidate:
        return RenderCandidate(
            segment=Seg(id=f"s{order}", job_id="j", text=text, location="p1", order=order),
            translated=text,
            meta=meta,
            style=style,
            fit_bbox=meta.bbox,
            base_size=10.0,
            min_size=8.0,
            group_key=(0, style, 10.0),
        )

    html = flow_story_html(
        [
            candidate("❶", "caption", 1),
            candidate("El filtro considera solo tiburones.", "body", 2),
        ]
    )
    assert html.count("<p") == 1
    assert "&#10102;" in html and "El filtro" in html


def test_extract_page_text_metrics_ignores_monospace_spans(tmp_path):
    path = tmp_path / "mono.pdf"
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_textbox(
        fitz.Rect(72, 200, 540, 260),
        "Prose paragraph rendered in a serif face for the QA metrics.",
        fontsize=11,
        fontname="tiro",
    )
    page.insert_textbox(
        fitz.Rect(72, 300, 540, 380),
        "SELECT * FROM users WHERE id = 1;",
        fontsize=8,
        fontname="cour",
    )
    doc.save(path)
    doc.close()

    doc = fitz.open(path)
    try:
        sizes, _lines = extract_page_text_metrics(doc[0])
    finally:
        doc.close()

    assert sizes, "expected prose sizes to be collected"
    assert all(size >= 10.5 for size in sizes), f"monospace sizes leaked into metrics: {sizes}"
