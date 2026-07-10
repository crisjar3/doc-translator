import zipfile

from docx import Document

from doc_translator.config import AppConfig
from doc_translator.pipeline import TranslationPipeline
from doc_translator.providers import FakeProvider


def test_docx_pipeline_translates_paragraphs_and_preserves_package(tmp_path):
    source = tmp_path / "sample.docx"
    output_dir = tmp_path / "out"
    doc = Document()
    paragraph = doc.add_paragraph()
    paragraph.add_run("Hello ")
    paragraph.add_run("world").bold = True
    table = doc.add_table(rows=1, cols=1)
    table.cell(0, 0).paragraphs[0].add_run("Table text")
    doc.save(source)

    pipeline = TranslationPipeline(
        AppConfig(provider_mode="fake", enable_word_qa=False),
        storage_path=tmp_path / "jobs.sqlite",
        provider=FakeProvider(prefix="ES: "),
    )
    result = pipeline.translate_file(source, output_dir)

    assert result.status == "exported"
    assert result.output_path is not None
    with zipfile.ZipFile(result.output_path, "r") as archive:
        assert archive.testzip() is None
        xml = archive.read("word/document.xml").decode("utf-8")
    assert "ES: Hello world" in xml
    assert "ES: Table text" in xml
    assert "<w:b" in xml
