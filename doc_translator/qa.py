from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path
from statistics import median

from .models import QaFinding, TranslationJob, write_json
from .quality import longest_repetition_run


def qa_report_path(job: TranslationJob) -> Path:
    return job.output_dir / f"{job.input_path.stem}.qa.json"


def write_qa_report(
    job: TranslationJob,
    findings: list[QaFinding],
    output_path: Path,
    metadata: dict,
    report_path: Path | None = None,
) -> Path:
    report = {
        "job_id": job.id,
        "input": str(job.input_path),
        "output": str(output_path),
        "status": "needs_review" if any(f.severity in {"error", "warning"} for f in findings) else "passed",
        "metadata": metadata,
        "findings": [
            {
                "severity": finding.severity,
                "kind": finding.kind,
                "page": finding.page,
                "bbox": finding.bbox,
                "message": finding.message,
                "action": finding.action,
            }
            for finding in findings
        ],
    }
    path = report_path or qa_report_path(job)
    write_json(path, report)
    return path


def qa_pdf(
    input_path: Path,
    output_path: Path,
    findings: list[QaFinding],
    allow_page_growth: bool = False,
) -> dict:
    try:
        import fitz  # type: ignore
    except ImportError:
        return {"visual_render": "skipped", "reason": "PyMuPDF is not installed"}

    input_doc = fitz.open(input_path)
    output_doc = fitz.open(output_path)
    try:
        metadata = {
            "input_pages": input_doc.page_count,
            "output_pages": output_doc.page_count,
            "visual_render": "available",
            "page_growth_allowed": allow_page_growth,
        }
        if input_doc.page_count != output_doc.page_count:
            if allow_page_growth and output_doc.page_count > input_doc.page_count:
                metadata["continuation_pages"] = output_doc.page_count - input_doc.page_count
            else:
                findings.append(
                    QaFinding(
                        severity="error",
                        kind="page_count_mismatch",
                        message="Output PDF page count does not match input PDF page count.",
                        action="Review composition and shard merge.",
                    )
                )
        scan_pdf_visual_quality(
            input_doc,
            output_doc,
            findings,
            compare_source_layout=not allow_page_growth,
        )
        return metadata
    finally:
        input_doc.close()
        output_doc.close()


def scan_pdf_visual_quality(
    input_doc,
    output_doc,
    findings: list[QaFinding],
    compare_source_layout: bool = True,
) -> None:
    for page_index in range(output_doc.page_count):
        input_sizes = []
        if compare_source_layout and page_index < input_doc.page_count:
            input_sizes, _input_lines = extract_page_text_metrics(input_doc[page_index])
        output_sizes, output_lines = extract_page_text_metrics(output_doc[page_index])
        suspicious = [line for line in output_lines if suspicious_question_glyph(line)]
        if suspicious:
            findings.append(
                QaFinding(
                    severity="warning",
                    kind="unicode_glyph_suspect",
                    page=page_index + 1,
                    message="Output PDF contains question-mark glyphs that look like broken Unicode symbols.",
                    action="Review Unicode rendering for bullets, accents, and inverted punctuation.",
                )
            )
        repetition = longest_repetition_run(" ".join(output_lines))
        if repetition and repetition.repetitions >= 4:
            findings.append(
                QaFinding(
                    severity="error",
                    kind="translation_repetition",
                    page=page_index + 1,
                    message=(
                        f"Output contains repeated phrase {repetition.phrase!r} "
                        f"{repetition.repetitions} consecutive times."
                    ),
                    action="Reject this output and translate the affected source segment again.",
                )
            )
        if len(output_sizes) >= 12:
            spread = max(output_sizes) - min(output_sizes)
            if spread > 2.4 and max(output_sizes) <= 13.5:
                findings.append(
                    QaFinding(
                        severity="warning",
                        kind="font_size_inconsistent",
                        page=page_index + 1,
                        message=f"Body-like text sizes vary by {spread:.1f}pt on the same page.",
                        action="Review visual consistency; sibling paragraphs or list items may have mismatched sizes.",
                    )
                )
        if compare_source_layout and len(input_sizes) >= 8 and len(output_sizes) >= 8:
            input_median = median(input_sizes)
            output_median = median(output_sizes)
            if abs(input_median - output_median) > 2.2:
                findings.append(
                    QaFinding(
                        severity="warning",
                        kind="font_size_drift",
                        page=page_index + 1,
                        message=(
                            f"Median body-like font size changed from {input_median:.1f}pt "
                            f"to {output_median:.1f}pt."
                        ),
                        action="Review composition settings for this page.",
                    )
                )


def extract_page_text_metrics(page) -> tuple[list[float], list[str]]:
    sizes: list[float] = []
    lines: list[str] = []
    page_dict = page.get_text("dict")
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", []):
            line_text = "".join(span.get("text", "") for span in line.get("spans", []))
            if line_text.strip():
                lines.append(line_text)
            line_bbox = line.get("bbox", block.get("bbox", (0, 0, 0, 0)))
            in_body_zone = page.rect.height * 0.07 <= float(line_bbox[1]) <= page.rect.height * 0.88
            for span in line.get("spans", []):
                text = span.get("text", "")
                if not in_body_zone or not text.strip() or not any(ch.isalpha() for ch in text):
                    continue
                # Code listings legitimately use a smaller monospace face; comparing
                # them against prose sizes produces false font-consistency warnings.
                if is_monospace_font(str(span.get("font", ""))):
                    continue
                size = float(span.get("size", 0))
                if 6.0 <= size <= 13.5:
                    sizes.append(round(size, 1))
    return sizes, lines


MONOSPACE_FONT_MARKERS = ("mono", "courier", "consolas", "menlo", "typewriter", "code")


def is_monospace_font(font_name: str) -> bool:
    lowered = font_name.lower()
    return any(marker in lowered for marker in MONOSPACE_FONT_MARKERS)


def suspicious_question_glyph(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    lowered = stripped.lower()
    if "http://" in lowered or "https://" in lowered:
        return False
    if re.search(r"\?[A-Za-z_][\w-]*", stripped) and any(
        marker in stripped for marker in ("SELECT", "WHERE", "SPARQL", ":", "{", "}")
    ):
        return False
    if re.search(r"(^|\s)\?\s*(?=[A-Za-zÁÉÍÓÚÜÑáéíóúüñ])", stripped):
        return True
    return bool(re.search(r"\?[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]", stripped))


def qa_docx(output_path: Path, findings: list[QaFinding], enable_word_qa: bool = True) -> dict:
    metadata = {"zip_valid": False, "word_export": "not_run"}
    try:
        with zipfile.ZipFile(output_path, "r") as archive:
            bad = archive.testzip()
            metadata["zip_valid"] = bad is None
            if bad:
                findings.append(
                    QaFinding(
                        severity="error",
                        kind="docx_zip_invalid",
                        message=f"DOCX zip validation failed at {bad}.",
                        action="Regenerate the DOCX.",
                    )
                )
    except zipfile.BadZipFile:
        findings.append(
            QaFinding(
                severity="error",
                kind="docx_zip_invalid",
                message="DOCX output is not a valid zip container.",
                action="Regenerate the DOCX.",
            )
        )
    if enable_word_qa and os.name == "nt":
        export_pdf = output_path.parent / ".doc_translator_jobs" / f"{output_path.stem}.word-qa.pdf"
        export_pdf.parent.mkdir(parents=True, exist_ok=True)
        try:
            export_docx_to_pdf_with_word(output_path, export_pdf)
            metadata["word_export"] = "passed"
            metadata["word_export_pdf"] = str(export_pdf)
            render_first_pdf_page(export_pdf, export_pdf.with_suffix(".page-1.png"))
            metadata["word_render_sample"] = str(export_pdf.with_suffix(".page-1.png"))
        except Exception as exc:  # pragma: no cover - depends on local Word/COM state
            metadata["word_export"] = "skipped"
            metadata["word_export_reason"] = str(exc)
            findings.append(
                QaFinding(
                    severity="info",
                    kind="word_qa_unavailable",
                    message="Microsoft Word QA export could not be completed on this machine.",
                    action="Open the DOCX in Word if visual QA is required.",
                )
            )
    return metadata


def export_docx_to_pdf_with_word(docx_path: Path, pdf_path: Path) -> None:
    import win32com.client  # type: ignore

    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    document = None
    try:
        document = word.Documents.Open(str(docx_path.resolve()), ReadOnly=True)
        document.ExportAsFixedFormat(str(pdf_path.resolve()), 17)
    finally:
        if document is not None:
            document.Close(False)
        word.Quit()


def render_first_pdf_page(pdf_path: Path, png_path: Path) -> None:
    try:
        import fitz  # type: ignore
    except ImportError:
        return
    doc = fitz.open(pdf_path)
    try:
        if doc.page_count == 0:
            return
        pix = doc[0].get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
        pix.save(png_path)
    finally:
        doc.close()
