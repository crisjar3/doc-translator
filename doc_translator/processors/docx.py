from __future__ import annotations

import re
import shutil
import zipfile
from pathlib import Path

from lxml import etree

from ..config import AppConfig
from ..models import QaFinding, Segment, TranslationJob, write_json
from .base import ProcessorError


W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XML_NS = "http://www.w3.org/XML/1998/namespace"
NS = {"w": W_NS}
TEXT_TAG = f"{{{W_NS}}}t"
PARA_TAG = f"{{{W_NS}}}p"


class DocxProcessor:
    def __init__(self, config: AppConfig):
        self.config = config

    def can_process(self, path: Path) -> bool:
        return path.suffix.lower() == ".docx"

    def preflight(self, path: Path) -> dict:
        parts = list(iter_docx_xml_parts(path))
        paragraphs = 0
        extracted_chars = 0
        for _part, root in parts:
            for paragraph in root.iter(PARA_TAG):
                text = paragraph_text(paragraph)
                if should_translate_docx_text(text):
                    paragraphs += 1
                    extracted_chars += len(text)
        return {
            "format": "docx",
            "page_count": None,
            "extracted_chars": extracted_chars,
            "paragraphs": paragraphs,
            "is_scanned": False,
            "estimated_shards": 1,
        }

    def extract_segments(self, job: TranslationJob) -> list[Segment]:
        segments: list[Segment] = []
        order = 0
        for part_name, root in iter_docx_xml_parts(job.input_path):
            paragraph_index = 0
            for paragraph in root.iter(PARA_TAG):
                text = normalize_docx_text(paragraph_text(paragraph))
                if not should_translate_docx_text(text):
                    paragraph_index += 1
                    continue
                order += 1
                segments.append(
                    Segment(
                        id=f"{job.id}:{part_name}#p{paragraph_index:06d}",
                        job_id=job.id,
                        text=text,
                        location=f"{part_name}#p{paragraph_index:06d}",
                        page=None,
                        bbox=None,
                        order=order,
                        kind="docx_paragraph",
                    )
                )
                paragraph_index += 1
        return segments

    def compose(
        self,
        job: TranslationJob,
        segments: list[Segment],
        translations: dict[str, str],
        findings: list[QaFinding],
    ) -> Path:
        output_path = job.output_dir / f"{job.input_path.stem}.es.docx"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        segment_locations = {segment.location: segment for segment in segments}

        if job.workspace_dir:
            write_json(
                job.workspace_dir / "job_manifest.json",
                {
                    "job_id": job.id,
                    "input": str(job.input_path),
                    "output": str(output_path),
                    "segments": len(segments),
                    "format": "docx",
                },
            )

        try:
            with zipfile.ZipFile(job.input_path, "r") as source, zipfile.ZipFile(
                output_path, "w", compression=zipfile.ZIP_DEFLATED
            ) as target:
                xml_cache = {
                    name: parse_xml(source.read(name))
                    for name in source.namelist()
                    if is_translatable_xml_part(name)
                }
                for part_name, root in xml_cache.items():
                    apply_docx_translations(part_name, root, segment_locations, translations, findings)

                for item in source.infolist():
                    if item.filename in xml_cache:
                        target.writestr(item, serialize_xml(xml_cache[item.filename]))
                    else:
                        target.writestr(item, source.read(item.filename))

            validate_docx_zip(output_path)
            return output_path
        except Exception as exc:
            if output_path.exists():
                output_path.unlink()
            raise ProcessorError(f"Failed to compose DOCX: {exc}") from exc


def iter_docx_xml_parts(path: Path):
    with zipfile.ZipFile(path, "r") as archive:
        for name in archive.namelist():
            if is_translatable_xml_part(name):
                yield name, parse_xml(archive.read(name))


def is_translatable_xml_part(name: str) -> bool:
    if not name.startswith("word/") or not name.endswith(".xml"):
        return False
    basename = Path(name).name
    if basename == "document.xml":
        return True
    return bool(
        re.match(r"header\d+\.xml$", basename)
        or re.match(r"footer\d+\.xml$", basename)
        or basename in {"footnotes.xml", "endnotes.xml", "comments.xml"}
    )


def parse_xml(data: bytes):
    parser = etree.XMLParser(remove_blank_text=False, recover=False)
    return etree.fromstring(data, parser=parser)


def serialize_xml(root) -> bytes:
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)


def paragraph_text(paragraph) -> str:
    return "".join(node.text or "" for node in paragraph.iter(TEXT_TAG))


def text_nodes(paragraph) -> list:
    return list(paragraph.iter(TEXT_TAG))


def normalize_docx_text(text: str) -> str:
    return " ".join(text.split()).strip()


def should_translate_docx_text(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 2:
        return False
    if not any(ch.isalpha() for ch in stripped):
        return False
    return True


def apply_docx_translations(
    part_name: str,
    root,
    segment_locations: dict[str, Segment],
    translations: dict[str, str],
    findings: list[QaFinding],
) -> None:
    paragraph_index = 0
    for paragraph in root.iter(PARA_TAG):
        location = f"{part_name}#p{paragraph_index:06d}"
        paragraph_index += 1
        segment = segment_locations.get(location)
        if not segment or segment.id not in translations:
            continue
        nodes = text_nodes(paragraph)
        if not nodes:
            findings.append(
                QaFinding(
                    severity="warning",
                    kind="docx_missing_text_nodes",
                    message=f"Could not apply translation at {location}; paragraph has no text nodes.",
                    action="Review the source paragraph.",
                )
            )
            continue
        translated = translations[segment.id]
        nodes[0].text = translated
        if translated[:1].isspace() or translated[-1:].isspace():
            nodes[0].set(f"{{{XML_NS}}}space", "preserve")
        for node in nodes[1:]:
            node.text = ""


def validate_docx_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "r") as archive:
        bad_file = archive.testzip()
        if bad_file:
            raise ProcessorError(f"DOCX zip validation failed at {bad_file}.")
        if "word/document.xml" not in archive.namelist():
            raise ProcessorError("DOCX is missing word/document.xml.")
