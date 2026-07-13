from __future__ import annotations

import io
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from ..config import AppConfig
from ..models import QaFinding, Segment, TranslationJob, write_json
from ..quality import is_monospace_font
from .base import DependencyMissingError, ProcessorError


BULLET_MARKERS = {"\u2022", "\u25e6", "\u25aa", "\u2013", "\u2014", "-"}
DASH_TRANSLATION = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u00ad": "",
    }
)


def _fitz():
    try:
        import fitz  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on optional runtime package
        raise DependencyMissingError("PyMuPDF is required for PDF processing.") from exc
    return fitz


@dataclass(slots=True)
class PdfSpanMeta:
    text: str
    bbox: tuple[float, float, float, float]
    size: float
    font: str
    color: int


@dataclass(slots=True)
class PdfLineMeta:
    text: str
    bbox: tuple[float, float, float, float]
    spans: list[PdfSpanMeta]

    @property
    def font_size(self) -> float:
        sizes = [span.size for span in self.spans if span.text.strip()]
        return float(median(sizes)) if sizes else 10.0


@dataclass(slots=True)
class PdfBlockMeta:
    number: int
    bbox: tuple[float, float, float, float]
    text: str
    lines: list[PdfLineMeta]
    font_size: float
    line_height: float
    color: int
    page_width: float
    page_height: float


@dataclass(slots=True)
class PdfStyleProfile:
    body_size: float
    toc_size: float
    caption_size: float


@dataclass(slots=True)
class RenderCandidate:
    segment: Segment
    translated: str
    meta: PdfBlockMeta
    style: str
    fit_bbox: tuple[float, float, float, float]
    base_size: float
    min_size: float
    group_key: tuple[int, str, float]
    fit_size: float | None = None


@dataclass(slots=True)
class ReflowPagePlan:
    flow_candidates: list[RenderCandidate]
    top_headings: list[RenderCandidate]
    fixed_candidates: list[RenderCandidate]
    first_frames: list[tuple[float, float, float, float]]
    continuation_frames: list[tuple[float, float, float, float]]


@dataclass(slots=True)
class PreparedReflowPage:
    source_page: int
    template: object
    plan: ReflowPagePlan
    profile: PdfStyleProfile


@dataclass(slots=True)
class PdfFontAssets:
    fitz: object
    archive: object | None
    css: str
    body_family: str
    sans_family: str
    narrow_family: str
    mono_family: str

    @classmethod
    def load(cls, fitz):
        font_dir = windows_font_dir()
        archive = None
        css_parts: list[str] = []
        body_family = "serif"
        sans_family = "sans-serif"
        narrow_family = "sans-serif"
        mono_family = "monospace"

        if font_dir:
            archive = fitz.Archive(str(font_dir))
            body_family = add_font_family(
                css_parts,
                "GeorgiaLocal",
                [
                    ("georgia.ttf", ""),
                    ("georgiab.ttf", "font-weight:bold;"),
                    ("georgiai.ttf", "font-style:italic;"),
                    ("georgiaz.ttf", "font-weight:bold;font-style:italic;"),
                ],
                font_dir,
            ) or body_family
            sans_family = add_font_family(
                css_parts,
                "ArialLocal",
                [
                    ("arial.ttf", ""),
                    ("arialbd.ttf", "font-weight:bold;"),
                    ("ariali.ttf", "font-style:italic;"),
                    ("arialbi.ttf", "font-weight:bold;font-style:italic;"),
                ],
                font_dir,
            ) or sans_family
            narrow_family = add_font_family(
                css_parts,
                "ArialNarrowLocal",
                [
                    ("ARIALN.TTF", ""),
                    ("ARIALNB.TTF", "font-weight:bold;"),
                    ("ARIALNI.TTF", "font-style:italic;"),
                    ("ARIALNBI.TTF", "font-weight:bold;font-style:italic;"),
                ],
                font_dir,
            ) or sans_family
            mono_family = add_font_family(
                css_parts,
                "ConsolasLocal",
                [
                    ("consola.ttf", ""),
                    ("consolab.ttf", "font-weight:bold;"),
                    ("consolai.ttf", "font-style:italic;"),
                    ("consolaz.ttf", "font-weight:bold;font-style:italic;"),
                ],
                font_dir,
            ) or mono_family

        return cls(
            fitz=fitz,
            archive=archive,
            css="\n".join(css_parts),
            body_family=body_family,
            sans_family=sans_family,
            narrow_family=narrow_family,
            mono_family=mono_family,
        )


class PdfProcessor:
    def __init__(self, config: AppConfig):
        self.config = config

    def can_process(self, path: Path) -> bool:
        return path.suffix.lower() == ".pdf"

    def preflight(self, path: Path) -> dict:
        fitz = _fitz()
        doc = fitz.open(path)
        try:
            page_count = doc.page_count
            extracted_chars = 0
            pages_with_text = 0
            for index in range(page_count):
                text = doc[index].get_text("text").strip()
                extracted_chars += len(text)
                if len(text) > 20:
                    pages_with_text += 1
            is_scanned = page_count > 0 and pages_with_text / page_count < 0.2
            return {
                "format": "pdf",
                "page_count": page_count,
                "extracted_chars": extracted_chars,
                "pages_with_text": pages_with_text,
                "is_scanned": is_scanned,
                "estimated_shards": max(1, (page_count + self.config.shard_pages - 1) // self.config.shard_pages),
            }
        finally:
            doc.close()

    def extract_segments(self, job: TranslationJob) -> list[Segment]:
        fitz = _fitz()
        doc = fitz.open(job.input_path)
        segments: list[Segment] = []
        try:
            order = 0
            for page_index in range(doc.page_count):
                page = doc[page_index]
                metadata = page_block_metadata(page)
                blocks = page.get_text("blocks", sort=True)
                profile = style_profile_for_blocks(metadata.values())
                for block in blocks:
                    if len(block) < 7:
                        continue
                    x0, y0, x1, y1, text, block_no, block_type = block[:7]
                    if block_type != 0:
                        continue
                    bbox = (float(x0), float(y0), float(x1), float(y1))
                    meta = metadata_for_block_bbox(int(block_no), bbox, metadata)
                    cleaned = normalize_pdf_text(text, bbox)
                    if not should_translate(cleaned):
                        continue
                    order += 1
                    style = classify_block(
                        meta,
                        cleaned,
                        page_index + 1,
                        profile,
                    )
                    context = {
                        "pdf": {
                            "block": int(block_no),
                            "style": style,
                            "font_size": round(meta.font_size, 2) if meta else None,
                            "line_height": round(meta.line_height, 3) if meta else None,
                            "line_count": len(meta.lines) if meta else cleaned.count("\n") + 1,
                        }
                    }
                    segments.append(
                        Segment(
                            id=f"{job.id}:p{page_index + 1:06d}-b{int(block_no):05d}",
                            job_id=job.id,
                            text=cleaned,
                            location=f"page:{page_index + 1}:block:{block_no}",
                            page=page_index + 1,
                            bbox=bbox,
                            order=order,
                            kind=f"pdf_{style}",
                            context=json.dumps(context, ensure_ascii=False),
                        )
                    )
            return segments
        finally:
            doc.close()

    def compose(
        self,
        job: TranslationJob,
        segments: list[Segment],
        translations: dict[str, str],
        findings: list[QaFinding],
        output_path: Path | None = None,
    ) -> Path:
        if self.config.pdf_layout_mode == "reflow":
            return self._compose_reflow(job, segments, translations, findings, output_path)
        return self._compose_fixed(job, segments, translations, findings, output_path)

    def _compose_reflow(
        self,
        job: TranslationJob,
        segments: list[Segment],
        translations: dict[str, str],
        findings: list[QaFinding],
        output_path: Path | None = None,
    ) -> Path:
        fitz = _fitz()
        output_path = output_path or job.output_dir / f"{job.input_path.stem}.es.pdf"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        source = fitz.open(job.input_path)
        output = fitz.open()
        assets = PdfFontAssets.load(fitz)
        page_segments: dict[int, list[Segment]] = defaultdict(list)
        page_map: list[dict] = []
        pending: list[PreparedReflowPage] = []
        for segment in segments:
            if segment.page is not None and segment.bbox and segment.id in translations:
                page_segments[segment.page - 1].append(segment)

        try:
            for page_index in range(source.page_count):
                template = fitz.open()
                template.insert_pdf(source, from_page=page_index, to_page=page_index)
                template_is_pending = False
                try:
                    template_page = template[0]
                    selected = page_segments.get(page_index, [])
                    if not selected:
                        flush_reflow_sequence(pending, output, page_map, assets)
                        output.insert_pdf(template)
                        page_map.append(
                            {
                                "source_page": page_index + 1,
                                "output_start": output.page_count,
                                "output_end": output.page_count,
                                "mode": "preserved",
                            }
                        )
                        continue

                    metadata = page_block_metadata(template_page)
                    profile = style_profile_for_blocks(metadata.values())
                    candidates, toc_candidates = build_render_candidates(
                        page_index,
                        template_page,
                        selected,
                        translations,
                        metadata,
                        profile,
                    )
                    plan = build_reflow_page_plan(template_page, candidates, toc_candidates, metadata.values())
                    if plan is None:
                        flush_reflow_sequence(pending, output, page_map, assets)
                        render_fixed_page(template_page, candidates, toc_candidates, assets, findings)
                        output.insert_pdf(template)
                        page_map.append(
                            {
                                "source_page": page_index + 1,
                                "output_start": output.page_count,
                                "output_end": output.page_count,
                                "mode": "fixed-fallback",
                            }
                        )
                        continue

                    if plan.top_headings and pending:
                        flush_reflow_sequence(pending, output, page_map, assets)
                    prepare_reflow_template_page(template_page, plan, assets, findings)
                    pending.append(
                        PreparedReflowPage(
                            source_page=page_index + 1,
                            template=template,
                            plan=plan,
                            profile=profile,
                        )
                    )
                    template_is_pending = True
                    if len(pending) >= max(1, self.config.shard_pages):
                        flush_reflow_sequence(pending, output, page_map, assets)
                finally:
                    if not template_is_pending:
                        template.close()

            flush_reflow_sequence(pending, output, page_map, assets)
            output.set_metadata(source.metadata)
            try:
                navigation = copy_reflow_navigation(source, output, page_map)
            except Exception as exc:
                navigation = {"status": "failed", "error": str(exc)}
                findings.append(
                    QaFinding(
                        severity="warning",
                        kind="navigation_copy_failed",
                        message="PDF bookmarks or links could not be fully preserved during reflow.",
                        action="Review the PDF outline and internal links.",
                    )
                )
            output.save(output_path, garbage=4, deflate=True)
            manifest = {
                "job_id": job.id,
                "input": str(job.input_path),
                "output": str(output_path),
                "source_page_count": source.page_count,
                "output_page_count": output.page_count,
                "segments": len(segments),
                "pdf_composer": "story-reflow-v2",
                "page_map": page_map,
                "navigation": navigation,
            }
            if job.workspace_dir:
                write_json(job.workspace_dir / "job_manifest.json", manifest)
                write_json(job.workspace_dir / "reflow_page_map.json", page_map)
            return output_path
        except Exception as exc:
            raise ProcessorError(f"Failed to compose reflow PDF: {exc}") from exc
        finally:
            for prepared in pending:
                prepared.template.close()
            output.close()
            source.close()

    def _compose_fixed(
        self,
        job: TranslationJob,
        segments: list[Segment],
        translations: dict[str, str],
        findings: list[QaFinding],
        output_path: Path | None = None,
    ) -> Path:
        fitz = _fitz()
        output_path = output_path or job.output_dir / f"{job.input_path.stem}.es.pdf"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        doc = fitz.open(job.input_path)
        assets = PdfFontAssets.load(fitz)
        page_segments: dict[int, list[Segment]] = defaultdict(list)
        for segment in segments:
            if segment.page is not None and segment.bbox and segment.id in translations:
                page_segments[segment.page - 1].append(segment)

        try:
            manifest = {
                "job_id": job.id,
                "input": str(job.input_path),
                "output": str(output_path),
                "page_count": doc.page_count,
                "shard_pages": self.config.shard_pages,
                "segments": len(segments),
                "pdf_composer": "htmlbox-v2",
            }
            if job.workspace_dir:
                write_json(job.workspace_dir / "job_manifest.json", manifest)

            for page_index, page in enumerate(doc):
                if page_index not in page_segments:
                    continue
                metadata = page_block_metadata(page)
                profile = style_profile_for_blocks(metadata.values())
                candidates: list[RenderCandidate] = []
                toc_candidates: list[RenderCandidate] = []

                for segment in page_segments[page_index]:
                    meta = metadata_for_segment(segment, metadata, page.rect)
                    translated_raw = normalize_translation(translations[segment.id], preserve_lines=True)
                    if not translated_raw:
                        continue
                    style = classify_block(meta, segment.text, page_index + 1, profile)
                    translated = (
                        translated_raw
                        if style in {"toc", "code"}
                        else normalize_translation(translated_raw, preserve_lines=False)
                    )
                    if style == "footer":
                        translated = preserve_footer_page_label(segment.text, translated)
                    base_size = base_font_size(style, meta, profile)
                    min_size = minimum_font_size(style, base_size)
                    group_key = (
                        page_index,
                        style,
                        round(base_size if style != "heading" else meta.font_size, 1),
                    )
                    candidate = RenderCandidate(
                        segment=segment,
                        translated=translated,
                        meta=meta,
                        style=style,
                        fit_bbox=expanded_fit_bbox(style, meta, metadata.values()),
                        base_size=base_size,
                        min_size=min_size,
                        group_key=group_key,
                    )
                    if style == "toc":
                        toc_candidates.append(candidate)
                    else:
                        candidates.append(candidate)

                plan_candidates(page, candidates, assets, findings)
                for candidate in toc_candidates:
                    if toc_candidate_fits(page, candidate, assets):
                        candidate.fit_size = candidate.base_size
                    else:
                        findings.append(
                            QaFinding(
                                severity="warning",
                                kind="layout_overflow",
                                page=candidate.segment.page,
                                bbox=candidate.segment.bbox,
                                message="Table-of-contents block did not fit consistently inside the original PDF text box.",
                                action="Original text was left untouched for this TOC block; review manually.",
                            )
                        )

                planned = [c for c in candidates if c.fit_size is not None] + [
                    c for c in toc_candidates if c.fit_size is not None
                ]
                if not planned:
                    continue

                for candidate in planned:
                    rect = fitz.Rect(candidate.segment.bbox)
                    page.add_redact_annot(rect, fill=(1, 1, 1))
                page.apply_redactions(
                    images=getattr(fitz, "PDF_REDACT_IMAGE_NONE", 0),
                    graphics=getattr(fitz, "PDF_REDACT_LINE_ART_NONE", 0),
                )

                for candidate in planned:
                    ok = render_candidate(page, candidate, assets, findings)
                    if not ok and candidate.style != "toc":
                        findings.append(
                            QaFinding(
                                severity="error",
                                kind="layout_insert_failed",
                                page=candidate.segment.page,
                                bbox=candidate.segment.bbox,
                                message="PDF HTML text insertion failed after fit check.",
                                action="Review this block manually.",
                            )
                        )

            doc.save(output_path, garbage=4, deflate=True)
            return output_path
        except Exception as exc:
            raise ProcessorError(f"Failed to compose PDF: {exc}") from exc
        finally:
            doc.close()


def build_render_candidates(
    page_index: int,
    page,
    segments: list[Segment],
    translations: dict[str, str],
    metadata: dict[int, PdfBlockMeta],
    profile: PdfStyleProfile,
) -> tuple[list[RenderCandidate], list[RenderCandidate]]:
    candidates: list[RenderCandidate] = []
    toc_candidates: list[RenderCandidate] = []
    for segment in segments:
        meta = metadata_for_segment(segment, metadata, page.rect)
        translated_raw = normalize_translation(translations[segment.id], preserve_lines=True)
        if not translated_raw:
            continue
        style = classify_block(meta, segment.text, page_index + 1, profile)
        translated = translated_raw if style in {"toc", "code"} else normalize_translation(translated_raw)
        if style == "footer":
            translated = preserve_footer_page_label(segment.text, translated)
        base_size = base_font_size(style, meta, profile)
        candidate = RenderCandidate(
            segment=segment,
            translated=translated,
            meta=meta,
            style=style,
            fit_bbox=expanded_fit_bbox(style, meta, metadata.values()),
            base_size=base_size,
            min_size=minimum_font_size(style, base_size),
            group_key=(
                page_index,
                style,
                round(base_size if style != "heading" else meta.font_size, 1),
            ),
        )
        if style == "toc":
            toc_candidates.append(candidate)
        else:
            candidates.append(candidate)
    return candidates, toc_candidates


def render_fixed_page(
    page,
    candidates: list[RenderCandidate],
    toc_candidates: list[RenderCandidate],
    assets: PdfFontAssets,
    findings: list[QaFinding],
) -> None:
    plan_candidates(page, candidates, assets, findings)
    for candidate in toc_candidates:
        if toc_candidate_fits(page, candidate, assets):
            candidate.fit_size = candidate.base_size
        else:
            findings.append(
                QaFinding(
                    severity="warning",
                    kind="layout_overflow",
                    page=candidate.segment.page,
                    bbox=candidate.segment.bbox,
                    message="Table-of-contents block did not fit consistently inside the original PDF text box.",
                    action="Original text was left untouched for this TOC block; review manually.",
                )
            )
    planned = [candidate for candidate in candidates + toc_candidates if candidate.fit_size is not None]
    if not planned:
        return
    fitz = assets.fitz
    for candidate in planned:
        page.add_redact_annot(fitz.Rect(candidate.segment.bbox), fill=(1, 1, 1))
    page.apply_redactions(
        images=getattr(fitz, "PDF_REDACT_IMAGE_NONE", 0),
        graphics=getattr(fitz, "PDF_REDACT_LINE_ART_NONE", 0),
    )
    for candidate in planned:
        if not render_candidate(page, candidate, assets, findings) and candidate.style != "toc":
            findings.append(
                QaFinding(
                    severity="error",
                    kind="layout_insert_failed",
                    page=candidate.segment.page,
                    bbox=candidate.segment.bbox,
                    message="PDF HTML text insertion failed after fit check.",
                    action="Review this block manually.",
                )
            )


def build_reflow_page_plan(
    page,
    candidates: list[RenderCandidate],
    toc_candidates: list[RenderCandidate],
    metadata_values,
) -> ReflowPagePlan | None:
    if toc_candidates or page.rotation:
        return None
    top_headings = [candidate for candidate in candidates if is_top_heading(page, candidate)]
    # Everything in the text column travels with the flow (code listings, captions,
    # and footnotes included) so pages fill continuously like a normal book. Only
    # running footers stay at their fixed position.
    flow_styles = {"body", "bullet_list", "heading", "caption", "code"}
    flow_candidates = [
        candidate
        for candidate in candidates
        if candidate.style in flow_styles and candidate not in top_headings
    ]
    fixed_candidates = [
        candidate
        for candidate in candidates
        if candidate not in flow_candidates
        and candidate not in top_headings
    ]
    if not flow_candidates:
        return None

    body_like = [candidate for candidate in flow_candidates if candidate.style in {"body", "bullet_list"}]
    geometry = body_like or flow_candidates
    x0s = [candidate.meta.bbox[0] for candidate in geometry]
    x1s = [candidate.meta.bbox[2] for candidate in geometry]
    if max(x0s) - min(x0s) > 24:
        return None

    x0 = min(x0s)
    x1 = max(x1s)
    y0 = min(candidate.meta.bbox[1] for candidate in flow_candidates)
    if top_headings:
        heading_bottom = max(candidate.meta.bbox[3] for candidate in top_headings)
        y0 = max(heading_bottom + 44.0, y0 - 48.0)
    metadata_list = list(metadata_values)
    footer_tops = [meta.bbox[1] for meta in metadata_list if is_footer(meta)]
    footer_top = min(footer_tops) if footer_tops else page.rect.height - 40
    y1 = footer_top - 10
    if x1 - x0 < 80 or y1 - y0 < 30:
        return None

    # Untranslated leftover blocks keep their original position on the template, so
    # they are obstacles: the flow frame must never cover them or the reflowed body
    # strikes through their text.
    candidate_numbers = {candidate.meta.number for candidate in flow_candidates}
    candidate_numbers.update(candidate.meta.number for candidate in top_headings)
    candidate_numbers.update(candidate.meta.number for candidate in fixed_candidates)
    span = y1 - y0
    for meta in metadata_list:
        if meta.number in candidate_numbers or is_footer(meta):
            continue
        ob_y0, ob_y1 = meta.bbox[1], meta.bbox[3]
        if ob_y1 <= y0 or ob_y0 >= y1:
            continue
        if horizontal_overlap((x0, y0, x1, y1), meta.bbox) < 0.05:
            continue
        if ob_y0 >= y0 + span * 0.6:
            # Bottom-zone leftover: stop the flow above it.
            y1 = min(y1, ob_y0 - 6)
        else:
            # Mid-page leftover: reflow cannot avoid it safely.
            return None
    if y1 - y0 < 30:
        return None

    flow_rect = assets_rect(page, (x0, y0, x1, y1))
    for block in page.get_text("dict").get("blocks", []):
        if block.get("type") == 0 or not block.get("bbox"):
            continue
        if flow_rect.intersects(assets_rect(page, tuple(block["bbox"]))):
            return None

    continuation_top = max(54.0, page.rect.height * 0.085)
    continuation_bottom = page.rect.height - 52.0
    return ReflowPagePlan(
        flow_candidates=sorted(flow_candidates, key=lambda candidate: candidate.segment.order),
        top_headings=sorted(top_headings, key=lambda candidate: candidate.segment.order),
        fixed_candidates=fixed_candidates,
        first_frames=[tuple(flow_rect)],
        continuation_frames=[(x0, continuation_top, x1, continuation_bottom)],
    )


def assets_rect(page, bbox):
    return page.rect.__class__(bbox)


def is_top_heading(page, candidate: RenderCandidate) -> bool:
    if candidate.style != "heading" or candidate.meta.bbox[1] > page.rect.height * 0.35:
        return False
    source = " ".join(candidate.segment.text.split())
    sizes = [line.font_size for line in candidate.meta.lines]
    has_size_hierarchy = len(sizes) >= 2 and max(sizes) - min(sizes) >= 2.0
    return has_size_hierarchy or bool(re.match(r"(?i)^(chapter|part|appendix)\b", source))


def prepare_reflow_template_page(
    page,
    plan: ReflowPagePlan,
    assets: PdfFontAssets,
    findings: list[QaFinding],
) -> None:
    fitz = assets.fitz
    plan_candidates(page, plan.fixed_candidates, assets, findings)
    planned_fixed = [candidate for candidate in plan.fixed_candidates if candidate.fit_size is not None]
    for candidate in plan.flow_candidates + plan.top_headings + planned_fixed:
        page.add_redact_annot(fitz.Rect(candidate.segment.bbox), fill=(1, 1, 1))
    page.apply_redactions(
        images=getattr(fitz, "PDF_REDACT_IMAGE_NONE", 0),
        graphics=getattr(fitz, "PDF_REDACT_LINE_ART_NONE", 0),
    )
    for candidate in plan.top_headings:
        if not render_heading_block(page, candidate, assets, dry_run=False):
            findings.append(
                QaFinding(
                    severity="warning",
                    kind="heading_layout_failed",
                    page=candidate.segment.page,
                    bbox=candidate.segment.bbox,
                    message="Translated chapter heading could not preserve the source hierarchy.",
                    action="Review this heading manually.",
                )
            )
    for candidate in planned_fixed:
        if not render_candidate(page, candidate, assets, findings):
            findings.append(
                QaFinding(
                    severity="warning",
                    kind="layout_insert_failed",
                    page=candidate.segment.page,
                    bbox=candidate.segment.bbox,
                    message="A fixed-position block could not be inserted during PDF reflow.",
                    action="Review this block manually.",
                )
            )


def flush_reflow_sequence(
    prepared_pages: list[PreparedReflowPage],
    output,
    page_map: list[dict],
    assets: PdfFontAssets,
) -> None:
    if not prepared_pages:
        return
    layer = None
    sequence_map: list[dict] = []
    try:
        layer = render_flow_sequence(prepared_pages, assets)
        for layer_index, prepared in enumerate(prepared_pages):
            template_page = prepared.template[0]
            output_page = output.new_page(
                width=template_page.rect.width,
                height=template_page.rect.height,
            )
            output_page.draw_rect(output_page.rect, color=None, fill=(1, 1, 1), overlay=False)
            output_page.show_pdf_page(output_page.rect, prepared.template, 0, overlay=True)
            output_page.show_pdf_page(output_page.rect, layer, layer_index, overlay=True)
            mapping = {
                "source_page": prepared.source_page,
                "output_start": output.page_count,
                "output_end": output.page_count,
                "mode": "reflow",
            }
            page_map.append(mapping)
            sequence_map.append(mapping)

        last = prepared_pages[-1]
        for layer_index in range(len(prepared_pages), layer.page_count):
            template_page = last.template[0]
            continuation = output.new_page(
                width=template_page.rect.width,
                height=template_page.rect.height,
            )
            continuation.draw_rect(
                continuation.rect,
                color=None,
                fill=(1, 1, 1),
                overlay=False,
            )
            continuation.show_pdf_page(continuation.rect, layer, layer_index, overlay=True)
            continuation_index = layer_index - len(prepared_pages) + 1
            draw_continuation_chrome(
                continuation,
                last.source_page,
                continuation_index,
                output.page_count,
                last.plan.continuation_frames[0],
                assets,
            )
        if sequence_map:
            sequence_map[-1]["output_end"] = output.page_count
            if output.page_count > sequence_map[-1]["output_start"]:
                sequence_map[-1]["mode"] = "reflow+continuation"
    finally:
        if layer is not None:
            layer.close()
        for prepared in prepared_pages:
            prepared.template.close()
        prepared_pages.clear()


def copy_reflow_navigation(source, output, page_map: list[dict]) -> dict:
    fitz = _fitz()
    source_to_output = {
        int(mapping["source_page"]) - 1: int(mapping["output_start"]) - 1
        for mapping in page_map
    }
    source_modes = {
        int(mapping["source_page"]) - 1: str(mapping.get("mode", ""))
        for mapping in page_map
    }
    toc = source.get_toc(simple=True)
    remapped_toc: list[list] = []
    for level, title, source_page in toc:
        target_page = source_page
        if source_page > 0:
            target_page = source_to_output.get(source_page - 1, source_page - 1) + 1
        remapped_toc.append([level, title, target_page])
    if remapped_toc:
        output.set_toc(remapped_toc)

    links_copied = 0
    for source_page_index, output_page_index in source_to_output.items():
        if not source_modes.get(source_page_index, "").startswith("reflow"):
            continue
        for link in source[source_page_index].get_links():
            kind = link.get("kind")
            payload = {"kind": kind, "from": link.get("from")}
            if kind == fitz.LINK_GOTO:
                target = link.get("page", -1)
                if target < 0:
                    continue
                payload["page"] = source_to_output.get(target, target)
                if link.get("to") is not None:
                    payload["to"] = link["to"]
                if link.get("zoom") is not None:
                    payload["zoom"] = link["zoom"]
            elif kind == fitz.LINK_URI and link.get("uri"):
                payload["uri"] = link["uri"]
            elif kind == fitz.LINK_LAUNCH and link.get("file"):
                payload["file"] = link["file"]
            else:
                continue
            output[output_page_index].insert_link(payload)
            links_copied += 1
    return {
        "status": "preserved",
        "bookmarks": len(remapped_toc),
        "links_copied": links_copied,
    }


def render_flow_sequence(
    prepared_pages: list[PreparedReflowPage],
    assets: PdfFontAssets,
):
    fitz = assets.fitz
    candidates = [
        candidate
        for prepared in prepared_pages
        for candidate in prepared.plan.flow_candidates
    ]
    html = flow_story_html(candidates)
    body_sizes = [
        candidate.base_size
        for candidate in candidates
        if candidate.style in {"body", "bullet_list"}
    ]
    profile_sizes = [prepared.profile.body_size for prepared in prepared_pages]
    body_size = float(median(body_sizes or profile_sizes))
    line_heights = [candidate.meta.line_height for candidate in candidates]
    line_height = min(1.3, max(1.08, float(median(line_heights)) if line_heights else 1.18))
    heading_size = max(body_size * 1.35, 12.0)
    code_size = max(6.5, body_size * 0.85)
    caption_size = max(6.5, body_size * 0.8)
    css = (
        f"{assets.css}\n"
        "body { margin:0; padding:0; }\n"
        f"p {{ margin:0 0 4.2pt 0; padding:0; font-family:{assets.body_family}; "
        f"font-size:{body_size:.3f}pt; line-height:{line_height:.3f}; color:#000000; "
        "text-align:left; }\n"
        f"h2 {{ margin:7pt 0 4pt 0; padding:0; font-family:{assets.narrow_family}; "
        f"font-size:{heading_size:.3f}pt; line-height:1.1; font-weight:bold; color:#000000; }}\n"
        "p.bullet { margin-left:13pt; text-indent:-10pt; text-align:left; }\n"
        f"p.code {{ margin:1pt 0 1pt 14pt; font-family:{assets.mono_family}; "
        f"font-size:{code_size:.3f}pt; line-height:1.25; }}\n"
        f"p.caption {{ margin:5pt 0 5pt 0; font-size:{caption_size:.3f}pt; line-height:1.2; }}\n"
        "span.marker { font-family:sans-serif; }\n"
    )
    buffer = io.BytesIO()
    writer = fitz.DocumentWriter(buffer)
    story = fitz.Story(html=html, user_css=css, archive=assets.archive)
    more = 1
    try:
        for prepared in prepared_pages:
            page_rect = prepared.template[0].rect
            device = writer.begin_page(page_rect)
            made_progress = False
            if more:
                for frame in prepared.plan.first_frames:
                    more, filled = story.place(frame)
                    story.draw(device)
                    made_progress = made_progress or not fitz.Rect(filled).is_empty
                    if not more:
                        break
            writer.end_page()
            if more and not made_progress:
                raise ProcessorError("Reflow could not place the next text fragment in the available frame.")

        continuation_count = 0
        last = prepared_pages[-1]
        while more:
            if continuation_count >= 12:
                raise ProcessorError("Reflow exceeded 12 continuation pages for one page sequence.")
            page_rect = last.template[0].rect
            device = writer.begin_page(page_rect)
            made_progress = False
            for frame in last.plan.continuation_frames:
                more, filled = story.place(frame)
                story.draw(device)
                made_progress = made_progress or not fitz.Rect(filled).is_empty
                if not more:
                    break
            writer.end_page()
            if more and not made_progress:
                raise ProcessorError("Reflow could not place continuation text in the available frame.")
            continuation_count += 1
    finally:
        writer.close()
    return fitz.open("pdf", buffer.getvalue())


def flow_story_html(candidates: list[RenderCandidate]) -> str:
    parts = ["<body>"]
    pending_marker = ""
    for candidate in candidates:
        text = printable_text(candidate.translated, multiline=candidate.style == "code")
        if not text:
            continue
        if candidate.style != "code" and is_callout_marker(text):
            # Tiny circled-digit blocks belong to the paragraph that follows them;
            # emitting them standalone leaves orphaned markers on the page.
            pending_marker = text
            continue
        lead = ""
        if pending_marker:
            lead = f'<span class="marker">{text_to_html(pending_marker)}</span> '
            pending_marker = ""
        if candidate.style == "heading":
            parts.append(f"<h2>{lead}{text_to_html(text)}</h2>")
        elif candidate.style == "bullet_list":
            marker, body = split_bullet(text)
            marker = marker or "\u2022"
            parts.append(
                f'<p class="bullet">{lead}<span class="marker">{text_to_html(marker)}</span> '
                f"{text_to_html(body)}</p>"
            )
        elif candidate.style == "code":
            for line in text.split("\n"):
                line_html = text_to_html(line) if line.strip() else "&nbsp;"
                parts.append(f'<p class="code">{lead}{line_html}</p>')
                lead = ""
        elif candidate.style == "caption":
            parts.append(f'<p class="caption">{lead}{text_to_html(text)}</p>')
        else:
            parts.append(f"<p>{lead}{text_to_html(text)}</p>")
    if pending_marker:
        parts.append(f'<p><span class="marker">{text_to_html(pending_marker)}</span></p>')
    parts.append("</body>")
    return "".join(parts)


def is_callout_marker(text: str) -> bool:
    """Detect enclosed-digit callout markers (\u2460-\u24ff, \u2776-\u2793) used by code annotations."""
    stripped = text.strip()
    if not stripped or len(stripped) > 3:
        return False
    return all("\u2460" <= ch <= "\u24ff" or "\u2776" <= ch <= "\u2793" for ch in stripped)


def draw_continuation_chrome(
    page,
    source_page: int,
    continuation_index: int,
    output_page: int,
    frame: tuple[float, float, float, float],
    assets: PdfFontAssets,
) -> None:
    fitz = assets.fitz
    rect = fitz.Rect(frame)
    rule_color = (0.45, 0.45, 0.45)
    page.draw_line((rect.x0, rect.y0 - 11), (rect.x1, rect.y0 - 11), color=rule_color, width=0.5)
    insert_html_text(
        page,
        fitz.Rect(rect.x0, max(8, rect.y0 - 30), rect.x1, rect.y0 - 13),
        f"Continuaci\u00f3n de la p\u00e1gina original {source_page} ({continuation_index})",
        family=assets.sans_family,
        size=8.0,
        color="#555555",
        line_height=1.0,
        assets=assets,
    )
    page.draw_line(
        (rect.x0, page.rect.height - 38),
        (rect.x1, page.rect.height - 38),
        color=rule_color,
        width=0.5,
    )
    insert_html_text(
        page,
        fitz.Rect(rect.x0, page.rect.height - 35, rect.x1, page.rect.height - 18),
        str(output_page),
        family=assets.sans_family,
        size=7.5,
        color="#333333",
        line_height=1.0,
        assets=assets,
        align="right",
    )


def page_block_metadata(page) -> dict[int, PdfBlockMeta]:
    blocks: dict[int, PdfBlockMeta] = {}
    page_dict = page.get_text("dict", sort=True)
    for fallback_no, block in enumerate(page_dict.get("blocks", [])):
        if block.get("type") != 0:
            continue
        block_no = int(block.get("number", fallback_no))
        lines: list[PdfLineMeta] = []
        sizes: list[float] = []
        colors: list[int] = []
        for line in block.get("lines", []):
            spans: list[PdfSpanMeta] = []
            for span in line.get("spans", []):
                text = span.get("text", "")
                if not text:
                    continue
                bbox = tuple(float(v) for v in span.get("bbox", line.get("bbox", block.get("bbox"))))
                size = float(span.get("size", 10.0))
                color = int(span.get("color", 0))
                spans.append(
                    PdfSpanMeta(
                        text=text,
                        bbox=bbox,
                        size=size,
                        font=str(span.get("font", "")),
                        color=color,
                    )
                )
                if text.strip():
                    sizes.extend([size] * max(1, min(len(text.strip()), 40)))
                    colors.append(color)
            if not spans:
                continue
            line_text = "".join(span.text for span in spans)
            lines.append(
                PdfLineMeta(
                    text=line_text,
                    bbox=tuple(float(v) for v in line.get("bbox", block.get("bbox"))),
                    spans=spans,
                )
            )
        if not lines:
            continue
        bbox = tuple(float(v) for v in block.get("bbox"))
        block_text = normalize_pdf_text("\n".join(line.text for line in lines), bbox)
        line_height = estimate_line_height(lines)
        blocks[block_no] = PdfBlockMeta(
            number=block_no,
            bbox=bbox,
            text=block_text,
            lines=lines,
            font_size=float(median(sizes)) if sizes else 10.0,
            line_height=line_height,
            color=colors[0] if colors else 0,
            page_width=float(page.rect.width),
            page_height=float(page.rect.height),
        )
    return blocks


def fallback_block_meta(segment: Segment, page_rect) -> PdfBlockMeta:
    assert segment.bbox is not None
    line_count = max(1, segment.text.count("\n") + 1)
    rect_height = segment.bbox[3] - segment.bbox[1]
    size = min(11.0, max(7.0, rect_height / (line_count * 1.2)))
    line = PdfLineMeta(text=segment.text, bbox=segment.bbox, spans=[])
    return PdfBlockMeta(
        number=segment_block_number(segment) or 0,
        bbox=segment.bbox,
        text=segment.text,
        lines=[line],
        font_size=size,
        line_height=1.18,
        color=0,
        page_width=float(page_rect.width),
        page_height=float(page_rect.height),
    )


def metadata_for_segment(segment: Segment, metadata: dict[int, PdfBlockMeta], page_rect) -> PdfBlockMeta:
    block_no = segment_block_number(segment)
    meta = metadata_for_block_bbox(block_no, segment.bbox, metadata)
    if meta is not None:
        return meta

    if segment.bbox is not None:
        closest = closest_metadata_by_bbox(segment.bbox, metadata.values())
        if closest and bbox_matches_segment(closest.bbox, segment.bbox, tolerance=6.0):
            return closest
    return fallback_block_meta(segment, page_rect)


def metadata_for_block_bbox(
    block_no: int | None,
    bbox: tuple[float, float, float, float] | None,
    metadata: dict[int, PdfBlockMeta],
) -> PdfBlockMeta | None:
    if block_no is None:
        return None
    meta = metadata.get(block_no)
    if meta and bbox_matches_segment(meta.bbox, bbox):
        return meta
    # PyMuPDF can number get_text("blocks") and get_text("dict") differently
    # on some PDFs. DDIA has pages where one stream is zero-based and the
    # richer dict metadata is one-based, so verify by bbox before trusting ids.
    for nearby in (block_no + 1, block_no - 1):
        meta = metadata.get(nearby)
        if meta and bbox_matches_segment(meta.bbox, bbox):
            return meta
    return None


def closest_metadata_by_bbox(
    bbox: tuple[float, float, float, float],
    metas,
) -> PdfBlockMeta | None:
    best: PdfBlockMeta | None = None
    best_distance: float | None = None
    for meta in metas:
        distance = bbox_distance(meta.bbox, bbox)
        if best_distance is None or distance < best_distance:
            best = meta
            best_distance = distance
    return best


def bbox_matches_segment(
    meta_bbox: tuple[float, float, float, float],
    segment_bbox: tuple[float, float, float, float] | None,
    tolerance: float = 2.0,
) -> bool:
    if segment_bbox is None:
        return False
    return max(abs(a - b) for a, b in zip(meta_bbox, segment_bbox)) <= tolerance


def bbox_distance(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    return sum(abs(left - right) for left, right in zip(a, b))


def style_profile_for_blocks(blocks) -> PdfStyleProfile:
    body_sizes: list[float] = []
    toc_sizes: list[float] = []
    caption_sizes: list[float] = []
    for meta in blocks:
        text = meta.text.strip()
        if not text:
            continue
        if is_probable_toc(meta, text, 1):
            toc_sizes.append(meta.font_size)
        elif 7.5 <= meta.font_size <= 12.8 and not is_footer(meta):
            body_sizes.append(meta.font_size)
        elif 5.5 <= meta.font_size < 9.0:
            caption_sizes.append(meta.font_size)
    body = float(median(body_sizes)) if body_sizes else 10.5
    toc = float(median(toc_sizes)) if toc_sizes else body
    caption = float(median(caption_sizes)) if caption_sizes else max(7.0, body - 2.0)
    return PdfStyleProfile(body_size=round(body, 2), toc_size=round(toc, 2), caption_size=round(caption, 2))


def estimate_line_height(lines: list[PdfLineMeta]) -> float:
    if len(lines) < 2:
        return 1.16
    ratios: list[float] = []
    previous_y = lines[0].bbox[1]
    for line in lines[1:]:
        size = max(1.0, line.font_size)
        ratios.append((line.bbox[1] - previous_y) / size)
        previous_y = line.bbox[1]
    if not ratios:
        return 1.16
    return min(1.35, max(1.02, float(median(ratios))))


def classify_block(
    meta: PdfBlockMeta | None,
    source_text: str,
    page_number: int,
    profile: PdfStyleProfile,
) -> str:
    text = source_text.strip()
    if not text:
        return "body"
    if meta and is_footer(meta):
        return "footer"
    if meta and is_probable_toc(meta, text, page_number):
        return "toc"
    if meta and is_code_block(meta):
        return "code"
    if starts_with_bullet(text):
        return "bullet_list"
    if meta and is_bold_standalone_heading(meta, text, profile):
        return "heading"
    if meta and meta.font_size >= max(profile.body_size * 1.55, profile.body_size + 4):
        return "heading"
    if meta and meta.font_size <= profile.body_size - 1.4:
        return "caption"
    return "body"


def is_footer(meta: PdfBlockMeta) -> bool:
    y0 = meta.bbox[1]
    height = meta.bbox[3] - meta.bbox[1]
    return y0 > meta.page_height * 0.88 and height < 24


def is_code_block(meta: PdfBlockMeta) -> bool:
    mono_chars = 0
    total_chars = 0
    for line in meta.lines:
        for span in line.spans:
            count = len(span.text.strip())
            if not count:
                continue
            total_chars += count
            if is_monospace_font(span.font):
                mono_chars += count
    return total_chars > 0 and mono_chars / total_chars >= 0.6


def is_bold_standalone_heading(meta: PdfBlockMeta, text: str, profile: PdfStyleProfile) -> bool:
    stripped = " ".join(text.split())
    if not stripped or len(stripped) > 90:
        return False
    if stripped.endswith((".", ",", ";", ":")):
        return False
    if len(meta.lines) > 2:
        return False
    if meta.font_size < profile.body_size - 0.8:
        return False
    alpha_count = sum(1 for ch in stripped if ch.isalpha())
    if alpha_count < 4:
        return False
    bold_chars = 0
    total_chars = 0
    for line in meta.lines:
        for span in line.spans:
            span_text = span.text.strip()
            if not span_text:
                continue
            count = sum(1 for ch in span_text if ch.isalpha())
            total_chars += count
            if "bold" in span.font.lower():
                bold_chars += count
    return total_chars > 0 and bold_chars / total_chars >= 0.65


def is_probable_toc(meta: PdfBlockMeta, text: str, page_number: int) -> bool:
    if page_number > 40:
        return False
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    if any(has_dot_leader(line) for line in lines):
        return True
    if len(lines) >= 2:
        endings = sum(1 for line in lines if trailing_page_number(line))
        return endings / len(lines) >= 0.75
    return False


def base_font_size(style: str, meta: PdfBlockMeta, profile: PdfStyleProfile) -> float:
    if style == "heading":
        return max(meta.font_size, profile.body_size)
    if style == "toc":
        return max(8.0, min(12.0, meta.font_size or profile.toc_size))
    if style == "caption":
        return max(6.5, min(profile.caption_size, meta.font_size))
    if style == "footer":
        return max(6.5, min(meta.font_size, profile.body_size))
    if style == "bullet_list":
        return max(8.0, min(profile.body_size, meta.font_size))
    return max(8.0, min(profile.body_size, meta.font_size if meta.font_size < 14 else profile.body_size))


def minimum_font_size(style: str, base_size: float) -> float:
    if style == "heading":
        floor = 11.0 if base_size >= 14.0 else 8.0
        return min(base_size, max(floor, base_size * 0.72))
    if style == "footer":
        return max(5.5, base_size * 0.72)
    if style == "caption":
        return max(5.8, base_size * 0.78)
    if style == "bullet_list":
        return max(7.4, base_size * 0.72)
    if style == "toc":
        return max(7.2, base_size * 0.78)
    return max(7.6, base_size * 0.78)


def plan_candidates(
    page,
    candidates: list[RenderCandidate],
    assets: PdfFontAssets,
    findings: list[QaFinding],
) -> None:
    by_group: dict[tuple[int, str, float], list[RenderCandidate]] = defaultdict(list)
    for candidate in candidates:
        candidate.fit_size = choose_candidate_size(page, candidate, assets)
        if candidate.fit_size is None:
            findings.append(
                QaFinding(
                    severity="warning",
                    kind="layout_overflow",
                    page=candidate.segment.page,
                    bbox=candidate.segment.bbox,
                    message="Translated text did not fit consistently inside the original PDF text box.",
                    action="Original text was left untouched for this block; review manually.",
                )
            )
            continue
        by_group[candidate.group_key].append(candidate)

    for group in by_group.values():
        if not group:
            continue
        group_size = min(candidate.fit_size or candidate.base_size for candidate in group)
        for candidate in group:
            candidate.fit_size = group_size


def choose_candidate_size(page, candidate: RenderCandidate, assets: PdfFontAssets) -> float | None:
    for size in font_size_steps(candidate.base_size, candidate.min_size):
        if candidate_fits(page, candidate, assets, size):
            return size
    return None


def candidate_fits(page, candidate: RenderCandidate, assets: PdfFontAssets, size: float) -> bool:
    fitz = assets.fitz
    scratch = fitz.open()
    try:
        scratch_page = scratch.new_page(width=page.rect.width, height=page.rect.height)
        return render_candidate(scratch_page, candidate, assets, [], force_size=size, dry_run=True)
    finally:
        scratch.close()


def toc_candidate_fits(page, candidate: RenderCandidate, assets: PdfFontAssets) -> bool:
    fitz = assets.fitz
    scratch = fitz.open()
    try:
        scratch_page = scratch.new_page(width=page.rect.width, height=page.rect.height)
        return render_toc_block(scratch_page, candidate, assets, [], dry_run=True)
    finally:
        scratch.close()


def render_candidate(
    page,
    candidate: RenderCandidate,
    assets: PdfFontAssets,
    findings: list[QaFinding],
    force_size: float | None = None,
    dry_run: bool = False,
) -> bool:
    style = candidate.style
    size = force_size or candidate.fit_size or candidate.base_size
    if style == "bullet_list":
        return render_bullet_list(page, candidate, assets, size, dry_run)
    if style == "toc":
        return render_toc_block(page, candidate, assets, findings, dry_run)
    if style == "heading" and len(candidate.meta.lines) > 1:
        return render_heading_block(page, candidate, assets, dry_run)
    return render_text_block(page, candidate, assets, size, dry_run)


def render_heading_block(
    page,
    candidate: RenderCandidate,
    assets: PdfFontAssets,
    dry_run: bool,
) -> bool:
    lines = [line for line in candidate.meta.lines if line.text.strip()]
    if len(lines) < 2:
        return render_text_block(
            page,
            candidate,
            assets,
            candidate.fit_size or candidate.base_size,
            dry_run,
        )
    translated_lines = split_heading_translation([line.text for line in lines], candidate.translated)
    if not translated_lines:
        return False

    fitz = assets.fitz
    is_top = candidate.meta.bbox[1] < candidate.meta.page_height * 0.35
    align = "right" if is_top and candidate.meta.bbox[0] > candidate.meta.page_width * 0.18 else "left"
    ok = True
    for index, translated_line in enumerate(translated_lines):
        source_line = lines[min(index, len(lines) - 1)]
        rect = fitz.Rect(source_line.bbox)
        rect.x0 = min(rect.x0, candidate.fit_bbox[0])
        if index == len(translated_lines) - 1:
            rect.y1 = max(rect.y1 + 1, candidate.fit_bbox[3])
        else:
            rect.y1 += 2
        base_size = source_line.font_size
        min_size = max(8.0, base_size * 0.78)
        chosen = choose_heading_line_size(
            page,
            rect,
            translated_line,
            base_size,
            min_size,
            align,
            assets,
            candidate.meta,
        )
        if chosen is None:
            return False
        ok = ok and insert_html_text(
            page,
            rect,
            translated_line,
            family=assets.narrow_family,
            size=chosen,
            color=color_hex(candidate.meta.color),
            line_height=1.05,
            assets=assets,
            align=align,
            dry_run=dry_run,
            font_weight="bold",
        )
    return ok


def split_heading_translation(source_lines: list[str], translated: str) -> list[str]:
    normalized = printable_text(translated)
    if not normalized:
        return []
    if len(source_lines) < 2:
        return [normalized]
    chapter_match = re.match(
        r"(?i)^(cap[i\u00ed]tulo|parte|ap[e\u00e9]ndice)\s+(?:\d+|[ivxlcdm]+)\b[\s:.-]*",
        normalized,
    )
    if chapter_match:
        label = chapter_match.group(0).strip(" .:-")
        title = normalized[chapter_match.end() :].strip()
        return [label, title] if title else [label]

    words = normalized.split()
    if len(words) < 2:
        return [normalized]
    source_lengths = [max(1, len(printable_text(line))) for line in source_lines]
    total_source = sum(source_lengths)
    result: list[str] = []
    cursor = 0
    for index, source_length in enumerate(source_lengths[:-1]):
        remaining_lines = len(source_lengths) - index - 1
        target = max(1, round(len(words) * source_length / total_source))
        target = min(target, len(words) - cursor - remaining_lines)
        result.append(" ".join(words[cursor : cursor + target]))
        cursor += target
    result.append(" ".join(words[cursor:]))
    return [line for line in result if line]


def choose_heading_line_size(
    page,
    rect,
    text: str,
    base_size: float,
    min_size: float,
    align: str,
    assets: PdfFontAssets,
    meta: PdfBlockMeta,
) -> float | None:
    fitz = assets.fitz
    for size in font_size_steps(base_size, min_size):
        scratch = fitz.open()
        try:
            scratch_page = scratch.new_page(width=meta.page_width, height=meta.page_height)
            if insert_html_text(
                scratch_page,
                rect,
                text,
                family=assets.narrow_family,
                size=size,
                color=color_hex(meta.color),
                line_height=1.05,
                assets=assets,
                align=align,
                dry_run=True,
                font_weight="bold",
            ):
                return size
        finally:
            scratch.close()
    return None


def render_text_block(
    page,
    candidate: RenderCandidate,
    assets: PdfFontAssets,
    size: float,
    dry_run: bool,
) -> bool:
    rect = assets.fitz.Rect(candidate.fit_bbox)
    family = font_family_for(candidate.style, assets)
    text = printable_text(candidate.translated, multiline=candidate.style in {"footer", "caption"})
    return insert_html_text(
        page,
        rect,
        text,
        family=family,
        size=size,
        color=color_hex(candidate.meta.color),
        line_height=candidate.meta.line_height,
        assets=assets,
        align="right" if candidate.style == "footer" else "left",
        dry_run=dry_run,
    )


def render_bullet_list(
    page,
    candidate: RenderCandidate,
    assets: PdfFontAssets,
    size: float,
    dry_run: bool,
) -> bool:
    fitz = assets.fitz
    rect = fitz.Rect(candidate.fit_bbox)
    marker, body = split_bullet(candidate.translated)
    if not marker:
        marker = "\u2022"
    body_x = bullet_body_x(candidate.meta)
    marker_rect = fitz.Rect(rect.x0, rect.y0, max(rect.x0 + 10, body_x - 2), rect.y1 + 1)
    body_rect = fitz.Rect(body_x, rect.y0, rect.x1, rect.y1 + 1)
    family = font_family_for(candidate.style, assets)
    marker_ok = insert_html_text(
        page,
        marker_rect,
        marker,
        family=family,
        size=size,
        color=color_hex(candidate.meta.color),
        line_height=candidate.meta.line_height,
        assets=assets,
        dry_run=dry_run,
    )
    body_ok = insert_html_text(
        page,
        body_rect,
        printable_text(body),
        family=family,
        size=size,
        color=color_hex(candidate.meta.color),
        line_height=candidate.meta.line_height,
        assets=assets,
        dry_run=dry_run,
    )
    return marker_ok and body_ok


def render_toc_block(
    page,
    candidate: RenderCandidate,
    assets: PdfFontAssets,
    findings: list[QaFinding],
    dry_run: bool,
) -> bool:
    fitz = assets.fitz
    source_lines = [line.strip() for line in candidate.segment.text.splitlines() if line.strip()]
    translated_lines = [line.strip() for line in candidate.translated.splitlines() if line.strip()]
    meta_lines = candidate.meta.lines or [PdfLineMeta(candidate.segment.text, candidate.segment.bbox, [])]
    ok = True
    for index, source_line in enumerate(source_lines):
        translated_line = translated_lines[index] if index < len(translated_lines) else source_line
        meta_line = meta_lines[min(index, len(meta_lines) - 1)]
        source_title, source_page, source_has_leaders = split_toc_line(source_line)
        translated_title, translated_page, translated_has_leaders = split_toc_line(translated_line)
        page_label = source_page or translated_page
        title = translated_title or source_title or translated_line
        title = normalize_translation(title)
        line_rect = fitz.Rect(meta_line.bbox)
        line_size = max(minimum_font_size("toc", meta_line.font_size), min(meta_line.font_size, 12.0))
        page_width = max(18.0, len(page_label) * line_size * 0.7) if page_label else 0
        page_rect = fitz.Rect(max(line_rect.x0, candidate.meta.bbox[2] - page_width), line_rect.y0, candidate.meta.bbox[2], line_rect.y1 + 1)
        has_leaders = source_has_leaders or translated_has_leaders
        title_right = page_rect.x0 - 8
        if has_leaders:
            available_width = max(10.0, page_rect.x0 - line_rect.x0 - 10)
            estimated_title_width = max(line_size * 3, len(title) * line_size * 0.42)
            title_right = line_rect.x0 + min(estimated_title_width, max(line_size * 4, available_width * 0.72))
        title_rect = fitz.Rect(line_rect.x0, line_rect.y0, max(line_rect.x0 + 8, title_right), line_rect.y1 + 1)
        family = font_family_for("toc_heading" if source_has_leaders or translated_has_leaders else "toc", assets)
        chosen_size = choose_toc_line_size(page, title_rect, title, family, line_size, assets, candidate.meta)
        if chosen_size is None:
            ok = False
            if not dry_run:
                findings.append(
                    QaFinding(
                        severity="warning",
                        kind="layout_overflow",
                        page=candidate.segment.page,
                        bbox=tuple(line_rect),
                        message="A table-of-contents line did not fit the original text box.",
                        action="Review this table-of-contents line manually.",
                    )
                )
            continue
        title_ok = insert_html_text(
            page,
            title_rect,
            title,
            family=family,
            size=chosen_size,
            color=color_hex(candidate.meta.color),
            line_height=1.05,
            assets=assets,
            dry_run=dry_run,
        )
        leaders_ok = True
        if page_label and has_leaders:
            leader_rect = fitz.Rect(title_rect.x1 + 1, line_rect.y0, max(title_rect.x1 + 1, page_rect.x0 - 2), line_rect.y1 + 1)
            leaders = "." * max(0, int(leader_rect.width / max(2.4, chosen_size * 0.35)))
            leaders_ok = not leaders or insert_html_text(
                page,
                leader_rect,
                leaders,
                family=family,
                size=chosen_size,
                color=color_hex(candidate.meta.color),
                line_height=1.0,
                assets=assets,
                dry_run=dry_run,
            )
        page_ok = True
        if page_label:
            page_ok = insert_html_text(
                page,
                page_rect,
                page_label,
                family=family,
                size=chosen_size,
                color=color_hex(candidate.meta.color),
                line_height=1.0,
                assets=assets,
                align="right",
                dry_run=dry_run,
            )
        ok = ok and title_ok and leaders_ok and page_ok
    return ok


def choose_toc_line_size(page, rect, title: str, family: str, base_size: float, assets: PdfFontAssets, meta: PdfBlockMeta) -> float | None:
    fitz = assets.fitz
    for size in font_size_steps(base_size, minimum_font_size("toc", base_size)):
        scratch = fitz.open()
        try:
            scratch_page = scratch.new_page(width=meta.page_width, height=meta.page_height)
            if insert_html_text(
                scratch_page,
                rect,
                title,
                family=family,
                size=size,
                color=color_hex(meta.color),
                line_height=1.0,
                assets=assets,
                dry_run=True,
            ):
                return size
        finally:
            scratch.close()
    return None


def insert_html_text(
    page,
    rect,
    text: str,
    *,
    family: str,
    size: float,
    color: str,
    line_height: float,
    assets: PdfFontAssets,
    align: str = "left",
    dry_run: bool = False,
    font_weight: str = "normal",
) -> bool:
    if rect.width <= 1 or rect.height <= 1:
        return False
    escaped = text_to_html(text)
    css = (
        f"{assets.css}\n"
        "body { margin:0; padding:0; }\n"
        f"p {{ margin:0; padding:0; font-family:{family}; font-size:{size:.3f}pt; "
        f"line-height:{line_height:.3f}; color:{color}; text-align:{align}; "
        f"font-weight:{font_weight}; }}\n"
    )
    spare_height, scale = page.insert_htmlbox(
        rect,
        f"<body><p>{escaped}</p></body>",
        css=css,
        archive=assets.archive,
        scale_low=1,
        overlay=True,
    )
    return spare_height >= -0.01 and scale >= 0.999


def font_size_steps(start: float, stop: float) -> list[float]:
    values: list[float] = []
    value = round(start, 2)
    stop = round(stop, 2)
    while value >= stop:
        values.append(round(value, 2))
        value -= 0.35
    if values[-1] != stop:
        values.append(stop)
    return values


def expanded_fit_bbox(style: str, meta: PdfBlockMeta, page_blocks) -> tuple[float, float, float, float]:
    if style in {"toc", "footer"}:
        return meta.bbox
    if style == "heading":
        x0, y0, x1, y1 = meta.bbox
        right = max(x1, text_column_right(meta, page_blocks))
        next_y = next_block_y(meta, page_blocks)
        vertical_limit = min(
            next_y - 1.5 if next_y else y1 + 28.0,
            meta.page_height * 0.88,
        )
        if vertical_limit <= y1:
            return (x0, y0, right, y1)
        height = max(1.0, y1 - y0)
        return (x0, y0, right, min(vertical_limit, y1 + min(28.0, height * 1.25)))
    x0, y0, x1, y1 = meta.bbox
    next_y = next_block_y(meta, page_blocks)
    page_limit = meta.page_height * 0.88
    limit = min(next_y - 1.5 if next_y else page_limit, page_limit)
    if limit <= y1:
        return meta.bbox
    height = max(1.0, y1 - y0)
    max_extra = min(24.0, height * 0.45)
    return (x0, y0, x1, min(limit, y1 + max_extra))


def text_column_right(meta: PdfBlockMeta, page_blocks) -> float:
    rights: list[float] = []
    for other in page_blocks:
        if is_footer(other):
            continue
        if abs(other.bbox[0] - meta.bbox[0]) <= 28 or horizontal_overlap(meta.bbox, other.bbox) > 0.15:
            rights.append(other.bbox[2])
    if rights:
        return min(max(rights), meta.page_width - 36.0)
    return min(meta.page_width - 72.0, max(meta.bbox[2], meta.page_width * 0.72))


def next_block_y(meta: PdfBlockMeta, page_blocks) -> float | None:
    # A low overlap threshold: any block below with even slight horizontal overlap
    # (footnotes, separators, odd x-ranges) must stop downward expansion, otherwise
    # translated text is drawn on top of it.
    best: float | None = None
    for other in page_blocks:
        if other.number == meta.number:
            continue
        if other.bbox[1] <= meta.bbox[1]:
            continue
        if horizontal_overlap(meta.bbox, other.bbox) < 0.05:
            continue
        if best is None or other.bbox[1] < best:
            best = other.bbox[1]
    return best


def horizontal_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    left = max(a[0], b[0])
    right = min(a[2], b[2])
    overlap = max(0.0, right - left)
    width = max(1.0, min(a[2] - a[0], b[2] - b[0]))
    return overlap / width


def font_family_for(style: str, assets: PdfFontAssets) -> str:
    if style in {"heading", "toc_heading", "footer"}:
        return assets.narrow_family
    if style == "caption":
        return assets.sans_family
    if style == "code":
        return assets.mono_family
    return assets.body_family


def normalize_pdf_text(text: str, bbox: tuple[float, float, float, float] | None = None) -> str:
    lines = [" ".join(line.split()) for line in text.replace("\r", "\n").split("\n")]
    lines = [line for line in lines if line]
    if bbox and len(lines) > 1:
        height = bbox[3] - bbox[1]
        if height < 14:
            return " ".join(lines).strip()
    return "\n".join(lines).strip()


def normalize_translation(text: str, preserve_lines: bool = False) -> str:
    cleaned = text.translate(DASH_TRANSLATION).replace("\r", "\n")
    cleaned = re.sub(
        r"(?<=[a-z\u00e1\u00e9\u00ed\u00f3\u00fa\u00fc\u00f10-9][.!?])(?=[A-Z\u00c1\u00c9\u00cd\u00d3\u00da\u00dc\u00d1\u00bf\u00a1])",
        " ",
        cleaned,
    )
    if preserve_lines:
        lines = [" ".join(line.split()) for line in cleaned.split("\n")]
        return "\n".join(line for line in lines if line).strip()
    return " ".join(cleaned.split()).strip()


def printable_text(text: str, multiline: bool = False) -> str:
    if multiline:
        return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())
    return " ".join(text.split())


def preserve_footer_page_label(source: str, translated: str) -> str:
    source_text = printable_text(source)
    translated_text = printable_text(translated)
    leading = re.match(
        r"(?i)^(?P<label>\d+|[ivxlcdm]+)(?:\s*[|\u00a6]\s*|\s+)(?P<body>.+)$",
        source_text,
    )
    if leading:
        label = leading.group("label")
        body = re.sub(
            r"(?i)^(?:\d+|[ivxlcdm]+)(?:\s*[|\u00a6]\s*|\s+)",
            "",
            translated_text,
        ).strip()
        return f"{label} | {body}" if body else label
    trailing = re.match(
        r"(?i)^(?P<body>.+?)(?:\s*[|\u00a6]\s*|\s+)(?P<label>\d+|[ivxlcdm]+)$",
        source_text,
    )
    if trailing:
        label = trailing.group("label")
        body = re.sub(
            r"(?i)(?:\s*[|\u00a6]\s*|\s+)(?:\d+|[ivxlcdm]+)$",
            "",
            translated_text,
        ).strip()
        return f"{body} | {label}" if body else label
    return translated_text


def text_to_html(text: str) -> str:
    parts: list[str] = []
    for ch in text:
        if ch == "\n":
            parts.append("<br/>")
        elif ch == "&":
            parts.append("&amp;")
        elif ch == "<":
            parts.append("&lt;")
        elif ch == ">":
            parts.append("&gt;")
        elif ch == '"':
            parts.append("&quot;")
        elif ord(ch) > 127:
            parts.append(f"&#{ord(ch)};")
        else:
            parts.append(ch)
    return "".join(parts)


def should_translate(text: str) -> bool:
    if len(text.strip()) < 2:
        return False
    stripped = text.strip()
    if stripped.isdigit() or is_roman_numeral(stripped):
        return False
    if not any(ch.isalpha() for ch in text):
        return False
    return True


def is_roman_numeral(text: str) -> bool:
    return bool(re.fullmatch(r"(?i)[ivxlcdm]+", text.strip()))


def starts_with_bullet(text: str) -> bool:
    stripped = text.lstrip()
    return bool(stripped) and stripped[0] in BULLET_MARKERS


def split_bullet(text: str) -> tuple[str, str]:
    stripped = text.strip()
    if not stripped:
        return "", ""
    first = stripped[0]
    if first in BULLET_MARKERS:
        marker = "\u2022" if first in {"-", "\u2013", "\u2014"} else first
        return marker, stripped[1:].strip()
    return "", stripped


def bullet_body_x(meta: PdfBlockMeta) -> float:
    if meta.lines:
        first = meta.lines[0]
        for span in first.spans:
            if span.text.strip() and span.text.strip()[0] not in BULLET_MARKERS:
                return max(meta.bbox[0] + 8, span.bbox[0])
    return meta.bbox[0] + 12


def has_dot_leader(line: str) -> bool:
    return bool(re.search(r"(?:\.\s*){4,}", line))


def trailing_page_number(line: str) -> str:
    match = re.search(r"(?i)(\d+|[ivxlcdm]+)\s*$", line.strip())
    return match.group(1) if match else ""


def split_toc_line(line: str) -> tuple[str, str, bool]:
    stripped = " ".join(line.strip().split())
    match = re.match(r"^(?P<title>.*?)(?P<leaders>(?:\s*\.\s*){3,}|\s{2,})(?P<page>\d+|[ivxlcdm]+)$", stripped, re.I)
    if not match:
        match = re.match(r"^(?P<title>.*?)[\s.]+(?P<page>\d+|[ivxlcdm]+)$", stripped, re.I)
    if not match:
        return stripped, "", False
    title = match.group("title").strip()
    page = match.group("page").strip()
    leaders = bool(match.groupdict().get("leaders") and "." in match.group("leaders"))
    title = re.sub(r"(?:\s*\.\s*)+$", "", title).strip()
    return title, page, leaders


def segment_block_number(segment: Segment) -> int | None:
    match = re.search(r"block:(\d+)", segment.location)
    if match:
        return int(match.group(1))
    match = re.search(r"-b(\d+)$", segment.id)
    if match:
        return int(match.group(1))
    return None


def color_hex(color: int) -> str:
    return f"#{(color >> 16) & 255:02x}{(color >> 8) & 255:02x}{color & 255:02x}"


def windows_font_dir() -> Path | None:
    font_dir = Path("C:/Windows/Fonts")
    return font_dir if font_dir.exists() else None


def add_font_family(css_parts: list[str], family: str, files: list[tuple[str, str]], font_dir: Path) -> str | None:
    added = False
    for file_name, style in files:
        if (font_dir / file_name).exists():
            css_parts.append(f"@font-face {{ font-family:{family}; src:url({file_name}); {style} }}")
            added = True
    return family if added else None
