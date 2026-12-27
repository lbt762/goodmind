"""Position-aware PDF text, table, and raster figure extraction."""

from __future__ import annotations

import io
import logging
import re
import shutil
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Any

from src.document_ocr import ocr_image
from src.document_text import clean_document_text, format_table

logger = logging.getLogger(__name__)
_PAGE_NUMBER = re.compile(r"(?:page\s+)?[-–—]?\s*\d+\s*[-–—]?(?:\s*(?:of|/)\s*\d+)?|第\s*\d+\s*页", re.I)
_FIGURE_CAPTION = re.compile(r"^(?:(?:figure|fig\.?)\s*\d|图\s*\d)", re.I | re.M)
_TABLE_CAPTION = re.compile(r"^(?:table\s+\d|表\s*\d)", re.I)


@dataclass(frozen=True)
class _Block:
    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    structured: bool = False

    @classmethod
    def from_words(cls, words: list[dict[str, Any]]) -> _Block:
        return cls(
            " ".join(word["text"] for word in words),
            words[0]["x0"], min(word["top"] for word in words),
            max(word["x1"] for word in words), max(word["bottom"] for word in words),
        )


def _inside(box: tuple, word: dict[str, Any]) -> bool:
    x0, top, x1, bottom = box
    x = (word["x0"] + word["x1"]) / 2
    y = (word["top"] + word["bottom"]) / 2
    return x0 <= x <= x1 and top <= y <= bottom


def _word_rows(words: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    rows: list[list[dict[str, Any]]] = []
    for word in sorted(words, key=lambda w: (w["bottom"], w["x0"])):
        if not rows or word["bottom"] - rows[-1][0]["bottom"] > 3:
            rows.append([])
        rows[-1].append(word)
    return [sorted(row, key=lambda w: w["x0"]) for row in rows]


def _row_columns(row: list[dict[str, Any]], gutter: float, min_gap: float) -> tuple[list, list]:
    left = [word for word in row if word["x1"] <= gutter]
    right = [word for word in row if word["x0"] >= gutter]
    if len(left) + len(right) != len(row):
        return [], []
    if left and right and right[0]["x0"] - max(word["x1"] for word in left) < min_gap:
        return [], []
    return left, right


def _find_gutter(rows: list[list[dict[str, Any]]], page: Any) -> float | None:
    """Infer two columns only when enough lines align on each side of a central gap."""
    width = page.width
    min_gap = width * 0.035
    center = page.bbox[0] + width / 2
    choices = []
    for offset in range(-9, 10):
        gutter = center + width * offset / 100
        parts = [_row_columns(row, gutter, min_gap) for row in rows]
        min_side = min(
            sum(len(left) >= 2 for left, _ in parts),
            sum(len(right) >= 2 for _, right in parts),
        )
        paired = sum(len(left) >= 2 and len(right) >= 2 for left, right in parts)
        spanning = sum(not left and not right for left, right in parts)
        if min_side >= 3 and paired >= 2 and spanning <= max(2, len(rows) // 4):
            choices.append((paired, min_side, -spanning, -abs(offset), gutter))
    return max(choices)[-1] if choices else None


def _order_blocks(
    rows: list[list[dict[str, Any]]], structured: list[_Block], page: Any,
) -> list[_Block]:
    gutter = _find_gutter(rows, page)
    if gutter is None:
        return sorted([_Block.from_words(row) for row in rows] + structured, key=lambda b: b.top)

    left_blocks, right_blocks, spanning = [], [], []
    for row in rows:
        left, right = _row_columns(row, gutter, page.width * 0.035)
        if left:
            left_blocks.append(_Block.from_words(left))
        if right:
            right_blocks.append(_Block.from_words(right))
        if not left and not right:
            spanning.append(_Block.from_words(row))
    for block in structured:
        if block.x1 <= gutter:
            left_blocks.append(block)
        elif block.x0 >= gutter:
            right_blocks.append(block)
        else:
            spanning.append(block)

    ordered: list[_Block] = []
    band_top = float("-inf")
    for boundary in sorted(spanning, key=lambda b: b.top):
        for column in (left_blocks, right_blocks):
            ordered.extend(sorted(
                (b for b in column if band_top <= b.top < boundary.top), key=lambda b: b.top,
            ))
        ordered.append(boundary)
        band_top = boundary.top
    for column in (left_blocks, right_blocks):
        ordered.extend(sorted((b for b in column if b.top >= band_top), key=lambda b: b.top))
    return ordered


def _margin(block: _Block, page: Any) -> str:
    if block.top - page.bbox[1] < page.height * 0.10:
        return "top"
    if page.bbox[3] - block.bottom < page.height * 0.10:
        return "bottom"
    return ""


def _margin_runs(row: list[dict[str, Any]], page: Any) -> list[list[dict[str, Any]]]:
    if not _margin(_Block.from_words(row), page):
        return [row]
    runs: list[list[dict[str, Any]]] = [[]]
    for word in row:
        if runs[-1] and word["x0"] - runs[-1][-1]["x1"] > max(24, page.width * 0.05):
            runs.append([])
        runs[-1].append(word)
    return runs


def _borderless_tables(page: Any, rows: list[list[dict[str, Any]]]) -> list[_Block]:
    """Recognize consistent, numeric tables immediately below a numbered caption."""
    tables = []
    blocks = [_Block.from_words(row) for row in rows]
    for position, caption in enumerate(blocks):
        if not _TABLE_CAPTION.match(caption.text):
            continue
        aligned: list[list[_Block]] = []
        bottom = caption.bottom
        for row, block in zip(rows[position + 1:], blocks[position + 1:]):
            if block.top - bottom > 24:
                break
            cells = []
            for word in row:
                if not cells or word["x0"] - cells[-1][-1]["x1"] >= max(12, page.width * 0.025):
                    cells.append([])
                cells[-1].append(word)
            starts = [_Block.from_words(cell) for cell in cells]
            if len(starts) < 2 or (aligned and (
                len(starts) != len(aligned[0])
                or any(abs(cell.x0 - header.x0) > 12 for cell, header in zip(starts, aligned[0]))
            )):
                break
            aligned.append(starts)
            bottom = block.bottom
        if len(aligned) < 3 or sum(
            any(re.match(r"^[+\-−]?\d", cell.text) for cell in row[1:]) for row in aligned[1:]
        ) < 2:
            continue
        cells = [cell for row in aligned for cell in row]
        tables.append(_Block(
            format_table([cell.text for cell in row] for row in aligned),
            min(cell.x0 for cell in cells), min(cell.top for cell in cells),
            max(cell.x1 for cell in cells), max(cell.bottom for cell in cells), structured=True,
        ))
    return tables


def _table_blocks(page: Any, words: list[dict[str, Any]]) -> list[_Block]:
    blocks = []
    for table in page.find_tables():
        rows = table.extract()
        if len(rows) < 2 or max(map(len, rows), default=0) < 2:
            continue
        formatted = format_table(rows)
        if formatted:
            blocks.append(_Block(formatted, *table.bbox, structured=True))
    boxes = [(b.x0, b.top, b.x1, b.bottom) for b in blocks]
    outside_ruled = [word for word in words if not any(_inside(box, word) for box in boxes)]
    blocks.extend(_borderless_tables(page, _word_rows(outside_ruled)))
    return blocks


def _ocr_region(page: Any, box: tuple, *, sparse: bool) -> str:
    if not shutil.which("tesseract"):
        return ""
    width, height = box[2] - box[0], box[3] - box[1]
    if min(width, height) <= 0:
        return ""
    resolution = min(180, max(1, int(72 * 2400 / max(width, height))))
    try:
        image = page.crop(box).to_image(resolution=resolution).original
        with io.BytesIO() as output:
            image.save(output, format="PNG")
            return ocr_image(output.getvalue(), sparse=sparse)
    except Exception as exc:
        logger.debug("Could not render PDF image for OCR: %s", exc)
        return ""


def _image_blocks(page: Any, native_text: str) -> list[_Block]:
    blocks = []
    bounds = page.bbox
    seen_boxes = set()
    for image in page.images:
        box = (
            max(bounds[0], image["x0"]), max(bounds[1], image["top"]),
            min(bounds[2], image["x1"]), min(bounds[3], image["bottom"]),
        )
        if box in seen_boxes or box[2] - box[0] < 45 or box[3] - box[1] < 30:
            continue
        seen_boxes.add(box)
        recognized = " ".join(_ocr_region(page, box, sparse=True).split())
        if recognized and recognized.casefold() not in " ".join(native_text.casefold().split()):
            blocks.append(_Block(f"[Figure OCR] {recognized}", *box, structured=True))
        elif not _FIGURE_CAPTION.search(native_text) and (
            box[1] >= bounds[1] + page.height * 0.10
            and box[3] <= bounds[3] - page.height * 0.10
        ):
            blocks.append(_Block("[Figure]", *box, structured=True))
    return blocks


def _page_text(page: Any, words: list[dict[str, Any]], repeated: set[tuple[str, str]]) -> str:
    tables = _table_blocks(page, words)
    boxes = [(b.x0, b.top, b.x1, b.bottom) for b in tables]
    rows = _word_rows([word for word in words if not any(_inside(box, word) for box in boxes)])
    body_rows = []
    for row in rows:
        retained = []
        for run in _margin_runs(row, page):
            block = _Block.from_words(run)
            side = _margin(block, page)
            if (side, block.text.casefold()) in repeated or (side and _PAGE_NUMBER.fullmatch(block.text)):
                continue
            retained.extend(run)
        if retained:
            body_rows.append(retained)

    native_text = "\n".join(_Block.from_words(row).text for row in body_rows)
    if not native_text and not tables:
        return clean_document_text(_ocr_region(page, page.bbox, sparse=False), repair_line_wrap=True)

    ordered = _order_blocks(body_rows, tables + _image_blocks(page, native_text), page)
    line_heights = [block.bottom - block.top for block in ordered if not block.structured]
    gap = max(5, median(line_heights) * 0.7) if line_heights else 5
    paragraphs: list[str] = []
    previous = None
    for block in ordered:
        if (
            previous is None or previous.structured or block.structured
            or block.top < previous.top or block.top - previous.bottom > gap
            or _FIGURE_CAPTION.match(block.text)
        ):
            paragraphs.append(block.text)
        else:
            paragraphs[-1] += "\n" + block.text
        previous = block
    return clean_document_text("\n\n".join(paragraphs), repair_line_wrap=True)


def extract_pdf_document(source: Path | bytes, *, max_pages: int | None = None) -> str:
    """Extract PDF content using the same path for local files and HTTP responses."""
    import pdfplumber

    try:
        with pdfplumber.open(io.BytesIO(source) if isinstance(source, bytes) else source) as pdf:
            pages = pdf.pages[:max_pages]
            words_by_page = [page.extract_words() for page in pages]
            counts: Counter[tuple[str, str]] = Counter()
            for page, words in zip(pages, words_by_page):
                margins = {
                    (side, block.text.casefold())
                    for row in _word_rows(words)
                    for run in _margin_runs(row, page)
                    if (side := _margin(block := _Block.from_words(run), page))
                }
                counts.update(margins)
            repeated = {
                key for key, count in counts.items() if count >= max(2, (len(pages) + 1) // 2)
            }
            parts = [_page_text(page, words, repeated) for page, words in zip(pages, words_by_page)]
    except Exception as exc:
        # Preserve text extraction for PDFs with layout data pdfplumber cannot read.
        from pypdf import PdfReader

        logger.debug("Layout extraction failed, falling back to pypdf: %s", exc)
        reader = PdfReader(io.BytesIO(source) if isinstance(source, bytes) else str(source))
        parts = [
            clean_document_text(page.extract_text() or "", repair_line_wrap=True)
            for page in reader.pages[:max_pages]
        ]
    return "\n\n".join(part for part in parts if part)
