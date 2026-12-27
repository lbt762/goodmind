"""Strip webpage boilerplate and retain article tables and figure descriptions."""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Iterator

from src.document_ocr import ocr_image
from src.document_text import clean_document_text, format_table

_TEMPLATE_CLASS = re.compile(
    r"(?:^|[\s_-])(?:site[-_]?(?:header|footer|nav)|navbar|navigation|breadcrumbs?|"
    r"cookie[-_]?(?:banner|notice|consent|dialog)|related[-_]?(?:articles|posts|content)|"
    r"newsletter|sidebar|copyright|advertisement|social[-_]?share)(?:$|[\s_-])",
    re.I,
)
_TEMPLATE_ROLES = {"banner", "navigation", "contentinfo", "complementary"}
_BLOCK_TAGS = {
    "address", "article", "blockquote", "dd", "div", "dl", "dt", "h1", "h2", "h3",
    "h4", "h5", "h6", "li", "main", "ol", "p", "pre", "section", "ul",
}
_INLINE_IMAGE = re.compile(r"^data:image/(?:png|jpeg|webp);base64,(.+)$", re.I | re.S)


def _remove_boilerplate(root) -> None:
    for element in list(root.iterdescendants()):
        tag = element.tag
        if not isinstance(tag, str) or element.getparent() is None:
            continue
        role = element.get("role", "").lower()
        labels = " ".join([element.get("class", ""), element.get("id", "")])
        if (
            tag in {"nav", "footer", "script", "style", "noscript", "form", "template", "iframe"}
            or role in _TEMPLATE_ROLES
            or "hidden" in element.attrib or element.get("aria-hidden") == "true"
            or (tag == "header" and not any(a.tag in {"main", "article"} for a in element.iterancestors()))
            or _TEMPLATE_CLASS.search(labels)
        ):
            element.drop_tree()


def _content_region(source: str):
    from lxml import html

    if not source.strip():
        return None, False
    root = html.document_fromstring(source)
    _remove_boilerplate(root)
    regions = root.xpath("//main | //*[@role='main']")
    if not regions:
        regions = root.xpath("//article[not(ancestor::article)]")
    if regions:
        return max(regions, key=lambda element: len(element.text_content())), True
    return root.find("body"), False


def web_image_sources(source: str) -> list[str]:
    """Find bounded OCR candidates in the same cleaned DOM used for extraction."""
    region, _ = _content_region(source)
    if region is None:
        return []
    candidates = {}
    for element in region.xpath(".//figure//img[@src] | .//img[@src and @alt != '']"):
        location = element.get("src", "").strip()
        if location and not location.lower().startswith("data:"):
            candidates[location] = None
        if len(candidates) >= 4:
            break
    return list(candidates)


def _span(cell, name: str) -> int:
    try:
        return min(100, max(1, int(cell.get(name, "1"))))
    except ValueError:
        return 1


def _table_text(table) -> str:
    rows = table.xpath("./tr | ./thead/tr | ./tbody/tr | ./tfoot/tr")
    grid: list[dict[int, str]] = [{} for _ in rows]
    for y, row in enumerate(rows):
        x = 0
        for cell in row.xpath("./th | ./td"):
            while x in grid[y]:
                x += 1
            width = _span(cell, "colspan")
            height = _span(cell, "rowspan")
            text = " ".join(cell.itertext())
            for ry in range(y, min(y + height, len(rows))):
                for rx in range(x, x + width):
                    grid[ry].setdefault(rx, text if rx == x else "")
            x += width
    caption = " ".join(table.xpath("./caption//text()")).strip()
    if caption:
        caption = f"[Table] {caption}"
    formatted = format_table(
        [row.get(column, "") for column in range(max(row, default=-1) + 1)] for row in grid
    )
    return "\n\n".join(part for part in (caption, formatted) if part)


def _figure_text(element, linked_images: dict[str, bytes]) -> str:
    images = [element] if element.tag == "img" else element.xpath(".//img")
    caption = " ".join(element.xpath("./figcaption//text()")).strip()
    descriptions = [caption] if caption else []
    for image in images:
        alt = " ".join((image.get("alt") or image.get("aria-label") or "").split())
        if alt and alt not in descriptions:
            descriptions.append(alt)
        source = image.get("src", "").strip()
        data = linked_images.get(source)
        if len(source) <= 3_000_000 and (inline := _INLINE_IMAGE.fullmatch(source)):
            try:
                data = base64.b64decode(inline[1], validate=True)
            except (ValueError, binascii.Error):
                data = None
        if data:
            recognized = " ".join(ocr_image(data, sparse=True).split())
            if recognized and recognized not in descriptions:
                descriptions.append(recognized)
    return "[Figure] " + " — ".join(descriptions) if descriptions else ""


def _body_parts(element, linked_images: dict[str, bytes]) -> Iterator[str]:
    tag = element.tag
    if not isinstance(tag, str):
        return
    if tag in {"table", "figure", "img"}:
        text = _table_text(element) if tag == "table" else _figure_text(element, linked_images)
        if text:
            yield f"\n\n{text}\n\n"
        return
    if tag == "br":
        yield "\n"
    elif tag in _BLOCK_TAGS:
        yield "\n\n"
    if re.fullmatch(r"h[1-6]", tag):
        yield "#" * int(tag[1]) + " "
    elif tag == "li":
        yield "- "
    if element.text:
        yield re.sub(r"\s+", " ", element.text)
    for child in element:
        yield from _body_parts(child, linked_images)
        if child.tail:
            yield re.sub(r"\s+", " ", child.tail)
    if tag in _BLOCK_TAGS:
        yield "\n\n"


def extract_html_document(source: str, *, linked_images: dict[str, bytes] | None = None) -> str:
    body, explicit = _content_region(source)
    if body is None:
        return ""
    if explicit or body.xpath(".//table | .//figure | .//img[@alt != '']"):
        return clean_document_text("".join(_body_parts(body, linked_images or {})))

    import trafilatura

    extracted = trafilatura.extract(
        body, include_comments=False, output_format="markdown", include_formatting=True,
    )
    return clean_document_text(extracted or "")
