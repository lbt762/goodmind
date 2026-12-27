"""Normalize document text while preserving headings, figures, and table rows."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Sequence

_FULL_WIDTH = str.maketrans({
    **{chr(c): chr(c - 0xFEE0) for c in range(0xFF10, 0xFF1A)},
    "％": "%", "＋": "+", "－": "-", "．": ".",
    "\u00a0": " ", "\u202f": " ", "\u3000": " ", "\u00ad": "",
})
_TEMPLATE_RE = re.compile(
    r"(?:©.{0,120}|copyright(?:\s*[:©]|\s+\(c\)|\s+\d{4}|\s+©).{0,120}"
    r"|all rights reserved[.!]?|版权所有[：: ]*.{0,80}|保留所有权利[。.]?"
    r"|skip to (?:main )?content|privacy policy|terms of (?:use|service)|cookie settings"
    r"|accept all cookies|reject all cookies|返回顶部|跳转到正文|隐私政策|使用条款|Cookie 设置)"
    r"\s*$",
    re.IGNORECASE,
)
_UNIT_ALIASES = {
    "℃": "°C", "℉": "°F", "° C": "°C", "° F": "°F",
    "μs": "µs", "μm": "µm", "μg": "µg", "μL": "µL",
    "㎜": "mm", "㎝": "cm", "㎞": "km", "㎎": "mg", "㎏": "kg",
    "毫秒": "ms", "微秒": "µs", "秒": "s", "毫米": "mm", "厘米": "cm",
    "千米": "km", "公里": "km", "米": "m", "毫克": "mg", "千克": "kg",
    "公斤": "kg", "克": "g", "毫升": "mL", "升": "L", "摄氏度": "°C",
}
_UNITS = set(_UNIT_ALIASES) | {
    "%", "°C", "°F", "nm", "µm", "mm", "cm", "m", "km", "m²", "cm²", "m³",
    "ns", "µs", "ms", "s", "min", "h", "µg", "mg", "g", "kg", "µL", "mL", "L",
    "Hz", "kHz", "MHz", "GHz", "Pa", "kPa", "MPa", "V", "mV", "A", "mA", "µW", "mW", "W", "kW", "MW",
    "J", "kJ", "K", "dB", "m/s", "m/s²", "km/h", "mg/L", "g/L", "kg/m³",
}
_UNIT_PATTERN = "|".join(re.escape(unit) for unit in sorted(_UNITS, key=lambda u: (-len(u), u)))
QUANTITY_RE = re.compile(
    rf"(?<![A-Za-z0-9_.])(?P<number>[+\-−]?\d+(?:[.,]\d+)*(?:[eE][+\-]?\d+)?)"
    rf"[ \t]*(?P<unit>{_UNIT_PATTERN})(?![A-Za-zµμ²³°/])"
)
TABLE_RE = re.compile(
    r"(?m)^\|[^\n]+\|\n\|[ \t:|-]+\|(?:\n\|[^\n]+\|)*"
)
_HYPHENATED_PREFIXES = {
    "cost", "cross", "dose", "high", "long", "low", "mass", "real", "self", "short",
    "state", "time", "user", "well",
}


def clean_document_text(text: str, *, repair_line_wrap: bool = False) -> str:
    """Strip standalone template lines and normalize unambiguous quantity formatting."""
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    if repair_line_wrap:
        text = re.sub(r"\u00ad[ \t]*\n[ \t]*(?=\w)", "", text)
    lines = [
        line.translate(_FULL_WIDTH).rstrip()
        for line in text.split("\n")
        if not _TEMPLATE_RE.fullmatch(line.strip())
    ]
    text = "\n".join(lines)
    if repair_line_wrap:
        words = set(re.findall(r"[A-Za-z]{2,}-[A-Za-z]{2,}", text.lower()))

        def join_wrapped_word(match: re.Match[str]) -> str:
            left, right = match.groups()
            if left.lower() in _HYPHENATED_PREFIXES or f"{left}-{right}".lower() in words:
                return f"{left}-{right}"
            return left + right

        text = re.sub(
            r"\b([A-Za-z]{2,})[-‐][ \t]*\n[ \t]*([a-z]{2,})", join_wrapped_word, text,
        )

    def normalize_quantity(match: re.Match[str]) -> str:
        number, unit = match.group("number", "unit")
        following = match.string[match.end():match.end() + 1]
        if len(unit) == 1 and "\u3400" <= unit <= "\u9fff" and "\u3400" <= following <= "\u9fff":
            if following not in "时后前内处的":
                return match[0]
        unit = _UNIT_ALIASES.get(unit, unit)
        return f"{number}{unit}" if unit == "%" else f"{number} {unit}"

    return re.sub(r"\n{3,}", "\n\n", QUANTITY_RE.sub(normalize_quantity, text)).strip()


def format_table(rows: Iterable[Sequence[str | None]]) -> str:
    """Serialize rows as a Markdown table, preserving empty cells and cell boundaries."""
    cells = [
        [" ".join((value or "").split()).replace("|", r"\|") for value in row]
        for row in rows
    ]
    cells = [row for row in cells if any(row)]
    if not cells:
        return ""
    width = max(map(len, cells))
    lines = ["| " + " | ".join(row + [""] * (width - len(row))) + " |" for row in cells]
    lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
    return "\n".join(lines)
