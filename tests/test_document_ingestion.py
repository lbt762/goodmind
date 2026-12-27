from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import ingest
from src.agents import url_verify
from src.document_chunks import CHUNK_SIZE, chunk_web_items, split_document
from src.document_fingerprints import FingerprintIndex, document_fingerprint
from src.document_html import extract_html_document
from src.document_pdf import extract_pdf_document
from src.document_text import clean_document_text
from src.memory import ChromaMemory
from src.rag_enhance import summarize_rag_items


def _pdf_page(
    writer: PdfWriter, labels: list[tuple[int, int, str]], lines: str = "", *, raster: bool = False,
) -> None:
    page = writer.add_blank_page(600, 800)
    key = NameObject
    page[key("/Resources")] = DictionaryObject({
        key("/Font"): DictionaryObject({
            key("/F1"): DictionaryObject({
                key("/Type"): key("/Font"),
                key("/Subtype"): key("/Type1"),
                key("/BaseFont"): key("/Helvetica"),
            }),
        }),
    })
    commands = [lines] + [
        f"BT /F1 11 Tf {x} {y} Td ({text}) Tj ET" for x, y, text in labels
    ]
    if raster:
        image = DecodedStreamObject()
        image.update({
            key("/Type"): key("/XObject"), key("/Subtype"): key("/Image"),
            key("/Width"): NumberObject(2), key("/Height"): NumberObject(2),
            key("/ColorSpace"): key("/DeviceGray"), key("/BitsPerComponent"): NumberObject(8),
        })
        image.set_data(bytes((0, 255, 255, 0)))
        page["/Resources"][key("/XObject")] = DictionaryObject({key("/Img"): writer._add_object(image)})
        commands.append("q 200 0 0 150 180 410 cm /Img Do Q")
    stream = DecodedStreamObject()
    stream.set_data("\n".join(commands).encode("ascii"))
    page[key("/Contents")] = writer._add_object(stream)


def test_pdf_layout_cleanup_and_tables() -> None:
    writer = PdfWriter()
    common = [(45, 778, "Repeating journal banner"), (45, 24, "Repeated publisher footer")]
    columns = [
        (45, 640, "Left column begins"), (320, 640, "Right column begins"),
        (45, 627, "Left column inter-"), (320, 627, "Right column continues"),
        (45, 614, "national results"), (320, 614, "Right column ends"),
    ]
    ruled = "\n".join(
        [f"{x} 470 m {x} 530 l S" for x in (45, 155, 270)]
        + [f"45 {y} m 270 {y} l S" for y in (470, 490, 510, 530)]
    )
    _pdf_page(writer, common + columns + [
        (290, 22, "1"),
        (50, 515, "Measure"), (160, 515, "Value"),
        (50, 495, "Mass"), (160, 495, "5kg"),
        (50, 475, "Length"), (160, 475, "4mm"),
    ], ruled)
    _pdf_page(writer, common + [
        (290, 22, "2"), (45, 680, "Table 2 Additional readings"),
        (45, 665, "Sample"), (180, 665, "Duration"),
        (45, 652, "Control"), (180, 652, "10ms"),
        (45, 639, "Treatment"), (180, 639, "12ms"),
        (45, 585, "Figure 1 Image caption"),
    ])
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary) / "layout.pdf"
        writer.write(path)
        text = extract_pdf_document(path)
        assert text == url_verify._extract_pdf_text(path.read_bytes())
    assert "journal banner" not in text and "publisher footer" not in text
    assert all(line not in {"1", "2"} for line in text.splitlines())
    assert text.index("international results") < text.index("Right column begins")
    assert "| Mass | 5 kg |" in text and "| Length | 4 mm |" in text
    assert "| Control | 10 ms |" in text and "| Treatment | 12 ms |" in text
    assert "Figure 1 Image caption" in text


def test_pdf_ocr_receives_raster_page_and_figure(tmp_path: Path) -> None:
    writer = PdfWriter()
    _pdf_page(writer, [], raster=True)
    _pdf_page(writer, [(45, 600, "Figure 1 Native chart caption")], raster=True)
    path = tmp_path / "with-images.pdf"
    writer.write(path)

    def recognize(image: bytes, *, sparse: bool) -> str:
        assert image.startswith(b"\x89PNG\r\n\x1a\n")
        return "Axis labels 5kg" if sparse else "Scanned body 3ms"

    with (
        patch("src.document_pdf.shutil.which", return_value="tesseract"),
        patch("src.document_pdf.ocr_image", side_effect=recognize),
    ):
        text = extract_pdf_document(path)
    assert "Scanned body 3 ms" in text
    assert "[Figure OCR] Axis labels 5 kg" in text and "Native chart caption" in text


def test_normalization_preserves_meaning_and_html_structure() -> None:
    cleaned = clean_document_text(
        "Copyright © 2026 Sample\n误差５％，温度２５℃，长度5µm。\n"
        "well-\nknown inter-\nnational",
        repair_line_wrap=True,
    )
    assert cleaned == "误差5%，温度25 °C，长度5 µm。\nwell-known international"
    html = """
        <nav>Top menu</nav><main><header><h1>Trial results</h1></header>
        <div id="cookie-banner">Tracking policy</div>
        <p>Copyright 2026 Publisher</p><p>Power was 3mW.</p>
        <table><caption>Measured values</caption><tr><th>Rate</th><th>Power</th></tr>
        <tr><td>50Hz</td><td>2W</td></tr></table>
        <figure><img src="/chart.png" alt="Optical power curve"><figcaption>Measured spectrum</figcaption></figure>
        <footer>Subscribe here</footer></main>
    """
    with patch("src.document_html.ocr_image", return_value="OCR: peak at 10Hz"):
        text = extract_html_document(html, linked_images={"/chart.png": b"fixture"})
    assert "Top menu" not in text and "Tracking policy" not in text
    assert "Publisher" not in text and "Subscribe here" not in text
    assert "# Trial results" in text and "| 50 Hz | 2 W |" in text
    assert "[Figure] Measured spectrum" in text and "Optical power curve" in text
    assert "OCR: peak at 10 Hz" in text


def _document() -> str:
    return (
        "An isolated optical shutter controls beam delivery within the calibrated enclosure. "
        "The detector records the reference amplitude before the sweep starts. "
        "Measurements account for variations in alignment and the stability of the source. "
        "Using the reference channel reduces interference during repeated temperature cycles. "
        "Independent observers record deviations in their notebooks after each calibration. "
        "A separate enclosure isolates changes in the controller from the optical system. "
        "This configuration supports comparisons between experiments using a consistent baseline. "
        "The reported output was 5 mV throughout the trial."
    )


def test_fingerprints_and_local_reimport(tmp_path: Path) -> None:
    body = _document()
    near_copy = body.replace("calibrated enclosure", "calibrated chamber")
    changed_values = near_copy.replace("5 mV", "6 mV")
    index = FingerprintIndex([document_fingerprint(body)])
    assert index.contains(document_fingerprint(near_copy))
    assert not index.contains(document_fingerprint(changed_values))
    paths = [tmp_path / name for name in ("paper.txt", "copy.txt", "revision.txt")]
    for path, text in zip(paths, (body, near_copy, changed_values)):
        path.write_text(text, encoding="utf-8")
    with (
        patch("src.memory._resolve_data_dir", return_value=tmp_path / "chroma"),
        patch("src.memory._embedding_fn", side_effect=lambda docs: [[1.0, 0.0] for _ in docs]),
    ):
        memory = ChromaMemory("user")
        assert ingest.ingest_file(memory, paths[0]) == 1
        memory = ChromaMemory("user")
        assert ingest.ingest_file(memory, paths[1]) == 0
        assert ingest.ingest_file(memory, paths[2]) == 1
        assert len(memory.document_fingerprints("local")) == 2
        fingerprint = document_fingerprint(body)
        ChromaMemory("pipeline").upsert([{
            "id": "web-document", "text": body,
            "metadata": {"document_group": "web", "document_fingerprint": fingerprint},
        }])
        assert memory.document_fingerprints("web") == [fingerprint]


def test_table_chunks_keep_rows_and_headers() -> None:
    rows = [f"| Row {number} | {'x' * 90} |" for number in range(40)]
    text = "\n".join(["| Name | Value |", "| --- | --- |", *rows])
    chunks = ingest._chunk_text(text)
    assert len(chunks) > 1 and all(len(chunk["text"]) <= CHUNK_SIZE for chunk in chunks)
    assert all(chunk["text"].startswith("| Name | Value |\n| --- | --- |") for chunk in chunks)
    assert [row for chunk in chunks for row in chunk["text"].splitlines()[2:]] == rows


def test_semantic_boundary_beats_length_limit_for_local_and_web() -> None:
    optics = ("激光经过光阑进入探测器，先测暗电流，再用参考通道校准光功率。"
              "校准结束后记录入射角度，并对每次重复实验使用相同的光路参数。") * 3
    database = ("数据库事务提交后写入预写日志，由副本按顺序重放。"
                "快照用于恢复一致的数据状态，索引只更新已经提交的记录。") * 4
    body = f"# 技术说明\n\n{optics}\n\n{database}"
    calls = []

    def embed(texts):
        calls.extend(texts)
        return [[1.0, 0.0] if "激光" in text else [0.0, 1.0] for text in texts]

    assert len(body) < CHUNK_SIZE
    local = ingest._chunk_text(body, embed=embed)
    assert calls == [optics, database]
    assert [item["text"] for item in local] == [
        f"# 技术说明\n\n{optics}", f"# 技术说明\n\n{database}",
    ]
    article = {
        "id": "search-test", "text": body,
        "metadata": {
            "url": "https://example.com/technical", "title": "技术资料",
            "document_group": "web", "document_fingerprint": "fingerprint",
        },
    }
    web = chunk_web_items([article], embed)
    assert [chunk["metadata"]["chunk_index"] for chunk in web] == [0, 1]
    assert all("https://example.com/technical" in chunk["text"] for chunk in web)
    assert database not in web[0]["text"] and optics not in web[1]["text"]
    assert web[0]["metadata"]["document_fingerprint"] == "fingerprint"
    assert "document_fingerprint" not in web[1]["metadata"]


def test_prose_cap_and_structure_with_unavailable_embeddings() -> None:
    # Chinese sentences are recognized without spaces. Bare oversized strings still respect the budget.
    line = "这是没有空格的长篇中文句子。"
    text = f"# Parent\n\n## Prose\n\n{line * 130}{'甲' * 1700}\n\n## Results\n\n[Figure] 测试图注"
    chunks = split_document(text, lambda _: (_ for _ in ()).throw(RuntimeError("offline")))
    assert all(len(chunk) <= CHUNK_SIZE for chunk in chunks)
    assert all(chunk.startswith("# Parent\n## Prose\n\n") for chunk in chunks[:-1])
    assert chunks[-1] == "# Parent\n## Results\n\n[Figure] 测试图注"
    assert sum(chunk.count(line) for chunk in chunks) >= 130
    assert sum(chunk.count("甲") for chunk in chunks) >= 1700


def test_table_caption_repeats_and_markdown_code_is_atomic() -> None:
    code = "~~~yaml\n# Not an article heading\n| A | B |\n| --- | --- |\n~~~"
    rows = "\n".join(f"| row {index} | {'v' * 100} |" for index in range(22))
    text = f"# Report\n\n{code}\n\nTable 1 Measurements\n\n| Name | Value |\n| --- | --- |\n{rows}"
    chunks = split_document(text)
    assert chunks[0] == f"# Report\n\n{code}"
    assert len(chunks) > 2 and all(
        chunk.startswith("# Report\n\nTable 1 Measurements\n\n| Name | Value |") for chunk in chunks[1:]
    )


def test_web_verifier_cleans_body_and_fingerprints_before_clipping() -> None:
    sample = (
        "<nav>Navigation text</nav><main><h1>Optical experiment</h1><p>"
        + _document() * 15
        + "</p><figure><img src='/figure.png' alt='Spectrum'><img src='https://other.example/figure.png' alt='Axis'></figure>"
        + "<p>Control limit was 8mV.</p></main>"
    )

    async def verify():
        requested = []

        def handler(request):
            requested.append(str(request.url))
            if request.url.path == "/figure.png":
                return httpx.Response(200, headers={"content-type": "image/png"}, content=b"fixture")
            return httpx.Response(200, text=sample)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with (
                patch.object(url_verify, "is_safe_url", return_value=True),
                patch.object(url_verify.shutil, "which", return_value="tesseract"),
                patch("src.document_html.ocr_image", return_value="Spectrum captured"),
            ):
                result = await url_verify._check_url({
                    "title": "Optical experiment", "url": "https://article.example/paper",
                }, client)
        return result, requested

    result, requested = asyncio.run(verify())
    assert result["citable"] and "Navigation text" not in result["extracted_text"]
    assert requested == ["https://article.example/paper", "https://article.example/figure.png"]
    assert len(result["extracted_text"]) == url_verify.MAX_EXTRACT_CHARS
    assert result["document_fingerprint"] != document_fingerprint(result["extracted_text"])


def test_summary_preserves_structured_items() -> None:
    table = {"text": "| A | B |", "metadata": {"preserve_structure": True}}
    prose = {"text": "Prose"}
    with patch("src.rag_enhance.summarize_batch", new=AsyncMock(return_value=["Summary"])) as summarize:
        assert asyncio.run(summarize_rag_items([table, prose])) == [table, prose]
    summarize.assert_awaited_once_with(["Prose"])
    assert table["text"] == "| A | B |" and prose["text"] == "Summary"


def test_search_ingestion_deduplicates_different_urls() -> None:
    body = _document()
    copy = body.replace("calibrated enclosure", "calibrated chamber")
    pages = [(body, "initial"), (copy, "mirror"), (copy.replace("5 mV", "6 mV"), "revision")]
    results = [{"url": f"https://{name}.example/article", "title": "Test article"} for _, name in pages]
    verified = [
        {**result, "url_verified": True, "extracted_text": text}
        for result, (text, _) in zip(results, pages)
    ]
    with patch.object(url_verify, "_check_url", new=AsyncMock(side_effect=verified)):
        items = asyncio.run(ingest._verify_and_build_items(results, "Optical experiment"))
    assert [item["metadata"]["url"] for item in items] == [results[0]["url"], results[2]["url"]]
