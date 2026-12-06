"""Tests for Chinese story importing (.txt UTF-8/GB18030, .docx, .epub) and ad cleaning."""

from __future__ import annotations

import zipfile
from pathlib import Path

from src.ai.importer import clean_chinese_source, load_story_file


def test_clean_chinese_source_strips_web_novel_ads_and_watermarks() -> None:
    raw = (
        "\ufeff第一章\u3000山边小村\n\n"
        "请记住本站域名 https://www.biquge.example.com\n"
        "韩立站在山坡上，望着远方的云海。\n"
        "求收藏！求推荐！求月票！\n"
        "风吹过树梢，带来阵阵凉意。\n"
        "本章完\n"
    )
    cleaned = clean_chinese_source(raw)
    assert "biquge" not in cleaned
    assert "求收藏" not in cleaned
    assert "本章完" not in cleaned
    assert "第一章 山边小村" in cleaned
    assert "韩立站在山坡上，望着远方的云海。" in cleaned
    assert "风吹过树梢，带来阵阵凉意。" in cleaned


def test_load_story_file_supports_utf8_and_gb18030_txt(tmp_path: Path) -> None:
    utf8_file = tmp_path / "ch01_utf8.txt"
    utf8_file.write_text("第一章 初入仙途\n\n王林微微一笑。", encoding="utf-8")
    assert "王林微微一笑。" in load_story_file(utf8_file)

    gb_file = tmp_path / "ch02_gb.txt"
    gb_file.write_bytes("第二章 风起云涌\n\n夜色深沉。".encode("gb18030"))
    loaded = load_story_file(gb_file)
    assert "第二章 风起云涌" in loaded
    assert "夜色深沉。" in loaded


def test_load_story_file_supports_docx_and_epub(tmp_path: Path) -> None:
    docx_path = tmp_path / "chapter.docx"
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        "<w:body>"
        "<w:p><w:r><w:t>第一段内容。</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>第二段内容。</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    with zipfile.ZipFile(docx_path, "w") as zf:
        zf.writestr("word/document.xml", doc_xml)

    docx_text = load_story_file(docx_path)
    assert "第一段内容。" in docx_text
    assert "第二段内容。" in docx_text

    epub_path = tmp_path / "novel.epub"
    container_xml = (
        '<?xml version="1.0"?>'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    opf_xml = (
        '<?xml version="1.0"?>'
        '<package xmlns="http://www.idpf.org/2007/opf">'
        '<manifest><item id="c1" href="ch1.xhtml" media-type="application/xhtml+xml"/></manifest>'
        '<spine><itemref idref="c1"/></spine>'
        "</package>"
    )
    xhtml = "<html><body><h1>第一章</h1><p>长夜漫漫，星河璀璨。</p></body></html>"
    with zipfile.ZipFile(epub_path, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("OEBPS/content.opf", opf_xml)
        zf.writestr("OEBPS/ch1.xhtml", xhtml)

    epub_text = load_story_file(epub_path)
    assert "第一章" in epub_text
    assert "长夜漫漫，星河璀璨。" in epub_text

