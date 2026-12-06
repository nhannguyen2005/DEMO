"""Import Chinese story chapters from .txt, .docx, and .epub and strip web-novel junk."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path

_TEXT_ENCODINGS: tuple[str, ...] = ("utf-8-sig", "utf-8", "gb18030", "gbk", "utf-16")

_JUNK_LINE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"https?://\S+", re.IGNORECASE),
    re.compile(r"\bwww\.[a-z0-9\-]+\.[a-z]{2,}\S*", re.IGNORECASE),
    re.compile(r"(?:笔趣阁|起点中文网|纵横中文网|晋江文学城|飞卢小说|顶点小说|全本小说网)"),
    re.compile(r"(?:求收藏|求推荐|求月票|求订阅|求打赏|求鲜花|求评价票|本章完|未完待续|请记住本站域名)"),
    re.compile(r"(?:PS|P\.S|作者有话说|小提示)[:：].*$", re.IGNORECASE),
)

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


class _HtmlTextExtractor(HTMLParser):
    """Minimal stdlib HTML-to-paragraph extractor for EPUB XHTML chapters."""

    _BLOCK_TAGS = frozenset({"p", "div", "br", "h1", "h2", "h3", "h4", "h5", "h6", "li"})

    def __init__(self) -> None:
        super().__init__()
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "head"}:
            self._skip_depth += 1
        elif lower == "br" and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        lower = tag.lower()
        if lower in {"script", "style", "head"}:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif lower in self._BLOCK_TAGS and self._skip_depth == 0:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0 and data:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def clean_chinese_source(text: str) -> str:
    """Remove common Chinese web-novel site ads, watermarks, and irregular whitespace."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _ZERO_WIDTH_RE.sub("", normalized)
    normalized = normalized.replace("\u3000", " ")

    cleaned_lines: list[str] = []
    for raw_line in normalized.split("\n"):
        line = raw_line.strip()
        if not line:
            cleaned_lines.append("")
            continue
        if any(pattern.search(line) for pattern in _JUNK_LINE_PATTERNS):
            # Drop short ad/watermark lines completely; strip only the matched junk on longer lines.
            if len(line) <= 60:
                continue
            for pattern in _JUNK_LINE_PATTERNS:
                line = pattern.sub("", line).strip()
            if not line:
                continue
        cleaned_lines.append(line)

    joined = "\n".join(cleaned_lines).strip()
    return _MULTI_BLANK_RE.sub("\n\n", joined)


def _read_txt(path: Path) -> str:
    raw_bytes = path.read_bytes()
    for enc in _TEXT_ENCODINGS:
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _read_docx(path: Path) -> str:
    with zipfile.ZipFile(path, "r") as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for para in root.findall(".//w:p", ns):
        runs = [node.text or "" for node in para.findall(".//w:t", ns)]
        line = "".join(runs).strip()
        if line:
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _read_epub(path: Path) -> str:
    with zipfile.ZipFile(path, "r") as zf:
        container_xml = ET.fromstring(zf.read("META-INF/container.xml"))
        rootfile_path = ""
        for elem in container_xml.iter():
            if elem.tag.endswith("rootfile") and "full-path" in elem.attrib:
                rootfile_path = elem.attrib["full-path"]
                break
        if not rootfile_path:
            raise ValueError(f"Invalid EPUB (missing rootfile): {path}")

        opf_root = ET.fromstring(zf.read(rootfile_path))
        opf_dir = Path(rootfile_path).parent

        manifest: dict[str, str] = {}
        spine_ids: list[str] = []
        for elem in opf_root.iter():
            tag = elem.tag.rsplit("}", 1)[-1]
            if tag == "item" and "id" in elem.attrib and "href" in elem.attrib:
                manifest[elem.attrib["id"]] = elem.attrib["href"]
            elif tag == "itemref" and "idref" in elem.attrib:
                spine_ids.append(elem.attrib["idref"])

        chapters: list[str] = []
        for item_id in spine_ids:
            href = manifest.get(item_id)
            if not href:
                continue
            member = (opf_dir / href).as_posix() if str(opf_dir) != "." else href
            if member not in zf.namelist():
                continue
            html_content = zf.read(member).decode("utf-8", errors="replace")
            parser = _HtmlTextExtractor()
            parser.feed(html_content)
            text = parser.get_text()
            if text:
                chapters.append(text)
        return "\n\n".join(chapters)


def load_story_file(path: Path, *, clean: bool = True) -> str:
    """Load story text from .txt, .docx, or .epub with automatic encoding handling."""
    if not path.is_file():
        raise FileNotFoundError(f"Story file not found: {path}")
    suffix = path.suffix.lower()
    if suffix in {".txt", ".md"}:
        content = _read_txt(path)
    elif suffix == ".docx":
        content = _read_docx(path)
    elif suffix == ".epub":
        content = _read_epub(path)
    else:
        raise ValueError(f"Unsupported story file extension: {suffix} (expected .txt, .docx, .epub)")
    return clean_chinese_source(content) if clean else content

