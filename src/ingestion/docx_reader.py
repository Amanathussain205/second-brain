"""Read Word (.docx) files with the standard library.

A .docx is a zip file whose main text is in word/document.xml. Headings become
Markdown headings, so Word files are split into sections like .md files.
"""

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree

from src.ingestion.errors import DocumentError

MAX_XML_BYTES = 50 * 1024 * 1024  # a small zip can unpack to a huge file
_OLD_WORD_OR_LOCKED = b"\xd0\xcf\x11\xe0"  # how .doc files and password-protected files start


def _name(element: ElementTree.Element) -> str:
    """Tag name without its namespace, because Word has two sets of namespaces."""
    return element.tag.rsplit("}", 1)[-1]


def _child(element: ElementTree.Element | None, name: str) -> ElementTree.Element | None:
    return next((c for c in element if _name(c) == name), None) if element is not None else None


def _value(element: ElementTree.Element | None) -> str:
    """The w:val attribute."""
    if element is None:
        return ""
    return next((v for k, v in element.attrib.items() if k.rsplit("}", 1)[-1] == "val"), "")


def _read_xml(archive: zipfile.ZipFile, name: str) -> ElementTree.Element:
    if archive.getinfo(name).file_size > MAX_XML_BYTES:
        raise DocumentError("This Word file has too much text. Split it into smaller files.")
    data = archive.read(name)
    if b"<!DOCTYPE" in data[:2000]:  # never used by Word, but used in attacks
        raise DocumentError("This Word file is damaged or isn't a real Word file.")
    return ElementTree.fromstring(data)


def _heading_levels(archive: zipfile.ZipFile) -> dict[str, int]:
    """Style id -> heading level. Ids are translated in some languages, names are not."""
    if "word/styles.xml" not in archive.namelist():
        return {}
    levels = {}
    for style in _read_xml(archive, "word/styles.xml"):
        style_id = next((v for k, v in style.attrib.items() if k.endswith("styleId")), "")
        style_name = _value(_child(style, "name")).lower()
        if style_name == "title":
            levels[style_id] = 1
        elif match := re.fullmatch(r"heading ([1-9])", style_name):
            levels[style_id] = int(match.group(1))
    return levels


def _text(element: ElementTree.Element) -> str:
    """All visible text inside an element."""
    name = _name(element)
    if name == "t":
        return element.text or ""
    if name in ("tab", "ptab"):
        return "\t"
    if name in ("br", "cr"):
        return "\n"
    if name in ("Fallback", "pPr", "rPr"):  # Fallback repeats the text of a text box
        return ""
    text = "".join(_text(child) for child in element)
    return f"\n{text}\n" if name == "txbxContent" else text


def _paragraph(paragraph: ElementTree.Element, levels: dict[str, int]) -> str:
    text = _text(paragraph).strip()
    if not text:
        return ""
    properties = _child(paragraph, "pPr")
    level = levels.get(_value(_child(properties, "pStyle")))
    if level:
        return f"{'#' * min(level, 3)} {' '.join(text.split())}"
    if _child(properties, "numPr") is not None:
        return f"- {text}"
    return re.sub(r"^#", r"\\#", text, flags=re.MULTILINE)  # not a heading in Word


def _table(table: ElementTree.Element) -> str:
    rows = []
    for row in (r for r in table if _name(r) == "tr"):
        cells = [" ".join(_cell_text(c).split()).replace("|", "/") for c in row if _name(c) == "tc"]
        if any(cells):
            rows.append(f"| {' | '.join(cells)} |")
    return "\n".join(rows)


def _cell_text(cell: ElementTree.Element) -> str:
    return " ".join(_text(part) for part in cell)


def _blocks(parent: ElementTree.Element, levels: dict[str, int]) -> list[str]:
    blocks = []
    for element in parent:
        name = _name(element)
        if name == "p":
            blocks.append(_paragraph(element, levels))
        elif name == "tbl":
            blocks.append(_table(element))
        elif name in ("sdt", "sdtContent", "ins", "customXml"):  # wrappers, e.g. a table of contents
            blocks += _blocks(element, levels)
    return [block for block in blocks if block]


def read_docx_text(path: Path) -> str:
    """The document's text as Markdown. Headers, footers, footnotes and images are left out."""
    with path.open("rb") as file:
        if file.read(4) == _OLD_WORD_OR_LOCKED:
            raise DocumentError(
                "This Word file is locked or in the old .doc format. Save it as .docx without a password."
            )
    try:
        with zipfile.ZipFile(path) as archive:
            levels = _heading_levels(archive)
            body = _child(_read_xml(archive, "word/document.xml"), "body")
    except (zipfile.BadZipFile, KeyError, ElementTree.ParseError, RuntimeError, NotImplementedError) as error:
        raise DocumentError("This Word file is damaged or isn't a real Word file.") from error

    text = "\n\n".join(_blocks(body, levels)) if body is not None else ""
    if not text.strip():
        raise DocumentError("No text was found in this Word file.")
    return text
