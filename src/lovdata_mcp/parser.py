from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from lxml import etree, html


@dataclass
class LawDocument:
    law_id: str
    title: str
    date: str | None
    path: str
    text: str
    metadata: dict[str, str | None]


def _normalize(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = " ".join(value.split())
    return cleaned or None


def _collect_text(node: etree._Element) -> str:
    """Flatten text nodes from the main body into readable paragraphs."""
    parts = [_normalize(part) for part in node.itertext() if part and part.strip()]
    return "\n".join(p for p in parts if p)


def _extract_metadata(doc: etree._Element) -> dict[str, str | None]:
    metadata: dict[str, str | None] = {}

    # Map the <dl> key/value pairs into a flat dict.
    dl_nodes = doc.xpath("//dl[contains(@class, 'data-document-key-info')]")
    if dl_nodes:
        dl = dl_nodes[0]
        for dt in dl.xpath(".//dt"):
            key = _normalize(dt.text_content())
            dd = dt.getnext()
            if dd is None or dd.tag.lower() != "dd":
                continue
            val = _normalize(dd.text_content())
            if key:
                slug = key.lower().replace(" ", "_")
                metadata[slug] = val

        # Legal areas are nested lists; capture a semicolon-separated string.
        legal_areas = [
            _normalize(li.text_content()) for li in dl.xpath(".//dd[contains(@class, 'legalArea')]//li")
        ]
        if legal_areas:
            metadata["legal_areas"] = "; ".join([la for la in legal_areas if la])

    # Titles and IDs
    metadata["document_id"] = metadata.get("dokumentid") or metadata.get("legacyid") or metadata.get("refid")
    metadata["title_short"] = metadata.get("tittelkort") or metadata.get("titleshort")
    metadata["title"] = metadata.get("tittel") or metadata.get("title")
    metadata["date_in_force"] = metadata.get("ikraft_fra") or metadata.get("dateinforce")
    metadata["last_updated"] = metadata.get("rettet") or metadata.get("lastupdated")

    # Canonical URL if present in the main body element.
    body = doc.xpath("//main[contains(@class, 'documentBody')]")
    if body:
        metadata["lovdata_url"] = body[0].get("data-lovdata-URL")

    return metadata


def parse_xml_file(path: Path) -> LawDocument:
    # Files are HTML-like; lxml.html handles it gracefully.
    doc = html.fromstring(path.read_bytes())
    metadata = _extract_metadata(doc)

    main_nodes = doc.xpath("//main[contains(@class, 'documentBody')]")
    target = main_nodes[0] if main_nodes else doc

    title = (
        metadata.get("title")
        or _normalize("".join(doc.xpath("string(//h1)")))
        or _normalize("".join(doc.xpath("string(//title)")))
        or path.stem
    )
    law_id = metadata.get("document_id") or path.stem
    date = metadata.get("date_in_force") or metadata.get("last_updated")

    text = _collect_text(target)

    metadata.update(
        {
            "path": str(path),
            "root_tag": doc.tag,
            "law_id": law_id,
            "title": title,
            "date": date,
        }
    )

    return LawDocument(
        law_id=law_id,
        title=title,
        date=date,
        path=str(path),
        text=text,
        metadata=metadata,
    )


def iter_documents(xml_dir: Path) -> Iterator[LawDocument]:
    for path in xml_dir.rglob("*.xml"):
        try:
            yield parse_xml_file(path)
        except Exception as exc:  # noqa: BLE001
            # Keep ingest resilient; log and skip bad files.
            print(f"Failed to parse {path}: {exc}")
            continue
