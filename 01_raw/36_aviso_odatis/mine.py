#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = ["requests>=2.31.0", "urllib3>=2.0.0"]
# ///
"""Raw metadata miner for CNES / CLS AVISO+ & ODATIS (`36_aviso_odatis`)."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LAST_ACCESS_FILE = BASE_DIR / "last_access.txt"
SOURCE_ID = "36_aviso_odatis"
SOURCE_TITLE = "CNES / CLS AVISO+ & ODATIS Ocean Altimetry and Climate Indicators"

DATACITE_API_URL = "https://api.datacite.org/dois"
DATACITE_PREFIX = "10.24400"
DATACITE_QUERY = (
    "doi:10.24400/527896/* AND NOT types.resourceTypeGeneral:ConferencePaper"
)
DATACITE_PAGE_SIZE = 25

THREDDS_ROOT_URL = "https://tds-odatis.aviso.altimetry.fr/thredds/catalog/catalog.xml"
THREDDS_BRANCHES = (
    ("L3", "L3/L3.xml"),
    ("L4", "L4/L4.xml"),
    ("L4P", "L4P/L4P.xml"),
    ("INDICATOR", "INDICATOR/INDICATOR.xml"),
)
THREDDS_SKIP = ("L2/", "L2P/", "SAR-S1-images/", "auxiliary/")
XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
XLINK_TITLE = "{http://www.w3.org/1999/xlink}title"


def build_session(max_retries: int = 3) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=max_retries,
        connect=max_retries,
        read=max_retries,
        status=max_retries,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET", "HEAD"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    ua = "Global-EO-L3-L4-Catalogue/1.0 (https://github.com/do-me/global-EO-products-L3-L4)"
    session.headers.update({"User-Agent": ua, "Accept": "*/*"})
    return session


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_last_access(endpoints: list[str], total_records: int, notes: str) -> None:
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [
        f"source_id: {SOURCE_ID}",
        f"source_title: {SOURCE_TITLE}",
        f"retrieved_at_utc: {now}",
        "http_status_summary: 200 OK",
        f"total_records_retrieved: {total_records}",
        "endpoints_queried:",
        *[f"  - {ep}" for ep in endpoints],
        f"notes: {notes}",
        "files_written:",
    ]
    for p in sorted(DATA_DIR.glob("*")):
        if p.is_file():
            lines.append(f"  - path: data/{p.name}")
            lines.append(f"    bytes: {p.stat().st_size}")
            lines.append(f"    sha256: {sha256_file(p)}")
    LAST_ACCESS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[{SOURCE_ID}] Wrote last_access.txt ({total_records} records)")


def _local_tag(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _is_dataset_scan(elem: ET.Element) -> bool:
    return any(
        _local_tag(c.tag) == "property"
        and (c.attrib.get("name") or "").strip() == "DatasetScan"
        and (c.attrib.get("value") or "").strip().lower() == "true"
        for c in elem.iter()
    )


def is_skipped_thredds_href(href: str) -> bool:
    clean = href.lstrip("/")
    return any(clean.startswith(p) or f"/{p}" in href for p in THREDDS_SKIP)


def parse_thredds_catalog(
    xml_bytes: bytes, catalog_url: str, level: str, trail: list[str]
) -> tuple[list[dict[str, Any]], list[tuple[str, list[str]]]]:
    """Parse THREDDS XML into suites and child catalogRefs, stopping at DatasetScan."""
    root = ET.fromstring(xml_bytes)
    suites: list[dict[str, Any]] = []
    next_cats: list[tuple[str, list[str]]] = []

    def add_suite(sid: str, title: str, path: list[str], url: str) -> None:
        suites.append(
            {
                "suite_id": sid,
                "level": level,
                "suite_title": title,
                "trail": path,
                "catalog_url": url.removesuffix(".xml") + ".html",
            }
        )

    def walk(elem: ET.Element, cur: list[str]) -> None:
        for ch in elem:
            tag = _local_tag(ch.tag)
            if tag == "catalogRef":
                href = (ch.attrib.get(XLINK_HREF) or "").strip()
                t = (ch.attrib.get(XLINK_TITLE) or ch.attrib.get("name") or "").strip()
                if not href or is_skipped_thredds_href(href):
                    continue
                abs_url = urllib.parse.urljoin(catalog_url, href)
                path = [*cur, t] if t else list(cur)
                if _is_dataset_scan(ch):
                    fb = Path(urllib.parse.urlparse(abs_url).path).parent.name
                    sid = (ch.attrib.get("ID") or t or fb).strip()
                    add_suite(sid, cur[-1] if cur else t, path, abs_url)
                elif href.endswith(".xml"):
                    next_cats.append((abs_url, path))
            elif tag == "dataset":
                name = (ch.attrib.get("name") or "").strip()
                upath = (ch.attrib.get("urlPath") or "").strip()
                path = [*cur, name] if name else list(cur)
                if upath:
                    sid = (ch.attrib.get("ID") or upath or name).strip()
                    add_suite(sid, cur[-1] if cur else name, path, catalog_url)
                walk(ch, path)

    walk(root, trail)
    return suites, next_cats


def harvest_datacite_dois(
    session: requests.Session,
) -> tuple[list[dict[str, Any]], int]:
    """Harvest non-conference DataCite DOIs under 10.24400/527896/* via cursor."""
    params = {
        "prefix": DATACITE_PREFIX,
        "query": DATACITE_QUERY,
        "disable-facets": "true",
        "page[size]": str(DATACITE_PAGE_SIZE),
        "page[cursor]": "1",
    }
    url: str | None = f"{DATACITE_API_URL}?{urllib.parse.urlencode(params)}"
    seen: dict[str, dict[str, Any]] = {}
    expected: int | None = None
    pages = 0

    while url:
        pages += 1
        batch: list[dict[str, Any]] | None = None
        nxt: str | None = None
        last_err: Exception | None = None
        for attempt in range(1, 5):
            try:
                resp = session.get(url, timeout=90)
                resp.raise_for_status()
                body = json.loads(resp.content.decode("utf-8"))
            except (requests.RequestException, ValueError) as exc:
                last_err = exc
                time.sleep(3.0 * attempt)
                continue
            tot = int((body.get("meta") or {}).get("total") or 0)
            cand = body.get("data") or []
            cand_nxt = (body.get("links") or {}).get("next")
            if tot <= 0:
                raise RuntimeError(f"DataCite returned empty total on page {pages}")
            expected = max(expected or 0, tot)
            rem = expected - len(seen)
            exp_len = min(DATACITE_PAGE_SIZE, rem)
            if len(cand) >= exp_len and (rem <= DATACITE_PAGE_SIZE or cand_nxt):
                batch, nxt = cand, cand_nxt
                break
            time.sleep(3.0 * attempt)
        if batch is None:
            raise RuntimeError(
                f"DataCite page {pages} failed completeness check: {last_err}"
            ) from last_err
        for item in batch:
            doi = str(item.get("id") or "").strip().lower()
            if not doi.startswith("10.24400/527896/"):
                raise RuntimeError(f"Unexpected DOI outside prefix: {doi}")
            seen[doi] = item
        url = urllib.parse.urljoin(url, nxt) if (nxt and len(seen) < expected) else None

    if expected is None or len(seen) != expected:
        raise RuntimeError(f"DataCite count mismatch: {len(seen)} != {expected}")
    return [seen[k] for k in sorted(seen)], pages


def harvest_thredds_catalog(
    session: requests.Session,
) -> tuple[list[dict[str, Any]], int]:
    """Harvest THREDDS L3/L4/L4P/INDICATOR suites without expanding DatasetScan."""
    resp = session.get(THREDDS_ROOT_URL, timeout=45)
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    avail = {
        (el.attrib.get(XLINK_HREF) or "").strip()
        for el in root.iter()
        if _local_tag(el.tag) == "catalogRef"
    }
    missing = [h for _, h in THREDDS_BRANCHES if h not in avail]
    if missing:
        raise RuntimeError(f"Expected THREDDS branches missing: {missing}")

    visited: set[str] = {THREDDS_ROOT_URL}
    suites: list[dict[str, Any]] = []
    for level, rel_href in THREDDS_BRANCHES:
        queue = deque([(urllib.parse.urljoin(THREDDS_ROOT_URL, rel_href), [level])])
        while queue:
            cat_url, trail = queue.popleft()
            if cat_url in visited:
                continue
            visited.add(cat_url)
            r = session.get(cat_url, timeout=45)
            r.raise_for_status()
            found, next_cats = parse_thredds_catalog(r.content, cat_url, level, trail)
            suites.extend(found)
            queue.extend((u, t) for u, t in next_cats if u not in visited)

    if not suites:
        raise RuntimeError("THREDDS harvest returned zero suites")
    suites.sort(key=lambda s: (s["level"], s["suite_id"].lower(), s["catalog_url"]))
    return suites, len(visited)


def main() -> None:
    session = build_session()
    dois, dc_pages = harvest_datacite_dois(session)
    suites, xml_count = harvest_thredds_catalog(session)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    dc_doc = {
        "prefix": DATACITE_PREFIX,
        "query": DATACITE_QUERY,
        "total": len(dois),
        "data": dois,
    }
    tds_doc = {
        "root_catalog": THREDDS_ROOT_URL,
        "branches": [lvl for lvl, _ in THREDDS_BRANCHES],
        "catalogs_visited": xml_count,
        "total_suites": len(suites),
        "suites": suites,
    }
    (DATA_DIR / "aviso_datacite_dois.json").write_text(
        json.dumps(dc_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (DATA_DIR / "aviso_thredds_catalog.json").write_text(
        json.dumps(tds_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    dc_ep = (
        f"{DATACITE_API_URL}?prefix={DATACITE_PREFIX}&query={DATACITE_QUERY}"
        f"&page[size]={DATACITE_PAGE_SIZE}&page[cursor]=1"
        f" ({dc_pages} pages, {len(dois)} DOIs)"
    )
    tds_ep = (
        f"{THREDDS_ROOT_URL} -> L3, L4, L4P, INDICATOR"
        f" ({xml_count} XMLs, {len(suites)} suites)"
    )
    notes = (
        f"Full harvest of CNES/AVISO+ DataCite DOIs under 10.24400/527896/* "
        f"excluding ConferencePaper ({len(dois)} DOIs) and AVISO+ ODATIS THREDDS "
        f"L3/L4/L4P/INDICATOR ({len(suites)} leaf suites; DatasetScan stopped at "
        f"suite level; L2, L2P, SAR-S1-images, auxiliary skipped)."
    )
    write_last_access([dc_ep, tds_ep], len(dois) + len(suites), notes)


if __name__ == "__main__":
    main()
