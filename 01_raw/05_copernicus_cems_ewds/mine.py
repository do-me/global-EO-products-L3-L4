#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "requests>=2.31.0",
#   "urllib3>=2.0.0",
# ]
# ///
"""Raw Metadata Miner: Copernicus CEMS Early Warning Data Store (EWDS) CADS STAC API."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
LAST_ACCESS_FILE = BASE_DIR / "last_access.txt"
SOURCE_ID = "05_copernicus_cems_ewds"
SOURCE_TITLE = "Copernicus Emergency Management Service (CEMS) Early Warning Data Store (EWDS) CADS STAC API"
API_BASE = "https://ewds.climate.copernicus.eu/api/catalogue/v1"
OUT_FILENAME = "cems_ewds_datasets.json"
DEPRECATED_CARRYFORWARD_IDS = ("cems-glofas-seasonal-reforecast",)
USER_AGENT = "Global-EO-L3-L4-Catalogue/1.0 (https://github.com/do-me/global-EO-products-L3-L4; Reproducible Metadata Miner)"


def build_session(pool_maxsize: int = 16) -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(
        max_retries=retry, pool_connections=pool_maxsize, pool_maxsize=pool_maxsize
    )
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return session


def _link_href(payload: dict[str, Any], rel: str, base_url: str) -> str | None:
    for lk in payload.get("links", []):
        if isinstance(lk, dict) and lk.get("rel") == rel and lk.get("href"):
            return urljoin(base_url, str(lk["href"]))
    return None


def _iter_tables(node: Any) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    if isinstance(node, list):
        for item in node:
            tables.extend(_iter_tables(item))
    elif isinstance(node, dict):
        if node.get("type") == "table":
            tables.append(node)
        for key in ("sections", "blocks"):
            if isinstance(node.get(key), list):
                tables.extend(_iter_tables(node[key]))
    return tables


def extract_data_description(layout: dict[str, Any]) -> dict[str, str] | None:
    body = layout.get("body")
    main_body = body.get("main") if isinstance(body, dict) else None
    if not isinstance(main_body, dict):
        return None
    merged: dict[str, list[str]] = {}
    for block in _iter_tables(main_body):
        caption = str(block.get("caption") or "").strip().lower()
        if block.get("id") != "data_description" and caption != "data description":
            continue
        rows = block.get("content")
        if not isinstance(rows, list):
            continue
        for row in (r for r in rows if isinstance(r, dict)):
            for k, v in row.items():
                if v is None:
                    continue
                parts = v if isinstance(v, list) else [v]
                text = "; ".join(
                    str(x).strip() for x in parts if x is not None and str(x).strip()
                )
                if text and text not in (vals := merged.setdefault(str(k).strip(), [])):
                    vals.append(text)
    return {k: "; ".join(vals) for k, vals in merged.items()} or None


def enrich_collections(collections: list[dict[str, Any]]) -> tuple[int, str | None]:
    tls, lock, sessions = threading.local(), threading.Lock(), []

    def get_session() -> requests.Session:
        if getattr(tls, "session", None) is None:
            tls.session = build_session(pool_maxsize=4)
            with lock:
                sessions.append(tls.session)
        return tls.session

    def fetch_one(
        col: dict[str, Any],
    ) -> tuple[dict[str, str] | None, str | None, str | None]:
        cid = str(col.get("id") or "").strip()
        if not cid:
            return None, None, None
        sess = get_session()
        try:
            r_col = sess.get(f"{API_BASE}/collections/{cid}", timeout=60)
            r_col.raise_for_status()
            href = _link_href(r_col.json(), "layout", r_col.url)
            if not href:
                return None, None, None
            r_lay = sess.get(href, timeout=60)
            r_lay.raise_for_status()
            tmpl = re.sub(
                rf"/{re.escape(cid)}/layout_[^/?#]+\.json$", "/{id}/layout_*.json", href
            )
            return extract_data_description(r_lay.json()), tmpl, None
        except (requests.RequestException, ValueError) as exc:
            return None, None, f"{cid}: {exc}"

    enriched, tmpl_out, failures = 0, None, []
    try:
        with ThreadPoolExecutor(max_workers=10) as pool:
            for col, (dd, tmpl, err) in zip(
                collections, pool.map(fetch_one, collections), strict=True
            ):
                if err:
                    failures.append(err)
                elif dd:
                    col["_cads_data_description"] = dd
                    enriched += 1
                tmpl_out = tmpl_out or tmpl
    finally:
        for sess in sessions:
            sess.close()
    if failures:
        raise RuntimeError(
            f"[{SOURCE_ID}] {len(failures)} layout fetch failure(s): {'; '.join(failures[:5])}"
        )
    return enriched, tmpl_out


def write_last_access(endpoints: list[str], total: int, notes: str) -> None:
    now = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    files = [p for p in sorted(DATA_DIR.glob("*")) if p.is_file()]
    lines = [
        f"source_id: {SOURCE_ID}",
        f"source_title: {SOURCE_TITLE}",
        f"retrieved_at_utc: {now}",
        "http_status_summary: 200 OK",
        f"total_records_retrieved: {total}",
        "endpoints_queried:",
        *(f"  - {ep}" for ep in endpoints),
        f"notes: {notes}",
        "files_written:",
    ]
    for p in files:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.extend(
            [
                f"  - path: data/{p.name}",
                f"    bytes: {p.stat().st_size}",
                f"    sha256: {sha}",
            ]
        )
    LAST_ACCESS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"[{SOURCE_ID}] Wrote {LAST_ACCESS_FILE.name} ({total} records across {len(files)} files)"
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    collections: list[dict[str, Any]] = []
    queried: list[str] = []
    with build_session() as session:
        next_url: str | None = f"{API_BASE}/datasets?limit=500"
        while next_url:
            queried.append(next_url)
            r = session.get(next_url, timeout=60)
            r.raise_for_status()
            payload = r.json()
            collections.extend(payload.get("collections", []))
            next_url = _link_href(payload, "next", r.url)
        present_ids = {str(c.get("id") or "") for c in collections}
        cf_added = 0
        for cid in DEPRECATED_CARRYFORWARD_IDS:
            if cid not in present_ids:
                cf_url = f"{API_BASE}/collections/{cid}"
                queried.append(cf_url)
                r_cf = session.get(cf_url, timeout=60)
                r_cf.raise_for_status()
                collections.append(r_cf.json())
                cf_added += 1
    collections.sort(key=lambda c: str(c.get("id") or ""))
    enriched, layout_tmpl = enrich_collections(collections)
    (DATA_DIR / OUT_FILENAME).write_text(
        json.dumps({"collections": collections}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    endpoints = [
        *queried,
        f"{API_BASE}/collections/{{id}}",
        *([layout_tmpl] if layout_tmpl else []),
    ]
    note = f"layout_enriched={enriched}/{len(collections)}"
    if cf_added:
        note += f"; carry_forward={cf_added}"
    write_last_access(endpoints, len(collections), note)


if __name__ == "__main__":
    main()
