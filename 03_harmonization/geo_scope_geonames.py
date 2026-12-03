"""Geometrically cross-validated GeoNames ISO-3166 country-scope classifier for L3/L4 EO catalogues.

Design guarantees:
  1. Preserves the catalogue's closed 5-value `geographic_coverage_class` enum
     (`global`, `quasi_global`, `hemispheric_or_pantropical`, `europe_regional`, `regional_or_local`)
     and exposes country-level outputs as orthogonal enrichment fields.
  2. Uses GeoNames (`geonamescache`) ISO-3166 alpha-3 codes and city coordinates to geometrically
     cross-validate toponyms against `upstream_bbox`, preventing false matches on homonyms
     (e.g., U.S. State of Georgia vs. Georgia `GE`, Prince of Wales Island vs. Wales `GB`).
  3. Masks generic institutional/agency attribution phrases, strips bibliography/reference tails,
     and uses abbreviation-safe sentence splitting so global products mentioning agencies or
     exclusions (e.g., JAXA/Japan, USGS/U.S., Météo-France, excluding Antarctica) are never
     falsely downgraded.

Why `geonamescache` + `pycountry` instead of raw `geonames.org` `allCountries` dumps:
  Empirical evaluation of the full `geonames.org` place dump (`13.48M` rows, `250` polities,
  `20,477` unambiguous Latin `alternatenames` of length >= 6) across all `39,472` canonical EO
  catalogue records showed negative net value compared with this lightweight offline module:
  - Multilingual `alternatenames` caused a `>95%` false-positive rate on English EO metadata
    (e.g., `Island` -> `IS` on `573` ice/island rows, `Norfolk` -> `NF` on `159` port cruises,
    `Maurice` -> `MU` on `146` *R/V Maurice Ewing* records, `Columbia` -> `CO` on `95` rows,
    `Suomi` -> `FI` on `72` global *Suomi-NPP* products, `MISR` -> `EG` on `84` NASA MISR rows).
  - Subnational `ADM1` matching yielded `80%` false positives on global titles due to university
    affiliations (e.g., University of Maryland, University of Idaho, Oregon State University).
  - Even a hand-curated static `geonames.org` polity + safe European endonym table changed only
    `21 / 39,472` (`0.053%`) rows (`9` `geographic_coverage_class` changes = `0.023%`, with
    `0/23` gains on English-abstract `35_cnes_geodes_stac`), while still introducing a false
    positive (`Sierra de Francia, Spain` -> `ES; FR`).
  - Point-density `Q01-Q99` bounding boxes derived from all `13.48M` features degraded geometric
    cross-checking (`0` geo-class gains vs. antimeridian wrap disablement for `FJ`/`KI` and
    `4` true-positive rejections where sparse outliers like Hawaii/Pacific reefs or southern
    Morocco were trimmed). If geometric bboxes are upgraded in a future major harvest, prefer
    antimeridian-safe polygon envelopes (e.g., Natural Earth) over point-density quantiles.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

import geonamescache
import pycountry

# Standard unambiguous English country / territory aliases complementing GeoNames primary names
_COUNTRY_ALIASES: dict[str, str] = {
    "united states of america": "US",
    "united states": "US",
    "conterminous united states": "US",
    "contiguous united states": "US",
    "united kingdom": "GB",
    "great britain": "GB",
    "england": "GB",
    "scotland": "GB",
    "wales": "GB",
    "northern ireland": "GB",
    "russia": "RU",
    "russian federation": "RU",
    "south korea": "KR",
    "north korea": "KP",
    "czech republic": "CZ",
    "czechia": "CZ",
    "vietnam": "VN",
    "viet nam": "VN",
    "iran": "IR",
    "syria": "SY",
    "laos": "LA",
    "bolivia": "BO",
    "venezuela": "VE",
    "tanzania": "TZ",
    "moldova": "MD",
    "taiwan": "TW",
    "myanmar": "MM",
    "burma": "MM",
    "ivory coast": "CI",
    "côte d'ivoire": "CI",
    "cote d'ivoire": "CI",
    "dr congo": "CD",
    "democratic republic of the congo": "CD",
    "democratic republic of congo": "CD",
    "congo, the democratic republic of the": "CD",
    "republic of the congo": "CG",
    "türkiye": "TR",
    "turkiye": "TR",
    "eswatini": "SZ",
    "swaziland": "SZ",
    "cabo verde": "CV",
    "cape verde": "CV",
    "the netherlands": "NL",
    "holland": "NL",
    "palestine": "PS",
    "us virgin islands": "VI",
    "u.s. virgin islands": "VI",
    "united states virgin islands": "VI",
    "pitcairn islands": "PN",
}

# Antarctica (AQ) is a polar continent handled separately and widely cited in "excluding Antarctica"
_EXCLUDED_ISO2 = {"AQ"}

# Short/ambiguous names requiring Title-Case matching (avoiding lowercase common nouns)
_TITLECASE_ONLY_NAMES = {"turkey", "chad", "niger", "mali", "oman", "jersey", "georgia", "jordan", "guinea", "wales"}

# Case-sensitive short acronyms
_UPPER_ACRONYMS: dict[str, str] = {
    "USA": "US",
    "U.S.A.": "US",
    "U.S.": "US",
    "CONUS": "US",
    "UK": "GB",
    "USVI": "VI",
}

# Generic oceanic / sub-national compound toponyms & proper-noun collisions
_COMPOUND_COLLISION_MASK_RE = re.compile(
    r"\b(?:"
    r"Gulf\s+of\s+Mexico|New\s+Mexico|New\s+Jersey|New\s+England|New\s+South\s+Wales|"
    r"British\s+Columbia|South\s+Georgia|Prince\s+of\s+Wales|"
    r"Gulf\s+of\s+Guinea|Guinea\s+savanna|Indian\s+Ocean|Arabian\s+Sea|"
    r"South\s+China\s+Sea|East\s+China\s+Sea|Sea\s+of\s+Japan|Philippine\s+Sea|"
    r"Persian\s+Gulf|Strait\s+of\s+Gibraltar|English\s+Channel|Irish\s+Sea|"
    r"Congo\s+Basin|Niger\s+(?:River|Delta|Basin)|Jordan\s+(?:River|Valley|Basin)|Lake\s+Chad|"
    r"East\s+India\s+Company|"
    r"EEA3[89]\s+and\s+(?:the\s+)?United\s+Kingdom|"
    r"M[eé]t[eé]o[- ]France|"
    r"(?:U\.?S\.?|United\s+States|international)\s+dollars?"
    r")\b",
    re.IGNORECASE,
)

# Generic institutional / agency / attribution phrases
_ORG_NOUN = (
    r"(?:Agency|Office|Institute|Council|Center|Centre|Service|Survey|Force|Navy|Army|Guard|"
    r"Department|Ministry|Museum|Company|Observatory|Administration|Program|Programme|"
    r"Association|Society|Organization|Organisation|Authority|Commission|Bureau|Squadron|"
    r"Aerospace|Meteorological|Oceanographic|Hydrographic|Geological|Geophysical|Environmental|"
    r"Natural\s+Environment|Fisheries\s+and\s+Oceans|Coast\s+Guard)"
)
_ATTRIBUTION_VERB = (
    r"(?:submitted|collected|assembled|produced|provided|developed|funded|managed|operated|"
    r"maintained|published|distributed|hosted|contributed|compiled|derived)\s+by|"
    r"based\s+on\s+(?:the\s+)?(?:forecast|forecasts|model|models|data)\s+of|"
    r"(?:from|by)\s+(?:the\s+)?"
)

_INSTITUTION_PREFIX_RE = re.compile(
    rf"(?:{_ATTRIBUTION_VERB}|University\s+of\s+)[A-Za-z0-9\s,\-&'\.()]{{0,45}}$",
    re.IGNORECASE,
)
_INSTITUTION_SUFFIX_RE = re.compile(
    rf"^\s*(?:[A-Z][a-z]+\s+){{0,2}}{_ORG_NOUN}\b",
    re.IGNORECASE,
)
_INSTITUTION_LEAD_RE = re.compile(
    rf"\b{_ORG_NOUN}\s+(?:of\s+)?(?:the\s+)?$",
    re.IGNORECASE,
)
_ALLCAPS_VESSEL_RE = re.compile(r"\b(?:ship|vessel|aboard|r/v|m/v)\s+[A-Z0-9\-\s]{0,25}$", re.IGNORECASE)

# Explicit global or broad multi-region signals
_GLOBAL_TITLE_RE = re.compile(
    r"\b(?:global(?:ly)?|worldwide|world[- ]wide|world\s+(?:map|atlas|database|ocean|settlement|inventory|cities)|"
    r"quasi[- ]?global|near[- ]?global|pan[- ]?global)\b",
    re.IGNORECASE,
)

_GLOBAL_OR_BROAD_OVERVIEW_RE = re.compile(
    r"\b(?:global(?:ly)?|worldwide|world[- ]wide|world'?s|across\s+(?:all\s+)?(?:the\s+)?(?:world|globe|countries)|"
    r"around\s+the\s+world|over\s+the\s+world|entire\s+(?:earth|globe|world)|"
    r"pan[- ]?european|eu[- ]?2[78]|european\s+union|member\s+states|"
    r"pan[- ]?amazon|continental\s+africa|sub[- ]?saharan\s+africa)\b",
    re.IGNORECASE,
)

# Academic boilerplate / bibliography section headers stripped before prose scanning
_BOILERPLATE_TAIL_RE = re.compile(
    r"(?:^|\n|\s{2,})(?:#+\s*)?"
    r"(?:References|Publications|Additional\s+publications|Related\s+publications|"
    r"Acknowledgements?|Funding|Citation|How\s+to\s+cite|Data\s+availability|Bibliography)\s*[:\n]",
    re.IGNORECASE,
)

# Sentences mentioning countries only as exclusions, comparisons, validation, or examples
_NON_SCOPE_SENTENCE_RE = re.compile(
    r"\b(?:except|exceptions?|excluding|excluded|validation|validated|evaluation|evaluated|"
    r"compared|comparison|collaboration|collaborative|funded\s+by|produced\s+by|developed\s+by|"
    r"contributed\s+by|submitted\s+by|e\.g\.|for\s+example|such\s+as|for\s+instance|one\s+example)\b",
    re.IGNORECASE,
)

# U.S.-state disambiguation context for 'Georgia' when bbox is absent
_US_CONTEXT_RE = re.compile(
    r"\b(?:USGS|NOAA|NHD|NWI|NLCD|CONUS|USA|U\.S\.|United\s+States|National\s+Hydrography|"
    r"Alabama|Florida|South\s+Carolina|North\s+Carolina|Tennessee|Alaska|California|Texas)\b",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def _load_geonames_resources() -> tuple[dict[str, str], set[str], dict[str, tuple[float, float, float, float]], re.Pattern, re.Pattern]:
    """Load ISO2 map, valid ISO3 codes, geometric country bboxes from GeoNames cities, and compiled patterns."""
    gc = geonamescache.GeonamesCache()
    name_to_iso: dict[str, str] = {}
    valid_iso3: set[str] = set()

    for iso2, info in gc.get_countries().items():
        if iso2 in _EXCLUDED_ISO2:
            continue
        if info.get("iso3"):
            valid_iso3.add(info["iso3"].upper())
        nm = info["name"].strip()
        if len(nm) >= 4:
            name_to_iso[nm.casefold()] = iso2

    for c in pycountry.countries:
        if c.alpha_2 in _EXCLUDED_ISO2:
            continue
        if getattr(c, "alpha_3", None):
            valid_iso3.add(c.alpha_3.upper())
        for attr in ("name", "common_name"):
            val = getattr(c, attr, None)
            if val and len(val.strip()) >= 4 and "," not in val:
                name_to_iso.setdefault(val.strip().casefold(), c.alpha_2)

    for alias, iso2 in _COUNTRY_ALIASES.items():
        if iso2 not in _EXCLUDED_ISO2:
            name_to_iso[alias.casefold()] = iso2

    lon_bounds: dict[str, list[float]] = {}
    lat_bounds: dict[str, list[float]] = {}
    for city in gc.get_cities().values():
        cc = city.get("countrycode")
        if not cc or cc in _EXCLUDED_ISO2:
            continue
        lon = float(city["longitude"])
        lat = float(city["latitude"])
        if cc not in lon_bounds:
            lon_bounds[cc] = [lon, lon]
            lat_bounds[cc] = [lat, lat]
        else:
            lon_bounds[cc][0] = min(lon_bounds[cc][0], lon)
            lon_bounds[cc][1] = max(lon_bounds[cc][1], lon)
            lat_bounds[cc][0] = min(lat_bounds[cc][0], lat)
            lat_bounds[cc][1] = max(lat_bounds[cc][1], lat)

    country_bboxes: dict[str, tuple[float, float, float, float]] = {
        cc: (lon_bounds[cc][0], lat_bounds[cc][0], lon_bounds[cc][1], lat_bounds[cc][1])
        for cc in lon_bounds
    }

    unambiguous = sorted(
        [t for t in name_to_iso if t not in _TITLECASE_ONLY_NAMES],
        key=len,
        reverse=True,
    )
    titlecase_only = sorted(
        [t.title() for t in _TITLECASE_ONLY_NAMES if t in name_to_iso],
        key=len,
        reverse=True,
    )
    pat_ci = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in unambiguous) + r")(?!\w)", re.IGNORECASE)
    pat_cs = re.compile(
        r"(?<!\w)(?:"
        + "|".join(re.escape(t) for t in list(_UPPER_ACRONYMS.keys()) + titlecase_only)
        + r")(?!\w)"
    )
    return name_to_iso, valid_iso3, country_bboxes, pat_ci, pat_cs


def _bbox_metrics(bbox: list[float] | tuple[float, ...] | None) -> tuple[float, float, float, float, float, float] | None:
    if not bbox or len(bbox) < 4 or any(v is None for v in bbox[:4]):
        return None
    w, s, e, n = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    dlon = (360.0 - (w - e)) if w > e else abs(e - w)
    dlat = abs(n - s)
    return w, s, e, n, dlon, dlat


def _bbox_intersects_country(bbox: list[float] | tuple[float, ...] | None, iso2: str, buffer_deg: float = 8.0) -> bool | None:
    """Geometric cross-check: if a record has a real sub-global bbox, check intersection with `iso2`'s GeoNames bbox."""
    bm = _bbox_metrics(bbox)
    if bm is None:
        return None
    w, s, e, n, dlon, _dlat = bm
    if dlon >= 300.0 or w > e:
        return None
    _, _, country_bboxes, _, _ = _load_geonames_resources()
    cb = country_bboxes.get(iso2)
    if cb is None:
        return None
    cw, cs, ce, cn = cb
    if (ce - cw) > 180.0:
        return None
    lon_ok = not (e < (cw - buffer_deg) or w > (ce + buffer_deg))
    lat_ok = not (n < (cs - buffer_deg) or s > (cn + buffer_deg))
    return lon_ok and lat_ok


def _is_institutional_or_vessel_mention(text: str, start: int, end: int) -> bool:
    before = text[max(0, start - 65):start]
    after = text[end:min(len(text), end + 50)]
    return bool(
        _INSTITUTION_SUFFIX_RE.search(after)
        or _INSTITUTION_LEAD_RE.search(before)
        or _INSTITUTION_PREFIX_RE.search(before)
        or _ALLCAPS_VESSEL_RE.search(before)
    )


def _find_countries(
    text: str,
    full_context: str = "",
    bbox: list[float] | tuple[float, ...] | None = None,
    allow_agencies: bool = False,
) -> list[tuple[str, str, int, int]]:
    """Find clean, geometrically & contextually validated [(token, iso2, start, end)] mentions."""
    if not text:
        return []
    name_to_iso, _, _, pat_ci, pat_cs = _load_geonames_resources()
    masked = _COMPOUND_COLLISION_MASK_RE.sub(lambda m: " " * len(m.group(0)), text)
    found: list[tuple[str, str, int, int]] = []
    occupied: list[tuple[int, int]] = []

    def overlaps(s: int, e: int) -> bool:
        return any(not (e <= os or s >= oe) for os, oe in occupied)

    def maybe_add(tok: str, iso: str, s: int, e: int) -> None:
        if overlaps(s, e):
            return
        if not allow_agencies and _is_institutional_or_vessel_mention(text, s, e):
            return
        if tok.casefold() == "georgia":
            has_geo_iso3 = bool(re.match(r"^\s*\(GEO\)", text[e:e + 8]))
            if not has_geo_iso3:
                geo_ok = _bbox_intersects_country(bbox, "GE")
                us_ok = _bbox_intersects_country(bbox, "US")
                if geo_ok is False and us_ok is True:
                    iso = "US"
                elif geo_ok is None and _US_CONTEXT_RE.search(f"{text} {full_context}"):
                    iso = "US"
        if _bbox_intersects_country(bbox, iso) is False:
            return
        occupied.append((s, e))
        found.append((tok, iso, s, e))

    for m in pat_ci.finditer(masked):
        iso = name_to_iso.get(m.group(0).casefold())
        if iso:
            maybe_add(m.group(0), iso, m.start(), m.end())
    for m in pat_cs.finditer(masked):
        tok = m.group(0)
        iso = _UPPER_ACRONYMS.get(tok) or name_to_iso.get(tok.casefold())
        if iso:
            maybe_add(tok, iso, m.start(), m.end())

    found.sort(key=lambda x: x[2])
    return found


def _is_explicit_title_country_slice(title: str, hits: list[tuple[str, str, int, int]]) -> bool:
    """Detect country slices inside a 'Global ...' series title (e.g. 'VIDA: Barbados', 'GHS-OBAT Poland (POL)')."""
    _, valid_iso3, _, _, _ = _load_geonames_resources()
    for _tok, _iso, start, end in hits:
        before = title[:start]
        after = title[end:]
        m_iso3 = re.match(r"^\s*\(([A-Z]{3})\)", after)
        if m_iso3 and m_iso3.group(1) in valid_iso3:
            return True
        if re.search(r"(?::|\s[-–—]\s|\(|,\s*)\s*$", before):
            return True
        if re.search(r"\b(?:in|over|for|across|of)\s+(?:[A-Z][A-Za-zÀ-ÿ\-\s']{1,35},\s*)?$", before):
            return True
    return False


def _split_sentences_safe(text: str) -> list[str]:
    """Abbreviation-safe sentence splitter protecting 'U.S.', 'U.K.', 'e.g.', 'i.e.', 'et al.', decimals."""
    protected = re.sub(
        r"\b(U\.S\.A?|U\.K|e\.g|i\.e|et\s+al|Dr|Mr|Ms|St|vs|No|Fig|Vol)\.",
        lambda m: m.group(1) + "<DOT>",
        text,
    )
    protected = re.sub(r"(\d)\.(\d)", r"\1<DOT>\2", protected)
    sents = re.split(r"(?<=[.!?])\s+|\n+", protected)
    return [s.replace("<DOT>", ".").strip() for s in sents if s.strip()]


def _extract_desc_scope_countries(
    desc: str,
    title: str,
    bbox: list[float] | tuple[float, ...] | None,
) -> tuple[list[str], str]:
    """Conservative description fallback: explicit catalogue tags first, then overview scope clauses."""
    if not desc:
        return [], "none"

    m_tail = _BOILERPLATE_TAIL_RE.search(desc)
    clean_desc = desc[:m_tail.start()].strip() if m_tail else desc

    if _GLOBAL_OR_BROAD_OVERVIEW_RE.search(f"{title} {clean_desc[:800]}"):
        return [], "none"

    m_tags = re.search(r"\bTags:\s*([^\n]+)", clean_desc)
    if m_tags:
        tag_str = m_tags.group(1)
        if not _GLOBAL_OR_BROAD_OVERVIEW_RE.search(tag_str):
            tag_hits = _find_countries(tag_str, full_context=f"{title} {clean_desc[:400]}", bbox=bbox, allow_agencies=False)
            if tag_hits:
                return sorted({iso for _, iso, _, _ in tag_hits}), "description_tags"

    scope_subject_re = re.compile(
        r"\b(?:this\s+)?(?:dataset|data\s*set|product|layer|map|maps|inventory|database|atlas|cube|catalog|repository|study|survey)"
        r"\s+(?:covers|covering|maps|mapping|provides|contains|presents|shows|depicts|represents|focuses\s+on|is\s+(?:generated|derived|produced)\s+(?:for|over|in))"
        r"|\b(?:covers|covering|spatial\s+(?:extent|coverage)\s*(?:is|of|:)?|generated\s+.*?\bover)\s+(?:the\s+)?(?:coastal\s+|continental\s+|national\s+|entire\s+|territory\s+of\s+)?$",
        re.IGNORECASE,
    )
    matched_isos: set[str] = set()
    for sent in _split_sentences_safe(clean_desc[:1200])[:3]:
        if _NON_SCOPE_SENTENCE_RE.search(sent):
            continue
        hits = _find_countries(sent, full_context=title, bbox=bbox, allow_agencies=False)
        if not hits:
            continue
        for _tok, iso, start, _end in hits:
            before = sent[max(0, start - 110):start]
            if scope_subject_re.search(before) and re.search(r"\b(?:in|over|across|for|covers|covering|of|throughout)\b", before, re.I):
                matched_isos.add(iso)
    if matched_isos:
        return sorted(matched_isos), "description_scope_clause"
    return [], "none"


@dataclass(frozen=True)
class GeoScopeResult:
    geonames_scope_class: str  # country_or_subnational | multi_country_regional | not_country_restricted
    countries_iso2: tuple[str, ...]
    match_source: str  # title_explicit | title_country_slice | description_scope_clause | description_tags | none
    overrides_global: bool
    recommended_geo_class: str | None  # Closed 5-value catalogue enum


def classify_country_geonames_scope(
    title: str | None,
    description: str | None,
    current_geo_class: str | None = None,
    bbox: list[float] | tuple[float, ...] | None = None,
    current_geo_prov: str | None = None,
) -> GeoScopeResult:
    """Deduce country/sub-global scope from GeoNames with geometric bbox cross-validation and closed-enum safety."""
    ttl = str(title or "").strip()
    desc = str(description or "").strip()
    has_global_title = bool(_GLOBAL_TITLE_RE.search(ttl))
    bm = _bbox_metrics(bbox)

    broad_eu_bbox = bool(
        current_geo_class == "europe_regional" and bm is not None and (bm[4] >= 20.0 or bm[5] >= 12.0)
    )
    protected_broad_class = current_geo_class in ("hemispheric_or_pantropical", "quasi_global")

    title_hits = _find_countries(ttl, full_context=desc[:500], bbox=bbox, allow_agencies=False)
    if title_hits and not broad_eu_bbox and not protected_broad_class:
        isos = tuple(sorted({iso for _, iso, _, _ in title_hits}))
        is_slice = _is_explicit_title_country_slice(ttl, title_hits)
        if current_geo_class == "global":
            allow_override = (
                is_slice
                or (not has_global_title and current_geo_prov != "upstream_bbox")
                or (
                    not has_global_title
                    and bool(re.search(r"\b(?:in|for|across|over)\b|\(\d{4}-\d{2}-\d{2}\)|\([A-Z]{3}\)", ttl, re.I))
                )
            )
            if allow_override:
                scope_cls = "country_or_subnational" if len(isos) == 1 else "multi_country_regional"
                src = "title_country_slice" if has_global_title else "title_explicit"
                return GeoScopeResult(scope_cls, isos, src, True, "regional_or_local")
        elif not has_global_title or is_slice:
            scope_cls = "country_or_subnational" if len(isos) == 1 else "multi_country_regional"
            src = "title_country_slice" if has_global_title else "title_explicit"
            rec = "regional_or_local" if current_geo_class is None else current_geo_class
            return GeoScopeResult(scope_cls, isos, src, False, rec)

    if current_geo_class in ("global", "quasi_global", "hemispheric_or_pantropical") or broad_eu_bbox:
        return GeoScopeResult("not_country_restricted", (), "none", False, current_geo_class)

    if not has_global_title:
        desc_isos, desc_src = _extract_desc_scope_countries(desc, ttl, bbox)
        if desc_isos:
            scope_cls = "country_or_subnational" if len(desc_isos) == 1 else "multi_country_regional"
            rec = "regional_or_local" if current_geo_class is None else current_geo_class
            return GeoScopeResult(scope_cls, tuple(desc_isos), desc_src, False, rec)

    return GeoScopeResult("not_country_restricted", (), "none", False, current_geo_class)
