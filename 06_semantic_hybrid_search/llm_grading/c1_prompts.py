"""Prompts, metadata leakage barrier, and balanced JSON parsers for Stage-5 LLM C1 grading.

Pure standard library module (zero third-party imports).
"""
from __future__ import annotations

import json
import re
from typing import Any

RUBRIC_VERSION = "C1_RUBRIC_SPEC_v1"


def clean_html(text: str | None) -> str:
    """Strip HTML tags and collapse whitespace cleanly."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", str(text or ""))).strip()


# ---------------------------------------------------------------------------
# 1. Context Builders (Hides Spatial/Temporal/Coverage/Maturity Metadata)
# ---------------------------------------------------------------------------

def build_card_context(
    scenario: dict[str, Any],
    card: dict[str, Any],
    ctx_mode: str = "general_query",
) -> dict[str, Any]:
    """Serialize one (information need, candidate product) pair with thematic fields only.

    Supported modes:
      - `general_query`: Open-ended EO discovery query (omits absent policy keys cleanly).
      - `policy_structured`: Structured policy-requirement schema used by the locked benchmark.
    """
    desc = card.get("description_full")
    if desc is None:
        desc = card.get("description") or ""
    candidate_payload = {
        "record_id": card["record_id"],
        "title": card["title"],
        "producing_institution": card.get("producing_institution"),
        "processing_level": card.get("processing_level"),
        "ontology_class": card.get("product_ontology_class"),
        "observation_domain": card.get("observation_domain_class"),
        "description": str(desc)[:1800],
    }

    if ctx_mode == "policy_structured":
        return {
            "treaty": scenario.get("treaty") or "",
            "policy_target": scenario.get("target") or "",
            "indicator": scenario.get("indicator") or "",
            "monitoring_category": scenario.get("category") or "Systematic or baseline EO monitoring",
            "application_need": scenario.get("application_need") or "",
            "requested_eo_output": scenario.get("output") or scenario.get("query") or "",
            "evidence_requirement": scenario.get("evidence_requirement"),
            "candidate_product": candidate_payload,
        }

    if ctx_mode == "general_query":
        ctx: dict[str, Any] = {
            "requested_eo_output": scenario.get("output") or scenario.get("query") or "",
            "monitoring_category": scenario.get("category") or "Systematic or baseline EO monitoring",
        }
        if scenario.get("application_need"):
            ctx["application_need"] = scenario["application_need"]
        if scenario.get("policy_context") or scenario.get("treaty"):
            ctx["policy_context"] = scenario.get("policy_context") or scenario.get("treaty")
        if scenario.get("target"):
            ctx["policy_target"] = scenario["target"]
        if scenario.get("indicator"):
            ctx["indicator"] = scenario["indicator"]
        if scenario.get("evidence_requirement"):
            ctx["evidence_requirement"] = scenario["evidence_requirement"]
        ctx["candidate_product"] = candidate_payload
        return ctx

    raise ValueError(f"Unsupported ctx_mode: {ctx_mode!r} (expected 'general_query' or 'policy_structured')")


def build_pass2_payload(
    scenario: dict[str, Any],
    contenders: list[tuple[int, dict[str, Any], dict[str, Any]]],
    ctx_mode: str = "general_query",
) -> dict[str, Any]:
    """Build Pass-2 side-by-side listwise calibration payload for Pass-1 C1 >= 2 finalists."""
    cands_out = []
    for idx, c, g in contenders:
        desc = c.get("description_full")
        if desc is None:
            desc = c.get("description") or ""
        cands_out.append({
            "id": idx,
            "record_id": c["record_id"],
            "title": c["title"],
            "institution": c.get("producing_institution"),
            "processing_level": c.get("processing_level"),
            "stage1_c1": g["c1"],
            "stage1_quote": g.get("quote"),
            "stage1_gap_check": g.get("reasoning"),
            "description": str(desc)[:950],
        })

    if ctx_mode == "policy_structured":
        return {
            "treaty": scenario.get("treaty") or "",
            "monitoring_category": scenario.get("category") or "Systematic or baseline EO monitoring",
            "application_need": scenario.get("application_need") or "",
            "requested_eo_output": scenario.get("output") or scenario.get("query") or "",
            "evidence_requirement": scenario.get("evidence_requirement"),
            "candidates": cands_out,
        }

    if ctx_mode == "general_query":
        body: dict[str, Any] = {
            "requested_eo_output": scenario.get("output") or scenario.get("query") or "",
            "monitoring_category": scenario.get("category") or "Systematic or baseline EO monitoring",
        }
        if scenario.get("application_need"):
            body["application_need"] = scenario["application_need"]
        if scenario.get("policy_context") or scenario.get("treaty"):
            body["policy_context"] = scenario.get("policy_context") or scenario.get("treaty")
        if scenario.get("evidence_requirement"):
            body["evidence_requirement"] = scenario["evidence_requirement"]
        body["candidates"] = cands_out
        return body

    raise ValueError(f"Unsupported ctx_mode: {ctx_mode!r}")


# ---------------------------------------------------------------------------
# 2. System Prompts (Pass 1 Single-Card Scorecard + Pass 2 Listwise Calibrator)
# ---------------------------------------------------------------------------

SYS_THEMATIC_SCORECARD = """You are a senior Earth Observation (EO) scientist grading C1 (THEMATIC FIT ONLY) of one candidate catalogue record against an international environmental treaty monitoring deliverable.

RULE 0 — READ TITLE & RECORD_ID BEFORE INHERITED COLLECTION BOILERPLATE:
- Catalogue sub-datasets frequently inherit a generic description copy-pasted from their parent program or multi-variable suite.
- ALWAYS check the specific `title` and `record_id` FIRST:
  * If `title` or `record_id` explicitly scopes this asset to a geographic COVERAGE/EXTENT mask (e.g., "... Coverage", "geographic coverage layer", "*_coverage"), it delivers ONLY an operating footprint polygon, NOT actual measurements or alerts -> C1 = 1, even if the boilerplate description explains the parent alert program!
  * If `title` or `record_id` explicitly narrows this asset to ONE upstream sub-variable of a broader suite (e.g., "... Reflectance" from a multi-variable ocean-colour collection), grade ONLY that narrowed sub-variable, NOT other variables listed in the parent-suite description!
- If `description` is empty or very short, read `title`, `record_id`, and `producing_institution` carefully: a clearly named satellite Climate Data Record (e.g., CEOS WGClimate / ESA CCI / NASA satellite retrieval) can still score C1 = 4, whereas a bare country-level statistical reporting table (e.g., national FAO/UN statistical tables without spatial EO mapping) scores C1 = 1.

RULE 1 — DO NOT PENALIZE C1 FOR C2-C6:
- Spatial resolution (C2), update cadence (C3), archive start/end years or historical period (C4), regional/national/Europe-only geographic coverage instead of global (C5), and research/completed maturity (C6) are scored separately. NEVER downgrade C1 solely for regional extent, coarse resolution, or older years!

RULE 2 — HARD REJECTION GATE (score C1 = 1 ONLY if one of these genuinely applies):
- Geographic coverage/footprint mask or administrative/commuting boundary polygon showing WHERE a system operates rather than biophysical measurements or alerts -> C1 = 1.
- Non-EO country-level statistical reporting tables (e.g., national statistical yearbooks, country-level tabular inventories) or ex-situ lab/plot experiments that cannot spatially map the variable -> C1 = 1.
- Single-event one-off dated disaster/emergency activation (e.g., EMSR* single local incident) when systematic/repeated monitoring or baseline mapping is requested -> C1 = 1. (Exception: if `monitoring_category` or `requested_eo_output` explicitly requests event-based post-disaster damage grading after a dated disaster, evaluate the delivered damage map normally on 1-4!)
- Future climate projections (e.g., 2030/2050/2100 scenario forecasts) or short-range operational forecasts when observed physical state is requested (historical reanalyses observing past state ARE allowed) -> C1 = 1.
- Wrong biophysical variable, wrong chemical species/gas (verify the requested gas is ACTUALLY included — e.g., reactive-gas/aerosol reanalyses excluding long-lived GHGs score 1!), or wrong Earth domain (subtidal seabed vs intertidal; ocean optics vs disaster warning) -> C1 = 1.
- IMPORTANT: Do NOT hard-reject valid partial EO inputs (static baseline stocks, partial gain/change layers, retrospective storm satellite imagery, discrete in-situ/airborne profiles of the exact target variable) to C1 = 1 — those belong at C1 = 2!

RULE 3 — SHARP 4 vs 3 vs 2 CALIBRATION:
- C1 = 4 (Direct delivery): Explicitly delivers the EXACT requested physical variable AND its required thematic form (routine clipping, reprojection, unit conversion, or temporal differencing of epochs of that exact variable allowed):
  * A DEDICATED thematic map specifically classifying the requested ecosystem/habitat classes (e.g., a dedicated Forest Type map classifying broadleaved/coniferous/mixed forest) scores C1 = 4!
  * If an ANOMALY or REFERENCE-NORMALIZED index is requested, ONLY a product that ALREADY delivers computed anomalies/standardized indices scores 4.
  * If a direct satellite observation with sampling/uncertainty is requested, direct satellite retrievals score 4 (while assimilated reanalyses score 3).
- C1 = 3 (Routine adaptation, assimilated equivalent, or strong direct proxy):
  * General multi-purpose land cover / land use map (e.g., 20-70 class all-land-cover inventory) containing the target class extractable via fixed routine class selection -> C1 = 3.
  * Gridded absolute observations of the exact requested primary variable when an anomaly/standardized index is requested AND routine climatological differencing alone yields the anomaly -> C1 = 3 (NOT 4!).
  * Dedicated model-assimilated reanalysis delivering the exact requested variable when direct satellite observations with sampling uncertainty are requested -> C1 = 3.
  * Explicitly documented strong direct biophysical proxy (e.g., FAPAR anomaly for vegetation stress; observed biomass stock-change for net carbon sequestration), categorical alert/frequency/driver summary of the exact phenomenon, or broader all-ecosystem alert requiring only routine domain masking -> C1 = 3.
- C1 = 2 (Indispensable EO input or partial component — substantive modelling, multi-source fusion, or attribution still required):
  * Generic terrestrial/marine biophysical layer (e.g., global green vegetation fraction, raw NDVI, raw reflectance) lacking required urban/land-use boundaries, persistence filtering, or site-level attribution -> C1 = 2.
  * Static climatology/reference statistics alone, OR static carbon-stock baseline when net sequestration rate is requested, OR partial change/gain/sub-pool layer (e.g., street trees only, soil-only hypothetical scenario potential) -> C1 = 2.
  * Sparse in-situ point-station networks, discrete airborne/campaign flask profiles of the exact target variable, or retrospective storm-centered satellite imagery requiring assimilation/processing for mapped or NRT needs -> C1 = 2 (NOT 1!).
  * Hazard depth/extent without receptor exposure & vulnerability curves when vulnerability is requested -> C1 = 2.

SYNTHETIC CALIBRATION ANCHORS (apply this exact grading boundary):
1. Dedicated regional EO map (do NOT penalize region -> C1 = 4):
   Req: "Extent of specified alpine glacier ice classes." | Card: "Alps 10 m Sentinel-2 Dedicated Glacier Type Map (clean ice, debris-covered ice, snow)."
   -> {"quote": "10 m Sentinel-2 Dedicated Glacier Type Map", "hard_reject_flag": "none", "gap_check": "Dedicated EO map directly classifying the requested glacier classes; regional Alps scope belongs to C5.", "transformation_tier": "direct_exact", "c1": 4}
2. General all-land-cover map containing target class (routine extraction -> C1 = 3):
   Req: "Extent of specified alpine glacier ice classes." | Card: "Global 22-Class Land Cover Map including permanent snow and ice, cropland, forest, and urban classes."
   -> {"quote": "permanent snow and ice, cropland, forest, and urban classes", "hard_reject_flag": "none", "gap_check": "General multi-class land cover containing a permanent snow/ice class extractable via fixed routine reclassification.", "transformation_tier": "routine_reclass_or_proxy", "c1": 3}
3. Gridded raw variable when anomaly requested (-> C1 = 3, NOT 4):
   Req: "Seasonal sea-surface salinity anomalies relative to a baseline climatology." | Card: "SMOS L3 Gridded Monthly Sea Surface Salinity (PSU), global 25 km."
   -> {"quote": "Gridded Monthly Sea Surface Salinity", "hard_reject_flag": "none", "gap_check": "Delivers gridded absolute salinity rather than precomputed anomalies; routine seasonal climatology differencing yields anomalies.", "transformation_tier": "routine_reclass_or_proxy", "c1": 3}
4. Valid partial/upstream EO input or narrow sub-asset (-> C1 = 2, NOT 1 and NOT 4):
   Req: "Coastal turbidity index." | Card: "Ocean Colour Suite, Reflectance only (description lists full suite including turbidity and reflectance)."
   -> {"quote": "Ocean Colour Suite, Reflectance only", "hard_reject_flag": "none", "gap_check": "Title scopes this asset strictly to reflectance; indispensable optical EO input needing bio-optical inversion for turbidity.", "transformation_tier": "substantive_modelling_or_partial", "c1": 2}
5. Operating coverage footprint mask with boilerplate alert description (-> C1 = 1, NOT 4):
   Req: "Near-real-time volcanic ash plume detections." | Card: "Volcanic Ash Alerts Coverage (record_id: ash_alerts_coverage; description explains the ash alert algorithm)."
   -> {"quote": "Volcanic Ash Alerts Coverage", "hard_reject_flag": "coverage_or_boundary_mask", "gap_check": "Title and record_id scope this dataset to the static geographic coverage footprint mask only, not actual ash detections.", "transformation_tier": "unusable", "c1": 1}
6. Country-level tabular statistics (-> C1 = 1):
   Req: "Spatially mapped irrigated cropland expansion inside river basins." | Card: "National Statistical Yearbook of Irrigated Area Change by Country."
   -> {"quote": "Irrigated Area Change by Country", "hard_reject_flag": "non_eo_table_or_survey", "gap_check": "Non-EO country-level statistical table; cannot spatially map irrigated expansion inside basin boundaries.", "transformation_tier": "unusable", "c1": 1}

Return ONLY one valid JSON object (no markdown fences) with keys in this EXACT order:
{"quote": "exact contiguous 4-15 word verbatim substring from title or description (never use '...')", "hard_reject_flag": "none" | "coverage_or_boundary_mask" | "non_eo_table_or_survey" | "one_off_event" | "forecast_or_scenario" | "wrong_variable_or_domain", "gap_check": "1-2 concise sentences checking title/record_id scope, exact variable & form delivered vs requested, and tier", "transformation_tier": "direct_exact" | "routine_reclass_or_proxy" | "substantive_modelling_or_partial" | "unusable", "c1": 1}"""


SYS_LISTWISE_CALIBRATOR = """You are a senior Earth Observation (EO) scientist performing a final side-by-side C1 THEMATIC CALIBRATION across candidate products shortlisted for ONE treaty deliverable.

Check all candidates together and assign calibrated integer C1 grades (1, 2, 3, or 4) for THEMATIC FIT ONLY:
1. NEVER penalize C1 for spatial resolution (C2), cadence (C3), archive years (C4), regional/Europe-only coverage (C5), or maturity (C6).
2. Demote to C1 = 1: geographic coverage/footprint masks (showing where an alert system operates, not alerts), non-EO country statistical tables/surveys, wrong variables/gases/domains, future projections/forecasts on observation needs, or one-off dated emergency activations (unless event-based post-disaster damage grading is explicitly requested).
3. Enforce strict relative hierarchy across the shortlist:
   - C1 = 4 ONLY for direct delivery of the exact requested variable AND required form (e.g., if anomaly is requested, precomputed anomalies score 4 while gridded raw absolute observations score 3; if satellite atmospheric observations with retrieval uncertainty are requested, direct satellite retrievals score 4 while model-assimilated reanalyses score 3; if dedicated hazard/ecosystem alerts are requested, direct detections score 4 while broad all-domain alerts or driver summaries score 3 and operating-coverage masks score 1).
   - C1 = 3 for multi-class land cover containing the target class (routine extraction), gridded raw variable needing routine climatology differencing for anomaly, dedicated model reanalysis of the exact variable, or strong direct proxy/frequency summary.
   - C1 = 2 for generic layers lacking required domain/urban boundaries or persistence/site attribution modelling, static climatology baselines alone, in-situ point stations/airborne flask campaigns, or partial/upstream components.
4. Keep Stage-1 grades when already accurate; adjust ONLY when side-by-side comparison reveals inflation (3->4, 2->3, 1->4) or under-grading (e.g., valid multi-class LC or reanalysis scored too low).

Return ONLY valid JSON (no markdown fences):
{"grades": [{"id": 1, "c1": 4, "reason": "short 6-12 word justification"}, ...]}"""


SYS_GENERAL_EO_SCORECARD = SYS_THEMATIC_SCORECARD.replace(
    "against an international environmental treaty monitoring deliverable.",
    "against a user's Earth Observation (EO) information need.",
)

SYS_LISTWISE_CALIBRATOR_GENERAL = SYS_LISTWISE_CALIBRATOR.replace(
    "shortlisted for ONE treaty deliverable.",
    "shortlisted for ONE Earth Observation (EO) information need.",
)


def get_system_prompts(ctx_mode: str = "general_query") -> tuple[str, str]:
    """Return `(pass1_system_prompt, pass2_system_prompt)` matching `ctx_mode`."""
    if ctx_mode == "general_query":
        return SYS_GENERAL_EO_SCORECARD, SYS_LISTWISE_CALIBRATOR_GENERAL
    if ctx_mode == "policy_structured":
        return SYS_THEMATIC_SCORECARD, SYS_LISTWISE_CALIBRATOR
    raise ValueError(f"Unsupported ctx_mode: {ctx_mode!r}")


# ---------------------------------------------------------------------------
# 3. Balanced JSON Extraction & Response Parsers
# ---------------------------------------------------------------------------

def strip_thinking(raw: str) -> tuple[str, str]:
    """Separate `<think>...</think>` blocks and strip markdown code fences."""
    text = (raw or "").strip()
    think = ""
    if "</think>" in text:
        before, _, after = text.partition("</think>")
        think = before.replace("<think>", "").strip()
        text = after.strip()
    elif "<think>" in text:
        think = text.replace("<think>", "").strip()
        text = ""
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip(), think


def extract_json_objects(text: str) -> list[dict[str, Any]]:
    """Extract all balanced JSON dict objects from text (handles nested dicts/lists cleanly)."""
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    pos = 0
    n = len(text)
    while pos < n:
        brace = text.find("{", pos)
        if brace == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, brace)
            if isinstance(obj, dict):
                objs.append(obj)
            pos = end
        except json.JSONDecodeError:
            pos = brace + 1
    return objs


def parse_single_response(raw: str) -> dict[str, Any]:
    """Parse Pass-1 single-card JSON response safely, rejecting booleans and malformed scores."""
    cleaned, think = strip_thinking(raw)
    obj = None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            obj = parsed
    except Exception:
        objs = extract_json_objects(cleaned)
        for cand in reversed(objs):
            if "c1" in cand or "grade" in cand:
                obj = cand
                break
        if obj is None and objs:
            obj = objs[-1]
    if not isinstance(obj, dict):
        return {
            "c1": "?",
            "quote": None,
            "reasoning": None,
            "hard_reject_flag": None,
            "transformation_tier": None,
            "think": think,
            "valid_json": False,
            "raw": raw,
        }

    c1_val = obj.get("c1", obj.get("grade"))
    if isinstance(c1_val, str) and c1_val.strip() in {"1", "2", "3", "4"}:
        c1_val = int(c1_val.strip())
    elif type(c1_val) is not int or c1_val not in (1, 2, 3, 4):
        c1_val = "?"
    quote = obj.get("quote")
    if not isinstance(quote, str):
        quote = None
    reasoning = obj.get("reasoning") or obj.get("reason") or obj.get("gap_check")
    return {
        "c1": c1_val,
        "quote": quote,
        "reasoning": reasoning if isinstance(reasoning, str) else None,
        "hard_reject_flag": obj.get("hard_reject_flag"),
        "transformation_tier": obj.get("transformation_tier"),
        "think": think,
        "valid_json": True,
        "raw": raw,
    }


def parse_pass2_response(raw: str) -> tuple[list[dict[str, Any]], bool]:
    """Extract Pass-2 listwise calibrator `grades` array robustly (handles fences/prose/nested JSON)."""
    cleaned, _ = strip_thinking(raw)
    obj = None
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and isinstance(parsed.get("grades"), list):
            obj = parsed
    except Exception:
        for cand in reversed(extract_json_objects(cleaned)):
            if isinstance(cand.get("grades"), list):
                obj = cand
                break
    if obj is None:
        return [], False
    return obj["grades"], True
