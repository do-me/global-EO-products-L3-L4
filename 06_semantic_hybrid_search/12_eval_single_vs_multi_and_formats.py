# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "duckdb>=1.5.0",
#   "huggingface_hub>=0.30.0",
#   "mlx>=0.32.3; sys_platform == 'darwin' and platform_machine == 'arm64'",
#   "mlx-lm>=0.25.0; sys_platform == 'darwin' and platform_machine == 'arm64'",
#   "mlx-vlm>=0.8.0; sys_platform == 'darwin' and platform_machine == 'arm64'",
#   "torch>=2.4.0; sys_platform != 'darwin' or platform_machine != 'arm64'",
#   "numpy>=1.26.0",
#   "pandas>=2.2.0",
#   "pyarrow>=18.0.0",
#   "safetensors>=0.4.0",
#   "scipy>=1.13.0",
#   "tokenizers>=0.21.0",
#   "transformers>=5.18.0",
# ]
# ///
"""12. Single-Variable vs Multi-Family Stratification, Dual-Variable Decomposition & Holdout B Query-Format Ablation.

Strict scientific discipline:
  - Zero training or tuning on any holdout: verifies the immutable `artifacts/frozen_v4_config.json`
    SHA-256 locks and reuses `10_run_blind_holdouts.py` helpers verbatim on locked HuggingFace snapshots.
  - Part A: Stratifies all three locked suites (`Dev-45`, `Holdout A`, `Holdout B`) into
    single-family (`n_expected_families == 1`) vs multi-family (`n_expected_families > 1`)
    with 10,000-draw paired bootstrap 95% CIs and Holm-Bonferroni significance tests.
  - Part B: Uses Holdout B's 7 bundled dual-variable queries twice — once as multi-variable
    bundled queries (locked `v4.3-standalone` baseline) and once decomposed into 14 atomic
    single-variable queries (evaluated individually and via zero-parameter round-robin fusion,
    and combined with Holdout B's 53 native single-variable queries into a 67-query pure
    single-variable benchmark).
  - Part C: Verifies bit-exact parity on locked Holdout B `F3` and summarizes the public
    5-format x 5-retriever query-format ablation overall (`N=60`) and on single-family (`N=44`)
    and native single-variable (`N=53`) slices.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = SCRIPT_DIR / "artifacts"

sys.path.insert(0, str(SCRIPT_DIR))
from eo_search_lib import (  # noqa: E402
    DuckDBLexicalIndex,
    compute_catalogue_content_sha256,
    ensure_hf_model_snapshot,
    ensure_search_indexes,
    holm_bonferroni_adjust,
    load_dense_embedder,
    resolve_device,
    verify_index_alignment,
)

_ev06_spec = importlib.util.spec_from_file_location("ev06", SCRIPT_DIR / "06_eval_rerankers.py")
_ev06 = importlib.util.module_from_spec(_ev06_spec)
assert _ev06_spec and _ev06_spec.loader
_ev06_spec.loader.exec_module(_ev06)

_ev10_spec = importlib.util.spec_from_file_location("ev10", SCRIPT_DIR / "10_run_blind_holdouts.py")
_ev10 = importlib.util.module_from_spec(_ev10_spec)
assert _ev10_spec and _ev10_spec.loader
_ev10_spec.loader.exec_module(_ev10)

load_reranker = _ev06.load_reranker
clear_device_cache = _ev06.clear_device_cache
blend_rrf_and_rerank = _ev06.blend_rrf_and_rerank
sha256_file = _ev10.sha256_file
eval_ranking_metrics = _ev10.eval_ranking_metrics
encode_queries_solo_timed = _ev10.encode_queries_solo_timed
run_stage1_for_suite = _ev10.run_stage1_for_suite

# The 7 Holdout B queries that bundle two distinct biophysical/infrastructure variables.
DUAL_VARIABLE_SPLIT_SPECS: dict[str, list[dict[str, str]]] = {
    "HB18_SEAGRASS_AND_BLUE_CARBON": [
        {
            "atomic_id": "HB18_A1_SEAGRASS_EXTENT",
            "family_id": "seagrass_extent",
            "query": "High-resolution coastal marine mapping of submerged seagrass meadow extent and benthic seagrass habitat distribution",
        },
        {
            "atomic_id": "HB18_A2_BLUE_CARBON_WETLANDS",
            "family_id": "blue_carbon_wetlands",
            "query": "High-resolution coastal tidal wetland and mangrove blue carbon organic carbon storage and stock maps",
        },
    ],
    "HB53_GLOBAL_RIVER_WIDTHS_AND_DISCHARGE": [
        {
            "atomic_id": "HB53_A1_RIVER_WIDTHS",
            "family_id": "grwl_river_widths",
            "query": "Global satellite-derived river channel width vector databases mapping inland river centerline morphology and surface extent",
        },
        {
            "atomic_id": "HB53_A2_RIVER_DISCHARGE",
            "family_id": "swot_river_discharge",
            "query": "Global spaceborne radar altimetry river discharge reach datasets estimating continental river flow rates from orbit",
        },
    ],
    "HB54_GLOBAL_SOIL_TEXTURE_PH_EROSION": [
        {
            "atomic_id": "HB54_A1_SOIL_TEXTURE_PH",
            "family_id": "openlandmap_soil_phys",
            "query": "Global gridded terrestrial soil property maps of sand and clay texture fractions, bulk density, and soil pH",
        },
        {
            "atomic_id": "HB54_A2_SOIL_EROSION",
            "family_id": "soil_erosion_maps",
            "query": "Gridded satellite and geospatial maps quantifying rainfall erosivity and rainfall-driven soil erosion risk across land surfaces",
        },
    ],
    "HB55_DRY_MATTER_PRODUCTIVITY_AND_VOD": [
        {
            "atomic_id": "HB55_A1_DRY_MATTER_PRODUCTIVITY",
            "family_id": "clms_dmp",
            "query": "Global 10-daily satellite dry matter productivity rasters monitoring terrestrial vegetation biomass growth rates over land",
        },
        {
            "atomic_id": "HB55_A2_MICROWAVE_VOD",
            "family_id": "microwave_vod",
            "query": "Global long-term passive microwave satellite vegetation optical depth records measuring canopy water content and live-fuel leaf moisture",
        },
    ],
    "HB57_STORM_SURGE_AND_FLOOD_HAZARD": [
        {
            "atomic_id": "HB57_A1_STORM_SURGE",
            "family_id": "global_storm_surge",
            "query": "Global hindcasts and projections of coastal storm surge water levels and extreme sea level return periods",
        },
        {
            "atomic_id": "HB57_A2_FLOOD_HAZARD",
            "family_id": "global_flood_hazard",
            "query": "Global gridded flood hazard frequency, spatial distribution, and return-period inundation exposure maps over land",
        },
    ],
    "HB59_GLOBAL_WIND_ENERGY_AND_POWER_PLANTS": [
        {
            "atomic_id": "HB59_A1_WIND_ENERGY_RESOURCE",
            "family_id": "global_wind_atlas",
            "query": "Global high-resolution wind energy resource datasets providing wind power density, wind capacity factor, and air density",
        },
        {
            "atomic_id": "HB59_A2_POWER_PLANT_INVENTORY",
            "family_id": "global_power_plant_db",
            "query": "Global geolocated electricity power generation facility inventories recording plant locations, energy sources, and installed capacity",
        },
    ],
    "HB60_ECOREGIONS_AND_PROTECTED_AREAS": [
        {
            "atomic_id": "HB60_A1_ECOREGIONS",
            "family_id": "terrestrial_marine_ecoregions",
            "query": "Global terrestrial and marine biogeographic ecoregion boundary polygons classifying major ecological biomes and habitat realms",
        },
        {
            "atomic_id": "HB60_A2_PROTECTED_AREAS",
            "family_id": "natura2000_protected",
            "query": "High-resolution European statutory protected conservation site rasters delineating legally designated biodiversity habitats and protected areas",
        },
    ],
}

ANTI_LEAK_BLOCKLIST = [
    "landsat", "grwl", "swot", "openlandmap", "clms", "copernicus", "vodca", "vod2lfmc",
    "ciesin", "chrr", "global wind atlas", "wri", "natura", "natura 2000", "noaa", "nasa",
    "esa", "sentinel", "modis", "emit", "gedi", "icesat", "chirps", "imerg", "era5",
]

CORE_SYSTEMS = [
    "02_BM25_PreFilter_GenericCollapse",
    "04_Dense_768d_GenericCollapse",
    "06_Stage1_HybridRRF_GenericCollapse",
    "10_Frozen_Apache2_Qwen3_Top50_RRFBlend",
    "08_Frozen_Best_JinaV35_Top50_RRFBlend",
]

SYSTEM_SHORT = {
    "02_BM25_PreFilter_GenericCollapse": "BM25+Col",
    "04_Dense_768d_GenericCollapse": "Dense+Col",
    "06_Stage1_HybridRRF_GenericCollapse": "Hybrid+Col",
    "10_Frozen_Apache2_Qwen3_Top50_RRFBlend": "Qwen3-0.6B",
    "08_Frozen_Best_JinaV35_Top50_RRFBlend": "Jina-v3.5",
}


def verify_frozen_config() -> dict[str, Any]:
    cfg = json.loads((ARTIFACTS_DIR / "frozen_v4_config.json").read_text(encoding="utf-8"))
    expected_sha = cfg.get("locked_artifact_sha256", cfg["code_and_index_sha256"])
    cat_pq = ARTIFACTS_DIR / "full_catalogue.parquet"
    if not cat_pq.exists():
        cat_pq = SCRIPT_DIR.parent / "03_harmonization" / "data" / "eo_l3_l4_canonical_products.parquet"
    check_paths = {
        "eo_search_lib.py": SCRIPT_DIR / "eo_search_lib.py",
        "06_eval_rerankers.py": SCRIPT_DIR / "06_eval_rerankers.py",
        "full_catalogue.parquet": cat_pq,
        "full_embeddings_bf16.npz": ARTIFACTS_DIR / "full_embeddings_bf16.npz",
        "policy_retrieval_benchmark.json": ARTIFACTS_DIR / "policy_retrieval_benchmark.json",
        "holdout_a_external_benchmark.json": ARTIFACTS_DIR / "holdout_a_external_benchmark.json",
        "holdout_b_blind_benchmark.json": ARTIFACTS_DIR / "holdout_b_blind_benchmark.json",
    }
    for k, p in check_paths.items():
        if k in expected_sha:
            actual = sha256_file(p)
            assert actual == expected_sha[k], f"SHA-256 mismatch for {k}: {actual} vs {expected_sha[k]}"
    return cfg


def paired_bootstrap_and_perm(a: np.ndarray, b: np.ndarray, n_draws: int = 10000, seed: int = 2026) -> dict[str, float]:
    diff = (a - b) * 100.0
    n = len(diff)
    mean_diff = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_draws, n))
    boot_means = diff[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_draws, n))
    perm_means = (signs * diff[None, :]).mean(axis=1)
    p_val = float((np.sum(np.abs(perm_means) >= abs(mean_diff) - 1e-12) + 1) / (n_draws + 1))
    return {
        "delta_pp": mean_diff,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "p_raw": p_val,
        "wins": int(np.sum(diff > 1e-9)),
        "ties": int(np.sum(np.abs(diff) <= 1e-9)),
        "losses": int(np.sum(diff < -1e-9)),
    }


def round_robin_interleave(lists: list[list[int]], limit: int = 50) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    max_len = max((len(x) for x in lists), default=0)
    for pos in range(max_len):
        for lst in lists:
            if pos < len(lst):
                doc_idx = lst[pos]
                if doc_idx not in seen:
                    seen.add(doc_idx)
                    out.append(doc_idx)
                    if len(out) >= limit:
                        return out
    return out


def lint_dual_variable_splits() -> None:
    for atomics in DUAL_VARIABLE_SPLIT_SPECS.values():
        for a in atomics:
            q_low = a["query"].lower()
            wc = len(a["query"].split())
            assert 12 <= wc <= 20, f"{a['atomic_id']} word count {wc} outside 12-20"
            for banned in ANTI_LEAK_BLOCKLIST:
                if re.search(rf"\b{re.escape(banned)}\b", q_low):
                    raise AssertionError(f"Brand leak '{banned}' in {a['atomic_id']}: {a['query']}")


def run_part_a_stratification() -> tuple[pd.DataFrame, pd.DataFrame]:
    suites = [
        ("Dev-45", "policy_retrieval_benchmark.json", "dev45_v4_per_task.csv"),
        ("Holdout_A", "holdout_a_external_benchmark.json", "holdout_a_v4_per_task.csv"),
        ("Holdout_B", "holdout_b_blind_benchmark.json", "holdout_b_v4_per_task.csv"),
    ]
    summary_rows: list[dict[str, Any]] = []
    sig_rows: list[dict[str, Any]] = []

    for suite_name, bm_file, per_task_file in suites:
        bm = json.loads((ARTIFACTS_DIR / bm_file).read_text(encoding="utf-8"))
        fam_cnt = {q["query_id"]: len(q["expected_families"]) for q in bm["queries"]}
        df = pd.read_csv(ARTIFACTS_DIR / per_task_file)

        slices: list[tuple[str, set[str]]] = [
            ("all", set(fam_cnt.keys())),
            ("single_family", {qid for qid, c in fam_cnt.items() if c == 1}),
            ("multi_family", {qid for qid, c in fam_cnt.items() if c > 1}),
        ]
        if suite_name == "Holdout_B":
            dual_set = set(DUAL_VARIABLE_SPLIT_SPECS.keys())
            slices.append(("single_variable_native", set(fam_cnt.keys()) - dual_set))
            slices.append(("dual_variable_bundled", dual_set))

        for slice_name, qids in slices:
            sub = df[df["item_id"].isin(qids)]
            for sys_name in CORE_SYSTEMS:
                s = sub[sub["system"] == sys_name]
                summary_rows.append(
                    {
                        "suite": suite_name,
                        "slice": slice_name,
                        "n_queries": len(qids),
                        "system": sys_name,
                        "system_short": SYSTEM_SHORT[sys_name],
                        "fam_ndcg_10": round(float(s["fam_ndcg_10"].mean() * 100.0), 2),
                        "p_at_1": round(float(s["hit_1"].mean() * 100.0), 2),
                        "mrr_10": round(float(s["mrr_10"].mean() * 100.0), 2),
                        "fam_r_10": round(float(s["fam_r_10"].mean() * 100.0), 2),
                        "hit_10": round(float(s["hit_10"].mean() * 100.0), 2),
                    }
                )

            if len(qids) >= 10 and slice_name in ("single_family", "multi_family", "single_variable_native"):
                comparisons = [
                    ("Jina_vs_Hybrid", "08_Frozen_Best_JinaV35_Top50_RRFBlend", "06_Stage1_HybridRRF_GenericCollapse"),
                    ("Qwen3_vs_Hybrid", "10_Frozen_Apache2_Qwen3_Top50_RRFBlend", "06_Stage1_HybridRRF_GenericCollapse"),
                    ("Jina_vs_Qwen3", "08_Frozen_Best_JinaV35_Top50_RRFBlend", "10_Frozen_Apache2_Qwen3_Top50_RRFBlend"),
                ]
                raw_ps = []
                temp = []
                ordered = sorted(qids)
                for comp_name, sys_a, sys_b in comparisons:
                    sa = sub[sub["system"] == sys_a].set_index("item_id").loc[ordered]["fam_ndcg_10"].to_numpy()
                    sb = sub[sub["system"] == sys_b].set_index("item_id").loc[ordered]["fam_ndcg_10"].to_numpy()
                    st = paired_bootstrap_and_perm(sa, sb)
                    raw_ps.append(st["p_raw"])
                    temp.append((comp_name, st))
                adj_ps = holm_bonferroni_adjust(raw_ps)
                for (comp_name, st), ph in zip(temp, adj_ps):
                    sig_rows.append(
                        {
                            "suite": suite_name,
                            "slice": slice_name,
                            "n_queries": len(qids),
                            "comparison": comp_name,
                            "delta_ndcg10_pp": round(st["delta_pp"], 2),
                            "ci_lo": round(st["ci_lo"], 2),
                            "ci_hi": round(st["ci_hi"], 2),
                            "p_raw": round(st["p_raw"], 4),
                            "p_holm": round(ph, 4),
                            "wins": st["wins"],
                            "ties": st["ties"],
                            "losses": st["losses"],
                        }
                    )

    sum_df = pd.DataFrame(summary_rows)
    sig_df = pd.DataFrame(sig_rows)
    sum_df.to_csv(ARTIFACTS_DIR / "v4_single_vs_multi_stratification.csv", index=False)
    sig_df.to_csv(ARTIFACTS_DIR / "v4_single_vs_multi_significance.csv", index=False)
    return sum_df, sig_df


def run_part_b_dual_variable_decomposition(cfg: dict[str, Any], device_req: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    lint_dual_variable_splits()
    hb = json.loads((ARTIFACTS_DIR / "holdout_b_blind_benchmark.json").read_text(encoding="utf-8"))
    hb_by_id = {q["query_id"]: q for q in hb["queries"]}
    hb_per_task = pd.read_csv(ARTIFACTS_DIR / "holdout_b_v4_per_task.csv")

    atomic_items: list[dict[str, Any]] = []
    for parent_id, atomics in DUAL_VARIABLE_SPLIT_SPECS.items():
        pq = hb_by_id[parent_id]
        fam_map = {f["family_id"]: f for f in pq["expected_families"]}
        for a in atomics:
            atomic_items.append(
                {
                    "query_id": a["atomic_id"],
                    "parent_query_id": parent_id,
                    "domain": pq["domain"],
                    "query": a["query"],
                    "filters": pq["filters"],
                    "expected_families": [fam_map[a["family_id"]]],
                }
            )

    split_json = {
        "benchmark_name": "Holdout B Dual-Variable Atomic Single-Variable Decomposition (7 Bundled -> 14 Atomic)",
        "source_benchmark": "holdout_b_blind_benchmark.json",
        "n_parent_dual_queries": len(DUAL_VARIABLE_SPLIT_SPECS),
        "n_atomic_single_variable_queries": len(atomic_items),
        "atomic_queries": atomic_items,
    }
    (ARTIFACTS_DIR / "holdout_b_dual_variable_split.json").write_text(
        json.dumps(split_json, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    device = resolve_device(device_req)
    ensure_search_indexes(ARTIFACTS_DIR, require_dense=True, allow_download=True)
    cat_pq = ARTIFACTS_DIR / "full_catalogue.parquet"
    if not cat_pq.exists():
        cat_pq = SCRIPT_DIR.parent / "03_harmonization" / "data" / "eo_l3_l4_canonical_products.parquet"

    df = pd.read_parquet(cat_pq)
    rid_by_idx = df["record_id"].tolist()
    z = np.load(ARTIFACTS_DIR / "full_embeddings_bf16.npz", allow_pickle=True)
    vecs = z["embeddings_f16"].astype(np.float32)
    vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
    generic_sigs = [str(s) for s in z["family_sigs"].tolist()]
    lex = DuckDBLexicalIndex(str(ARTIFACTS_DIR / "full_bm25.duckdb"), read_only=True)
    verify_index_alignment(df, lex_index=lex, emb_npz=z, catalogue_path=cat_pq)
    expected_sha = cfg.get("locked_artifact_sha256", cfg["code_and_index_sha256"])
    if "catalogue_content_sha256" in expected_sha:
        assert compute_catalogue_content_sha256(df) == expected_sha["catalogue_content_sha256"]
    if "bm25_content_sha256" in expected_sha:
        assert lex.compute_content_sha256() == expected_sha["bm25_content_sha256"]

    locked_revs = cfg.get("locked_model_revisions") or {}
    s1_cfg = cfg["stage1"]
    s2_best = cfg["stage2_frozen_systems"]["primary_best_quality"]
    s2_qwen = cfg["stage2_frozen_systems"]["permissive_apache2"]
    active_embed_mid = s1_cfg["dense_model_mlx"] if device == "mlx" else s1_cfg["dense_model_pytorch"]
    active_jina_mid = s2_best["model_mlx"] if device == "mlx" else s2_best["model_pytorch"]
    active_qwen_mid = s2_qwen["model_mlx"] if device == "mlx" else s2_qwen["model_pytorch"]
    snaps: dict[str, str] = {}
    for mid in (active_embed_mid, active_jina_mid, active_qwen_mid):
        exp_rev = locked_revs.get(mid)
        target_rev = exp_rev if (exp_rev and exp_rev != "unresolved") else None
        snap_dir, got_rev = ensure_hf_model_snapshot(mid, revision=target_rev)
        if target_rev:
            assert got_rev == target_rev
        snaps[mid] = str(snap_dir)

    # Stage 0 + Stage 1 (exact frozen v4.3-standalone helpers)
    enc, _, _ = load_dense_embedder(device=device, model_id=snaps[active_embed_mid])
    _ = enc.encode_queries(["warmup satellite query"], max_length=256)
    qv, qms = encode_queries_solo_timed(enc, [x["query"] for x in atomic_items])
    del enc
    clear_device_cache(device)

    s1 = run_stage1_for_suite(atomic_items, qv, qms, df, vecs, generic_sigs, lex, cfg)

    # Stage 2A: Jina v3.5
    jina, _, _ = load_reranker(
        "jina-v3.5",
        device=device,
        max_doc_length=int(s2_best["max_doc_length"]),
        model_id=snaps[active_jina_mid],
    )
    _ = jina.score_candidates("warmup", ["warmup 1", "warmup 2"])
    jina_b50 = []
    for qi, it in enumerate(atomic_items):
        c50, d50 = s1["hybrid_col50"][qi], s1["docs50"][qi]
        sc50 = jina.score_candidates(it["query"], d50) if d50 else []
        jina_b50.append(
            blend_rrf_and_rerank(
                c50,
                sc50,
                rrf_k=int(s2_best["blend"]["rrf_k"]),
                w_rrf=float(s2_best["blend"]["w_rrf"]),
                w_rerank=float(s2_best["blend"]["w_rerank"]),
            )
            if c50
            else []
        )
    del jina
    clear_device_cache(device)

    # Stage 2B: Qwen3-0.6B
    qwen, _, _ = load_reranker(
        "qwen3-0.6b",
        device=device,
        verify_exactness=(device == "mlx"),
        model_id=snaps[active_qwen_mid],
    )
    _ = qwen.score_candidates("warmup", ["warmup 1"], batch_size=1, max_length=128)
    qwen_b50 = []
    for qi, it in enumerate(atomic_items):
        c50, d50 = s1["hybrid_col50"][qi], s1["docs50"][qi]
        sc50 = qwen.score_candidates(it["query"], d50, batch_size=8, max_length=int(s2_qwen["max_length"])) if d50 else []
        qwen_b50.append(
            blend_rrf_and_rerank(
                c50,
                sc50,
                rrf_k=int(s2_qwen["blend"]["rrf_k"]),
                w_rrf=float(s2_qwen["blend"]["w_rrf"]),
                w_rerank=float(s2_qwen["blend"]["w_rerank"]),
            )
            if c50
            else []
        )
    del qwen
    clear_device_cache(device)

    rankings_by_sys = {
        "02_BM25_PreFilter_GenericCollapse": s1["bm25_col"],
        "04_Dense_768d_GenericCollapse": s1["dense_col"],
        "06_Stage1_HybridRRF_GenericCollapse": s1["hybrid_col50"],
        "10_Frozen_Apache2_Qwen3_Top50_RRFBlend": qwen_b50,
        "08_Frozen_Best_JinaV35_Top50_RRFBlend": jina_b50,
    }
    aid_to_qi = {it["query_id"]: qi for qi, it in enumerate(atomic_items)}

    atomic_rows: list[dict[str, Any]] = []
    for qi, it in enumerate(atomic_items):
        fam_sets = {f["family_id"]: set(f["record_ids"]) for f in it["expected_families"]}
        for sys_name in CORE_SYSTEMS:
            m = eval_ranking_metrics(rankings_by_sys[sys_name][qi], rid_by_idx, fam_sets)
            atomic_rows.append(
                {
                    "atomic_id": it["query_id"],
                    "parent_query_id": it["parent_query_id"],
                    "domain": it["domain"],
                    "system": sys_name,
                    "system_short": SYSTEM_SHORT[sys_name],
                    **m,
                }
            )
    atomic_df = pd.DataFrame(atomic_rows)
    atomic_df.to_csv(ARTIFACTS_DIR / "holdout_b_dual_atomic_n14_per_task.csv", index=False)

    native_single_ids = sorted(set(hb_by_id.keys()) - set(DUAL_VARIABLE_SPLIT_SPECS.keys()))
    comp_rows: list[dict[str, Any]] = []
    for sys_name in CORE_SYSTEMS:
        b7 = hb_per_task[(hb_per_task["system"] == sys_name) & (hb_per_task["item_id"].isin(DUAL_VARIABLE_SPLIT_SPECS.keys()))]
        rr_metrics = []
        for pid, atomics in DUAL_VARIABLE_SPLIT_SPECS.items():
            pq = hb_by_id[pid]
            fam_sets = {f["family_id"]: set(f["record_ids"]) for f in pq["expected_families"]}
            fused_rr = round_robin_interleave(
                [rankings_by_sys[sys_name][aid_to_qi[a["atomic_id"]]] for a in atomics],
                limit=50,
            )
            rr_metrics.append(eval_ranking_metrics(fused_rr, rid_by_idx, fam_sets))
        rr_df = pd.DataFrame(rr_metrics)
        a14 = atomic_df[atomic_df["system"] == sys_name]
        n53 = hb_per_task[(hb_per_task["system"] == sys_name) & (hb_per_task["item_id"].isin(native_single_ids))]
        n67_ndcg = pd.concat([n53["fam_ndcg_10"], a14["fam_ndcg_10"]], ignore_index=True)
        n67_p1 = pd.concat([n53["hit_1"], a14["hit_1"]], ignore_index=True)
        n67_hit10 = pd.concat([n53["hit_10"], a14["hit_10"]], ignore_index=True)
        n67_famr10 = pd.concat([n53["fam_r_10"], a14["fam_r_10"]], ignore_index=True)

        for view_name, n_q, ndcg, p1, famr, hit10 in [
            ("Dual7_Bundled_Locked", 7, b7["fam_ndcg_10"].mean(), b7["hit_1"].mean(), b7["fam_r_10"].mean(), b7["hit_10"].mean()),
            ("Dual7_Decomposed_RR_Fused", 7, rr_df["fam_ndcg_10"].mean(), rr_df["hit_1"].mean(), rr_df["fam_r_10"].mean(), rr_df["hit_10"].mean()),
            ("Dual7_Atomic_Individual_N14", 14, a14["fam_ndcg_10"].mean(), a14["hit_1"].mean(), a14["fam_r_10"].mean(), a14["hit_10"].mean()),
            ("HoldoutB_PureSingleVar_N67", 67, n67_ndcg.mean(), n67_p1.mean(), n67_famr10.mean(), n67_hit10.mean()),
        ]:
            comp_rows.append(
                {
                    "view": view_name,
                    "n_queries": n_q,
                    "system": sys_name,
                    "system_short": SYSTEM_SHORT[sys_name],
                    "fam_ndcg_10": round(float(ndcg * 100.0), 2),
                    "p_at_1": round(float(p1 * 100.0), 2),
                    "fam_r_10": round(float(famr * 100.0), 2),
                    "hit_10": round(float(hit10 * 100.0), 2),
                }
            )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(ARTIFACTS_DIR / "holdout_b_dual_variable_decomposition_summary.csv", index=False)
    return atomic_df, comp_df


def run_part_c_format_summary() -> pd.DataFrame:
    per_task_path = ARTIFACTS_DIR / "holdout_b_query_format_per_task.csv"
    df = pd.read_csv(per_task_path)
    hb = json.loads((ARTIFACTS_DIR / "holdout_b_blind_benchmark.json").read_text(encoding="utf-8"))
    single_fam_ids = {q["query_id"] for q in hb["queries"] if len(q["expected_families"]) == 1}
    native_single_var_ids = set(q["query_id"] for q in hb["queries"]) - set(DUAL_VARIABLE_SPLIT_SPECS.keys())

    # Bit-exact parity assertion against locked Holdout B F3
    hb_locked = pd.read_csv(ARTIFACTS_DIR / "holdout_b_v4_per_task.csv")
    locked_jina = hb_locked[hb_locked["system"] == "08_Frozen_Best_JinaV35_Top50_RRFBlend"]["fam_ndcg_10"].mean() * 100.0
    f3_jina = df[(df["format"] == "F3_Concise_Biophysical") & (df["system"] == "Jina-v3.5")]["fam_ndcg_10"].mean() * 100.0
    assert abs(locked_jina - f3_jina) < 1e-6, f"F3 parity mismatch: locked={locked_jina} vs ablation={f3_jina}"

    rows = []
    for slice_name, qset in [
        ("all_60", set(q["query_id"] for q in hb["queries"])),
        ("single_family_44", single_fam_ids),
        ("single_variable_53", native_single_var_ids),
    ]:
        sub = df[df["item_id"].isin(qset)]
        for fmt in [
            "F1_Terse_Keywords",
            "F2_Short_Noun_Phrase",
            "F3_Concise_Biophysical",
            "F4_Verbose_Policy_Narrative",
            "F5_Unfiltered_Control",
        ]:
            for sys_s in ["BM25+Col", "Dense+Col", "Hybrid+Col", "Qwen3-0.6B", "Jina-v3.5"]:
                s = sub[(sub["format"] == fmt) & (sub["system"] == sys_s)]
                rows.append(
                    {
                        "slice": slice_name,
                        "n_queries": len(qset),
                        "format": fmt,
                        "system": sys_s,
                        "fam_ndcg_10": round(float(s["fam_ndcg_10"].mean() * 100.0), 2),
                        "p_at_1": round(float(s["hit_1"].mean() * 100.0), 2),
                        "hit_10": round(float(s["hit_10"].mean() * 100.0), 2),
                    }
                )
    out = pd.DataFrame(rows)
    out.to_csv(ARTIFACTS_DIR / "holdout_b_query_format_by_slice.csv", index=False)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "mlx", "cuda", "mps", "cpu"])
    args = parser.parse_args()

    cfg = verify_frozen_config()
    print(f"[OK] Verified immutable frozen_v4_config.json ({cfg['protocol_version']})", flush=True)

    sum_df, sig_df = run_part_a_stratification()
    print("\n=== PART A: Single-Family vs Multi-Family Stratification (Core Systems) ===", flush=True)
    print(sum_df[sum_df["system_short"].isin(["Hybrid+Col", "Qwen3-0.6B", "Jina-v3.5"])].to_string(index=False), flush=True)
    print("\n=== PART A: Paired Bootstrap + Holm-Bonferroni Significance ===", flush=True)
    print(sig_df.to_string(index=False), flush=True)

    _, comp_df = run_part_b_dual_variable_decomposition(cfg, args.device)
    print("\n=== PART B: Holdout B Dual-Variable Decomposition (7 Bundled -> 14 Atomic & Pure Single-Variable N=67) ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)

    fmt_df = run_part_c_format_summary()
    print("\n=== PART C: Holdout B Query-Format Ablation (Single-Family N=44 slice, Fam-nDCG@10 %) ===", flush=True)
    piv = fmt_df[fmt_df["slice"] == "single_family_44"].pivot(index="format", columns="system", values="fam_ndcg_10")
    print(piv[["BM25+Col", "Dense+Col", "Hybrid+Col", "Qwen3-0.6B", "Jina-v3.5"]].to_string(), flush=True)


if __name__ == "__main__":
    main()
