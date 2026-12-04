# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26.0",
#   "pyarrow>=18.0.0",
#   "huggingface-hub>=0.25.0",
# ]
# ///
"""Optional Stage-5 Local LLM Thematic-Fit (`C1`) Grader & Shortlist Calibrator CLI.

Pure `uv run` entry point with automatic RAM/VRAM-aware backend selection (`--backend auto`):
  - NVIDIA CUDA GPU : `llama-server -ngl 99 --kv-unified` (requires llama.cpp >= b12611)
  - Apple Silicon   : `omlx serve --memory-guard safe` (`mlx-community/Inkling-2-Mini-oQ4e-mtp`)
  - CPU-only        : `llama-server -ngl 0 --kv-unified` (`Inkling-2-Mini-UD-Q4_K_M.gguf`)
  - External Server : `--external-url http://host:port` (vLLM, SGLang, llama-server, LM Studio, Ollama)

Supports three clean input modes:
  1. Single EO query (`--query "..."`): runs Hybrid Search Top-K via `04_search_cli.py`
     (or `--search-server`), enriches full canonical metadata, releases retrieval memory,
     and runs Pass 1 + Pass 2 LLM thematic-fit grading.
  2. Batch queries (`--queries-file batch.jsonl|.csv`): two-phase sequential execution —
     Phase 1 warms one `04_search_server.py` session to retrieve & checkpoint all shortlists,
     then shuts down the search server to release 100% of GPU/RAM before Phase 2 starts the LLM.
  3. Pre-retrieved shortlists (`--shortlists-json shortlists.json`): grades pre-computed
     candidate lists (including raw `04_search_cli.py --json` exports) with resumable atomic
     per-case checkpoints + `run_manifest.json`.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.request import Request, urlopen

import pyarrow.parquet as pq

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = Path(__file__).resolve().parent
SEARCH_DIR = SCRIPT_DIR.parent
REPO_ROOT = SEARCH_DIR.parent
DEFAULT_CANONICAL_PARQUET = REPO_ROOT / "03_harmonization" / "data" / "eo_l3_l4_canonical_products.parquet"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from c1_backends import (  # noqa: E402
    RETRY2_SEED,
    OpenAIBatchServerRunner,
    atomic_write_json,
    default_cache_dir,
    detect_hardware,
    free_port,
    grade_shortlists_chunk,
    resolve_auto_backend,
    resolve_effective_reasoning_effort,
    sha256_file,
    sha256_text,
)
from c1_prompts import RUBRIC_VERSION, clean_html, get_system_prompts  # noqa: E402

ENRICH_COLUMNS = [
    "record_id",
    "title",
    "description",
    "producing_institution",
    "processing_level",
    "product_ontology_class",
    "observation_domain_class",
]
RESERVED_FILENAMES = {"run_manifest", "_retrieved_shortlists"}


# ---------------------------------------------------------------------------
# Strict CSV/JSONL Parsing & Case-Key Hygiene Helpers
# ---------------------------------------------------------------------------

def parse_opt_str(val: Any, default: str | None) -> str | None:
    if val is None:
        return default
    s = str(val).strip()
    return s if s else default


def parse_opt_num(val: Any, cast: Callable[[Any], Any], default: Any) -> Any:
    if val is None:
        return default
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        return cast(s)
    return cast(val)


def parse_opt_bool(val: Any, default: bool) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if not s:
        return default
    if s in ("true", "1", "yes", "y", "on"):
        return True
    if s in ("false", "0", "no", "n", "off"):
        return False
    raise ValueError(f"Invalid boolean value in batch input: {val!r}")


def parse_opt_levels(val: Any, default: list[str] | None) -> list[str] | None:
    if val is None:
        return default
    if isinstance(val, list):
        cleaned = [str(x).strip().upper() for x in val if str(x).strip()]
        return cleaned or default
    s = str(val).strip()
    if not s:
        return default
    parts = [p.strip().upper() for p in re.split(r"[,;\s]+", s) if p.strip()]
    return parts or default


def sanitize_filename(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "case"


def validate_unique_case_keys(items: list[dict[str, Any]]) -> None:
    """Reject duplicate case_keys, sanitized filename collisions, or reserved filenames upfront."""
    seen_keys: set[str] = set()
    seen_fnames: dict[str, str] = {}
    for item in items:
        ck = str(item["case_key"])
        if ck in seen_keys:
            raise ValueError(f"Duplicate case_key in batch input: {ck!r}")
        seen_keys.add(ck)
        fname = sanitize_filename(ck)
        if fname in RESERVED_FILENAMES:
            raise ValueError(f"case_key {ck!r} maps to reserved output filename {fname!r}")
        if fname in seen_fnames:
            raise ValueError(
                f"Sanitized filename collision ({fname}.json) between case_keys {seen_fnames[fname]!r} and {ck!r}"
            )
        seen_fnames[fname] = ck


def load_canonical_lookup(parquet_path: Path | None) -> tuple[dict[str, dict[str, Any]], str | None]:
    """Load the 7 thematic metadata columns from canonical Parquet keyed by `record_id`."""
    if parquet_path is None or not parquet_path.exists():
        return {}, None
    schema_names = set(pq.read_schema(parquet_path).names)
    cols = [c for c in ENRICH_COLUMNS if c in schema_names]
    tbl = pq.read_table(parquet_path, columns=cols)
    rows = {str(r["record_id"]): r for r in tbl.to_pylist()}
    return rows, sha256_file(parquet_path)


def enrich_candidates(
    raw_items: list[dict[str, Any]],
    canon: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Enrich candidate dicts with full description, institution, level, ontology & domain."""
    cards: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw_items, 1):
        rid = str(item["record_id"] if isinstance(item, dict) else item)
        if rid in seen:
            continue
        seen.add(rid)
        rank = int(item.get("rank", idx)) if isinstance(item, dict) and item.get("rank") is not None else idx
        row = canon.get(rid, {})
        raw_desc = (
            row.get("description")
            or (item.get("description_full") if isinstance(item, dict) else None)
            or (item.get("description") if isinstance(item, dict) else None)
        )
        desc = clean_html(raw_desc)
        title = clean_html(
            row.get("title") or (item.get("title") if isinstance(item, dict) else None) or rid
        )
        cards.append({
            "rank": rank,
            "record_id": rid,
            "title": title,
            "producing_institution": row.get("producing_institution") or (item.get("producing_institution") if isinstance(item, dict) else None),
            "processing_level": row.get("processing_level") or (item.get("processing_level") if isinstance(item, dict) else None),
            "product_ontology_class": row.get("product_ontology_class") or (item.get("product_ontology_class") if isinstance(item, dict) else None),
            "observation_domain_class": row.get("observation_domain_class") or (item.get("observation_domain_class") if isinstance(item, dict) else None),
            "description_full": desc[:2400],
        })
    return cards


def _search_mode_from_args(args: argparse.Namespace) -> str:
    if args.bm25_only:
        return "bm25"
    if args.rerank == "none":
        return "hybrid"
    if args.rerank == "qwen3-0.6b":
        return "qwen3-0.6b"
    return "jina-v3.5"


def retrieve_single_query_via_cli(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Run `04_search_cli.py --json` as an isolated subprocess so retrieval memory exits cleanly."""
    uv_bin = shutil.which("uv") or "uv"
    cmd = [
        uv_bin, "run", str(SEARCH_DIR / "04_search_cli.py"),
        "--query", args.query,
        "--top-k", str(args.top_k),
        "--rerank", args.rerank,
        "--eo-scope", args.eo_scope,
        "--json",
    ]
    if args.search_server:
        cmd.extend(["--server", args.search_server])
    if args.bm25_only:
        cmd.append("--bm25-only")
    if args.pool:
        cmd.extend(["--pool", args.pool])
    if args.geo:
        cmd.extend(["--geo", args.geo])
    if args.max_grid_m is not None:
        cmd.extend(["--max-grid-m", str(args.max_grid_m)])
    if args.min_end_year is not None:
        cmd.extend(["--min-end-year", str(args.min_end_year)])
    if args.level:
        cmd.append("--level")
        cmd.extend(args.level)
    if args.hard_limits:
        cmd.append("--hard-limits")

    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"04_search_cli.py failed (exit {res.returncode}):\n{res.stderr.strip() or res.stdout.strip()}"
        )
    data = json.loads(res.stdout)
    return list(data.get("results") or [])


def _post_search_server(base_url: str, body: dict[str, Any]) -> list[dict[str, Any]]:
    req = Request(
        f"{base_url.rstrip('/')}/api/search",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    with urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return list(data.get("results") or [])


def load_queries_file(path: Path) -> list[dict[str, Any]]:
    """Load batch queries from `.jsonl` or `.csv`."""
    rows: list[dict[str, Any]] = []
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            for idx, row in enumerate(csv.DictReader(f), 1):
                q = (row.get("query") or row.get("output") or "").strip()
                if not q:
                    continue
                ck = (row.get("case_key") or row.get("id") or f"q_{idx:04d}").strip()
                rows.append({**row, "case_key": ck, "query": q, "output": (row.get("output") or q).strip()})
    else:
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            q = str(obj.get("query") or obj.get("output") or "").strip()
            if not q:
                continue
            ck = str(obj.get("case_key") or obj.get("id") or f"q_{idx:04d}").strip()
            rows.append({**obj, "case_key": ck, "query": q, "output": str(obj.get("output") or q).strip()})
    return rows


def build_search_request_body(row: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Build a schema-valid `POST /api/search` payload safely from CSV/JSONL row + CLI defaults."""
    return {
        "query": row["query"],
        "mode": parse_opt_str(row.get("mode"), _search_mode_from_args(args)),
        "pool": parse_opt_str(row.get("pool"), args.pool),
        "geo": parse_opt_str(row.get("geo"), args.geo),
        "max_grid_m": parse_opt_num(row.get("max_grid_m"), float, args.max_grid_m),
        "eo_scope": parse_opt_str(row.get("eo_scope"), args.eo_scope),
        "levels": parse_opt_levels(row.get("levels"), args.level),
        "min_end_year": parse_opt_num(row.get("min_end_year"), int, args.min_end_year),
        "hard_limits": parse_opt_bool(row.get("hard_limits"), args.hard_limits),
        "top_k": parse_opt_num(row.get("top_k"), int, args.top_k),
    }


def retrieve_batch_sequentially(
    query_rows: list[dict[str, Any]],
    args: argparse.Namespace,
    canon: dict[str, dict[str, Any]],
    log_dir: Path,
) -> list[dict[str, Any]]:
    """Phase 1: Warm single-session retrieval via temporary `04_search_server.py` (or `--search-server`),
    enrich all required metadata columns, then shut down the temporary search server before Phase 2.
    """
    proc: subprocess.Popen | None = None
    log_fh = None
    base_url = args.search_server.rstrip("/") if args.search_server else None

    try:
        if not base_url:
            port = free_port()
            base_url = f"http://127.0.0.1:{port}"
            uv_bin = shutil.which("uv") or "uv"
            cmd = [
                uv_bin, "run", str(SEARCH_DIR / "04_search_server.py"),
                "--host", "127.0.0.1",
                "--port", str(port),
            ]
            if args.bm25_only:
                cmd.append("--bm25-only")
            elif args.rerank in ("jina-v3.5", "qwen3-0.6b"):
                cmd.extend(["--preload-reranker", args.rerank])
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"search_server_{port}.log"
            log_fh = log_path.open("w", encoding="utf-8")
            print(f"[PHASE 1] Starting temporary warm search server at {base_url} ...", file=sys.stderr)
            proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
            deadline = time.time() + 300
            ready = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"04_search_server.py exited early ({proc.returncode}); see {log_path}")
                try:
                    with urlopen(f"{base_url}/api/status", timeout=2) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.5)
            if not ready:
                raise RuntimeError(f"04_search_server.py health timeout; see {log_path}")

        scenarios: list[dict[str, Any]] = []
        for idx, row in enumerate(query_rows, 1):
            body = build_search_request_body(row, args)
            raw_results = _post_search_server(base_url, body)
            cards = enrich_candidates(raw_results, canon)
            sc = {
                "case_key": row["case_key"],
                "query": row["query"],
                "output": row.get("output") or row["query"],
                "category": parse_opt_str(row.get("monitoring_category") or row.get("category"), args.monitoring_category),
                "application_need": parse_opt_str(row.get("application_need"), args.application_need),
                "policy_context": parse_opt_str(row.get("policy_context") or row.get("treaty"), args.context),
                "treaty": parse_opt_str(row.get("treaty"), "") or "",
                "target": parse_opt_str(row.get("target"), "") or "",
                "indicator": parse_opt_str(row.get("indicator"), "") or "",
                "evidence_requirement": parse_opt_str(row.get("evidence_requirement"), args.evidence_requirement),
                "candidates": cards,
            }
            scenarios.append(sc)
            print(f"  [PHASE 1] Retrieved {idx}/{len(query_rows)}: {row['case_key']} ({len(cards)} candidates)", file=sys.stderr)
        return scenarios
    finally:
        if proc is not None and proc.poll() is None:
            print("[PHASE 1] Terminating temporary search server to free RAM/VRAM before LLM phase...", file=sys.stderr)
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        if log_fh is not None:
            log_fh.close()


def load_shortlists_json(path: Path, canon: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Load pre-retrieved shortlists JSON (also accepts direct `04_search_cli.py --json` output)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = [raw] if isinstance(raw, dict) else list(raw)
    scenarios: list[dict[str, Any]] = []
    for idx, sc in enumerate(items, 1):
        ck = str(sc.get("case_key") or sc.get("id") or f"case_{idx:04d}")
        raw_cands = sc.get("candidates")
        if raw_cands is None:
            raw_cands = sc.get("products")
        if raw_cands is None:
            raw_cands = sc.get("results")
        cands = enrich_candidates(raw_cands or [], canon)
        scenarios.append({
            **sc,
            "case_key": ck,
            "output": sc.get("output") or sc.get("query") or "",
            "candidates": cands,
        })
    return scenarios


def infer_ctx_mode(scenarios: list[dict[str, Any]], requested: str) -> str:
    if requested != "auto":
        return requested
    has_policy = any(bool(sc.get("treaty") or sc.get("target") or sc.get("indicator")) for sc in scenarios)
    return "policy_structured" if has_policy else "general_query"


def _build_empty_result(sc: dict[str, Any], ctx_mode: str, catalogue_sha: str | None) -> dict[str, Any]:
    sys_p1, sys_p2 = get_system_prompts(ctx_mode)
    return {
        "case_key": sc["case_key"],
        "query": sc.get("output") or sc.get("query") or "",
        "provenance": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "rubric_version": RUBRIC_VERSION,
            "backend": "skipped_no_candidates",
            "model": None,
            "hf_model_repo": "",
            "hf_model_revision": "",
            "ctx_mode": ctx_mode,
            "pass1_prompt_sha256": sha256_text(sys_p1),
            "pass2_listwise": False,
            "pass2_prompt_sha256": sha256_text(sys_p2),
            "reasoning_effort": None,
            "retry2_seed": RETRY2_SEED,
            "ontology_guard": True,
            "catalogue_parquet_sha256": catalogue_sha,
        },
        "pass2_audit": None,
        "winner": {
            "status": "NO_CANDIDATES",
            "winner_record_id": None,
            "winner_c1": None,
            "winner_rank": None,
            "n_unresolved": 0,
        },
        "grades": [],
    }


def print_single_result_table(result: dict[str, Any]) -> None:
    w = result["winner"]
    print(f"\nQuery : {result['query']}")
    print(
        f"Winner: {w['status']} | record_id={w.get('winner_record_id')} | "
        f"C1={w.get('winner_c1')} | rank={w.get('winner_rank')} | unresolved={w.get('n_unresolved', 0)}"
    )
    if not result["grades"]:
        print("(No candidate records retrieved for this query/filter combination.)")
        return
    print("-" * 104)
    print(f"{'Rank':>4}  {'C1':>2}  {'P1':>2}  {'Q':>1}  {'Record ID':<42}  {'Title'}")
    print("-" * 104)
    ordered = sorted(
        result["grades"],
        key=lambda g: (g["c1"] if type(g["c1"]) is int else 0, -int(g["rank"])),
        reverse=True,
    )
    for g in ordered:
        q_ok = "Y" if g.get("quote_norm_ok") else "N"
        rid = str(g["record_id"])[:42]
        title = str(g["title"])[:46]
        print(f"{g['rank']:>4}  {str(g['c1']):>2}  {str(g['c1_pass1']):>2}  {q_ok:>1}  {rid:<42}  {title}")
    print("-" * 104)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage-5 Local LLM Thematic-Fit (C1) Grader & Shortlist Calibrator (`uv run`)."
    )
    ap.add_argument("--query", "-q", default=None, help="Single EO information need (runs Hybrid Search Top-K -> LLM C1).")
    ap.add_argument("--queries-file", type=Path, default=None, help="Batch `.jsonl` or `.csv` of queries (two-phase sequential).")
    ap.add_argument("--shortlists-json", type=Path, default=None, help="Pre-retrieved shortlists JSON (skips retrieval).")
    ap.add_argument("--output-dir", type=Path, default=None, help="Directory for resumable checkpoint JSONs + run_manifest.json.")
    ap.add_argument("--output-json", type=Path, default=None, help="Optional file path to save single-query JSON result.")
    ap.add_argument(
        "--catalogue-parquet",
        type=Path,
        default=DEFAULT_CANONICAL_PARQUET,
        help="Canonical catalogue Parquet for metadata enrichment (default: 03_harmonization/data/eo_l3_l4_canonical_products.parquet).",
    )

    ap.add_argument("--context", default=None, help="Optional policy or application context for --query.")
    ap.add_argument("--monitoring-category", default="Systematic or baseline EO monitoring", help="Monitoring scope (e.g. 'Systematic or baseline EO monitoring' or 'Event-based post-disaster damage grading').")
    ap.add_argument("--application-need", default=None, help="Optional application-need clarification for --query.")
    ap.add_argument("--evidence-requirement", default=None, help="Optional mandatory technical/evidence requirement.")
    ap.add_argument("--ctx-mode", choices=["auto", "general_query", "policy_structured"], default="auto")

    ap.add_argument("--search-server", default=None, help="Optional URL of a running 04_search_server.py instance.")
    ap.add_argument("--top-k", "-k", type=int, default=10, help="Top-K retrieved candidates to grade (default: 10).")
    ap.add_argument("--rerank", choices=["jina-v3.5", "qwen3-0.6b", "none"], default="jina-v3.5", help="Retrieval Stage-2 reranker (jina-v3.5 = CC BY-NC 4.0; qwen3-0.6b / none = Apache-2.0).")
    ap.add_argument("--bm25-only", action="store_true", help="Use zero-model DuckDB BM25 retrieval only.")
    ap.add_argument("--pool", choices=["copernicus_services", "eu_non_copernicus", "non_eu"], default=None)
    ap.add_argument("--geo", choices=["global", "europe"], default=None)
    ap.add_argument("--max-grid-m", type=float, default=None)
    ap.add_argument("--min-end-year", type=int, default=None)
    ap.add_argument("--level", nargs="+", choices=["L3", "L4"], default=None)
    ap.add_argument("--eo-scope", choices=["all", "eo_and_hybrid", "strict_eo"], default="all")
    ap.add_argument("--hard-limits", action="store_true", help="Enforce verified hard-limits during retrieval.")

    ap.add_argument(
        "--backend",
        choices=["auto", "omlx", "llama_server", "llama_server_cpu"],
        default="auto",
        help="Default `auto`: CUDA (llama-server -ngl 99) -> Apple Silicon (oMLX) -> CPU (llama-server -ngl 0).",
    )
    ap.add_argument("--model", default=None, help="Optional model id override (auto-resolved per local backend; defaults to 'Inkling-2-Mini' on --external-url).")
    ap.add_argument("--external-url", default=None, help="Connect to an already-running OpenAI-compatible server (e.g. http://127.0.0.1:8000).")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable holding Bearer token for --external-url.")
    ap.add_argument("--parallel", type=int, default=None, help="Concurrent LLM requests (default: RAM/VRAM auto-scaled, or 8 for --external-url).")
    ap.add_argument("--chunk-shortlists", type=int, default=16, help="Checkpoint batch size in batch mode.")
    ap.add_argument("--pass1-max-tokens", type=int, default=1536)
    ap.add_argument("--pass2-max-tokens", type=int, default=2048)
    ap.add_argument("--max-retries", type=int, default=2, help="Adaptive doubling retries for truncated/broken JSON outputs.")
    ap.add_argument(
        "--reasoning-effort",
        default=None,
        help="Reasoning effort (auto: 'minimal' for local Inkling-2-Mini backends, omitted for --external-url unless explicitly specified; pass 'none' to disable).",
    )
    ap.add_argument("--no-pass2", dest="pass2", action="store_false", default=True, help="Disable Pass-2 listwise shortlist calibration.")
    ap.add_argument("--no-ontology-guard", dest="ontology_guard", action="store_false", default=True, help="Disable deterministic non_eo_contextual -> C1=1 guard.")
    ap.add_argument("--unpinned", action="store_true", help="Allow unpinned latest upstream commits/HF snapshots instead of locked revisions.")
    ap.add_argument("--limit", type=int, default=None, help="Limit number of batch scenarios to grade.")
    ap.add_argument("--force", action="store_true", help="Overwrite existing checkpoints in --output-dir.")
    ap.add_argument("--json", action="store_true", help="Emit strict machine-readable JSON on stdout.")
    ap.add_argument("--detect-only", action="store_true", help="Print detected hardware & selected backend, then exit.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    hw = detect_hardware()
    resolved_backend, eff_parallel, rationale = resolve_auto_backend(
        hw, args.backend, args.parallel, external_url=args.external_url
    )

    if args.detect_only:
        info = {
            "hardware": hw,
            "selected_backend": resolved_backend,
            "effective_parallel": eff_parallel,
            "rationale": rationale,
        }
        if args.json:
            print(json.dumps(info, indent=2))
        else:
            print(
                f"[HARDWARE] os={hw['os']} arch={hw['arch']} ram_gb={hw['ram_gb']} "
                f"cuda={hw['has_cuda']} vram_gb={hw['cuda_vram_gb']} apple_silicon={hw['is_apple_silicon']} "
                f"llama_build={hw['llama_server_build']}"
            )
            print(f"[BACKEND ] selected={resolved_backend} parallel={eff_parallel} ({rationale})")
        return

    modes_set = sum(bool(x) for x in (args.query, args.queries_file, args.shortlists_json))
    if modes_set != 1:
        raise SystemExit("Specify exactly one of `--query`, `--queries-file`, or `--shortlists-json` (or `--detect-only`).")

    if (args.queries_file or args.shortlists_json) and not args.output_dir:
        raise SystemExit("`--output-dir` is required for `--queries-file` and `--shortlists-json` batch modes.")

    if not args.external_url:
        if hw["ram_gb"] is not None and hw["ram_gb"] < 20 and not hw["has_cuda"]:
            print(
                "[WARNING ] Detected <20 GB system RAM. Running a 15-16 GB Q4 26B model locally may swap or OOM; "
                "consider `--external-url` to connect to a remote GPU server.",
                file=sys.stderr,
            )
        if resolved_backend == "llama_server_cpu":
            print(
                "[WARNING ] CPU-only fallback selected (`llama-server -ngl 0`). Grading a 10-card shortlist on CPU "
                "takes several minutes; consider GPU hosting or `--external-url` for large batches.",
                file=sys.stderr,
            )

    canon, catalogue_sha = load_canonical_lookup(args.catalogue_parquet)

    # Phase 1: Retrieve / load scenarios BEFORE starting local LLM server (zero RAM/VRAM overlap)
    if args.query:
        print(f"[PHASE 1] Retrieving Top-{args.top_k} candidates via Hybrid Search (mode={_search_mode_from_args(args)})...", file=sys.stderr)
        raw_results = retrieve_single_query_via_cli(args)
        cards = enrich_candidates(raw_results, canon)
        scenarios = [{
            "case_key": "query_0001",
            "query": args.query,
            "output": args.query,
            "category": args.monitoring_category,
            "application_need": args.application_need,
            "policy_context": args.context,
            "evidence_requirement": args.evidence_requirement,
            "candidates": cards,
        }]
    elif args.queries_file:
        query_rows = load_queries_file(args.queries_file)
        if args.limit is not None:
            query_rows = query_rows[: args.limit]
        validate_unique_case_keys(query_rows)
        out_dir = args.output_dir
        assert out_dir is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        pending_rows = [
            r for r in query_rows
            if args.force or not (out_dir / f"{sanitize_filename(r['case_key'])}.json").exists()
        ]
        if not pending_rows:
            print(f"[DONE] All {len(query_rows)} queries already checkpointed in {out_dir}.", file=sys.stderr)
            return

        # Reuse cached Phase-1 retrievals on resume instead of re-booting search server & clobbering file
        cache_path = out_dir / "_retrieved_shortlists.json"
        cached_by_key: dict[str, dict[str, Any]] = {}
        if cache_path.exists() and not args.force:
            try:
                for sc in json.loads(cache_path.read_text(encoding="utf-8")):
                    cached_by_key[str(sc["case_key"])] = sc
            except Exception:
                cached_by_key = {}

        to_retrieve = [r for r in pending_rows if r["case_key"] not in cached_by_key]
        if to_retrieve:
            fresh = retrieve_batch_sequentially(to_retrieve, args, canon, log_dir=out_dir / "_logs")
            for sc in fresh:
                cached_by_key[sc["case_key"]] = sc
            ordered_all = [cached_by_key[r["case_key"]] for r in query_rows if r["case_key"] in cached_by_key]
            atomic_write_json(cache_path, ordered_all)
        else:
            print(f"[PHASE 1] Reusing {len(pending_rows)} cached retrieved shortlists from {cache_path}.", file=sys.stderr)
        scenarios = [cached_by_key[r["case_key"]] for r in pending_rows]
    else:
        assert args.shortlists_json is not None
        all_scenarios = load_shortlists_json(args.shortlists_json, canon)
        if args.limit is not None:
            all_scenarios = all_scenarios[: args.limit]
        validate_unique_case_keys(all_scenarios)
        out_dir = args.output_dir
        assert out_dir is not None
        out_dir.mkdir(parents=True, exist_ok=True)
        scenarios = [
            sc for sc in all_scenarios
            if args.force or not (out_dir / f"{sanitize_filename(sc['case_key'])}.json").exists()
        ]
        if not scenarios:
            print(f"[DONE] All shortlists already checkpointed in {out_dir}.", file=sys.stderr)
            return

    ctx_mode = infer_ctx_mode(scenarios, args.ctx_mode)

    # Short-circuit cleanly before booting 16 GB LLM server if zero candidates were retrieved
    if not any(sc["candidates"] for sc in scenarios):
        print("[PHASE 2] Zero candidates retrieved across all pending scenarios; skipping LLM load.", file=sys.stderr)
        if args.query:
            result = _build_empty_result(scenarios[0], ctx_mode, catalogue_sha)
            if args.output_json:
                atomic_write_json(args.output_json, result)
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print_single_result_table(result)
            return
        assert args.output_dir is not None
        for sc in scenarios:
            atomic_write_json(
                args.output_dir / f"{sanitize_filename(sc['case_key'])}.json",
                _build_empty_result(sc, ctx_mode, catalogue_sha),
            )
        return

    api_key = os.environ.get(args.api_key_env) if args.external_url else None
    eff_re = resolve_effective_reasoning_effort(args.reasoning_effort, external=bool(args.external_url))
    send_re = eff_re is not None

    print(
        f"[PHASE 2] Starting LLM backend={resolved_backend} parallel={eff_parallel} "
        f"ctx_mode={ctx_mode} reasoning_effort={eff_re} ...",
        file=sys.stderr,
    )
    runner = OpenAIBatchServerRunner(
        backend=resolved_backend,
        model_id=args.model,
        parallel=eff_parallel,
        external_url=args.external_url,
        api_key=api_key,
        send_reasoning_effort=send_re,
        log_dir=(args.output_dir / "_logs") if args.output_dir else (default_cache_dir() / "logs"),
        pinned=not args.unpinned,
    )
    print(
        f"[PHASE 2] Server ready in {runner.load_seconds}s at {runner.base_url} "
        f"(model={runner.model_id}, rev={runner.hf_model_revision})",
        file=sys.stderr,
    )

    sys_p1, sys_p2 = get_system_prompts(ctx_mode)
    run_started_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_start = time.perf_counter()
    total_p1_retries = total_p1_broken = total_p2_retries = total_p2_broken = 0
    done = 0

    try:
        if args.query:
            outs, stats = grade_shortlists_chunk(
                runner,
                scenarios,
                ctx_mode=ctx_mode,
                pass2_calibration=args.pass2,
                ontology_guard=args.ontology_guard,
                pass1_max_tokens=args.pass1_max_tokens,
                pass2_max_tokens=args.pass2_max_tokens,
                max_retries=args.max_retries,
                reasoning_effort=eff_re,
                catalogue_parquet_sha256=catalogue_sha,
                verbose=True,
            )
            result = {**outs[0], "timing": stats}
            if args.output_json:
                atomic_write_json(args.output_json, result)
            if args.json:
                print(json.dumps(result, indent=2, ensure_ascii=False))
            else:
                print_single_result_table(result)
            return

        assert args.output_dir is not None
        out_dir = args.output_dir
        for start in range(0, len(scenarios), args.chunk_shortlists):
            chunk = scenarios[start : start + args.chunk_shortlists]
            outs, stats = grade_shortlists_chunk(
                runner,
                chunk,
                ctx_mode=ctx_mode,
                pass2_calibration=args.pass2,
                ontology_guard=args.ontology_guard,
                pass1_max_tokens=args.pass1_max_tokens,
                pass2_max_tokens=args.pass2_max_tokens,
                max_retries=args.max_retries,
                reasoning_effort=eff_re,
                catalogue_parquet_sha256=catalogue_sha,
                verbose=True,
            )
            total_p1_retries += sum(stats["pass1"]["retry_counts"])
            total_p1_broken += stats["pass1"]["still_broken_after_retries"]
            total_p2_retries += sum(stats["pass2"]["retry_counts"])
            total_p2_broken += stats["pass2"]["still_broken_after_retries"]
            for payload in outs:
                fname = f"{sanitize_filename(payload['case_key'])}.json"
                atomic_write_json(out_dir / fname, payload)
                done += 1
            elapsed = time.perf_counter() - t_start
            print(
                f"[CHECKPOINT] {done}/{len(scenarios)} shortlists | "
                f"pass1={stats['pass1']['wall_s']:.1f}s pass2={stats['pass2']['wall_s']:.1f}s | elapsed={elapsed/60:.1f}m",
                file=sys.stderr,
            )

        manifest = {
            "started_at_utc": run_started_utc,
            "completed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "wall_seconds": round(time.perf_counter() - t_start, 2),
            "rubric_version": RUBRIC_VERSION,
            "backend": runner.backend,
            "parallel": eff_parallel,
            "model": runner.model_id,
            "hf_model_repo": runner.hf_model_repo,
            "hf_model_revision": runner.hf_model_revision,
            "ctx_mode": ctx_mode,
            "pass1_prompt_sha256": sha256_text(sys_p1),
            "pass2_listwise": args.pass2,
            "pass2_prompt_sha256": sha256_text(sys_p2) if args.pass2 else None,
            "reasoning_effort": eff_re,
            "retry2_seed": RETRY2_SEED,
            "catalogue_parquet_sha256": catalogue_sha,
            "n_shortlists_processed": done,
            "pass1_total_retries": total_p1_retries,
            "pass1_still_broken": total_p1_broken,
            "pass2_total_retries": total_p2_retries,
            "pass2_still_broken": total_p2_broken,
        }
        atomic_write_json(out_dir / "run_manifest.json", manifest)
        if args.json:
            print(json.dumps(manifest, indent=2, ensure_ascii=False))
    finally:
        runner.close()


if __name__ == "__main__":
    main()
