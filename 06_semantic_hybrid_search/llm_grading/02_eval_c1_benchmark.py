# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26.0",
#   "huggingface-hub>=0.25.0",
# ]
# ///
"""Reproducible C1 Thematic-Fit Benchmark Evaluator & Cryptographic Lock Verifier.

Verifies cross-OS (LF-normalized) SHA-256 locks across `artifacts/c1_dataset_lock.json` and
`artifacts/c1_frozen_config.json`, evaluates the deterministic `H0` retrieval-order baseline
(zero GPU required), and reproduces Pass-1 + Pass-2 LLM grading metrics and 10,000-resample
paired cluster bootstrap + Holm-Bonferroni significance tests.

Quick commands:
  # Fast zero-GPU CI verification of all SHA-256 locks & dataset integrity:
  uv run 06_semantic_hybrid_search/llm_grading/02_eval_c1_benchmark.py --verify-locks-only

  # Deterministic zero-GPU H0 retrieval-order baseline evaluation:
  uv run 06_semantic_hybrid_search/llm_grading/02_eval_c1_benchmark.py --baseline-only

  # Full Holdout benchmark evaluation (auto-selects CUDA / Apple Silicon oMLX / CPU):
  uv run 06_semantic_hybrid_search/llm_grading/02_eval_c1_benchmark.py \
    --split holdout --out-dir 06_semantic_hybrid_search/llm_grading/runs/holdout_eval
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from typing import Any

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = SCRIPT_DIR / "artifacts"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from c1_backends import (  # noqa: E402
    OpenAIBatchServerRunner,
    atomic_write_json,
    detect_hardware,
    grade_shortlists_chunk,
    resolve_auto_backend,
    resolve_effective_reasoning_effort,
    sha256_text,
    sha256_text_file,
)
from c1_metrics import (  # noqa: E402
    evaluate_predictions,
    holm_bonferroni,
    paired_cluster_bootstrap,
    paired_cluster_bootstrap_pooled_qwk,
)
from c1_prompts import get_system_prompts  # noqa: E402


def verify_all_locks() -> dict[str, Any]:
    """Verify cross-OS LF-normalized SHA-256 integrity of all locked datasets, prompts, and code files."""
    dataset_lock = json.loads((ARTIFACTS_DIR / "c1_dataset_lock.json").read_text(encoding="utf-8"))
    frozen_cfg = json.loads((ARTIFACTS_DIR / "c1_frozen_config.json").read_text(encoding="utf-8"))

    checks: dict[str, str] = {}
    for fname, expected in dataset_lock["sha256"].items():
        p = ARTIFACTS_DIR / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing locked benchmark file: {p}")
        actual = sha256_text_file(p)
        if actual != expected:
            raise RuntimeError(f"Dataset lock mismatch for {fname}: {actual} != {expected}")
        checks[f"artifacts/{fname}"] = actual

    for rel_name, expected in frozen_cfg["locked_code_sha256"].items():
        p = SCRIPT_DIR / rel_name
        if not p.exists():
            raise FileNotFoundError(f"Missing locked code/spec file: {p}")
        actual = sha256_text_file(p)
        if actual != expected:
            raise RuntimeError(f"Code lock mismatch for {rel_name}: {actual} != {expected}")
        checks[rel_name] = actual

    sys_p1, sys_p2 = get_system_prompts("policy_structured")
    sys_p1_gen, sys_p2_gen = get_system_prompts("general_query")
    prompt_actuals = {
        "pass1_policy_scorecard": sha256_text(sys_p1),
        "pass2_policy_calibrator": sha256_text(sys_p2),
        "pass1_general_scorecard": sha256_text(sys_p1_gen),
        "pass2_general_calibrator": sha256_text(sys_p2_gen),
    }
    for key, actual in prompt_actuals.items():
        expected = frozen_cfg["locked_prompt_sha256"][key]
        if actual != expected:
            raise RuntimeError(f"Prompt SHA-256 mismatch for {key}: {actual} != {expected}")
        checks[key] = actual

    # Verify structural invariants on both splits (0 within-shortlist duplicates, strict int 1..4 labels)
    for split_file in ("c1_dev_v1.json", "c1_holdout_v1.json"):
        shortlists = json.loads((ARTIFACTS_DIR / split_file).read_text(encoding="utf-8"))
        for sc in shortlists:
            rids = [c["record_id"] for c in sc["candidates"]]
            if len(rids) != len(set(rids)):
                raise RuntimeError(f"Duplicate record_id detected in {split_file}:{sc['case_key']}")
            for c in sc["candidates"]:
                if type(c["gold_c1"]) is not int or c["gold_c1"] not in (1, 2, 3, 4):
                    raise RuntimeError(f"Invalid gold_c1 in {split_file}:{sc['case_key']}:{c['record_id']}")

    return {"verified": True, "n_checks": len(checks), "hashes": checks}


def build_h0_predictions(shortlists: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Deterministic retrieval-order baseline (`H0`): accepts Rank #1 as top candidate."""
    preds: dict[tuple[str, str], dict[str, Any]] = {}
    for sc in shortlists:
        ck = sc["case_key"]
        for c in sc["candidates"]:
            rank = int(c["rank"])
            preds[(ck, c["record_id"])] = {
                "c1": 4 if rank == 1 else 1,
                "quote": None,
                "valid_json": True,
            }
    return preds


def compute_significance_vs_h0(
    eval_llm: dict[str, Any],
    eval_h0: dict[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired cluster bootstrap + Holm-Bonferroni comparing LLM grading vs H0 Search Order."""
    qwk_res = paired_cluster_bootstrap_pooled_qwk(
        eval_llm["per_shortlist"], eval_h0["per_shortlist"], n_boot=n_boot, seed=seed
    )
    metrics_list = [
        ("pooled_qwk", qwk_res),
        ("winner_in_gold_best", paired_cluster_bootstrap(eval_llm["per_shortlist"], eval_h0["per_shortlist"], "winner_in_gold_best", n_boot=n_boot, seed=seed)),
        ("regret", paired_cluster_bootstrap(eval_llm["per_shortlist"], eval_h0["per_shortlist"], "regret", n_boot=n_boot, seed=seed)),
        ("ndcg3", paired_cluster_bootstrap(eval_llm["per_shortlist"], eval_h0["per_shortlist"], "ndcg3", n_boot=n_boot, seed=seed)),
        ("pair_acc", paired_cluster_bootstrap(eval_llm["per_shortlist"], eval_h0["per_shortlist"], "pair_acc", n_boot=n_boot, seed=seed)),
    ]
    p_adj = holm_bonferroni([m[1]["p_value"] for m in metrics_list])
    out: dict[str, Any] = {}
    for (name, res), ph in zip(metrics_list, p_adj):
        out[name] = {**res, "p_holm": ph}
    return out


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Reproducible C1 Benchmark Evaluator & Lock Verifier (`uv run`).")
    ap.add_argument("--verify-locks-only", action="store_true", help="Verify all SHA-256 dataset/code/prompt locks and exit.")
    ap.add_argument("--baseline-only", action="store_true", help="Evaluate zero-GPU deterministic H0 retrieval-order baseline only.")
    ap.add_argument("--split", choices=["dev", "holdout", "both"], default="holdout")
    ap.add_argument(
        "--backend",
        choices=["auto", "omlx", "llama_server", "llama_server_cpu"],
        default="auto",
    )
    ap.add_argument("--model", default=None, help="Optional model id override.")
    ap.add_argument("--external-url", default=None)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--parallel", type=int, default=None)
    ap.add_argument("--reasoning-effort", default=None, help="Auto: 'minimal' locally, omitted for --external-url unless specified.")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--unpinned", action="store_true")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    lock_report = verify_all_locks()
    print(f"[LOCKS OK] Verified {lock_report['n_checks']} dataset, code, and prompt SHA-256 locks.")
    if args.verify_locks_only:
        return

    splits = ["dev", "holdout"] if args.split == "both" else [args.split]
    split_data = {
        s: json.loads((ARTIFACTS_DIR / f"c1_{s}_v1.json").read_text(encoding="utf-8"))
        for s in splits
    }

    h0_reports: dict[str, dict[str, Any]] = {}
    for s, shortlists in split_data.items():
        h0_eval = evaluate_predictions(shortlists, build_h0_predictions(shortlists), rank_only_baseline=True)
        h0_reports[s] = h0_eval
        print(
            f"[H0 {s.upper():7s}] Win@1={h0_eval['winner_best_at1']:.4f} "
            f"Regret={h0_eval['mean_regret_at1']:.4f} NDCG@3={h0_eval['shortlist_ndcg3']:.4f} "
            f"PairAcc(rank_order)={h0_eval['pairwise_concordance']:.4f} PooledQWK={h0_eval['pooled_qwk']:.4f}"
        )
    if args.baseline_only:
        return

    hw = detect_hardware()
    resolved_backend, eff_parallel, rationale = resolve_auto_backend(
        hw, args.backend, args.parallel, external_url=args.external_url
    )
    eff_re = resolve_effective_reasoning_effort(args.reasoning_effort, external=bool(args.external_url))
    print(f"[BACKEND ] selected={resolved_backend} parallel={eff_parallel} ({rationale})")
    api_key = os.environ.get(args.api_key_env) if args.external_url else None
    runner = OpenAIBatchServerRunner(
        backend=resolved_backend,
        model_id=args.model,
        parallel=eff_parallel,
        external_url=args.external_url,
        api_key=api_key,
        send_reasoning_effort=eff_re is not None,
        pinned=not args.unpinned,
    )
    print(f"[READY   ] {runner.load_seconds}s at {runner.base_url} (model={runner.model_id}, rev={runner.hf_model_revision})")

    summary_out: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "backend": runner.backend,
        "model": runner.model_id,
        "hf_model_repo": runner.hf_model_repo,
        "hf_model_revision": runner.hf_model_revision,
        "reasoning_effort": eff_re,
        "splits": {},
    }

    try:
        for s, shortlists in split_data.items():
            outs, timing = grade_shortlists_chunk(
                runner,
                shortlists,
                ctx_mode="policy_structured",
                pass2_calibration=True,
                ontology_guard=True,
                pass1_max_tokens=1536,
                pass2_max_tokens=2048,
                max_retries=2,
                reasoning_effort=eff_re,
                verbose=True,
            )
            preds_p1: dict[tuple[str, str], dict[str, Any]] = {}
            preds_p2: dict[tuple[str, str], dict[str, Any]] = {}
            for payload in outs:
                ck = payload["case_key"]
                for g in payload["grades"]:
                    rid = g["record_id"]
                    preds_p1[(ck, rid)] = {**g, "c1": g["c1_pass1"]}
                    preds_p2[(ck, rid)] = g

            eval_p1 = evaluate_predictions(shortlists, preds_p1)
            eval_p2 = evaluate_predictions(shortlists, preds_p2)
            sig_p2_vs_h0 = compute_significance_vs_h0(eval_p2, h0_reports[s])
            print(
                f"[PASS 1 {s.upper():7s}] PooledQWK={eval_p1['pooled_qwk']:.4f} Acc={eval_p1['exact_e2e']:.4f} "
                f"Win@1={eval_p1['winner_best_at1']:.4f} Regret={eval_p1['mean_regret_at1']:.4f} "
                f"NDCG@3={eval_p1['shortlist_ndcg3']:.4f} PairAcc={eval_p1['pairwise_concordance']:.4f} "
                f"JSON={eval_p1['valid_json_rate']:.4f} QuoteNorm={eval_p1['quote_norm_rate']:.4f}"
            )
            print(
                f"[PASS 2 {s.upper():7s}] PooledQWK={eval_p2['pooled_qwk']:.4f} Acc={eval_p2['exact_e2e']:.4f} "
                f"Win@1={eval_p2['winner_best_at1']:.4f} Regret={eval_p2['mean_regret_at1']:.4f} "
                f"NDCG@3={eval_p2['shortlist_ndcg3']:.4f} PairAcc={eval_p2['pairwise_concordance']:.4f} "
                f"JSON={eval_p2['valid_json_rate']:.4f} QuoteNorm={eval_p2['quote_norm_rate']:.4f}"
            )
            summary_out["splits"][s] = {
                "timing": timing,
                "h0_baseline": {k: v for k, v in h0_reports[s].items() if k != "per_shortlist"},
                "pass1": {k: v for k, v in eval_p1.items() if k != "per_shortlist"},
                "pass2": {k: v for k, v in eval_p2.items() if k != "per_shortlist"},
                "pass2_vs_h0_significance": sig_p2_vs_h0,
            }
            if args.out_dir:
                atomic_write_json(args.out_dir / f"eval_{s}_{runner.backend}_predictions.json", outs)
        if args.out_dir:
            atomic_write_json(args.out_dir / f"eval_{runner.backend}_summary.json", summary_out)
    finally:
        runner.close()


if __name__ == "__main__":
    main()
