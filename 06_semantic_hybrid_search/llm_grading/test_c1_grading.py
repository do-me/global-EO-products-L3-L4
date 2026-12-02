# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "numpy>=1.26.0",
#   "pyarrow>=18.0.0",
# ]
# ///
"""Offline unit & mock-server integration test suite for `06_semantic_hybrid_search/llm_grading/`.

Runs in <1 second with zero GPU, zero network calls, and zero model downloads:
  uv run 06_semantic_hybrid_search/llm_grading/test_c1_grading.py
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from c1_backends import (
    OpenAIBatchServerRunner,
    RETRY2_SEED,
    atomic_write_json,
    deduplicate_candidates,
    grade_shortlists_chunk,
    parse_llama_server_build,
    resolve_auto_backend,
    resolve_effective_reasoning_effort,
    select_winner,
    sha256_text_file,
    validate_and_extract_pass2_grades,
)
from c1_metrics import (
    evaluate_predictions,
    holm_bonferroni,
    is_valid_c1_int,
    paired_cluster_bootstrap,
    paired_cluster_bootstrap_pooled_qwk,
    verify_quote,
)
from c1_prompts import (
    build_card_context,
    build_pass2_payload,
    get_system_prompts,
    parse_pass2_response,
    parse_single_response,
)

# Load CLI module helpers without executing main()
_cli_spec = importlib.util.spec_from_file_location("grade_c1_cli", SCRIPT_DIR / "01_grade_c1_cli.py")
assert _cli_spec and _cli_spec.loader
_cli = importlib.util.module_from_spec(_cli_spec)
_cli_spec.loader.exec_module(_cli)


class TestHardwareAndBackendResolution(unittest.TestCase):
    def test_cuda_selects_llama_server_scaled_by_vram(self):
        hw_48 = {
            "os": "Linux", "arch": "x86_64", "ram_gb": 64.0,
            "has_cuda": True, "cuda_gpus": ["A6000, 49140"], "cuda_vram_gb": 48.0,
            "is_apple_silicon": False, "has_llama_server": True,
        }
        self.assertEqual(resolve_auto_backend(hw_48, "auto", None)[:2], ("llama_server", 8))
        self.assertEqual(resolve_auto_backend({**hw_48, "cuda_vram_gb": 24.0}, "auto", None)[:2], ("llama_server", 4))
        self.assertEqual(resolve_auto_backend({**hw_48, "cuda_vram_gb": 16.0}, "auto", None)[:2], ("llama_server", 2))

    def test_apple_silicon_scales_parallel_by_ram(self):
        base = {
            "os": "Darwin", "arch": "arm64", "has_cuda": False, "cuda_gpus": [],
            "cuda_vram_gb": None, "is_apple_silicon": True, "has_llama_server": True,
        }
        self.assertEqual(resolve_auto_backend({**base, "ram_gb": 128.0}, "auto", None)[:2], ("omlx", 24))
        self.assertEqual(resolve_auto_backend({**base, "ram_gb": 64.0}, "auto", None)[:2], ("omlx", 16))
        self.assertEqual(resolve_auto_backend({**base, "ram_gb": 48.0}, "auto", None)[:2], ("omlx", 8))
        self.assertEqual(resolve_auto_backend({**base, "ram_gb": 32.0}, "auto", None)[:2], ("omlx", 4))
        self.assertEqual(resolve_auto_backend({**base, "ram_gb": 24.0}, "auto", None)[:2], ("omlx", 2))

    def test_external_url_defaults_parallel_8_and_reasoning_effort_opt_in(self):
        hw_mac = {"os": "Darwin", "arch": "arm64", "ram_gb": 128.0, "has_cuda": False, "cuda_gpus": [], "cuda_vram_gb": None, "is_apple_silicon": True}
        self.assertEqual(
            resolve_auto_backend(hw_mac, "auto", None, external_url="http://127.0.0.1:8000")[:2],
            ("external_url", 8),
        )
        self.assertEqual(
            resolve_auto_backend(hw_mac, "auto", 12, external_url="http://127.0.0.1:8000")[:2],
            ("external_url", 12),
        )
        self.assertEqual(resolve_effective_reasoning_effort(None, external=False), "minimal")
        self.assertIsNone(resolve_effective_reasoning_effort(None, external=True))
        self.assertEqual(resolve_effective_reasoning_effort("minimal", external=True), "minimal")
        self.assertIsNone(resolve_effective_reasoning_effort("none", external=False))

    def test_cpu_fallback_parallel_validation_and_platform_guard(self):
        hw = {
            "os": "Windows", "arch": "amd64", "ram_gb": 16.0, "has_cuda": False,
            "cuda_gpus": [], "cuda_vram_gb": None, "is_apple_silicon": False, "has_llama_server": False,
        }
        self.assertEqual(resolve_auto_backend(hw, "auto", None)[:2], ("llama_server_cpu", 2))
        self.assertEqual(parse_llama_server_build("version: 1.1.0 (build 12774, commit 171527522)"), 12774)
        self.assertEqual(parse_llama_server_build("llama.cpp b12611"), 12611)
        with self.assertRaises(ValueError):
            resolve_auto_backend(hw, "auto", 0)
        with self.assertRaises(ValueError):
            resolve_auto_backend(hw, "auto", -2)
        with patch("c1_backends.is_apple_silicon_host", return_value=False):
            with self.assertRaises(RuntimeError) as ctx:
                OpenAIBatchServerRunner(backend="omlx", parallel=4)
            self.assertIn("Apple Silicon", str(ctx.exception))


class TestCliCsvAndBatchHygiene(unittest.TestCase):
    def test_csv_parsers_handle_false_blank_and_levels_lists(self):
        self.assertFalse(_cli.parse_opt_bool("false", True))
        self.assertFalse(_cli.parse_opt_bool("0", True))
        self.assertFalse(_cli.parse_opt_bool("no", True))
        self.assertTrue(_cli.parse_opt_bool("true", False))
        self.assertTrue(_cli.parse_opt_bool("", True))  # blank preserves CLI default
        self.assertEqual(_cli.parse_opt_levels("L3,L4", None), ["L3", "L4"])
        self.assertEqual(_cli.parse_opt_levels("L3", None), ["L3"])
        self.assertEqual(_cli.parse_opt_levels("", ["L4"]), ["L4"])
        self.assertEqual(_cli.parse_opt_num("", float, 300.0), 300.0)
        self.assertEqual(_cli.parse_opt_num("  ", int, 2024), 2024)
        self.assertEqual(_cli.parse_opt_num("250", float, 300.0), 250.0)

        fake_args = argparse.Namespace(
            bm25_only=False, rerank="jina-v3.5", pool="copernicus_services", geo="global",
            max_grid_m=300.0, eo_scope="all", level=["L3"], min_end_year=2020,
            hard_limits=True, top_k=10,
        )
        body = _cli.build_search_request_body(
            {"query": "water", "hard_limits": "false", "levels": "L3,L4", "max_grid_m": "", "geo": "  "},
            fake_args,
        )
        self.assertFalse(body["hard_limits"])
        self.assertEqual(body["levels"], ["L3", "L4"])
        self.assertEqual(body["max_grid_m"], 300.0)
        self.assertEqual(body["geo"], "global")

    def test_unique_case_key_and_filename_collision_validation(self):
        _cli.validate_unique_case_keys([{"case_key": "a1"}, {"case_key": "a2"}])
        with self.assertRaises(ValueError):
            _cli.validate_unique_case_keys([{"case_key": "flood/eu"}, {"case_key": "flood:eu"}])
        with self.assertRaises(ValueError):
            _cli.validate_unique_case_keys([{"case_key": "run_manifest"}])
        with self.assertRaises(ValueError):
            _cli.validate_unique_case_keys([{"case_key": "dup"}, {"case_key": "dup"}])

    def test_load_shortlists_json_accepts_search_cli_results_format(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "search_out.json"
            p.write_text(json.dumps({
                "query": "Global mangrove extent",
                "results": [{"rank": 1, "record_id": "test::1", "title": "Mangrove Map"}],
            }), encoding="utf-8")
            scs = _cli.load_shortlists_json(p, {})
            self.assertEqual(len(scs), 1)
            self.assertEqual(scs[0]["candidates"][0]["record_id"], "test::1")


class TestContextBarrierDualModeAndParsers(unittest.TestCase):
    def test_general_query_mode_works_without_treaty_fields(self):
        sc = {"query": "Global 30m mangrove extent"}
        card = {
            "record_id": "test::mangrove", "title": "Global Mangrove Watch",
            "producing_institution": "JAXA", "processing_level": "L3",
            "product_ontology_class": "eo_thematic_or_biophysical",
            "observation_domain_class": "terrestrial",
            "description_full": "Global mangrove forest extent.",
            "adjudicated_output_grid_meters": 25,
            "temporal_start_year": 1996,
        }
        ctx = build_card_context(sc, card, ctx_mode="general_query")
        self.assertEqual(ctx["requested_eo_output"], "Global 30m mangrove extent")
        self.assertNotIn("treaty", ctx)
        self.assertNotIn("adjudicated_output_grid_meters", json.dumps(ctx))
        p1, p2 = get_system_prompts("general_query")
        self.assertIn("user's Earth Observation (EO) information need", p1)
        self.assertIn("ONE Earth Observation (EO) information need", p2)

        body2 = build_pass2_payload(sc, [(1, card, {"c1": 4, "quote": "Global mangrove", "reasoning": "direct"})], ctx_mode="general_query")
        self.assertNotIn("treaty", body2)
        self.assertEqual(body2["requested_eo_output"], "Global 30m mangrove extent")

    def test_policy_structured_hides_operational_metadata(self):
        sc = {
            "treaty": "Paris Agreement", "target": "T1", "indicator": "I1",
            "category": "Monitoring", "application_need": "Need", "output": "Forest map",
            "evidence_requirement": None,
        }
        card = {
            "record_id": "test::123", "title": "Forest Map", "producing_institution": "ESA",
            "processing_level": "L3", "product_ontology_class": "eo_thematic_or_biophysical",
            "observation_domain_class": "terrestrial", "description_full": "Global forest extent.",
            "adjudicated_output_grid_meters": 1000, "geographic_coverage_class": "regional",
            "temporal_start_year": 2000, "temporal_end_year": 2015,
        }
        ctx = build_card_context(sc, card, "policy_structured")
        flat = json.dumps(ctx)
        self.assertIn("test::123", flat)
        for forbidden in ("adjudicated_output_grid_meters", "geographic_coverage_class", "temporal_start_year", "1000", "2015"):
            self.assertNotIn(forbidden, flat)

    def test_bool_rejection_and_pass2_atomicity(self):
        self.assertFalse(is_valid_c1_int(True))
        self.assertFalse(is_valid_c1_int(False))
        self.assertEqual(parse_single_response('{"quote": "x", "c1": true}')["c1"], "?")
        _, ok, reason = validate_and_extract_pass2_grades('{"grades":[{"id":1,"c1":true},{"id":2,"c1":3}]}', "stop", {1, 2})
        self.assertFalse(ok)
        self.assertEqual(reason, "invalid_id_or_c1_type")
        _, ok, reason = validate_and_extract_pass2_grades('{"grades":[{"id":1,"c1":4},{"id":1,"c1":3}]}', "stop", {1, 2})
        self.assertFalse(ok)
        self.assertIn("duplicate_id", reason)
        _, ok, reason = validate_and_extract_pass2_grades('{"grades":[{"id":1,"c1":4}]}', "stop", {1, 2})
        self.assertFalse(ok)
        self.assertIn("missing_ids", reason)

    def test_balanced_json_extraction_and_quote_verifier(self):
        raw = '<think>Check {nested: 1}</think>\n```json\n{"quote": "10 m Glacier Map", "meta": {"k": 2}, "c1": 4}\n```'
        p = parse_single_response(raw)
        self.assertTrue(p["valid_json"] and p["c1"] == 4)
        q = verify_quote("10 m Glacier Map", "Alps 10 m Glacier Map", "Desc")
        self.assertTrue(q["strict"] and q["normalized"])
        arr, ok = parse_pass2_response('Result:\n{"grades":[{"id":1,"c1":4,"reason":"direct"}]}')
        self.assertTrue(ok and len(arr) == 1)


class TestEndToEndMockServerAndGuardrails(unittest.TestCase):
    def test_doubling_retry_pass1_ontology_guard_token_totals_and_4xx_fast_fail(self):
        seen_calls: list[dict] = []

        class MockHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length))
                user_text = req["messages"][1]["content"]
                seen_calls.append({
                    "mt": req["max_tokens"],
                    "temp": req["temperature"],
                    "seed": req.get("seed"),
                    "has_re": "reasoning_effort" in req,
                    "re_val": req.get("reasoning_effort"),
                    "auth": self.headers.get("Authorization"),
                    "n_msgs": len(req["messages"]),
                })
                if "TRIGGER_400" in user_text:
                    body = b'{"error": "invalid_request"}'
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if '"stage1_c1"' in user_text:
                    if "PARTIAL_P2" in user_text:
                        content, finish = json.dumps({"grades": [{"id": 1, "c1": 4, "reason": "only one"}]}), "stop"
                    else:
                        content, finish = json.dumps({
                            "grades": [
                                {"id": 1, "c1": 4, "reason": "exact match"},
                                {"id": 2, "c1": 3, "reason": "proxy"},
                            ]
                        }), "stop"
                elif "TRUNC_THEN_OK" in user_text:
                    if req["max_tokens"] <= 1536:
                        content, finish = "<think>cut off...", "length"
                    else:
                        content, finish = json.dumps({"quote": "Global mangrove", "c1": 4}), "stop"
                elif "LOOP_THEN_R2" in user_text:
                    if req["temperature"] == 0.0:
                        content, finish = "<think>loop...", "length"
                    else:
                        content, finish = json.dumps({"quote": "Coastal forest", "c1": 3}), "stop"
                else:
                    content, finish = json.dumps({"quote": "Administrative borders", "c1": 4}), "stop"

                resp = {
                    "choices": [{"message": {"content": content}, "finish_reason": finish}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            runner = OpenAIBatchServerRunner(
                backend="external_url",
                model_id="mock-inkling",
                parallel=3,
                external_url=f"http://127.0.0.1:{port}",
                api_key="secret-tok",
            )
            self.assertEqual(runner.backend, "external_url")
            scenario = {
                "case_key": "q_001",
                "query": "Global mangrove extent",
                "output": "Global mangrove extent",
                "candidates": [
                    {
                        "rank": 1, "record_id": "r1", "title": "TRUNC_THEN_OK Global mangrove map",
                        "product_ontology_class": "eo_thematic_or_biophysical", "description_full": "Global mangrove extent.",
                    },
                    {
                        "rank": 2, "record_id": "r2", "title": "LOOP_THEN_R2 Coastal forest cover",
                        "product_ontology_class": "eo_thematic_or_biophysical", "description_full": "Coastal forest classes.",
                    },
                    {
                        "rank": 3, "record_id": "r3", "title": "Administrative borders",
                        "product_ontology_class": "non_eo_contextual", "description_full": "Administrative borders.",
                    },
                    {
                        "rank": 4, "record_id": "r1", "title": "Duplicate r1",
                        "product_ontology_class": "eo_thematic_or_biophysical", "description_full": "Dup.",
                    },
                ],
            }
            outs, stats = grade_shortlists_chunk(runner, [scenario], ctx_mode="general_query", reasoning_effort=None, verbose=False)
            res = outs[0]
            self.assertEqual(res["provenance"]["backend"], "external_url")
            self.assertIsNone(res["provenance"]["reasoning_effort"])
            self.assertEqual(len(res["grades"]), 3)
            by_rid = {g["record_id"]: g for g in res["grades"]}
            self.assertEqual(by_rid["r1"]["c1"], 4)
            self.assertEqual(by_rid["r1"]["attempts"], 2)
            self.assertEqual(by_rid["r2"]["c1"], 3)
            self.assertEqual(by_rid["r2"]["attempts"], 3)
            self.assertTrue(by_rid["r2"]["retry2_nondeterministic"])
            # Ontology guard must sync BOTH c1 and c1_pass1 while preserving c1_pass1_raw
            self.assertEqual(by_rid["r3"]["c1"], 1)
            self.assertEqual(by_rid["r3"]["c1_pass1"], 1)
            self.assertEqual(by_rid["r3"]["c1_pass1_raw"], 4)
            self.assertTrue(by_rid["r3"]["ontology_guard_applied"])
            # Token totals accumulated across Attempt 0 (3 calls) + Retry 1 (2 calls) + Retry 2 (1 call) = 6 calls * 20
            self.assertEqual(stats["pass1"]["gen_tokens"], 120)
            self.assertTrue(res["pass2_audit"]["pass2_applied"])
            self.assertEqual(res["winner"]["winner_record_id"], "r1")

            r2_calls = [c for c in seen_calls if c["temp"] == 0.2]
            self.assertEqual(r2_calls[0]["seed"], RETRY2_SEED)
            self.assertEqual(r2_calls[0]["auth"], "Bearer secret-tok")
            self.assertFalse(r2_calls[0]["has_re"])

            # Verify explicit opt-in reasoning_effort works on external_url when send_reasoning_effort=True
            runner_optin = OpenAIBatchServerRunner(
                backend="external_url", model_id="mock-inkling", parallel=2,
                external_url=f"http://127.0.0.1:{port}", send_reasoning_effort=True,
            )
            outs_opt, _ = grade_shortlists_chunk(
                runner_optin,
                [{"case_key": "q_opt", "query": "mangrove", "output": "mangrove", "candidates": [
                    {"rank": 1, "record_id": "p1", "title": "Clean map", "product_ontology_class": "eo_thematic_or_biophysical", "description_full": "Desc."}
                ]}],
                ctx_mode="general_query", reasoning_effort="minimal", verbose=False,
            )
            self.assertEqual(outs_opt[0]["provenance"]["reasoning_effort"], "minimal")
            self.assertEqual(seen_calls[-1]["re_val"], "minimal")

            # Verify atomic Pass-2 rollback on incomplete response
            sc_partial = {
                "case_key": "q_002",
                "query": "PARTIAL_P2 mangrove",
                "output": "PARTIAL_P2 mangrove",
                "candidates": [
                    {"rank": 1, "record_id": "p1", "title": "Clean EO mangrove map 1", "product_ontology_class": "eo_thematic_or_biophysical", "description_full": "Global mangrove extent."},
                    {"rank": 2, "record_id": "p2", "title": "Clean EO mangrove map 2", "product_ontology_class": "eo_thematic_or_biophysical", "description_full": "Coastal mangrove map."},
                ],
            }
            outs2, _ = grade_shortlists_chunk(runner, [sc_partial], ctx_mode="general_query", max_retries=0, verbose=False)
            self.assertFalse(outs2[0]["pass2_audit"]["pass2_applied"])
            self.assertIn("missing_ids", outs2[0]["pass2_audit"]["pass2_fallback_reason"])
            self.assertEqual([g["c1"] for g in outs2[0]["grades"]], [4, 4])

            # Verify HTTP 400 fails fast (1 call, not 5 retries)
            before = len(seen_calls)
            with self.assertRaises(RuntimeError) as ctx:
                runner.generate_batch_detailed([[{"role": "system", "content": "s"}, {"role": "user", "content": "TRIGGER_400"}]])
            self.assertIn("invalid_request", str(ctx.exception))
            self.assertEqual(len(seen_calls) - before, 1)
        finally:
            server.shutdown()
            server.server_close()


class TestMetricsWinnerAndCrossOsStorage(unittest.TestCase):
    def test_winner_no_candidates_incomplete_and_no_suitable(self):
        self.assertEqual(select_winner([], {})["status"], "NO_CANDIDATES")
        self.assertIsNone(select_winner([], {})["winner_c1"])
        cands = deduplicate_candidates([
            {"record_id": "a", "rank": 1, "title": "A"},
            {"record_id": "a", "rank": 2, "title": "A dup"},
            {"record_id": "b", "rank": 3, "title": "B"},
        ])
        self.assertEqual(len(cands), 2)
        w_inc = select_winner(cands, {"a": {"c1": "?"}, "b": {"c1": "?"}})
        self.assertEqual(w_inc["status"], "INCOMPLETE_GRADING")
        self.assertEqual(w_inc["n_unresolved"], 2)
        self.assertEqual(select_winner(cands, {"a": {"c1": 1}, "b": {"c1": 1}})["status"], "NO_SUITABLE_PRODUCT")

    def test_metrics_edge_cases_and_pooled_qwk_bootstrap(self):
        # Empty shortlists / empty candidates never produce NaN or ValueError
        ev_empty = evaluate_predictions([], {})
        self.assertEqual(ev_empty["winner_best_at1"], 0.0)
        self.assertEqual(ev_empty["valid_json_rate"], 0.0)
        ev_nocand = evaluate_predictions([{"case_key": "k1", "candidates": []}], {})
        self.assertEqual(ev_nocand["n_cards"], 0)

        shortlists = [
            {
                "case_key": "s1",
                "candidates": [
                    {"record_id": "c1", "rank": 1, "title": "t1", "description_full": "d", "gold_c1": 1},
                    {"record_id": "c2", "rank": 2, "title": "t2", "description_full": "d", "gold_c1": 4},
                    {"record_id": "c3", "rank": 3, "title": "t3", "description_full": "d", "gold_c1": 2},
                ],
            },
            {
                "case_key": "s2",
                "candidates": [
                    {"record_id": "d1", "rank": 1, "title": "t1", "description_full": "d", "gold_c1": 4},
                    {"record_id": "d2", "rank": 2, "title": "t2", "description_full": "d", "gold_c1": 3},
                    {"record_id": "d3", "rank": 3, "title": "t3", "description_full": "d", "gold_c1": 1},
                ],
            },
        ]
        # Missing predictions must NOT count as valid_json!
        ev_missing = evaluate_predictions(shortlists, {})
        self.assertEqual(ev_missing["valid_json_rate"], 0.0)
        self.assertEqual(ev_missing["spurious_q_rate"], 1.0)

        preds_h0 = {
            ("s1", "c1"): {"c1": 4}, ("s1", "c2"): {"c1": 1}, ("s1", "c3"): {"c1": 1},
            ("s2", "d1"): {"c1": 4}, ("s2", "d2"): {"c1": 1}, ("s2", "d3"): {"c1": 1},
        }
        preds_perfect = {
            ("s1", "c1"): {"c1": 1}, ("s1", "c2"): {"c1": 4}, ("s1", "c3"): {"c1": 2},
            ("s2", "d1"): {"c1": 4}, ("s2", "d2"): {"c1": 3}, ("s2", "d3"): {"c1": 1},
        }
        ev_h0 = evaluate_predictions(shortlists, preds_h0, rank_only_baseline=True)
        self.assertAlmostEqual(ev_h0["per_shortlist"][1]["pair_acc"], 1.0, places=6)
        ev_perf = evaluate_predictions(shortlists, preds_perfect)
        self.assertEqual(ev_perf["pooled_qwk"], 1.0)
        boot = paired_cluster_bootstrap_pooled_qwk(ev_perf["per_shortlist"], ev_h0["per_shortlist"], n_boot=500, seed=42)
        self.assertGreater(boot["delta"], 0.0)
        self.assertEqual(holm_bonferroni([0.01, 0.04, 0.20]), [0.03, 0.08, 0.2])

        # Disjoint case_keys must raise ValueError instead of silent NaN / p=0.0
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap(ev_perf["per_shortlist"], [{"case_key": "other", "ndcg3": 0.5}], "ndcg3")
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap_pooled_qwk(ev_perf["per_shortlist"], [{"case_key": "other", "y_true": [1], "y_pred": [1]}])

    def test_cross_os_lf_crlf_hash_parity_and_atomic_write(self):
        with tempfile.TemporaryDirectory() as td:
            p_lf = Path(td) / "lf.json"
            p_crlf = Path(td) / "crlf.json"
            atomic_write_json(p_lf, {"ok": True, "vals": [1, 2, 3]})
            raw_lf = p_lf.read_bytes()
            self.assertNotIn(b"\r\n", raw_lf)
            p_crlf.write_bytes(raw_lf.replace(b"\n", b"\r\n"))
            self.assertEqual(sha256_text_file(p_lf), sha256_text_file(p_crlf))


if __name__ == "__main__":
    unittest.main(verbosity=2)
