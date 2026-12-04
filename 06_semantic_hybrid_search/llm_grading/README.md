# Optional Stage 5: Local LLM Thematic-Fit Grading (`06_semantic_hybrid_search/llm_grading`)

Self-contained optional **1–4 thematic-fit (`C1`) grading and listwise shortlist calibration** on top of [`06_semantic_hybrid_search`](../README.md) Top-10 candidates. Runs locally with `Apache-2.0` [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (`26.4B` MoE / `3.4B` active) without modifying any frozen `v4.3` retrieval scripts, SHA-256 locks, or GitHub Pages workflows.

- **Sealed Holdout-16 (`160` cards, AI-assisted silver reference):**
  - **Apple Silicon `oMLX` (`Inkling-2-Mini-oQ4e-mtp`):** `Pooled QWK = 0.8538`, `Exact Acc = 75.6%`, `C1≥3 F1 = 0.8533`, `Win@1 = 87.5%`, `NDCG@3 = 0.9130`, `PairAcc = 0.9138` (`+24.4 pp` over retrieval order, `p_holm = 0.0020`), `Valid JSON = 100.0%`, `QuoteNorm = 100.0%` (`14.7 min` on 128 GB RAM).
  - **Cross-platform `llama-server` (`UD-Q4_K_M` GGUF):** `Pooled QWK = 0.8421`, `Exact Acc = 72.5%`, `C1≥3 F1 = 0.8333`, `Win@1 = 93.8%`, `NDCG@3 = 0.9446`, `PairAcc = 0.8874` (`+21.7 pp`, `p_holm = 0.0072`), `Valid JSON = 100.0%`, `QuoteNorm = 100.0%`.
  - **Cross-backend parity (`oMLX` vs `GGUF`):** `ΔPooled QWK = +0.0117 [-0.033, +0.061]` (`p_holm = 1.000`).

---

## 1. Quick Start (`uv run`)

Requires only [`uv`](https://docs.astral.sh/uv/) (PEP 723 dependencies: `numpy`, `pyarrow`, `huggingface-hub`). Run from the repository root:

```bash
# Detect hardware, RAM/VRAM & auto-selected backend (zero downloads)
uv run 06_semantic_hybrid_search/llm_grading/01_grade_c1_cli.py --detect-only

# Single EO query: Hybrid Search Top-10 -> Pass 1 + Pass 2 LLM thematic grading
uv run 06_semantic_hybrid_search/llm_grading/01_grade_c1_cli.py \
  --query "Global 30m annual inland surface water occurrence and seasonality" \
  --geo global --max-grid-m 300 --top-k 10

# End-to-end Apache-2.0 / commercial-safe mode (Qwen3-0.6B reranker + Inkling-2-Mini)
uv run 06_semantic_hybrid_search/llm_grading/01_grade_c1_cli.py \
  --query "Global mangrove forest extent and change" --rerank qwen3-0.6b --json

# Batch queries (.jsonl or .csv; warm retrieval -> release memory -> batch LLM grading)
uv run 06_semantic_hybrid_search/llm_grading/01_grade_c1_cli.py \
  --queries-file queries.jsonl --output-dir 06_semantic_hybrid_search/llm_grading/runs/my_batch

# Pre-retrieved shortlists JSON (also accepts direct `04_search_cli.py --json` exports)
uv run 06_semantic_hybrid_search/llm_grading/01_grade_c1_cli.py \
  --shortlists-json shortlists.json --output-dir 06_semantic_hybrid_search/llm_grading/runs/my_run

# Any external OpenAI-compatible server (vLLM, SGLang, llama-server, LM Studio, Ollama)
uv run 06_semantic_hybrid_search/llm_grading/01_grade_c1_cli.py \
  --query "Coastal flood hazard mapping" \
  --external-url http://127.0.0.1:8000 --model Inkling-2-Mini --api-key-env OPENAI_API_KEY
```

---

## 2. How It Works

```mermaid
flowchart LR
    A["Query / Batch / Shortlists\n+ Hybrid Search Top-10"] --> B["Thematic Barrier\nHide spatial/temporal/maturity\nEnrich 7 canonical columns"]
    B --> C["Pass 1: Single-Card Scorecard\nQuote-first JSON + 6 anchors\nDoubling retry (1536->3072->6144)"]
    C --> D["Guardrail & Quote Audit\nnon_eo_contextual -> 1\nVerbatim quote check"]
    D --> E["Pass 2: Listwise Calibration\nSide-by-side check of C1>=2\nAtomic commit/rollback"]
    E --> F["Winner & Provenance\nMATCHED | NO_SUITABLE_PRODUCT\nNO_CANDIDATES | INCOMPLETE_GRADING"]
```

- **Thematic-only scope ([`C1_RUBRIC_SPEC.md`](C1_RUBRIC_SPEC.md)):** Spatial resolution, cadence, archive years, geographic extent, and maturity are hidden from the LLM and filtered separately via search facets (`--geo`, `--max-grid-m`, `--min-end-year`, `--hard-limits`).
- **Two-phase batch execution:** `--queries-file` retrieves all queries in one warm `04_search_server.py` session, caches them, and shuts down the search server before loading the LLM so RAM/VRAM never overlap.
- **3-tier adaptive doubling auto-retry:** Re-runs only truncated or malformed items (`temp=0.0` at `1×` and `2×`, then `temp=0.2, seed=2026` + concise nudge at `4×`).
- **Atomic Pass-2 calibration & non-EO guard:** Pass 2 commits only when all contender IDs return unique strict integers (`1..4`); otherwise it rolls back cleanly to Pass 1. `non_eo_contextual` records are deterministically capped at `1`.

---

## 3. Backends, RAM Scaling & Licensing

| Hardware | `--backend auto` | Auto `parallel` | Notes |
| :--- | :--- | :--- | :--- |
| **NVIDIA CUDA GPU** | `llama_server` (`-ngl 99 --kv-unified`) | `8` (≥48 GB VRAM), `4` (24 GB), `2` (<24 GB) | Requires `llama-server >= b12611`; dynamic KV (`max(32768, parallel * 14336)`). |
| **Apple Silicon (`Darwin/arm64`)** | `omlx` (`--memory-guard safe`) | `24` (≥96 GB), `16` (64 GB), `8` (48 GB), `4` (32 GB), `2` (20–24 GB) | Pinned `omlx` (`--python 3.12`) + `oQ4e-mtp` (16 GB weights); override via `--backend llama_server`. |
| **CPU-only** | `llama_server_cpu` (`-ngl 0 --kv-unified`) | `4` (≥24 GB RAM), `2` (<24 GB) | Slow on CPU (minutes/shortlist); prefer `--external-url` for batch workloads. |
| **`--external-url <URL>`** | `external_url` | `8` (or `--parallel N`) | Supports `--api-key-env`; omits `reasoning_effort` unless explicitly passed; fast-fails on HTTP 4xx. |

Caches and server logs live strictly in `~/.cache/eo-c1-grader/` (never inside the repo). Code is `MIT`, rubric/benchmark artifacts are `CC-BY-4.0`, and `Inkling-2-Mini` is `Apache-2.0`. Note that default search `--rerank jina-v3.5` is `CC BY-NC 4.0`; pass `--rerank qwen3-0.6b`, `--rerank none`, or `--bm25-only` for end-to-end `Apache-2.0` / `MIT` commercial use.

---

## 4. Benchmark Provenance & Results

- **Transparent provenance:** `artifacts/c1_dev_v1.json` (`16` shortlists / `160` cards) and `artifacts/c1_holdout_v1.json` (`16` shortlists / `160` cards) cover 4 EO domains (`302` unique canonical `record_id`s across `320` pairs, `0` within-shortlist duplicates). Reference grades (`gold_c1`) were produced via **two blind AI-assisted annotation passes** (`QWK = 0.9676`, `97.19%` exact match) plus **adversarial Pass 3 adjudication** of all `9/9` disagreements and a `25`-card random audit (`0` overturned; see [`c1_dataset_lock.json`](artifacts/c1_dataset_lock.json)). They constitute an **AI-assisted silver reference** (distinct from independent human domain-expert ground truth).
- **Guardrail note:** `0/320` benchmark cards carry `product_ontology_class == "non_eo_contextual"`; the non-EO override is a unit-tested production safety guardrail (`test_c1_grading.py`).

### Benchmark Summary ([`artifacts/c1_benchmark_summary.csv`](artifacts/c1_benchmark_summary.csv))

| Split | System | Backend | `Pooled QWK` | `Exact Acc` | `Within-±1` | `C1≥3 F1` | `Win@1` | `Regret@1` | `NDCG@3` | `PairAcc` | `JSON` | `QuoteNorm` |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Dev-16** | `H0_Search_Order_Baseline` | deterministic | 0.0448 | 38.8% | 58.8% | 0.1750 | 56.3% | 0.813 | 0.7004 | 0.6255 | 100.0% | — |
| **Dev-16** | `Inkling2Mini_oMLX_Pass1_Pass2` | `omlx` | **0.8698** | **80.0%** | **96.9%** | **0.8955** | **81.3%** | **0.313** | **0.8955** | **0.9143** | **100.0%** | **99.4%** |
| **Holdout-16** | `H0_Search_Order_Baseline` | deterministic | 0.1083 | 51.3% | 77.5% | 0.2500 | 56.3% | 0.750 | 0.6330 | 0.6702 | 100.0% | — |
| **Holdout-16** | `Inkling2Mini_GGUF_Pass1` | `llama_server` | 0.8290 | 73.1% | 97.5% | 0.8378 | **93.8%** | **0.063** | 0.9401 | 0.8585 | 100.0% | 100.0% |
| **Holdout-16** | `Inkling2Mini_GGUF_Pass1_Pass2` | `llama_server` | 0.8421 | 72.5% | **98.1%** | 0.8333 | **93.8%** | **0.063** | **0.9446** | 0.8874 | 100.0% | 100.0% |
| **Holdout-16** | `Inkling2Mini_oMLX_Pass1` | `omlx` | 0.8342 | **75.6%** | 95.0% | 0.8378 | 87.5% | 0.125 | 0.8983 | 0.8739 | 100.0% | 100.0% |
| **Holdout-16** | **`Inkling2Mini_oMLX_Pass1_Pass2`** | **`omlx`** | **0.8538** | **75.6%** | 96.9% | **0.8533** | 87.5% | 0.125 | 0.9130 | **0.9138** | **100.0%** | **100.0%** |

### Holdout Significance ([`artifacts/c1_holdout_significance.json`](artifacts/c1_holdout_significance.json), `10,000` cluster bootstraps, Holm-Bonferroni)

| Comparison (Holdout-16) | `Δ Pooled QWK` (`[95% CI]`, `p_holm`) | `Δ NDCG@3` (`p_holm`) | `Δ PairAcc` (`p_holm`) | `Δ Win@1` (`p_holm`) |
| :--- | :--- | :--- | :--- | :--- |
| **`oMLX Pass 1+2` vs `H0` Search Order** | **`+0.7455`** `[+0.527, +0.876]` (`0.0024`) | **`+0.2801`** (`0.0132`) | **`+0.2436`** (`0.0020`) | `+0.3125` (`0.0630`) |
| **`GGUF Pass 1+2` vs `H0` Search Order** | **`+0.7338`** `[+0.509, +0.872]` (`0.0040`) | **`+0.3116`** (`0.0132`) | **`+0.2171`** (`0.0072`) | `+0.3750` (`0.0630`) |
| **`oMLX Pass 1+2` vs `GGUF Pass 1+2`** | `+0.0117` `[-0.033, +0.061]` (`1.0000`) | `-0.0316` (`1.0000`) | `+0.0264` (`0.8150`) | `-0.0625` (`1.0000`) |

---

## 5. Verification & Reproducibility

```bash
uv run 06_semantic_hybrid_search/llm_grading/test_c1_grading.py
uv run 06_semantic_hybrid_search/llm_grading/02_eval_c1_benchmark.py --verify-locks-only
uv run 06_semantic_hybrid_search/llm_grading/02_eval_c1_benchmark.py --baseline-only --split both
uv run 06_semantic_hybrid_search/llm_grading/02_eval_c1_benchmark.py --split holdout --out-dir 06_semantic_hybrid_search/llm_grading/runs/holdout_replay
```

Cross-OS GitHub Actions CI ([`c1-grading-tests.yml`](../../.github/workflows/c1-grading-tests.yml)) runs the offline tests, 12 cross-OS LF-normalized SHA-256 locks, and deterministic `H0` baseline on Ubuntu, macOS, and Windows.
