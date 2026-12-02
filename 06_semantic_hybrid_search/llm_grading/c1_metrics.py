"""Evaluation metrics, verbatim quote verification, and clustered statistical inference for C1 grading.

Pure `numpy` + standard library module.

Statistical rigor guarantees:
- Strict integer checks (`type(v) is int`) reject Python booleans (`True`/`False`).
- Separates `pooled_qwk` (computed over all cards pooled) from `mean_shortlist_qwk` (mean of per-shortlist
  10-card QWKs), and bootstraps **pooled QWK** across resampled shortlist clusters (`paired_cluster_bootstrap_pooled_qwk`).
- Computes rank-only baseline (`H0` search order) pairwise concordance directly on true search rank order
  (`-rank`), avoiding artificial tie deflation from binary `[4, 1, ..., 1]` encoding.
- Provides step-down Holm-Bonferroni family-wise p-value adjustment (`holm_bonferroni`).
"""
from __future__ import annotations

import math
import re
from typing import Any

import numpy as np


def is_valid_c1_int(val: Any) -> bool:
    """Return True iff `val` is strictly an `int` in {1, 2, 3, 4} (explicitly rejects `bool`)."""
    return type(val) is int and val in (1, 2, 3, 4)


def normalize_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", str(text or ""))).strip()


def normalize_loose(text: str | None) -> str:
    t = normalize_text(text).casefold()
    t = re.sub(r"[\u2010-\u2015\u2212]", "-", t)
    t = re.sub(r"[\u2018\u2019]", "'", t)
    t = re.sub(r"[\u201c\u201d]", '"', t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def verify_quote(quote: str | None, title: str, description: str) -> dict[str, bool]:
    """Verify strict verbatim substring AND normalized (case/punctuation/ellipsis-split) match."""
    q_raw = normalize_text(quote)
    if not q_raw:
        return {"non_empty": False, "strict": False, "normalized": False}
    t_raw = normalize_text(title)
    d_raw = normalize_text(description)
    strict_ok = (q_raw in t_raw) or (q_raw in d_raw)

    hay = normalize_loose(title) + " " + normalize_loose(description)
    q_loose = normalize_loose(quote)
    parts = [p.strip(" .,;:()[]\"'") for p in re.split(r"\.\.\.|…|\[\.\.\.\]", q_loose) if p.strip(" .,;:()[]\"'")]
    if not parts:
        norm_ok = False
    elif len(parts) == 1:
        norm_ok = parts[0] in hay
    else:
        valid_parts = [p for p in parts if len(p) >= 6]
        norm_ok = bool(valid_parts) and all(p in hay for p in valid_parts)
    return {"non_empty": True, "strict": strict_ok, "normalized": norm_ok}


def quadratic_weighted_kappa(y_true: list[int], y_pred: list[int], labels: tuple[int, ...] = (1, 2, 3, 4)) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    k = len(labels)
    idx = {v: i for i, v in enumerate(labels)}
    O = np.zeros((k, k), dtype=np.float64)
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            O[idx[t], idx[p]] += 1.0
    total = O.sum()
    if total == 0:
        return 0.0
    W = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            W[i, j] = ((i - j) ** 2) / ((k - 1) ** 2)
    hist_t = O.sum(axis=1)
    hist_p = O.sum(axis=0)
    E = np.outer(hist_t, hist_p) / total
    denom = float((W * E).sum())
    if denom == 0.0:
        return 1.0 if float((W * O).sum()) == 0.0 else 0.0
    return float(1.0 - (W * O).sum() / denom)


def spearman_corr(x: list[float], y: list[float]) -> float:
    if len(x) < 2:
        return 0.0
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    if np.std(ax) == 0 or np.std(ay) == 0:
        return 0.0

    def avg_rank(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        ranks = np.empty_like(a, dtype=np.float64)
        i = 0
        while i < len(a):
            j = i
            while j + 1 < len(a) and a[order[j + 1]] == a[order[i]]:
                j += 1
            r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = r
            i = j + 1
        return ranks

    rx, ry = avg_rank(ax), avg_rank(ay)
    return float(np.corrcoef(rx, ry)[0, 1])


def binary_metrics(y_true: list[int], y_pred: list[int], thresh: int) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for t, p in zip(y_true, y_pred):
        gt = t >= thresh
        pr = p >= thresh
        if gt and pr:
            tp += 1
        elif not gt and pr:
            fp += 1
        elif gt and not pr:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    bal = 0.5 * (rec + spec)
    return {
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "balanced_acc": round(bal, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def ndcg_at_k(rels: list[int], k: int = 3) -> float:
    def dcg(arr: list[int]) -> float:
        return sum((2 ** (r - 1) - 1) / math.log2(i + 2) for i, r in enumerate(arr[:k]))

    ideal = dcg(sorted(rels, reverse=True))
    if ideal == 0:
        return 1.0
    return dcg(rels) / ideal


def _pairwise_concordance(gold_scores: list[int], rank_keys: list[tuple[int, int]] | list[int]) -> float:
    conc = disc = ties = 0
    n = len(gold_scores)
    for i in range(n):
        for j in range(n):
            if gold_scores[i] > gold_scores[j]:
                if rank_keys[i] > rank_keys[j]:
                    conc += 1
                elif rank_keys[i] < rank_keys[j]:
                    disc += 1
                else:
                    ties += 1
    denom = conc + disc + ties
    return (conc + 0.5 * ties) / denom if denom > 0 else 1.0


def evaluate_predictions(
    gold_shortlists: list[dict[str, Any]],
    preds: dict[tuple[str, str], dict[str, Any]],
    *,
    rank_only_baseline: bool = False,
) -> dict[str, Any]:
    """Evaluate predictions keyed by `(case_key, record_id)` against reference shortlists.

    If `rank_only_baseline=True` (used for the `H0` retrieval-order baseline), `pairwise_concordance`
    and `ndcg3` evaluate the full search rank ordering (`-rank`) rather than collapsing ranks 2..10
    into artificial ties.
    """
    y_true_all: list[int] = []
    y_pred_strict_num: list[int] = []
    y_true_resolved: list[int] = []
    y_pred_resolved: list[int] = []

    valid_json_n = 0
    spurious_q_n = 0
    quote_nonempty_n = 0
    quote_strict_n = 0
    quote_norm_n = 0
    total_cards = 0

    per_shortlist: list[dict[str, Any]] = []
    conf = [[0] * 4 for _ in range(4)]

    for sc in gold_shortlists:
        ck = sc["case_key"]
        gold_cards = sc.get("candidates") or []
        if not gold_cards:
            continue
        gold_max = max(int(c["gold_c1"]) for c in gold_cards)

        scored_cards = []
        sl_true: list[int] = []
        sl_pred: list[int] = []
        sl_ranks: list[int] = []
        for c in gold_cards:
            total_cards += 1
            rid = c["record_id"]
            g = int(c["gold_c1"])
            rank = int(c["rank"])
            has_pred = (ck, rid) in preds
            pr = preds.get((ck, rid), {})
            if has_pred and pr.get("valid_json", True):
                valid_json_n += 1
            q_check = verify_quote(
                pr.get("quote"),
                c["title"],
                c.get("description_full") or c.get("description") or "",
            )
            if q_check["non_empty"]:
                quote_nonempty_n += 1
            if q_check["strict"]:
                quote_strict_n += 1
            if q_check["normalized"]:
                quote_norm_n += 1

            p = pr.get("c1")
            y_true_all.append(g)
            sl_true.append(g)
            sl_ranks.append(-rank)
            if is_valid_c1_int(p):
                y_pred_strict_num.append(p)
                y_true_resolved.append(g)
                y_pred_resolved.append(p)
                conf[g - 1][p - 1] += 1
                sl_pred.append(p)
                scored_cards.append((p, -rank, g, rid))
            else:
                spurious_q_n += 1
                y_pred_strict_num.append(1)
                sl_pred.append(0)
                scored_cards.append((0, -rank, g, rid))

        # Winner selection: highest predicted C1 >= 2, tie-broken by search rank
        eligible_scored = [x for x in scored_cards if x[0] >= 2]
        if not eligible_scored:
            if gold_max == 1:
                win_best = 1.0
                regret = 0.0
                picked_gold = 1
            else:
                win_best = 0.0
                regret = float(gold_max - 1)
                picked_gold = 1
        else:
            best = max(eligible_scored, key=lambda x: (x[0], x[1]))
            picked_gold = best[2]
            win_best = 1.0 if picked_gold == gold_max else 0.0
            regret = float(gold_max - picked_gold)

        if rank_only_baseline:
            ranked = sorted(scored_cards, key=lambda x: x[1], reverse=True)
            pair_acc = _pairwise_concordance(sl_true, sl_ranks)
        else:
            ranked = sorted(scored_cards, key=lambda x: (x[0], x[1]), reverse=True)
            pair_acc = _pairwise_concordance(sl_true, sl_pred)

        sl_ndcg3 = ndcg_at_k([x[2] for x in ranked], k=3)
        sl_pred_num = [p if p > 0 else 1 for p in sl_pred]
        per_shortlist.append({
            "case_key": ck,
            "domain": sc.get("domain", ""),
            "pool_scope": sc.get("pool_scope", ""),
            "gold_max": gold_max,
            "picked_gold": picked_gold,
            "winner_in_gold_best": win_best,
            "regret": regret,
            "ndcg3": sl_ndcg3,
            "pair_acc": pair_acc,
            "shortlist_qwk": quadratic_weighted_kappa(sl_true, sl_pred_num),
            "exact_e2e": sum(t == p for t, p in zip(sl_true, sl_pred_num)) / len(sl_true),
            "c1_ge3_hit": sum((t >= 3) == (p >= 3) for t, p in zip(sl_true, sl_pred_num)) / len(sl_true),
            "y_true": sl_true,
            "y_pred": sl_pred_num,
        })

    qwk_pooled = quadratic_weighted_kappa(y_true_all, y_pred_strict_num)
    mean_sl_qwk = float(np.mean([x["shortlist_qwk"] for x in per_shortlist])) if per_shortlist else 0.0
    exact_e2e = sum(t == p for t, p in zip(y_true_all, y_pred_strict_num)) / total_cards if total_cards else 0.0
    within1_e2e = sum(abs(t - p) <= 1 for t, p in zip(y_true_all, y_pred_strict_num)) / total_cards if total_cards else 0.0
    mae_e2e = sum(abs(t - p) for t, p in zip(y_true_all, y_pred_strict_num)) / total_cards if total_cards else 0.0
    bias_e2e = sum(p - t for t, p in zip(y_true_all, y_pred_strict_num)) / total_cards if total_cards else 0.0
    rho_e2e = spearman_corr(y_true_all, y_pred_strict_num)

    qwk_res = quadratic_weighted_kappa(y_true_resolved, y_pred_resolved) if y_true_resolved else 0.0
    exact_res = (sum(t == p for t, p in zip(y_true_resolved, y_pred_resolved)) / len(y_true_resolved)) if y_true_resolved else 0.0

    per_class = {}
    for cls in (1, 2, 3, 4):
        tp = sum(t == cls and p == cls for t, p in zip(y_true_all, y_pred_strict_num))
        fp = sum(t != cls and p == cls for t, p in zip(y_true_all, y_pred_strict_num))
        fn = sum(t == cls and p != cls for t, p in zip(y_true_all, y_pred_strict_num))
        pr = tp / (tp + fp) if (tp + fp) else 0.0
        rc = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * pr * rc / (pr + rc) if (pr + rc) else 0.0
        per_class[str(cls)] = {"p": round(pr, 4), "r": round(rc, 4), "f1": round(f1, 4), "support": tp + fn}

    return {
        "n_shortlists": len(gold_shortlists),
        "n_cards": total_cards,
        "pooled_qwk": round(qwk_pooled, 4),
        "mean_shortlist_qwk": round(mean_sl_qwk, 4),
        "exact_e2e": round(exact_e2e, 4),
        "within1_e2e": round(within1_e2e, 4),
        "mae_e2e": round(mae_e2e, 4),
        "bias_e2e": round(bias_e2e, 4),
        "spearman_e2e": round(rho_e2e, 4),
        "qwk_resolved_only": round(qwk_res, 4),
        "exact_resolved_only": round(exact_res, 4),
        "c1_ge3": binary_metrics(y_true_all, y_pred_strict_num, 3),
        "c1_ge2": binary_metrics(y_true_all, y_pred_strict_num, 2),
        "winner_best_at1": round(float(np.mean([x["winner_in_gold_best"] for x in per_shortlist])), 4) if per_shortlist else 0.0,
        "mean_regret_at1": round(float(np.mean([x["regret"] for x in per_shortlist])), 4) if per_shortlist else 0.0,
        "shortlist_ndcg3": round(float(np.mean([x["ndcg3"] for x in per_shortlist])), 4) if per_shortlist else 0.0,
        "pairwise_concordance": round(float(np.mean([x["pair_acc"] for x in per_shortlist])), 4) if per_shortlist else 0.0,
        "valid_json_rate": round(valid_json_n / total_cards, 4) if total_cards else 0.0,
        "spurious_q_rate": round(spurious_q_n / total_cards, 4) if total_cards else 0.0,
        "quote_nonempty_rate": round(quote_nonempty_n / total_cards, 4) if total_cards else 0.0,
        "quote_strict_rate": round(quote_strict_n / total_cards, 4) if total_cards else 0.0,
        "quote_norm_rate": round(quote_norm_n / total_cards, 4) if total_cards else 0.0,
        "per_class": per_class,
        "confusion_4x4": conf,
        "per_shortlist": per_shortlist,
    }


def paired_cluster_bootstrap(
    shortlists_a: list[dict[str, Any]],
    shortlists_b: list[dict[str, Any]],
    metric_key: str,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired cluster bootstrap (by shortlist) and sign-flip permutation test for additive metrics (A - B)."""
    map_a = {x["case_key"]: float(x[metric_key]) for x in shortlists_a}
    map_b = {x["case_key"]: float(x[metric_key]) for x in shortlists_b}
    keys = sorted(set(map_a) & set(map_b))
    if not keys:
        raise ValueError("No overlapping case_keys between shortlists_a and shortlists_b.")
    diffs = np.array([map_a[k] - map_b[k] for k in keys], dtype=np.float64)
    obs = float(diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    boots = diffs[idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])
    signs = rng.choice([-1.0, 1.0], size=(n_boot, len(diffs)))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    p_val = float((np.abs(perm_means) >= abs(obs) - 1e-12).mean())
    return {
        "delta": round(obs, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "p_value": round(p_val, 4),
        "wins": int((diffs > 1e-12).sum()),
        "ties": int((np.abs(diffs) <= 1e-12).sum()),
        "losses": int((diffs < -1e-12).sum()),
    }


def paired_cluster_bootstrap_pooled_qwk(
    shortlists_a: list[dict[str, Any]],
    shortlists_b: list[dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Cluster bootstrap & paired cluster-swap permutation test directly on **pooled QWK** (A - B).

    Resamples complete shortlist clusters (preserving within-shortlist correlation) and computes
    exact pooled QWK on each bootstrap draw and each paired cluster-swap permutation draw.
    """
    map_a = {x["case_key"]: x for x in shortlists_a}
    map_b = {x["case_key"]: x for x in shortlists_b}
    keys = sorted(set(map_a) & set(map_b))
    if not keys:
        raise ValueError("No overlapping case_keys between shortlists_a and shortlists_b.")
    n = len(keys)
    W = np.array([[((i - j) ** 2) / 9.0 for j in range(4)] for i in range(4)], dtype=np.float64)

    # Precompute 4x4 confusion matrix per shortlist cluster for fast vectorized resampling
    O_a = np.zeros((n, 4, 4), dtype=np.float64)
    O_b = np.zeros((n, 4, 4), dtype=np.float64)
    for k_i, ck in enumerate(keys):
        for t, p in zip(map_a[ck]["y_true"], map_a[ck]["y_pred"]):
            O_a[k_i, int(t) - 1, int(p) - 1] += 1.0
        for t, p in zip(map_b[ck]["y_true"], map_b[ck]["y_pred"]):
            O_b[k_i, int(t) - 1, int(p) - 1] += 1.0

    def qwk_from_conf_batch(O_batch: np.ndarray) -> np.ndarray:
        # O_batch: (B, 4, 4)
        total = O_batch.sum(axis=(1, 2))
        hist_t = O_batch.sum(axis=2)  # (B, 4)
        hist_p = O_batch.sum(axis=1)  # (B, 4)
        E = (hist_t[:, :, None] * hist_p[:, None, :]) / np.maximum(total[:, None, None], 1.0)
        num = (O_batch * W[None, :, :]).sum(axis=(1, 2))
        den = (E * W[None, :, :]).sum(axis=(1, 2))
        out = np.where(den > 0.0, 1.0 - num / np.where(den > 0.0, den, 1.0), np.where(num == 0.0, 1.0, 0.0))
        return out

    obs_a = float(qwk_from_conf_batch(O_a.sum(axis=0, keepdims=True))[0])
    obs_b = float(qwk_from_conf_batch(O_b.sum(axis=0, keepdims=True))[0])
    obs_delta = obs_a - obs_b

    rng = np.random.default_rng(seed)
    # Cluster bootstrap for 95% CI
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    # Process in chunks to keep RAM tiny
    boot_deltas = np.empty(n_boot, dtype=np.float64)
    chunk = 2000
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        idx_c = boot_idx[s:e]
        Oa_sum = O_a[idx_c].sum(axis=1)
        Ob_sum = O_b[idx_c].sum(axis=1)
        boot_deltas[s:e] = qwk_from_conf_batch(Oa_sum) - qwk_from_conf_batch(Ob_sum)
    ci_lo, ci_hi = np.percentile(boot_deltas, [2.5, 97.5])

    # Paired cluster-swap permutation test for two-sided p-value
    perm_deltas = np.empty(n_boot, dtype=np.float64)
    for s in range(0, n_boot, chunk):
        e = min(n_boot, s + chunk)
        swap = rng.integers(0, 2, size=(e - s, n, 1, 1))
        Oa_p = np.where(swap == 1, O_b[None, :, :, :], O_a[None, :, :, :]).sum(axis=1)
        Ob_p = np.where(swap == 1, O_a[None, :, :, :], O_b[None, :, :, :]).sum(axis=1)
        perm_deltas[s:e] = qwk_from_conf_batch(Oa_p) - qwk_from_conf_batch(Ob_p)
    p_val = float((np.abs(perm_deltas) >= abs(obs_delta) - 1e-12).mean())

    return {
        "qwk_a": round(obs_a, 4),
        "qwk_b": round(obs_b, 4),
        "delta": round(obs_delta, 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "p_value": round(p_val, 4),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Compute step-down Holm-Bonferroni adjusted p-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adj[orig_idx] = round(running_max, 4)
    return adj
