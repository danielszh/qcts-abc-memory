"""Track-1 v3 Shootout: Zero-Write-LLM SOTA Baselines on N=560 x 4 Vendor Families.

Evaluates 5 new zero-write-LLM / multi-call baselines on the exact N=560 untouched Test suite
(MAB_CR_Test=200, HaluMem_Medium_Test=200, STALE_Test=160) with Stage-2 parity
(k=8, chronological Context: prompt, max_tokens=48, GEN_QA_SYS / STALE_QA_SYS):
  1. HYBRID_RRF_CHRONO: Top-8 Dense-BGE + BM25 RRF sorted chronologically.
  2. BGE_RERANKER_V2_M3: Top-16 RRF reranked to Top-8 via BAAI/bge-reranker-v2-m3-int8.
  3. G3RAG_DIFFUSION: Zero-token geometric gain graph over Top-40 RRF + 2-step PPR -> Top-8.
  4. GC_MEM_INFERENCE: Inference-time state-conflict resolution over Top-25 RRF -> Top-8.
  5. IRCOT_2CALL: Interleaved Retrieval with Chain-of-Thought (up to 2 LLM calls, k=8).
"""

from __future__ import annotations

import concurrent.futures
import json
import pickle
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
from fastembed.rerank.cross_encoder import TextCrossEncoder

ROOT = Path(__file__).resolve().parents[3]
PROBES = Path(__file__).resolve().parent
for p in (str(ROOT), str(PROBES), str(PROBES.parent / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import _public_bench_io as pb
from core.db import ResearchDB
from qcts_abc import retrieval as rt
from qcts_abc.api import CAMPAIGN_ID, _DB_LOCK, call_openrouter
from qcts_abc.wave3 import GEN_QA_SYS, STALE_QA_SYS, _fmt

MODELS = [
    "meta-llama/llama-3.1-8b-instruct",
    "mistralai/mistral-small-3.2-24b-instruct",
    "google/gemma-3-27b-it",
    "qwen/qwen3-32b",
]

IRCOT_STEP1_SYS = (
    "You are answering a question from retrieved memory facts. "
    "If the facts are sufficient to answer directly, output exactly: FINAL: <concise answer>. "
    "If a specific bridge entity or updated fact is missing, output exactly: QUERY: <short search query>. "
    "Output nothing else."
)

_TLS = threading.local()


def _db() -> ResearchDB:
    if not hasattr(_TLS, "db"):
        with _DB_LOCK:
            d = ResearchDB(ROOT / ".cache" / "index.db")
            d.conn.execute("PRAGMA busy_timeout = 30000;")
            d.conn.execute("PRAGMA journal_mode = WAL;")
            _TLS.db = d
    return _TLS.db


def fast_rrf(
    q: str,
    fs: list[dict[str, Any]],
    embs: np.ndarray,
    q_emb: np.ndarray,
    bm: Any,
    k: int = 8,
    chrono: bool = True,
) -> list[dict[str, Any]]:
    if not fs:
        return []
    b_sc = np.array(bm.get_scores(rt.tokenize(q)), dtype=np.float32) if bm else np.zeros(len(fs), dtype=np.float32)
    d_sc = embs @ q_emb
    b_r = np.argsort(np.argsort(-b_sc))
    d_r = np.argsort(np.argsort(-d_sc))
    idx = np.argsort(-(1.0 / (60.0 + b_r) + 1.0 / (60.0 + d_r)))[:k]
    sel = [fs[int(i)] for i in idx]
    return sorted(sel, key=lambda x: x["ts"]) if chrono else sel


def fast_rrf_indices(
    q: str,
    fs: list[dict[str, Any]],
    embs: np.ndarray,
    q_emb: np.ndarray,
    bm: Any,
    k: int,
) -> list[int]:
    if not fs:
        return []
    b_sc = np.array(bm.get_scores(rt.tokenize(q)), dtype=np.float32) if bm else np.zeros(len(fs), dtype=np.float32)
    d_sc = embs @ q_emb
    b_r = np.argsort(np.argsort(-b_sc))
    d_r = np.argsort(np.argsort(-d_sc))
    idx = np.argsort(-(1.0 / (60.0 + b_r) + 1.0 / (60.0 + d_r)))[:k]
    return [int(i) for i in idx]


def g3rag_diffusion_retrieve(
    q: str, fs: list[dict[str, Any]], embs: np.ndarray, q_emb: np.ndarray, bm: Any, k: int = 8
) -> list[dict[str, Any]]:
    n = len(fs)
    if n <= k:
        return sorted(fs, key=lambda x: x["ts"])
    c_ids = fast_rrf_indices(q, fs, embs, q_emb, bm, min(40, n))
    s_ids = c_ids[:5]
    c_embs = embs[c_ids]
    sim = np.maximum(0.0, c_embs @ c_embs.T)
    toks = [rt.content_tokens(fs[i]["text"]) for i in c_ids]
    m = len(c_ids)

    adj = np.zeros((m, m), dtype=np.float32)
    for a in range(m):
        ta = toks[a]
        for b in range(a + 1, m):
            cos_ab = float(sim[a, b])
            if cos_ab >= 0.45 or (ta & toks[b]):
                un = len(ta | toks[b]) or 1
                jac = len(ta & toks[b]) / un
                w = 0.55 * cos_ab + 0.45 * jac
                if w > 0.15:
                    adj[a, b] = w
                    adj[b, a] = w
    row_sum = adj.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0.0] = 1.0
    P = adj / row_sum

    p0 = np.zeros(m, dtype=np.float32)
    for rank, sid in enumerate(s_ids):
        p0[rank] = 1.0 / (rank + 1.0)
    if p0.sum() > 0:
        p0 /= p0.sum()

    alpha = 0.55
    p = p0.copy()
    for _ in range(2):
        p = alpha * p0 + (1.0 - alpha) * (P.T @ p)

    order = np.argsort(-p)[:k]
    sel = [fs[c_ids[int(idx)]] for idx in order]
    return sorted(sel, key=lambda x: x["ts"])


def gc_mem_inference_retrieve(
    q: str, fs: list[dict[str, Any]], embs: np.ndarray, q_emb: np.ndarray, bm: Any, k: int = 8
) -> list[dict[str, Any]]:
    n = len(fs)
    if n <= k:
        return sorted(fs, key=lambda x: x["ts"])
    c_ids = fast_rrf_indices(q, fs, embs, q_emb, bm, min(25, n))
    c_embs = embs[c_ids]
    sim = np.maximum(0.0, c_embs @ c_embs.T)
    toks = [rt.content_tokens(fs[i]["text"]) for i in c_ids]
    m = len(c_ids)

    scores = np.array([1.0 / (r + 1.0) for r in range(m)], dtype=np.float64)
    for i in range(m):
        fi = fs[c_ids[i]]
        for j in range(m):
            if i == j:
                continue
            fj = fs[c_ids[j]]
            if fj["ts"] > fi["ts"] and fj["timestamp"] != fi["timestamp"]:
                un = len(toks[i] | toks[j]) or 1
                jac = len(toks[i] & toks[j]) / un
                if sim[i, j] >= 0.70 and jac >= 0.40:
                    scores[i] *= 0.15
                    break
    order = np.argsort(-scores)[:k]
    sel = [fs[c_ids[int(idx)]] for idx in order]
    return sorted(sel, key=lambda x: x["ts"])


def _ledger_delta(db: ResearchDB, max_id_before: int, model: str, role_prefix: str) -> dict[str, Any]:
    with _DB_LOCK:
        row = db.conn.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cost_usd), 0.0)
            FROM cost_ledger
            WHERE campaign_id = ? AND model = ? AND role LIKE ? AND rowid > ?
            """,
            (CAMPAIGN_ID, model, f"{role_prefix}%", max_id_before),
        ).fetchone()
    return {
        "db_calls": int(row[0]),
        "prompt_tokens": int(row[1]),
        "completion_tokens": int(row[2]),
        "cost_usd": round(float(row[3]), 4),
    }


def _max_ledger_id(db: ResearchDB) -> int:
    with _DB_LOCK:
        row = db.conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM cost_ledger").fetchone()
    return int(row[0])


def main() -> None:
    t0 = time.perf_counter()
    print("Loading N=560 untouched Test suite + s2_precomp_560.pkl...", flush=True)
    mab = pb.load_mab_cr_balanced_test(60, 40, 60, 40)
    halu = pb.load_halumem_test(50, 50, 50, 50)
    stale = pb.load_stale_test(40)
    items = mab + halu + stale
    assert len(items) == 560, f"Expected 560 items, got {len(items)}"

    precomp_path = ROOT / ".cache/public_benchmarks/c008/s2_precomp_560.pkl"
    embs_map, _, st_cache, _ = pickle.loads(precomp_path.read_bytes())

    ctx_pkl = ROOT / ".cache/public_benchmarks/c008/v3_t1_ctxs_560.pkl"
    part_pkl = ROOT / ".cache/public_benchmarks/c008/v3_t1_ctxs_560.partial.pkl"
    if ctx_pkl.exists():
        print(f"Loaded cached CPU contexts from {ctx_pkl}", flush=True)
        ctx_cache = pickle.loads(ctx_pkl.read_bytes())
    else:
        if part_pkl.exists():
            ctx_cache = pickle.loads(part_pkl.read_bytes())
            start_idx = len(ctx_cache["HYBRID_RRF_CHRONO"])
            print(f"Resuming CPU contexts from {start_idx}/560", flush=True)
        else:
            ctx_cache = {
                "HYBRID_RRF_CHRONO": [],
                "BGE_RERANKER_V2_M3": [],
                "G3RAG_DIFFUSION": [],
                "GC_MEM_INFERENCE": [],
                "RRF_INITIAL": [],
            }
            start_idx = 0
        print("Embedding 560 queries once + loading BAAI/bge-reranker-v2-m3-int8...", flush=True)
        q_embs = rt.embed_texts([it["question"] for it in items])
        reranker = TextCrossEncoder("BAAI/bge-reranker-v2-m3-int8", threads=4)
        for idx in range(start_idx, len(items)):
            it = items[idx]
            q = it["question"]
            fs = it["facts"]
            embs = embs_map[it["id"]]
            qe = q_embs[idx]
            gk = (it["cluster_id"], len(fs), fs[-1]["id"])
            bm = st_cache[gk]["bm"]

            ctx_cache["HYBRID_RRF_CHRONO"].append(fast_rrf(q, fs, embs, qe, bm, k=8, chrono=True))
            top16_idx = fast_rrf_indices(q, fs, embs, qe, bm, k=min(16, len(fs)))
            top16 = [fs[i] for i in top16_idx]
            scores = list(reranker.rerank(q, [f["text"] for f in top16], batch_size=16))
            top8_bge = [f for _, f in sorted(zip(scores, top16), key=lambda x: -x[0])][:8]
            ctx_cache["BGE_RERANKER_V2_M3"].append(sorted(top8_bge, key=lambda x: x["ts"]))
            ctx_cache["G3RAG_DIFFUSION"].append(g3rag_diffusion_retrieve(q, fs, embs, qe, bm, k=8))
            ctx_cache["GC_MEM_INFERENCE"].append(gc_mem_inference_retrieve(q, fs, embs, qe, bm, k=8))
            ctx_cache["RRF_INITIAL"].append(fast_rrf(q, fs, embs, qe, bm, k=8, chrono=False))
            if (idx + 1) % 20 == 0:
                part_pkl.write_bytes(pickle.dumps(ctx_cache))
                print(f"  CPU retrieval {idx + 1}/560 ({time.perf_counter() - t0:.1f}s)", flush=True)
        ctx_pkl.write_bytes(pickle.dumps(ctx_cache))
        if part_pkl.exists():
            part_pkl.unlink()
        print(f"Cached CPU contexts to {ctx_pkl} ({time.perf_counter() - t0:.1f}s)", flush=True)

    main_db = _db()

    def eval_single_arm(model: str, arm: str, idx: int) -> dict[str, Any]:
        db = _db()
        it = items[idx]
        sm = STALE_QA_SYS if it["benchmark"].startswith("STALE") else GEN_QA_SYS
        prompt = f"Context:\n{_fmt(ctx_cache[arm][idx])}\n\nQuestion: {it['question']}\nAnswer:"
        ans, ok, _ = call_openrouter(db, model, prompt, f"v3_t1_{arm.lower()}", max_tokens=48, sys_msg=sm)
        em, f1 = rt.score_prediction(ans, it) if ok else (0.0, 0.0)
        return {
            "id": it["id"],
            "benchmark": it["benchmark"],
            "q_type": it["q_type"],
            "em": em,
            "f1": f1,
            "calls": 1,
            "failed": int(not ok),
        }

    def eval_ircot(model: str, idx: int) -> dict[str, Any]:
        db = _db()
        it = items[idx]
        sm = STALE_QA_SYS if it["benchmark"].startswith("STALE") else GEN_QA_SYS
        init_facts = ctx_cache["RRF_INITIAL"][idx]
        p1 = f"Context:\n{_fmt(init_facts)}\n\nQuestion: {it['question']}"
        r1, ok1, _ = call_openrouter(db, model, p1, "v3_t1_ircot_2call_1", max_tokens=48, sys_msg=IRCOT_STEP1_SYS)
        r1_up = r1.strip()
        if ok1 and r1_up.upper().startswith("FINAL:"):
            ans = r1_up[6:].strip()
            em, f1 = rt.score_prediction(ans, it)
            return {
                "id": it["id"],
                "benchmark": it["benchmark"],
                "q_type": it["q_type"],
                "em": em,
                "f1": f1,
                "calls": 1,
                "failed": 0,
            }

        subq = r1_up[6:].strip() if (ok1 and r1_up.upper().startswith("QUERY:")) else f"{it['question']} {r1_up}"
        if not subq.strip():
            subq = it["question"]
        fs = it["facts"]
        embs = embs_map[it["id"]]
        gk = (it["cluster_id"], len(fs), fs[-1]["id"])
        bm = st_cache[gk]["bm"]
        sub_emb = rt.embed_texts([subq])[0]
        hop2 = fast_rrf(subq, fs, embs, sub_emb, bm, k=8, chrono=False)
        seen: set[str] = set()
        merged: list[dict[str, Any]] = []
        for f in init_facts[:4] + hop2:
            if f["id"] not in seen:
                seen.add(f["id"])
                merged.append(f)
        for f in init_facts[4:]:
            if len(merged) >= 8:
                break
            if f["id"] not in seen:
                seen.add(f["id"])
                merged.append(f)
        merged = sorted(merged[:8], key=lambda x: x["ts"])
        p2 = f"Context:\n{_fmt(merged)}\n\nQuestion: {it['question']}\nAnswer:"
        ans, ok2, _ = call_openrouter(db, model, p2, "v3_t1_ircot_2call_2", max_tokens=48, sys_msg=sm)
        em, f1 = rt.score_prediction(ans, it) if ok2 else (0.0, 0.0)
        return {
            "id": it["id"],
            "benchmark": it["benchmark"],
            "q_type": it["q_type"],
            "em": em,
            "f1": f1,
            "calls": 2,
            "failed": int(not ok2),
        }

    arms = ["HYBRID_RRF_CHRONO", "BGE_RERANKER_V2_M3", "G3RAG_DIFFUSION", "GC_MEM_INFERENCE", "IRCOT_2CALL"]
    part_json = PROBES / "v3_zero_write_sota_results.partial.json"
    if part_json.exists():
        results = json.loads(part_json.read_text(encoding="utf-8"))
        total_cost = sum(v.get("cost_usd", 0.0) for m_d in results.values() for v in m_d.values())
    else:
        results = {}
        total_cost = 0.0

    for model in MODELS:
        results.setdefault(model, {})
        for arm in arms:
            if arm in results[model]:
                print(f"  [{model.split('/')[1]}] {arm:18s}: cached in partial", flush=True)
                continue
            t_arm = time.perf_counter()
            max_id_before = _max_ledger_id(main_db)
            fn = (lambda i, m=model: eval_ircot(m, i)) if arm == "IRCOT_2CALL" else (lambda i, m=model, a=arm: eval_single_arm(m, a, i))
            with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                rows = list(ex.map(fn, range(len(items))))

            by_b: dict[str, list[float]] = {}
            by_q: dict[str, list[float]] = {}
            for r in rows:
                by_b.setdefault(r["benchmark"], []).append(r["em"])
                by_q.setdefault(r["q_type"], []).append(r["em"])

            role_prefix = f"v3_t1_{arm.lower()}"
            ldg = _ledger_delta(main_db, max_id_before, model, role_prefix)
            total_cost += ldg["cost_usd"]
            n_fail = sum(r["failed"] for r in rows)

            summary = {
                "em": round(sum(r["em"] for r in rows) / len(rows), 4),
                "f1": round(sum(r["f1"] for r in rows) / len(rows), 4),
                "by_bench": {b: round(sum(xs) / len(xs), 4) for b, xs in by_b.items()},
                "by_qtype": {q: round(sum(xs) / len(xs), 4) for q, xs in by_q.items()},
                "stale_valid": round(sum(r["em"] for r in rows if "STILL_VALID" in r["q_type"]) / max(1, sum(1 for r in rows if "STILL_VALID" in r["q_type"])), 4),
                "basic_em": round(sum(r["em"] for r in rows if r["q_type"] == "Basic Fact Recall") / max(1, sum(1 for r in rows if r["q_type"] == "Basic Fact Recall")), 4),
                "calls_per_turn": round(sum(r["calls"] for r in rows) / len(rows), 4),
                "n_failed_calls": n_fail,
                "prompt_tokens": ldg["prompt_tokens"],
                "completion_tokens": ldg["completion_tokens"],
                "cost_usd": ldg["cost_usd"],
                "per_item": [
                    {"id": r["id"], "benchmark": r["benchmark"], "q_type": r["q_type"], "em": r["em"], "f1": r["f1"], "calls": r["calls"]}
                    for r in rows
                ],
            }
            results[model][arm] = summary
            part_json.write_text(json.dumps(results), encoding="utf-8")
            print(
                f"  [{model.split('/')[1]}] {arm:18s}: EM={summary['em']:.4f} "
                f"(MAB={summary['by_bench']['MAB_CR_Test']:.4f}, "
                f"HM={summary['by_bench']['HaluMem_Medium_Test']:.4f}, "
                f"STALE={summary['by_bench']['STALE_Test']:.4f}) "
                f"calls={summary['calls_per_turn']:.2f} fail={n_fail} cost=${ldg['cost_usd']:.4f} ({time.perf_counter()-t_arm:.1f}s)",
                flush=True,
            )

    s2_path = PROBES / "stage2_3family_results.json"
    comparisons: dict[str, Any] = {}
    if s2_path.exists():
        s2 = json.loads(s2_path.read_text(encoding="utf-8"))
        for model in MODELS:
            q_s2 = s2["models"][model]["QCTS_ABC"]
            comparisons[model] = {
                "qcts_abc_em": q_s2["em"],
                "qcts_abc_by_bench": q_s2["by_bench"],
                "deltas_pp": {
                    arm: {
                        "overall": round((q_s2["em"] - results[model][arm]["em"]) * 100.0, 2),
                        "MAB_CR_Test": round((q_s2["by_bench"]["MAB_CR_Test"] - results[model][arm]["by_bench"]["MAB_CR_Test"]) * 100.0, 2),
                        "HaluMem_Medium_Test": round((q_s2["by_bench"]["HaluMem_Medium_Test"] - results[model][arm]["by_bench"]["HaluMem_Medium_Test"]) * 100.0, 2),
                        "STALE_Test": round((q_s2["by_bench"]["STALE_Test"] - results[model][arm]["by_bench"]["STALE_Test"]) * 100.0, 2),
                    }
                    for arm in arms
                },
            }

    out = {
        "n_items": len(items),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_api_cost_usd": round(total_cost, 4),
        "models": results,
        "vs_stage2_qcts_abc": comparisons,
    }
    out_path = PROBES / "v3_zero_write_sota_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} | total_cost=${total_cost:.4f} | elapsed={out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
