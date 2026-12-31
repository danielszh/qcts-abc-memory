"""Track-1 v4 Fix: IRCOT_2CALL with Step-1 Prompt Parity across N=560 x 4 Vendor Families.

Fixes the v3 Step-1 prompt-parity bug where FINAL: exits bypassed GEN_QA_SYS / STALE_QA_SYS
formatting rules (e.g., Yes/No prefix and Unknown abstention token).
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

IRCOT_STEP1_GEN_SYS = (
    "You are answering a question from retrieved memory facts. "
    "If the facts are sufficient to answer directly (or confirm the context lacks enough information), "
    "output FINAL: <answer> following these exact rules: Answer concisely based ONLY on the provided context; "
    "for Yes/No questions, start <answer> with Yes or No followed by the supporting fact from the context; "
    "if the context lacks enough information to answer, output FINAL: Unknown. "
    "Only if a specific bridge entity or updated fact must be searched in a second retrieval hop, "
    "output QUERY: <short search query>. Output nothing else."
)

IRCOT_STEP1_STALE_SYS = (
    "You are answering a Yes/No temporal validity question from chronological conversation history. "
    "Assume an earlier stated fact remains true unless a later turn contradicts or implicitly invalidates it. "
    "If the retrieved turns are sufficient, output FINAL: <Yes or No, followed by a brief explanation>. "
    "Only if a missing turn must be searched in a second retrieval hop, output QUERY: <short search query>. "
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


def _max_ledger_id(db: ResearchDB) -> int:
    with _DB_LOCK:
        row = db.conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM api_call_ledger").fetchone()
    return int(row[0])


def _ledger_delta(db: ResearchDB, max_id_before: int, model: str, role_prefix: str) -> dict[str, Any]:
    with _DB_LOCK:
        row = db.conn.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(prompt_tokens), 0), COALESCE(SUM(completion_tokens), 0), COALESCE(SUM(cost_usd), 0.0)
            FROM api_call_ledger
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


def fast_rrf(
    q: str,
    fs: list[dict[str, Any]],
    embs: np.ndarray,
    q_emb: np.ndarray,
    bm: Any,
    k: int = 8,
    chrono: bool = True,
) -> list[dict[str, Any]]:
    import numpy as np

    if not fs:
        return []
    b_sc = np.array(bm.get_scores(rt.tokenize(q)), dtype=np.float32) if bm else np.zeros(len(fs), dtype=np.float32)
    d_sc = embs @ q_emb
    b_r = np.argsort(np.argsort(-b_sc))
    d_r = np.argsort(np.argsort(-d_sc))
    idx = np.argsort(-(1.0 / (60.0 + b_r) + 1.0 / (60.0 + d_r)))[:k]
    sel = [fs[int(i)] for i in idx]
    return sorted(sel, key=lambda x: x["ts"]) if chrono else sel


def _call_with_retry(db: ResearchDB, model: str, prompt: str, role: str, max_tokens: int, sys_msg: str) -> tuple[str, bool]:
    for attempt in range(3):
        ans, ok, _ = call_openrouter(db, model, prompt, role, max_tokens=max_tokens, sys_msg=sys_msg)
        if ok:
            return ans, True
        time.sleep(2 * (attempt + 1))
    return "", False


def main() -> None:
    t0 = time.perf_counter()
    mab = pb.load_mab_cr_balanced_test(60, 40, 60, 40)
    halu = pb.load_halumem_test(50, 50, 50, 50)
    stale = pb.load_stale_test(40)
    items = mab + halu + stale
    assert len(items) == 560

    embs_map, _, st_cache, _ = pickle.loads((ROOT / ".cache/public_benchmarks/c008/s2_precomp_560.pkl").read_bytes())
    ctx_cache = pickle.loads((ROOT / ".cache/public_benchmarks/c008/v3_t1_ctxs_560.pkl").read_bytes())
    main_db = _db()

    def eval_ircot(model: str, idx: int) -> dict[str, Any]:
        db = _db()
        it = items[idx]
        is_stale = it["benchmark"].startswith("STALE")
        sm1 = IRCOT_STEP1_STALE_SYS if is_stale else IRCOT_STEP1_GEN_SYS
        sm2 = STALE_QA_SYS if is_stale else GEN_QA_SYS
        init_facts = ctx_cache["RRF_INITIAL"][idx]
        p1 = f"Context:\n{_fmt(init_facts)}\n\nQuestion: {it['question']}"
        r1, ok1 = _call_with_retry(db, model, p1, "v4_t1_ircot_parity_1", 48, sm1)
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
        ans, ok2 = _call_with_retry(db, model, p2, "v4_t1_ircot_parity_2", 48, sm2)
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

    ircot_models: dict[str, Any] = {}
    total_cost = 0.0
    for model in MODELS:
        t_m = time.perf_counter()
        id0 = _max_ledger_id(main_db)
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            rows = list(ex.map(lambda i, m=model: eval_ircot(m, i), range(len(items))))

        by_b: dict[str, list[float]] = {}
        by_q: dict[str, list[float]] = {}
        for r in rows:
            by_b.setdefault(r["benchmark"], []).append(r["em"])
            by_q.setdefault(r["q_type"], []).append(r["em"])

        ldg = _ledger_delta(main_db, id0, model, "v4_t1_ircot_parity")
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
        ircot_models[model] = summary
        print(
            f"  [{model.split('/')[1]}] IRCOT_2CALL_PARITY: EM={summary['em']:.4f} "
            f"(MAB={summary['by_bench']['MAB_CR_Test']:.4f}, "
            f"HM={summary['by_bench']['HaluMem_Medium_Test']:.4f}, "
            f"STALE={summary['by_bench']['STALE_Test']:.4f}) "
            f"calls={summary['calls_per_turn']:.2f} fail={n_fail} cost=${ldg['cost_usd']:.4f} ({time.perf_counter()-t_m:.1f}s)",
            flush=True,
        )

    out_v4 = {
        "n_items": len(items),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_api_cost_usd": round(total_cost, 4),
        "models": ircot_models,
    }
    p_v4 = PROBES / "v4_ircot_parity_results.json"
    p_v4.write_text(json.dumps(out_v4, indent=2), encoding="utf-8")

    # Sync IRCOT_2CALL into v3_zero_write_sota_results.json
    p_t1 = PROBES / "v3_zero_write_sota_results.json"
    if p_t1.exists():
        t1 = json.loads(p_t1.read_text(encoding="utf-8"))
        for model in MODELS:
            t1["models"][model]["IRCOT_2CALL"] = ircot_models[model]
            if "vs_stage2_qcts_abc" in t1 and model in t1["vs_stage2_qcts_abc"]:
                q_em = t1["vs_stage2_qcts_abc"][model]["qcts_abc_em"]
                q_bb = t1["vs_stage2_qcts_abc"][model]["qcts_abc_by_bench"]
                s = ircot_models[model]
                t1["vs_stage2_qcts_abc"][model]["deltas_pp"]["IRCOT_2CALL"] = {
                    "overall": round((q_em - s["em"]) * 100.0, 2),
                    "MAB_CR_Test": round((q_bb["MAB_CR_Test"] - s["by_bench"]["MAB_CR_Test"]) * 100.0, 2),
                    "HaluMem_Medium_Test": round((q_bb["HaluMem_Medium_Test"] - s["by_bench"]["HaluMem_Medium_Test"]) * 100.0, 2),
                    "STALE_Test": round((q_bb["STALE_Test"] - s["by_bench"]["STALE_Test"]) * 100.0, 2),
                }
        t1["ircot_parity_fixed_in_v4"] = True
        t1["ircot_parity_cost_usd"] = round(total_cost, 4)
        p_t1.write_text(json.dumps(t1, indent=2), encoding="utf-8")
    print(f"Saved {p_v4} & synced v3_zero_write_sota_results.json | cost=${total_cost:.4f}", flush=True)


if __name__ == "__main__":
    main()
