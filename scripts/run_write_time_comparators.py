"""Track-2 v3 Head-to-Head: Write-Time LLM Systems & Faithful ActionRAG vs. QCTS-ABC.

Evaluates on N=174 multi-haystack Test items (MAB_CR_6k_Test=120 [2 streams x 455 facts]
+ HaluMem_u4_Test=54 [1 stream x 2,158 facts across 27 causal prefix cutoffs & all 4 strata])
across 3 >=24B vendor families:
  - mistralai/mistral-small-3.2-24b-instruct
  - google/gemma-3-27b-it
  - qwen/qwen3-32b

Arms (Stage-2 parity: k=8 chronological Context:, max_tokens=48, GEN_QA_SYS):
  1. MEM0_WRITE_LLM: Causal ADD/UPDATE/DELETE consolidation against Top-4 active memories.
  2. SIMPLEMEM_WRITE_LLM: Causal atomic coreference-resolved memory synthesis.
  3. ACTIONRAG_FULL_LLM: Causal LLM Subject|Relation|Object extraction + bipartite entity PPR.
  4. BGE_RERANKER_V2_M3: Paired scores loaded from v3_zero_write_sota_results.json (0 extra calls).
  5. QCTS_ABC: Exact Stage-2 run_qcts_abc(..., mode="full") control (0 write-time calls).

Reports EM, F1, Write-Time + Read-Time Token/USD Cost (from cost_ledger),
n_boot=2,000 paired bootstrap CIs, two-sided sign-test p-values, and Holm-Bonferroni p_holm.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import pickle
import sys
import threading
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
PROBES = Path(__file__).resolve().parent
for p in (str(ROOT), str(PROBES), str(PROBES.parent / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import _public_bench_io as pb
from core.db import ResearchDB
from qcts_abc import retrieval as rt
from qcts_abc.api import CAMPAIGN_ID, _DB_LOCK, call_openrouter, paired_bootstrap_ci
from qcts_abc.wave3 import GEN_QA_SYS, _fmt
from stage2_3family_shootout import run_qcts_abc

RUN_T0 = time.perf_counter()

MODELS_24B = [
    "mistralai/mistral-small-3.2-24b-instruct",
    "google/gemma-3-27b-it",
    "qwen/qwen3-32b",
]

MEM0_INGEST_SYS = (
    "You are a stateful memory manager (Mem0 style). Given existing active memories [id] and new "
    "observations, output memory operations one per line:\n"
    "ADD: <concise fact>\n"
    "UPDATE <id>: <updated fact>\n"
    "DELETE <id>\n"
    "NOOP\n"
    "Output ONLY operations, no commentary."
)

SIMPLEMEM_INGEST_SYS = (
    "You are a semantic lossless memory synthesizer (SimpleMem style). Convert the observations into "
    "self-contained atomic facts with explicit entity names and timestamps [ts], merging redundant "
    "duplicates while keeping all distinct state transitions. Output one fact per line."
)

ACTIONRAG_INGEST_SYS = (
    "You are an action-entity graph extractor (ActionRAG style). From each observation, extract "
    "structured action/state triples in the exact format: Subject | Relation | Object. "
    "Output one triple per line."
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
        row = db.conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM cost_ledger").fetchone()
    return int(row[0])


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
        "calls": int(row[0]),
        "pt": int(row[1]),
        "ct": int(row[2]),
        "cost_usd": round(float(row[3]), 4),
    }


def _sign_p(a: list[float], b: list[float]) -> float:
    wins = sum(1 for x, y in zip(a, b) if x > y + 1e-12)
    losses = sum(1 for x, y in zip(a, b) if y > x + 1e-12)
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p)


def _holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        prev = max(prev, val)
        adj[idx] = round(prev, 6)
    return adj


def build_causal_batches(stream_facts: list[dict[str, Any]], cutoff_lens: list[int], max_batch: int = 25) -> list[tuple[int, int, list[dict[str, Any]]]]:
    """Partition stream_facts at every distinct prefix cutoff length with <= max_batch facts per batch."""
    cuts = sorted(set(c for c in cutoff_lens if 0 < c <= len(stream_facts)))
    if not cuts or cuts[-1] != len(stream_facts):
        cuts.append(len(stream_facts))
    batches: list[tuple[int, int, list[dict[str, Any]]]] = []
    pos = 0
    for cut in cuts:
        while pos < cut:
            nxt = min(cut, pos + max_batch)
            batches.append((pos, nxt, stream_facts[pos:nxt]))
            pos = nxt
    return batches


def ingest_mem0_stream(
    _db_unused: ResearchDB, model: str, sk: str, batches: list[tuple[int, int, list[dict[str, Any]]]]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Causal Mem0 ADD/UPDATE/DELETE with [valid_from_idx, valid_until_idx) intervals."""
    mshort = model.split("/")[1]
    ckpt_p = ROOT / ".cache/public_benchmarks/c008" / f"v3_t2_mem0_{mshort}_{sk}.pkl"
    if ckpt_p.exists():
        st = pickle.loads(ckpt_p.read_bytes())
        records: list[dict[str, Any]] = st["records"]
        rec_embs: list[np.ndarray] = st["rec_embs"]
        start_bi: int = st["next_bi"]
        w_stats: dict[str, Any] = st.get("w_stats", {"calls": 0, "pt": 0, "ct": 0, "cost_usd": 0.0})
    else:
        records = []
        rec_embs = []
        start_bi = 0
        w_stats = {"calls": 0, "pt": 0, "ct": 0, "cost_usd": 0.0}

    db = _db()
    w_role = f"v3_t2_mem0_w_{sk}"
    for bi in range(start_bi, len(batches)):
        if time.perf_counter() - RUN_T0 > 330.0:
            ckpt_p.write_bytes(pickle.dumps({"records": records, "rec_embs": rec_embs, "next_bi": bi, "w_stats": w_stats}))
            print(f"[SOFT_EXIT] saved {sk} at {bi}/{len(batches)}", flush=True)
            sys.exit(42)

        _, end_idx, chunk = batches[bi]
        batch_ts = chunk[-1]["ts"]
        chunk_embs = rt.embed_texts([f["text"] for f in chunk])
        active = [(idx, r) for idx, r in enumerate(records) if r["valid_until"] is None]
        cand_str = "None."
        if active:
            a_embs = np.stack([rec_embs[idx] for idx, _ in active])
            sims = np.max(a_embs @ chunk_embs.T, axis=1)
            top8 = [active[int(i)] for i in np.argsort(-sims)[:8]]
            cand_str = "\n".join(f"[{idx}] (t={r['ts']}) {r['text']}" for idx, r in top8)

        obs_str = "\n".join(f"- (t={f['ts']}) {f['text']}" for f in chunk)
        prompt = f"Existing Active Memories:\n{cand_str}\n\nNew Observations:\n{obs_str}\n\nOperations:"
        id_b0 = _max_ledger_id(db)
        resp, ok, _ = call_openrouter(db, model, prompt, w_role, max_tokens=1024, sys_msg=MEM0_INGEST_SYS)
        if not ok:
            time.sleep(5)
            resp, ok, _ = call_openrouter(db, model, prompt, w_role, max_tokens=1024, sys_msg=MEM0_INGEST_SYS)
        if not ok:
            ckpt_p.write_bytes(pickle.dumps({"records": records, "rec_embs": rec_embs, "next_bi": bi, "w_stats": w_stats}))
            print(f"[API_FAIL_EXIT] {sk} at {bi}/{len(batches)} saved for clean resume", flush=True)
            sys.exit(42)

        b_ldg = _ledger_delta(db, id_b0, model, w_role)
        w_stats["calls"] += b_ldg["calls"]
        w_stats["pt"] += b_ldg["pt"]
        w_stats["ct"] += b_ldg["ct"]
        w_stats["cost_usd"] = round(w_stats["cost_usd"] + b_ldg["cost_usd"], 6)

        new_texts: list[str] = []
        for raw_ln in resp.splitlines():
            ln = raw_ln.strip(" -*\t")
            if not ln:
                continue
            up = ln.upper()
            if up == "NOOP" or up.startswith("NOOP:") or up.startswith("NOOP "):
                continue
            if up.startswith("ADD:"):
                txt = ln[4:].strip()
                if len(txt) >= 4:
                    records.append({"id": f"m0_{len(records)}", "text": txt, "ts": batch_ts, "valid_from": end_idx, "valid_until": None})
                    new_texts.append(txt)
            elif up.startswith("UPDATE ") and ":" in ln:
                head, txt = ln.split(":", 1)
                txt = txt.strip()
                try:
                    tid = int("".join(ch for ch in head if ch.isdigit()))
                except ValueError:
                    tid = -1
                if 0 <= tid < len(records) and records[tid]["valid_until"] is None:
                    records[tid]["valid_until"] = end_idx
                if len(txt) >= 4:
                    records.append({"id": f"m0_{len(records)}", "text": txt, "ts": batch_ts, "valid_from": end_idx, "valid_until": None})
                    new_texts.append(txt)
            elif up.startswith("DELETE "):
                try:
                    tid = int("".join(ch for ch in ln if ch.isdigit()))
                except ValueError:
                    tid = -1
                if 0 <= tid < len(records) and records[tid]["valid_until"] is None:
                    records[tid]["valid_until"] = end_idx
            elif len(ln) >= 10:
                records.append({"id": f"m0_{len(records)}", "text": ln, "ts": batch_ts, "valid_from": end_idx, "valid_until": None})
                new_texts.append(ln)
        if new_texts:
            em = rt.embed_texts(new_texts)
            for row in em:
                rec_embs.append(row)
        if (bi + 1) % 5 == 0:
            ckpt_p.write_bytes(pickle.dumps({"records": records, "rec_embs": rec_embs, "next_bi": bi + 1, "w_stats": w_stats}))
            print(f"    [MEM0 {mshort}] {sk} {bi + 1}/{len(batches)} recs={len(records)}", flush=True)
    ckpt_p.write_bytes(pickle.dumps({"records": records, "rec_embs": rec_embs, "next_bi": len(batches), "w_stats": w_stats}))
    return records, w_stats


def ingest_simplemem_stream(
    _db_unused: ResearchDB, model: str, _sk: str, batches: list[tuple[int, int, list[dict[str, Any]]]]
) -> list[dict[str, Any]]:
    def _run_batch(b: tuple[int, int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        _, end_idx, chunk = b
        db = _db()
        obs_str = "\n".join(f"- [{f['ts']}] {f['text']}" for f in chunk)
        prompt = f"Observations:\n{obs_str}\n\nAtomic Memory Facts:"
        resp, ok, _ = call_openrouter(db, model, prompt, "v3_t2_simplemem_w", max_tokens=1024, sys_msg=SIMPLEMEM_INGEST_SYS)
        if not ok:
            raise RuntimeError(f"SimpleMem OpenRouter call failed on {model}")
        lines = [ln.strip(" -*\t") for ln in resp.splitlines() if len(ln.strip(" -*\t")) >= 6]
        if not lines:
            lines = [f["text"] for f in chunk]
        batch_ts = chunk[-1]["ts"]
        return [{"text": ln, "ts": batch_ts, "valid_from": end_idx} for ln in lines]

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        batch_recs = list(ex.map(_run_batch, batches))
    records: list[dict[str, Any]] = []
    for sub in batch_recs:
        for r in sub:
            records.append({"id": f"sm_{len(records)}", **r})
    return records


def ingest_actionrag_stream(
    _db_unused: ResearchDB, model: str, _sk: str, batches: list[tuple[int, int, list[dict[str, Any]]]]
) -> list[dict[str, Any]]:
    def _run_batch(b: tuple[int, int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        _, end_idx, chunk = b
        db = _db()
        obs_str = "\n".join(f"- [{f['ts']}] {f['text']}" for f in chunk)
        prompt = f"Observations:\n{obs_str}\n\nExtracted Triples:"
        resp, ok, _ = call_openrouter(db, model, prompt, "v3_t2_actionrag_w", max_tokens=1024, sys_msg=ACTIONRAG_INGEST_SYS)
        if not ok:
            raise RuntimeError(f"ActionRAG OpenRouter call failed on {model}")
        lines = [ln.strip(" -*\t") for ln in resp.splitlines() if "|" in ln and len(ln.strip()) >= 6]
        if not lines:
            lines = [f"Event | states | {f['text']}" for f in chunk]
        batch_ts = chunk[-1]["ts"]
        out: list[dict[str, Any]] = []
        for ln in lines:
            parts = [p.strip() for p in ln.split("|")]
            ents = set()
            if len(parts) >= 3:
                ents.update(rt.content_tokens(parts[0]))
                ents.update(rt.content_tokens(parts[2]))
            ents.update(rt.entity_anchors(ln))
            out.append({"text": ln, "ts": batch_ts, "valid_from": end_idx, "ents": ents})
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        batch_recs = list(ex.map(_run_batch, batches))
    records: list[dict[str, Any]] = []
    for sub in batch_recs:
        for r in sub:
            records.append({"id": f"ar_{len(records)}", **r})
    return records


def actionrag_llm_ppr_retrieve(q: str, facts: list[dict[str, Any]], fact_embs: np.ndarray, k: int = 8) -> list[dict[str, Any]]:
    if not facts:
        return []
    seeds = rt.rrf_rank(q, facts, fact_embs, mode="rrf", k=min(4, len(facts)), chrono=False)
    g = nx.Graph()
    for f in facts:
        g.add_node(f["id"])
        for ent in (f.get("ents") or rt.entity_anchors(f["text"])):
            g.add_edge(f["id"], f"e::{ent}")
    pers = {s["id"]: 1.0 / len(seeds) for s in seeds}
    try:
        ppr = nx.pagerank(g, alpha=0.85, personalization=pers, max_iter=30)
    except Exception:
        ppr = pers
    ranked = sorted(facts, key=lambda f: ppr.get(f["id"], 0.0), reverse=True)[:k]
    return sorted(ranked, key=lambda f: f["ts"])


def main() -> None:
    t0 = time.perf_counter()
    print("Loading N=174 Track-2 suite (MAB_CR_6k=120 + HaluMem_u4=54)...", flush=True)
    mab_6k = [x for x in pb.load_mab_cr_balanced_test(60, 40, 60, 40) if len(x["facts"]) <= 600]
    hm_u4 = [x for x in pb.load_halumem_test(50, 50, 50, 50) if x.get("user_id") == "hm_u4"]
    items = mab_6k + hm_u4
    assert len(mab_6k) == 120 and len(hm_u4) == 54 and len(items) == 174

    # Group into the 3 chronological streams
    streams: dict[str, dict[str, Any]] = {}
    item_stream: list[tuple[str, int]] = []
    for it in items:
        sk = it["cluster_id"] if it["benchmark"] == "MAB_CR_Test" else "hm_u4"
        ent = streams.setdefault(sk, {"facts": it["facts"], "cutoffs": []})
        if len(it["facts"]) > len(ent["facts"]):
            ent["facts"] = it["facts"]
        ent["cutoffs"].append(len(it["facts"]))
        item_stream.append((sk, len(it["facts"])))

    stream_batches = {
        sk: build_causal_batches(d["facts"], d["cutoffs"], max_batch=15)
        for sk, d in streams.items()
    }
    print("Stream batches:", {sk: (len(d["facts"]), len(stream_batches[sk])) for sk, d in streams.items()}, flush=True)

    precomp_path = ROOT / ".cache/public_benchmarks/c008/s2_precomp_560.pkl"
    embs_map, _, st_cache, _ = pickle.loads(precomp_path.read_bytes())

    t1_path = PROBES / "v3_zero_write_sota_results.json"
    t1_data = json.loads(t1_path.read_text(encoding="utf-8")) if t1_path.exists() else {}

    cli = argparse.ArgumentParser()
    cli.add_argument("--model", default="", help="Run single model (e.g., google/gemma-3-27b-it)")
    cli.add_argument("--merge", action="store_true", help="Merge per-model checkpoints into final JSON")
    ag = cli.parse_args()

    target_models = [ag.model] if ag.model else MODELS_24B
    main_db = _db()

    if not ag.merge:
        for model in target_models:
            mshort = model.split("/")[1]
            ckpt_json = PROBES / f"v3_t2_ckpt_{mshort}.json"
            mres: dict[str, Any] = json.loads(ckpt_json.read_text(encoding="utf-8")) if ckpt_json.exists() else {}
            print(f"\n=== Model: {model} ===", flush=True)

            # 1. Write-time LLM arms
            for arm, ingest_fn, role_pfx in [
                ("MEM0_WRITE_LLM", ingest_mem0_stream, "v3_t2_mem0"),
                ("SIMPLEMEM_WRITE_LLM", ingest_simplemem_stream, "v3_t2_simplemem"),
                ("ACTIONRAG_FULL_LLM", ingest_actionrag_stream, "v3_t2_actionrag"),
            ]:
                if arm in mres:
                    print(f"  [{mshort}] {arm:20s}: cached in {ckpt_json.name}", flush=True)
                    continue
                id_w0 = _max_ledger_id(main_db)
                stream_records: dict[str, tuple[list[dict[str, Any]], np.ndarray]] = {}
                if arm == "MEM0_WRITE_LLM":
                    w_ldg = {"calls": 0, "pt": 0, "ct": 0, "cost_usd": 0.0}
                    for sk, batches in stream_batches.items():
                        recs, wst = ingest_fn(_db(), model, sk, batches)
                        rembs = rt.embed_texts([r["text"] for r in recs])
                        stream_records[sk] = (recs, rembs)
                        w_ldg["calls"] += wst["calls"]
                        w_ldg["pt"] += wst["pt"]
                        w_ldg["ct"] += wst["ct"]
                        w_ldg["cost_usd"] = round(w_ldg["cost_usd"] + wst["cost_usd"], 4)
                else:
                    for sk, batches in stream_batches.items():
                        recs = ingest_fn(main_db, model, sk, batches)
                        rembs = rt.embed_texts([r["text"] for r in recs])
                        stream_records[sk] = (recs, rembs)
                    w_ldg = _ledger_delta(main_db, id_w0, model, f"{role_pfx}_w")

                id_r0 = _max_ledger_id(main_db)

                def eval_wt(i: int) -> dict[str, Any]:
                    db = _db()
                    it = items[i]
                    sk, cut = item_stream[i]
                    recs, rembs = stream_records[sk]
                    if arm == "MEM0_WRITE_LLM":
                        mask = [idx for idx, r in enumerate(recs) if r["valid_from"] <= cut and (r["valid_until"] is None or r["valid_until"] > cut)]
                    else:
                        mask = [idx for idx, r in enumerate(recs) if r["valid_from"] <= cut]
                    sub_fs = [recs[idx] for idx in mask]
                    sub_embs = rembs[mask] if mask else np.zeros((0, 384), dtype=np.float32)
                    if arm == "ACTIONRAG_FULL_LLM":
                        ctx = actionrag_llm_ppr_retrieve(it["question"], sub_fs, sub_embs, k=8)
                    else:
                        ctx = rt.rrf_rank(it["question"], sub_fs, sub_embs, mode="rrf", k=8, chrono=True)
                    prompt = f"Context:\n{_fmt(ctx)}\n\nQuestion: {it['question']}\nAnswer:"
                    ans, ok, _ = call_openrouter(db, model, prompt, f"{role_pfx}_r", max_tokens=48, sys_msg=GEN_QA_SYS)
                    em, f1 = rt.score_prediction(ans, it) if ok else (0.0, 0.0)
                    return {"id": it["id"], "em": em, "f1": f1, "failed": int(not ok)}

                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    rows = list(ex.map(eval_wt, range(len(items))))
                r_ldg = _ledger_delta(main_db, id_r0, model, f"{role_pfx}_r")

                mres[arm] = {
                    "overall_em": round(sum(r["em"] for r in rows) / len(rows), 4),
                    "overall_f1": round(sum(r["f1"] for r in rows) / len(rows), 4),
                    "mab6k_em": round(sum(r["em"] for r in rows[:120]) / 120, 4),
                    "halumem_u4_em": round(sum(r["em"] for r in rows[120:]) / 54, 4),
                    "n_failed_calls": sum(r["failed"] for r in rows),
                    "write_calls": w_ldg["calls"],
                    "write_pt": w_ldg["pt"],
                    "write_ct": w_ldg["ct"],
                    "write_cost_usd": w_ldg["cost_usd"],
                    "read_calls": r_ldg["calls"],
                    "read_pt": r_ldg["pt"],
                    "read_ct": r_ldg["ct"],
                    "read_cost_usd": r_ldg["cost_usd"],
                    "total_cost_usd": round(w_ldg["cost_usd"] + r_ldg["cost_usd"], 4),
                    "per_item_em": [r["em"] for r in rows],
                }
                ckpt_json.write_text(json.dumps(mres, indent=2), encoding="utf-8")
                if arm == "MEM0_WRITE_LLM":
                    for sk in stream_batches:
                        cp = ROOT / ".cache/public_benchmarks/c008" / f"v3_t2_mem0_{mshort}_{sk}.pkl"
                        if cp.exists():
                            cp.unlink()
                print(
                    f"  [{mshort}] {arm:20s}: EM={mres[arm]['overall_em']:.4f} "
                    f"(MAB6k={mres[arm]['mab6k_em']:.4f}, HMu4={mres[arm]['halumem_u4_em']:.4f}) "
                    f"write$={w_ldg['cost_usd']:.4f} read$={r_ldg['cost_usd']:.4f}",
                    flush=True,
                )

            # 2. BGE_RERANKER_V2_M3 paired scores from Track-1 (0 extra LLM calls)
            if "BGE_RERANKER_V2_M3" not in mres:
                bge_map = {r["id"]: r for r in t1_data["models"][model]["BGE_RERANKER_V2_M3"]["per_item"]}
                bge_rows = [bge_map[it["id"]] for it in items]
                bge_ems = [r["em"] for r in bge_rows]
                bge_f1s = [r["f1"] for r in bge_rows]
                bge_read_cost = round(t1_data["models"][model]["BGE_RERANKER_V2_M3"]["cost_usd"] * (len(items) / 560.0), 4)
                mres["BGE_RERANKER_V2_M3"] = {
                    "overall_em": round(sum(bge_ems) / len(bge_ems), 4),
                    "overall_f1": round(sum(bge_f1s) / len(bge_f1s), 4),
                    "mab6k_em": round(sum(bge_ems[:120]) / 120, 4),
                    "halumem_u4_em": round(sum(bge_ems[120:]) / 54, 4),
                    "write_cost_usd": 0.0,
                    "read_cost_usd": bge_read_cost,
                    "total_cost_usd": bge_read_cost,
                    "per_item_em": bge_ems,
                }
                ckpt_json.write_text(json.dumps(mres, indent=2), encoding="utf-8")
                print(f"  [{mshort}] {'BGE_RERANKER_V2_M3':20s}: EM={mres['BGE_RERANKER_V2_M3']['overall_em']:.4f} (from Track-1)", flush=True)

            # 3. QCTS_ABC exact Stage-2 paired control
            if "QCTS_ABC" not in mres:
                id_q0 = _max_ledger_id(main_db)

                def eval_qcts(i: int) -> dict[str, Any]:
                    db = _db()
                    it = items[i]
                    gk = (it["cluster_id"], len(it["facts"]), it["facts"][-1]["id"])
                    st = st_cache[gk]
                    embs = embs_map[it["id"]]
                    memo: dict[tuple[str, str], tuple[str, bool]] = {}

                    def ask(p: str, role: str, mt: int, sys_m: str) -> tuple[str, bool]:
                        k = (sys_m, p)
                        if k not in memo:
                            t, ok, _ = call_openrouter(db, model, p, f"v3_t2_qcts_{role}", mt, False, sys_m)
                            memo[k] = (t, ok)
                        return memo[k]

                    sv, fl, cl, _ = run_qcts_abc(ask, it, embs, st, GEN_QA_SYS, "full")
                    em, f1 = sv if sv is not None else (0.0, 0.0)
                    return {"em": em, "f1": f1, "calls": cl, "failed": fl}

                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    q_rows = list(ex.map(eval_qcts, range(len(items))))
                q_ldg = _ledger_delta(main_db, id_q0, model, "v3_t2_qcts")
                q_ems = [r["em"] for r in q_rows]
                mres["QCTS_ABC"] = {
                    "overall_em": round(sum(q_ems) / len(q_ems), 4),
                    "overall_f1": round(sum(r["f1"] for r in q_rows) / len(q_rows), 4),
                    "mab6k_em": round(sum(q_ems[:120]) / 120, 4),
                    "halumem_u4_em": round(sum(q_ems[120:]) / 54, 4),
                    "calls_per_turn": round(sum(r["calls"] for r in q_rows) / len(q_rows), 4),
                    "n_failed_calls": sum(r["failed"] for r in q_rows),
                    "write_calls": 0,
                    "write_pt": 0,
                    "write_ct": 0,
                    "write_cost_usd": 0.0,
                    "read_calls": q_ldg["calls"],
                    "read_pt": q_ldg["pt"],
                    "read_ct": q_ldg["ct"],
                    "read_cost_usd": q_ldg["cost_usd"],
                    "total_cost_usd": q_ldg["cost_usd"],
                    "per_item_em": q_ems,
                }
                ckpt_json.write_text(json.dumps(mres, indent=2), encoding="utf-8")

            q_ems = mres["QCTS_ABC"]["per_item_em"]
            comp_arms = ["MEM0_WRITE_LLM", "SIMPLEMEM_WRITE_LLM", "ACTIONRAG_FULL_LLM", "BGE_RERANKER_V2_M3"]
            pvals = [_sign_p(q_ems, mres[a]["per_item_em"]) for a in comp_arms]
            padj = _holm(pvals)
            paired_stats = {}
            for a, p_raw, p_h in zip(comp_arms, pvals, padj):
                other = mres[a]["per_item_em"]
                diff = float(np.mean(q_ems) - np.mean(other))
                lo, hi = paired_bootstrap_ci(q_ems, other, seed=42, n_boot=2000)
                paired_stats[a] = {
                    "delta_pp": round(diff * 100.0, 2),
                    "ci95_lo_pp": round(lo * 100.0, 2),
                    "ci95_hi_pp": round(hi * 100.0, 2),
                    "p_raw": round(p_raw, 6),
                    "p_holm": p_h,
                }
            mres["paired_vs_qcts_abc"] = paired_stats
            ckpt_json.write_text(json.dumps(mres, indent=2), encoding="utf-8")
            print(
                f"  [{mshort}] {'QCTS_ABC':20s}: EM={mres['QCTS_ABC']['overall_em']:.4f} "
                f"read$={mres['QCTS_ABC']['read_cost_usd']:.4f} | paired={paired_stats}",
                flush=True,
            )

    # Merge if all 3 per-model checkpoints exist
    merged_models: dict[str, Any] = {}
    all_ready = True
    for model in MODELS_24B:
        cp = PROBES / f"v3_t2_ckpt_{model.split('/')[1]}.json"
        if cp.exists():
            merged_models[model] = json.loads(cp.read_text(encoding="utf-8"))
        else:
            all_ready = False
    if all_ready or ag.merge:
        total_api_cost = sum(
            v.get("total_cost_usd", 0.0)
            for md in merged_models.values()
            for k, v in md.items()
            if isinstance(v, dict) and k not in ("BGE_RERANKER_V2_M3", "paired_vs_qcts_abc")
        )
        out = {
            "n_items": len(items),
            "max_batch": 15,
            "max_tokens_write": 1024,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "total_api_cost_usd": round(total_api_cost, 4),
            "models": merged_models,
        }
        out_path = PROBES / "v3_write_time_comparators_results.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved {out_path} | total_cost=${total_api_cost:.4f} | elapsed={out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
