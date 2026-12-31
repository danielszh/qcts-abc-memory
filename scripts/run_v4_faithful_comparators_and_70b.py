"""Track-2 v4 Shootout: Official/Equation-Faithful Comparators (24B-32B) + Llama-3.3-70B Generalization (N=174).

Evaluates on N = 174 untouched multi-haystack items (MAB_CR_6k = 120 + HaluMem_u4 = 54,
213 causal batches at max_batch=15, max_tokens_write=1024, 0 failed calls):
  - SIMPLEMEM_OFFICIAL (aiming-lab/SimpleMem 3-stage coref+temporal JSON + hybrid semantic/BM25/symbolic retrieval)
  - ACTIONRAG_DIFFUSION (arXiv:2610.32752 Sec 3.2-3.3 & Table 9 closed-form receiver-normalized diffusion)
  - HIPPORAG2_PPR (OSU-NLP-Group/HippoRAG v2 phrase-passage graph + Recognition Memory LLM filter + PPR)
  - MEMORAI_DWPR (arXiv:2605.01386v2 Sec 3.2-3.3 heterogeneous Entity-Turn-Segment graph + Dynamic Weighted PPR)
  - Plus carried-over QCTS_ABC / MEM0_CAUSAL* / BGE_RERANKER_V2_M3 / QCTS_1CALL_ONLY / BM25_CHRONO on 24B-32B
  - And live QCTS_ABC / QCTS_1CALL_ONLY / BM25_CHRONO / BGE_RERANKER_V2_M3 on meta-llama/llama-3.3-70b-instruct.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import heapq
import json
import math
import pickle
import re
import sys
import threading
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
from fastembed.rerank.cross_encoder import TextCrossEncoder
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[3]
PROBES = Path(__file__).resolve().parent
for p in (str(ROOT), str(PROBES), str(PROBES.parent / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import _public_bench_io as pb
from core.db import ResearchDB


def paired_bootstrap_ci(a: list[float], b: list[float], seed: int = 42, n_boot: int = 2000) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(d)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
from qcts_abc import retrieval as rt
from qcts_abc.api import CAMPAIGN_ID, _DB_LOCK, call_openrouter
from qcts_abc.wave3 import GEN_QA_SYS, _fmt
from stage2_3family_shootout import run_qcts_abc

MODELS_24B = [
    "mistralai/mistral-small-3.2-24b-instruct",
    "google/gemma-3-27b-it",
    "qwen/qwen3-32b",
]
MODEL_70B = "meta-llama/llama-3.3-70b-instruct"
ALL_MODELS = MODELS_24B + [MODEL_70B]

SIMPLEMEM_SYS = (
    "You are a professional information extraction assistant, skilled at extracting structured, "
    "unambiguous information from conversations. You must output a valid JSON array only."
)

OPENIE_PROVENANCE_SYS = (
    "You are a structured OpenIE graph extractor. For the given chronological observations "
    "(each prefixed with [idx=<id> | t=<ts>]), output:\n"
    "1) One line: SUMMARY: <concise 1-sentence summary of this batch>\n"
    "2) One line per extracted fact: TRIPLE: <idx> | <Head> (<Type>) | <Relation> | <Tail> (<Type>)\n"
    "Preserve exact entity names and numeric/temporal values. Output ONLY SUMMARY and TRIPLE lines."
)

HIPPORAG2_RECOG_SYS = (
    "You are a recognition-memory filter. Given a question and 5 candidate knowledge-graph triples, "
    "output ONLY the comma-separated indices (e.g., 1, 3) of triples that are directly useful to answer "
    "the question, or output NONE if none are relevant. Output nothing else."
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
        "calls": int(row[0]),
        "pt": int(row[1]),
        "ct": int(row[2]),
        "cost_usd": round(float(row[3]), 4),
    }


def _call_retry(db: ResearchDB, model: str, prompt: str, role: str, max_tokens: int, sys_msg: str) -> tuple[str, bool]:
    for attempt in range(4):
        txt, ok, _ = call_openrouter(db, model, prompt, role, max_tokens=max_tokens, sys_msg=sys_msg)
        if ok:
            return txt, True
        time.sleep(2 * (attempt + 1))
    return "", False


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


def build_causal_batches(
    stream_facts: list[dict[str, Any]], cutoff_lens: list[int], max_batch: int = 15
) -> list[tuple[int, int, list[dict[str, Any]]]]:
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


# ==============================================================================
# A. SIMPLEMEM_OFFICIAL (aiming-lab/SimpleMem 3-Stage Protocol)
# ==============================================================================
def _parse_simplemem_json(resp: str, chunk: list[dict[str, Any]], end_idx: int) -> list[dict[str, Any]]:
    txt = resp.strip()
    m = re.search(r"\[.*\]", txt, re.S)
    parsed: list[dict[str, Any]] = []
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                for obj in arr:
                    if isinstance(obj, dict) and str(obj.get("lossless_restatement", "")).strip():
                        parsed.append({
                            "text": str(obj["lossless_restatement"]).strip(),
                            "keywords": [str(x).lower() for x in (obj.get("keywords") or [])],
                            "persons": [str(x).lower() for x in (obj.get("persons") or [])],
                            "entities": [str(x).lower() for x in (obj.get("entities") or [])],
                            "topic": str(obj.get("topic") or "").lower(),
                            "ts": chunk[-1]["ts"],
                            "valid_from": end_idx,
                        })
        except Exception:
            parsed = []
    if not parsed:
        lines = [ln.strip(" -*\t") for ln in resp.splitlines() if len(ln.strip(" -*\t")) >= 8 and not ln.strip().startswith(("{", "}", "[", "]", "```"))]
        if lines:
            for ln in lines:
                parsed.append({
                    "text": ln,
                    "keywords": list(rt.content_tokens(ln))[:5],
                    "persons": [],
                    "entities": list(rt.entity_anchors(ln)),
                    "topic": "",
                    "ts": chunk[-1]["ts"],
                    "valid_from": end_idx,
                })
        else:
            for f in chunk:
                parsed.append({
                    "text": f["text"],
                    "keywords": list(rt.content_tokens(f["text"]))[:5],
                    "persons": [],
                    "entities": list(rt.entity_anchors(f["text"])),
                    "topic": "",
                    "ts": f["ts"],
                    "valid_from": end_idx,
                })
    return parsed


def ingest_simplemem_official(
    model: str, stream_batches: dict[str, list[tuple[int, int, list[dict[str, Any]]]]]
) -> tuple[dict[str, tuple[list[dict[str, Any]], np.ndarray]], dict[str, Any]]:
    main_db = _db()
    mshort = model.split("/")[1]
    out: dict[str, tuple[list[dict[str, Any]], np.ndarray]] = {}

    for sk, batches in stream_batches.items():
        bcache_p = ROOT / ".cache/public_benchmarks/c008" / f"v4_bcache_{mshort}_sm_{sk}.pkl"
        batch_lists: list[list[dict[str, Any]]] = pickle.loads(bcache_p.read_bytes()) if bcache_p.exists() else []
        start_bi = len(batch_lists)

        def _run_batch(b: tuple[int, int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
            _, end_idx, chunk = b
            db = _db()
            obs_str = "\n".join(f"[{f['timestamp']} | t={f['ts']}] {f['text']}" for f in chunk)
            prompt = (
                "Extract all valuable information into structured atomic memory entries.\n"
                "Requirements:\n"
                "1. Complete coverage of all facts.\n"
                "2. Force disambiguation: prohibit pronouns (he, she, it, they) and relative time.\n"
                "3. Return ONLY a JSON array of objects with keys: "
                "\"lossless_restatement\", \"keywords\", \"timestamp\", \"persons\", \"entities\", \"topic\".\n\n"
                f"[Observations]\n{obs_str}\n\nJSON:"
            )
            resp, ok = _call_retry(db, model, prompt, "v4_t2_simplemem_w", 1024, SIMPLEMEM_SYS)
            if not ok:
                raise RuntimeError(f"SimpleMem write failed on {model} {sk}")
            return _parse_simplemem_json(resp, chunk, end_idx)

        for pos in range(start_bi, len(batches), 25):
            sub_b = batches[pos : pos + 25]
            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
                batch_lists.extend(list(ex.map(_run_batch, sub_b)))
            bcache_p.write_bytes(pickle.dumps(batch_lists))
            print(f"    [{mshort}] SimpleMem {sk}: {len(batch_lists)}/{len(batches)} batches", flush=True)

        # Stage-2 consolidation: deduplicate near-identical restatements (cos >= 0.92)
        raw_recs: list[dict[str, Any]] = []
        for sub in batch_lists:
            raw_recs.extend(sub)
        raw_embs = rt.embed_texts([r["text"] for r in raw_recs]) if raw_recs else np.zeros((0, 384), np.float32)

        kept_recs: list[dict[str, Any]] = []
        kept_embs: list[np.ndarray] = []
        for idx, r in enumerate(raw_recs):
            emb = raw_embs[idx]
            dup = False
            if kept_embs:
                sims = np.dot(np.stack(kept_embs), emb)
                if float(np.max(sims)) >= 0.92:
                    dup = True
            if not dup:
                kept_recs.append({"id": f"sm_{len(kept_recs)}", **r})
                kept_embs.append(emb)

        emb_mat = np.stack(kept_embs) if kept_embs else np.zeros((0, 384), np.float32)
        out[sk] = (kept_recs, emb_mat)

    w_ldg = _ledger_delta(main_db, 0, model, "v4_t2_simplemem_w")
    return out, w_ldg


def retrieve_simplemem_hybrid(
    q: str, sub_fs: list[dict[str, Any]], sub_embs: np.ndarray, k: int = 8
) -> list[dict[str, Any]]:
    if not sub_fs:
        return []
    q_emb = rt.embed_texts([q])[0]
    d_sc = np.maximum(0.0, sub_embs @ q_emb)
    d_max = float(np.max(d_sc)) + 1e-6
    d_norm = d_sc / d_max

    bm = BM25Okapi([rt.tokenize(f["text"]) for f in sub_fs])
    b_sc = np.array(bm.get_scores(rt.tokenize(q)), dtype=np.float32)
    b_norm = b_sc / (float(np.max(b_sc)) + 1e-6)

    q_toks = rt.content_tokens(q)
    sym = np.zeros(len(sub_fs), dtype=np.float32)
    if q_toks:
        for i, r in enumerate(sub_fs):
            meta = set(r.get("keywords", [])) | set(r.get("persons", [])) | set(r.get("entities", []))
            meta_toks = {t for m in meta for t in rt.tokenize(m)}
            if meta_toks:
                sym[i] = len(q_toks & meta_toks) / max(1, len(q_toks))

    score = 0.50 * d_norm + 0.35 * b_norm + 0.15 * sym
    idx = np.argsort(-score)[:k]
    return sorted([sub_fs[int(i)] for i in idx], key=lambda x: x["ts"])


# ==============================================================================
# B. Shared Causal Provenance-OpenIE Graph Index
# ==============================================================================
def ingest_openie_provenance(
    model: str, stream_batches: dict[str, list[tuple[int, int, list[dict[str, Any]]]]]
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    main_db = _db()
    mshort = model.split("/")[1]
    graphs: dict[str, dict[str, Any]] = {}

    for sk, batches in stream_batches.items():
        bcache_p = ROOT / ".cache/public_benchmarks/c008" / f"v4_bcache_{mshort}_og_{sk}.pkl"
        b_outs: list[dict[str, Any]] = pickle.loads(bcache_p.read_bytes()) if bcache_p.exists() else []
        start_bi = len(b_outs)

        def _run_batch(b: tuple[int, int, list[dict[str, Any]]]) -> dict[str, Any]:
            start_idx, end_idx, chunk = b
            db = _db()
            obs_str = "\n".join(f"[idx={start_idx + off} | t={f['ts']}] {f['text']}" for off, f in enumerate(chunk))
            prompt = f"Observations:\n{obs_str}\n\nOutput SUMMARY and TRIPLE lines:"
            resp, ok = _call_retry(db, model, prompt, "v4_t2_openie_w", 1024, OPENIE_PROVENANCE_SYS)
            if not ok:
                raise RuntimeError(f"OpenIE write failed on {model} {sk}")

            summary = ""
            triples: list[dict[str, Any]] = []
            for raw_ln in resp.splitlines():
                ln = raw_ln.strip(" -*\t")
                if not ln:
                    continue
                if ln.upper().startswith("SUMMARY:"):
                    summary = ln.split(":", 1)[1].strip()
                elif ln.upper().startswith("TRIPLE:") or ln.count("|") >= 3:
                    body = ln.split(":", 1)[1].strip() if ln.upper().startswith("TRIPLE:") else ln
                    parts = [p.strip() for p in body.split("|")]
                    if len(parts) >= 4:
                        m_idx = re.search(r"\d+", parts[0])
                        src_idx = int(m_idx.group(0)) if m_idx else start_idx
                        src_idx = max(start_idx, min(end_idx - 1, src_idx))
                        h_raw, rel, t_raw = parts[1], parts[2], parts[3]
                        hm = re.match(r"^(.*?)\(([^()]+)\)\s*$", h_raw)
                        tm = re.match(r"^(.*?)\(([^()]+)\)\s*$", t_raw)
                        h_name, h_type = (hm.group(1).strip(), hm.group(2).strip().lower()) if hm else (h_raw, "entity")
                        t_name, t_type = (tm.group(1).strip(), tm.group(2).strip().lower()) if tm else (t_raw, "entity")
                        if h_name and t_name:
                            triples.append({
                                "src_idx": src_idx,
                                "valid_from": end_idx,
                                "ts": chunk[src_idx - start_idx]["ts"],
                                "head": h_name,
                                "head_type": h_type,
                                "rel": rel or "related_to",
                                "tail": t_name,
                                "tail_type": t_type,
                                "text": f"{h_name} {rel} {t_name}",
                            })

            if not summary:
                summary = " ".join(f["text"] for f in chunk[:3])[:240]
            if not triples:
                for off, f in enumerate(chunk):
                    ents = sorted(rt.entity_anchors(f["text"]))
                    h = ents[0] if ents else f"Turn_{start_idx + off}"
                    t = ents[1] if len(ents) > 1 else f["text"][:60]
                    triples.append({
                        "src_idx": start_idx + off,
                        "valid_from": end_idx,
                        "ts": f["ts"],
                        "head": h,
                        "head_type": "entity",
                        "rel": "states",
                        "tail": t,
                        "tail_type": "fact",
                        "text": f["text"],
                    })
            return {"start_idx": start_idx, "end_idx": end_idx, "summary": summary, "triples": triples}

        for pos in range(start_bi, len(batches), 25):
            sub_b = batches[pos : pos + 25]
            with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
                b_outs.extend(list(ex.map(_run_batch, sub_b)))
            bcache_p.write_bytes(pickle.dumps(b_outs))
            print(f"    [{mshort}] OpenIE {sk}: {len(b_outs)}/{len(batches)} batches", flush=True)

        # Precompute segment summary embeddings & triple embeddings once per stream
        seg_texts = [bo["summary"] for bo in b_outs]
        seg_embs = rt.embed_texts(seg_texts) if seg_texts else np.zeros((0, 384), np.float32)

        all_triples: list[dict[str, Any]] = []
        for seg_id, bo in enumerate(b_outs):
            for tr in bo["triples"]:
                tr["seg_id"] = seg_id
                all_triples.append(tr)
        tr_embs = rt.embed_texts([tr["text"] for tr in all_triples]) if all_triples else np.zeros((0, 384), np.float32)

        # Canonicalize entities across stream (ActionRAG Sec. 3.2 style)
        raw_ents: dict[str, list[str]] = collections.defaultdict(list)
        for tr in all_triples:
            raw_ents[rt.norm_text(tr["head"]) or tr["head"].lower()].append(tr["text"])
            raw_ents[rt.norm_text(tr["tail"]) or tr["tail"].lower()].append(tr["text"])

        ent_keys = list(raw_ents.keys())
        ent_descs = [f"{ek}: " + "; ".join(raw_ents[ek][:4]) for ek in ent_keys]
        ent_embs_raw = rt.embed_texts(ent_descs) if ent_descs else np.zeros((0, 384), np.float32)

        # Merge near-identical entity names/descriptions (cos >= 0.90)
        canon_map: dict[str, int] = {}
        canon_names: list[str] = []
        canon_descs: list[str] = []
        canon_embs: list[np.ndarray] = []
        for idx, ek in enumerate(ent_keys):
            e_vec = ent_embs_raw[idx]
            merged_id = -1
            if canon_embs:
                sims = np.dot(np.stack(canon_embs), e_vec)
                best_i = int(np.argmax(sims))
                if float(sims[best_i]) >= 0.90:
                    merged_id = best_i
            if merged_id < 0:
                merged_id = len(canon_names)
                canon_names.append(ek)
                canon_descs.append(ent_descs[idx])
                canon_embs.append(e_vec)
            canon_map[ek] = merged_id

        for tr in all_triples:
            tr["h_id"] = canon_map[rt.norm_text(tr["head"]) or tr["head"].lower()]
            tr["t_id"] = canon_map[rt.norm_text(tr["tail"]) or tr["tail"].lower()]

        graphs[sk] = {
            "triples": all_triples,
            "triple_embs": tr_embs,
            "seg_batches": b_outs,
            "seg_embs": seg_embs,
            "canon_names": canon_names,
            "canon_descs": canon_descs,
            "canon_embs": np.stack(canon_embs) if canon_embs else np.zeros((0, 384), np.float32),
        }

    w_ldg = _ledger_delta(main_db, 0, model, "v4_t2_openie_w")
    return graphs, w_ldg


# ==============================================================================
# C. ACTIONRAG_DIFFUSION (arXiv:2610.32752 Sec 3.2-3.3 & Table 9)
# ==============================================================================
def retrieve_actionrag_diffusion(
    q: str,
    turns: list[dict[str, Any]],
    turn_embs: np.ndarray,
    og: dict[str, Any],
    cut: int,
    k: int = 8,
) -> list[dict[str, Any]]:
    # Filter to causal prefix <= cut
    tr_idxs = [i for i, tr in enumerate(og["triples"]) if tr["valid_from"] <= cut]
    if not tr_idxs:
        return rt.rrf_rank(q, turns, turn_embs, mode="rrf", k=k, chrono=True)

    q_emb = rt.embed_texts([q])[0]
    sub_tr = [og["triples"][i] for i in tr_idxs]
    sub_tr_embs = og["triple_embs"][tr_idxs]
    tr_cos = np.maximum(0.0, sub_tr_embs @ q_emb)

    # Build bounded entity-triple adjacency within causal prefix
    ent_to_tr: dict[int, list[int]] = collections.defaultdict(list)
    active_ents: set[int] = set()
    for local_i, tr in enumerate(sub_tr):
        ent_to_tr[tr["h_id"]].append(local_i)
        ent_to_tr[tr["t_id"]].append(local_i)
        active_ents.add(tr["h_id"])
        active_ents.add(tr["t_id"])

    active_ent_list = sorted(active_ents)
    if not active_ent_list:
        return rt.rrf_rank(q, turns, turn_embs, mode="rrf", k=k, chrono=True)

    ent_sub_embs = og["canon_embs"][active_ent_list]
    ent_cos = np.maximum(0.0, ent_sub_embs @ q_emb)

    # Dual-channel seeds (Table 9: K_E=10, K_T=10, D_E=2, D_T=1, hub<=80, K_init=200)
    top_e_pos = np.argsort(-ent_cos)[:10]
    seed_ents = [active_ent_list[int(p)] for p in top_e_pos]
    top_t_pos = np.argsort(-tr_cos)[:10]
    seed_trs = [int(p) for p in top_t_pos]

    # Expand entity seeds (D_E=2) and triple seeds (D_T=1), capped at 8 neighbors/hop, hub<=80
    cand_tr_set: set[int] = set(seed_trs)
    frontier_e = list(seed_ents)
    seen_e = set(frontier_e)
    for _ in range(2):
        nxt_e: list[int] = []
        for e in frontier_e:
            inc = ent_to_tr.get(e, [])
            if len(inc) > 80:
                continue
            inc_sorted = sorted(inc, key=lambda ti: -float(tr_cos[ti]))[:8]
            for ti in inc_sorted:
                cand_tr_set.add(ti)
                for oe in (sub_tr[ti]["h_id"], sub_tr[ti]["t_id"]):
                    if oe not in seen_e:
                        seen_e.add(oe)
                        nxt_e.append(oe)
        frontier_e = nxt_e

    for ti in seed_trs:
        for e in (sub_tr[ti]["h_id"], sub_tr[ti]["t_id"]):
            inc = ent_to_tr.get(e, [])
            if len(inc) <= 80:
                for nti in sorted(inc, key=lambda x: -float(tr_cos[x]))[:8]:
                    cand_tr_set.add(nti)

    v0_trs = sorted(cand_tr_set, key=lambda ti: -float(tr_cos[ti]))[:200]
    if not v0_trs:
        return rt.rrf_rank(q, turns, turn_embs, mode="rrf", k=k, chrono=True)

    # Item set V_0: concrete triples in v0_trs
    m = len(v0_trs)
    s_vec = np.array([float(tr_cos[ti]) for ti in v0_trs], dtype=np.float64)

    # Local entity graph G_Q for hop-bounded Dijkstra (H=3, c_tau = max(0.01, 1 - cos), beta=1.0)
    e_adj: dict[int, list[tuple[int, float, float, int]]] = collections.defaultdict(list)
    for ti in v0_trs:
        tr = sub_tr[ti]
        r_plus = float(tr_cos[ti])
        c_tau = max(0.01, 1.0 - r_plus)
        e_adj[tr["h_id"]].append((tr["t_id"], c_tau, r_plus, ti))
        e_adj[tr["t_id"]].append((tr["h_id"], c_tau, r_plus, ti))

    # Map each item i -> endpoints; compute shortest path within H=3 hops between item endpoints
    item_eps = [(sub_tr[ti]["h_id"], sub_tr[ti]["t_id"]) for ti in v0_trs]
    ep_to_items: dict[int, list[int]] = collections.defaultdict(list)
    for i, (h, t) in enumerate(item_eps):
        ep_to_items[h].append(i)
        ep_to_items[t].append(i)

    A = np.zeros((m, m), dtype=np.float64)
    for src_e in ep_to_items:
        # Bounded BFS/Dijkstra from src_e up to H=3 hops
        dist_cost: dict[int, tuple[float, int, float]] = {src_e: (0.0, 0, 0.0)}
        pq_h: list[tuple[float, int, int, float]] = [(0.0, 0, src_e, 0.0)]
        while pq_h:
            cost_u, hops_u, u, max_r_u = heapq.heappop(pq_h)
            if hops_u >= 3:
                continue
            for v, c_e, r_e, _ in e_adj.get(u, []):
                nc, nh, nr = cost_u + c_e, hops_u + 1, max(max_r_u, r_e)
                if v not in dist_cost or nc < dist_cost[v][0]:
                    dist_cost[v] = (nc, nh, nr)
                    heapq.heappush(pq_h, (nc, nh, v, nr))

        src_items = ep_to_items[src_e]
        for dst_e, (_, d_hops, max_r) in dist_cost.items():
            if dst_e not in ep_to_items:
                continue
            for i in src_items:
                for j in ep_to_items[dst_e]:
                    if i == j:
                        continue
                    r_ij = 1.0 if d_hops == 0 else max_r
                    val = math.exp(-1.0 * d_hops) * r_ij
                    if val > A[i, j]:
                        A[i, j] = val
                        A[j, i] = val

    # Eq. (2): Receiver-normalized diffusion x = alpha * (I - (1 - alpha) * P)^(-1) * s
    row_sums = A.sum(axis=1)
    P = np.zeros_like(A)
    nz = row_sums > 1e-12
    P[nz] = A[nz] / row_sums[nz, None]
    alpha = 0.15
    try:
        x = np.linalg.solve(np.eye(m) - (1.0 - alpha) * P, alpha * s_vec)
    except np.linalg.LinAlgError:
        x = s_vec.copy()

    # Eq. (4): Seed protection + pruning (eps=0.10, S=10)
    m_max = float(np.max(x)) if m > 0 else 0.0
    top_s = set(int(i) for i in np.argsort(-s_vec)[:10])
    if m_max > 0:
        keep = sorted(set(i for i in range(m) if x[i] >= 0.10 * m_max) | top_s, key=lambda i: -x[i])
    else:
        keep = sorted(top_s, key=lambda i: -s_vec[i])

    # Eq. (5): Hub-penalized flux materialization (L=5) from non-V_0 triples on shared endpoints
    v0_set = set(v0_trs)
    flux_scores: dict[int, float] = {}
    for i in keep[:25]:
        h_i_deg = max(len(e_adj.get(item_eps[i][0], [])), len(e_adj.get(item_eps[i][1], [])))
        hi = min(1.0, 1.0 / math.log(max(h_i_deg, 2)))
        for ep in item_eps[i]:
            for cand_ti in ent_to_tr.get(ep, []):
                if cand_ti not in v0_set:
                    f_val = float(x[i]) * math.exp(-1.0) * float(tr_cos[cand_ti]) * hi
                    if f_val > flux_scores.get(cand_ti, 0.0):
                        flux_scores[cand_ti] = f_val

    mat_trs = [ti for ti, _ in sorted(flux_scores.items(), key=lambda kv: -kv[1])[:5]]
    ordered_trs = [v0_trs[i] for i in keep] + mat_trs

    # Map ordered triples back to unique source turns up to budget k=8, sorted chronologically
    seen_turns: set[int] = set()
    sel_turns: list[dict[str, Any]] = []
    for ti in ordered_trs:
        s_idx = sub_tr[ti]["src_idx"]
        if 0 <= s_idx < len(turns) and s_idx not in seen_turns:
            seen_turns.add(s_idx)
            sel_turns.append(turns[s_idx])
            if len(sel_turns) >= k:
                break
    if len(sel_turns) < k:
        for f in rt.rrf_rank(q, turns, turn_embs, mode="rrf", k=k, chrono=False):
            if len(sel_turns) >= k:
                break
            if f["id"] not in {t["id"] for t in sel_turns}:
                sel_turns.append(f)
    return sorted(sel_turns[:k], key=lambda f: f["ts"])


# ==============================================================================
# D. HIPPORAG2_PPR (OSU-NLP-Group/HippoRAG v2 Protocol)
# ==============================================================================
def retrieve_hipporag2(
    db: ResearchDB,
    model: str,
    q: str,
    turns: list[dict[str, Any]],
    turn_embs: np.ndarray,
    og: dict[str, Any],
    cut: int,
    k: int = 8,
) -> list[dict[str, Any]]:
    tr_idxs = [i for i, tr in enumerate(og["triples"]) if tr["valid_from"] <= cut]
    if not tr_idxs:
        return rt.rrf_rank(q, turns, turn_embs, mode="dense", k=k, chrono=True)

    q_emb = rt.embed_texts([q])[0]
    sub_tr = [og["triples"][i] for i in tr_idxs]
    sub_tr_embs = og["triple_embs"][tr_idxs]
    tr_cos = np.maximum(0.0, sub_tr_embs @ q_emb)

    # Top-5 candidate facts -> 1 LLM Recognition Memory filter call (HippoRAG 2 Sec. 3)
    top5 = [int(i) for i in np.argsort(-tr_cos)[:5]]
    cand_lines = "\n".join(f"{r + 1}. ({sub_tr[ti]['head']}, {sub_tr[ti]['rel']}, {sub_tr[ti]['tail']})" for r, ti in enumerate(top5))
    rec_prompt = f"Question: {q}\n\nCandidate Facts:\n{cand_lines}\n\nRelevant indices:"
    rec_out, ok = _call_retry(db, model, rec_prompt, "v4_t2_hippo2_recog", 32, HIPPORAG2_RECOG_SYS)

    surv_ranks: list[int] = []
    if ok and "NONE" not in rec_out.upper():
        for m in re.findall(r"[1-5]", rec_out):
            idx_r = int(m) - 1
            if idx_r not in surv_ranks:
                surv_ranks.append(idx_r)

    if not surv_ranks:
        return rt.rrf_rank(q, turns, turn_embs, mode="dense", k=k, chrono=True)

    # Build phrase-passage graph + synonym edges (cos >= 0.80)
    g = nx.Graph()
    phrase_turns: dict[int, set[int]] = collections.defaultdict(set)
    active_ents: set[int] = set()
    for ti, tr in enumerate(sub_tr):
        h_n = f"e::{tr['h_id']}"
        t_n = f"e::{tr['t_id']}"
        p_n = f"p::{tr['src_idx']}"
        g.add_edge(h_n, t_n, weight=1.0)
        g.add_edge(h_n, p_n, weight=1.0)
        g.add_edge(t_n, p_n, weight=1.0)
        phrase_turns[tr["h_id"]].add(tr["src_idx"])
        phrase_turns[tr["t_id"]].add(tr["src_idx"])
        active_ents.add(tr["h_id"])
        active_ents.add(tr["t_id"])

    act_list = sorted(active_ents)
    if len(act_list) > 1:
        ae_embs = og["canon_embs"][act_list]
        sim_ee = ae_embs @ ae_embs.T
        for a_i in range(len(act_list)):
            for b_i in range(a_i + 1, len(act_list)):
                if sim_ee[a_i, b_i] >= 0.80:
                    g.add_edge(f"e::{act_list[a_i]}", f"e::{act_list[b_i]}", weight=float(sim_ee[a_i, b_i]))

    # Personalization: phrase weights (fact_score / num_turns) + dense passage weights * 0.05
    pers: dict[str, float] = {}
    for r in surv_ranks:
        ti = top5[r]
        tr = sub_tr[ti]
        fs_val = float(tr_cos[ti])
        for eid in (tr["h_id"], tr["t_id"]):
            w = fs_val / max(1, len(phrase_turns[eid]))
            pers[f"e::{eid}"] = pers.get(f"e::{eid}", 0.0) + w

    d_scores = turn_embs @ q_emb
    d_min, d_max = float(np.min(d_scores)), float(np.max(d_scores))
    d_norm = (d_scores - d_min) / max(1e-6, d_max - d_min)
    for ti_idx in range(len(turns)):
        pn = f"p::{ti_idx}"
        if pn in g:
            pers[pn] = pers.get(pn, 0.0) + float(d_norm[ti_idx]) * 0.05

    if sum(pers.values()) <= 0:
        return rt.rrf_rank(q, turns, turn_embs, mode="dense", k=k, chrono=True)

    try:
        ppr = nx.pagerank(g, alpha=0.50, personalization=pers, max_iter=50, tol=1e-4)
    except Exception:
        ppr = pers

    ranked = sorted(range(len(turns)), key=lambda i: ppr.get(f"p::{i}", float(d_norm[i]) * 0.05), reverse=True)[:k]
    return sorted([turns[i] for i in ranked], key=lambda f: f["ts"])


# ==============================================================================
# E. MEMORAI_DWPR (arXiv:2605.01386v2 Sec 3.2-3.3 Dynamic Weighted PageRank)
# ==============================================================================
def retrieve_memorai_dwpr(
    q: str,
    turns: list[dict[str, Any]],
    turn_embs: np.ndarray,
    og: dict[str, Any],
    cut: int,
    k: int = 8,
) -> list[dict[str, Any]]:
    tr_idxs = [i for i, tr in enumerate(og["triples"]) if tr["valid_from"] <= cut]
    seg_idxs = [i for i, bo in enumerate(og["seg_batches"]) if bo["end_idx"] <= cut]
    if not tr_idxs:
        return rt.rrf_rank(q, turns, turn_embs, mode="dense", k=k, chrono=True)

    q_emb = rt.embed_texts([q])[0]
    sub_tr = [og["triples"][i] for i in tr_idxs]
    sub_tr_embs = og["triple_embs"][tr_idxs]
    tr_cos = np.maximum(0.0, sub_tr_embs @ q_emb)
    turn_cos = np.maximum(0.0, turn_embs @ q_emb)

    active_ents = sorted({tr["h_id"] for tr in sub_tr} | {tr["t_id"] for tr in sub_tr})
    ent_cos_map = {eid: float(max(0.0, og["canon_embs"][eid] @ q_emb)) for eid in active_ents}

    # Sec 3.3.1 Multi-aspect seeding: top-8 entities, top-8 triples, top-5 segments
    seed_e = set(sorted(active_ents, key=lambda eid: -ent_cos_map[eid])[:8])
    seed_tr = [int(i) for i in np.argsort(-tr_cos)[:8]]
    seed_s: set[int] = set()
    if seg_idxs:
        seg_cos = np.maximum(0.0, og["seg_embs"][seg_idxs] @ q_emb)
        seed_s = {seg_idxs[int(i)] for i in np.argsort(-seg_cos)[:5]}

    # 1-hop query-focused subgraph G_q
    sub_turns: set[int] = set()
    sub_ents: set[int] = set(seed_e)
    sub_segs: set[int] = set(seed_s)
    for ti in seed_tr:
        tr = sub_tr[ti]
        sub_ents.update((tr["h_id"], tr["t_id"]))
        sub_turns.add(tr["src_idx"])
        sub_segs.add(tr["seg_id"])
    for tr in sub_tr:
        if tr["h_id"] in seed_e or tr["t_id"] in seed_e or tr["seg_id"] in seed_s:
            sub_turns.add(tr["src_idx"])
            sub_ents.update((tr["h_id"], tr["t_id"]))
            sub_segs.add(tr["seg_id"])

    if not sub_turns:
        return rt.rrf_rank(q, turns, turn_embs, mode="dense", k=k, chrono=True)

    # Sec 3.3.2 Dynamic Weighted PageRank (Eqs. 1-3)
    gd = nx.DiGraph()
    turn_ents: dict[int, list[int]] = collections.defaultdict(list)
    turn_seg: dict[int, int] = {}
    for tr in sub_tr:
        if tr["src_idx"] in sub_turns:
            turn_ents[tr["src_idx"]].append(tr["h_id"])
            turn_ents[tr["src_idx"]].append(tr["t_id"])
            turn_seg[tr["src_idx"]] = tr["seg_id"]
            if tr["h_id"] in sub_ents and tr["t_id"] in sub_ents:
                r_w = max(1e-4, float(tr_cos[sub_tr.index(tr)] if False else max(0.0, float(og["triple_embs"][tr_idxs[0]] @ q_emb))))
    # Build fast weighted edges using precomputed tr_cos
    for local_i, tr in enumerate(sub_tr):
        if tr["src_idx"] not in sub_turns:
            continue
        hn, tn, pn, sn = f"e::{tr['h_id']}", f"e::{tr['t_id']}", f"p::{tr['src_idx']}", f"s::{tr['seg_id']}"
        rw = max(1e-4, float(tr_cos[local_i]))
        gd.add_edge(hn, tn, weight=rw)
        gd.add_edge(tn, hn, weight=rw)
        for eid, en in ((tr["h_id"], hn), (tr["t_id"], tn)):
            ew = max(1e-4, ent_cos_map.get(eid, 0.0))
            gd.add_edge(en, pn, weight=ew)
            gd.add_edge(pn, en, weight=ew)
    for t_idx in sub_turns:
        pn, sn = f"p::{t_idx}", f"s::{turn_seg.get(t_idx, 0)}"
        eids = turn_ents.get(t_idx, [])
        sw = max(1e-4, float(np.mean([ent_cos_map.get(e, 0.0) for e in eids])) if eids else 0.0)
        gd.add_edge(pn, sn, weight=sw)
        gd.add_edge(sn, pn, weight=sw)

    pers: dict[str, float] = {}
    for nd in gd.nodes():
        if nd.startswith("e::"):
            pers[nd] = max(1e-4, ent_cos_map.get(int(nd[3:]), 0.0))
        elif nd.startswith("p::"):
            pers[nd] = max(1e-4, float(turn_cos[int(nd[3:])]))
        elif nd.startswith("s::"):
            sid = int(nd[3:])
            pers[nd] = max(1e-4, float(max(0.0, og["seg_embs"][sid] @ q_emb))) if sid < len(og["seg_embs"]) else 1e-4

    try:
        ppr = nx.pagerank(gd, alpha=0.85, personalization=pers, weight="weight", max_iter=50, tol=1e-4)
    except Exception:
        ppr = pers

    ranked = sorted(sub_turns, key=lambda ti: ppr.get(f"p::{ti}", 0.0), reverse=True)[:k]
    if len(ranked) < k:
        for ti in np.argsort(-turn_cos):
            if len(ranked) >= k:
                break
            if int(ti) not in ranked:
                ranked.append(int(ti))
    return sorted([turns[i] for i in ranked[:k]], key=lambda f: f["ts"])


# ==============================================================================
# Main Driver
# ==============================================================================
def main() -> None:
    t0 = time.perf_counter()
    cli = argparse.ArgumentParser()
    cli.add_argument("--model", default="", help="Run single model (e.g., meta-llama/llama-3.3-70b-instruct)")
    cli.add_argument("--merge", action="store_true", help="Merge checkpoints into probes/v4_track2_faithful_results.json")
    ag = cli.parse_args()

    mab_6k = [x for x in pb.load_mab_cr_balanced_test(60, 40, 60, 40) if len(x["facts"]) <= 600]
    hm_u4 = [x for x in pb.load_halumem_test(50, 50, 50, 50) if x.get("user_id") == "hm_u4"]
    items = mab_6k + hm_u4
    assert len(mab_6k) == 120 and len(hm_u4) == 54 and len(items) == 174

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

    embs_map, _, st_cache, _ = pickle.loads((ROOT / ".cache/public_benchmarks/c008/s2_precomp_560.pkl").read_bytes())
    v3_t2 = json.loads((PROBES / "v3_write_time_comparators_results.json").read_text(encoding="utf-8"))
    s2 = json.loads((PROBES / "stage2_3family_results.json").read_text(encoding="utf-8"))
    v3_t1 = json.loads((PROBES / "v3_zero_write_sota_results.json").read_text(encoding="utf-8"))

    target_models = [ag.model] if ag.model else ALL_MODELS
    main_db = _db()

    if not ag.merge:
        for model in target_models:
            mshort = model.split("/")[1]
            ckpt_json = PROBES / f"v4_t2_ckpt_{mshort}.json"
            idx_pkl = ROOT / ".cache/public_benchmarks/c008" / f"v4_t2_idx_{mshort}.pkl"
            mres: dict[str, Any] = json.loads(ckpt_json.read_text(encoding="utf-8")) if ckpt_json.exists() else {}
            idx_cache: dict[str, Any] = pickle.loads(idx_pkl.read_bytes()) if idx_pkl.exists() else {}
            print(f"\n=== Model: {model} ===", flush=True)

            # 1. Carry over verified QCTS_ABC / MEM0_CAUSAL* / BGE_RERANKER_V2_M3 on 24B-32B
            if model in MODELS_24B:
                for src_k, dst_k in [("QCTS_ABC", "QCTS_ABC"), ("MEM0_WRITE_LLM", "MEM0_CAUSAL"), ("BGE_RERANKER_V2_M3", "BGE_RERANKER_V2_M3")]:
                    if dst_k not in mres and src_k in v3_t2["models"][model]:
                        mres[dst_k] = v3_t2["models"][model][src_k]
                ckpt_json.write_text(json.dumps(mres, indent=2), encoding="utf-8")

            # 2. SIMPLEMEM_OFFICIAL
            if "SIMPLEMEM_OFFICIAL" not in mres:
                if "simplemem" not in idx_cache:
                    sm_recs, sm_wldg = ingest_simplemem_official(model, stream_batches)
                    idx_cache["simplemem"] = (sm_recs, sm_wldg)
                    idx_pkl.write_bytes(pickle.dumps(idx_cache))
                else:
                    sm_recs, sm_wldg = idx_cache["simplemem"]

                id_r0 = _max_ledger_id(main_db)
                def eval_sm(i: int) -> dict[str, Any]:
                    db = _db()
                    it = items[i]
                    sk, cut = item_stream[i]
                    recs, rembs = sm_recs[sk]
                    mask = [idx for idx, r in enumerate(recs) if r["valid_from"] <= cut]
                    sub_fs = [recs[idx] for idx in mask]
                    sub_embs = rembs[mask] if mask else np.zeros((0, 384), np.float32)
                    ctx = retrieve_simplemem_hybrid(it["question"], sub_fs, sub_embs, k=8)
                    ans, ok = _call_retry(db, model, f"Context:\n{_fmt(ctx)}\n\nQuestion: {it['question']}\nAnswer:", "v4_t2_simplemem_r", 48, GEN_QA_SYS)
                    em, f1 = rt.score_prediction(ans, it) if ok else (0.0, 0.0)
                    return {"em": em, "f1": f1, "failed": int(not ok)}

                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    rows = list(ex.map(eval_sm, range(len(items))))
                r_ldg = _ledger_delta(main_db, id_r0, model, "v4_t2_simplemem_r")
                ems = [r["em"] for r in rows]
                mres["SIMPLEMEM_OFFICIAL"] = {
                    "overall_em": round(sum(ems) / len(ems), 4),
                    "mab6k_em": round(sum(ems[:120]) / 120, 4),
                    "halumem_u4_em": round(sum(ems[120:]) / 54, 4),
                    "n_failed_calls": sum(r["failed"] for r in rows),
                    "write_calls": sm_wldg["calls"],
                    "write_pt": sm_wldg["pt"],
                    "write_ct": sm_wldg["ct"],
                    "write_cost_usd": sm_wldg["cost_usd"],
                    "read_calls": r_ldg["calls"],
                    "read_pt": r_ldg["pt"],
                    "read_ct": r_ldg["ct"],
                    "read_cost_usd": r_ldg["cost_usd"],
                    "total_cost_usd": round(sm_wldg["cost_usd"] + r_ldg["cost_usd"], 4),
                    "per_item_em": ems,
                }
                ckpt_json.write_text(json.dumps(mres, indent=2), encoding="utf-8")
                print(f"  [{mshort}] SIMPLEMEM_OFFICIAL : EM={mres['SIMPLEMEM_OFFICIAL']['overall_em']:.4f} (MAB6k={mres['SIMPLEMEM_OFFICIAL']['mab6k_em']:.4f}, HMu4={mres['SIMPLEMEM_OFFICIAL']['halumem_u4_em']:.4f}) cost=${mres['SIMPLEMEM_OFFICIAL']['total_cost_usd']:.4f}", flush=True)

            # 3. Shared OpenIE Index for ACTIONRAG_DIFFUSION, HIPPORAG2_PPR, MEMORAI_DWPR
            if "openie" not in idx_cache:
                og_graphs, og_wldg = ingest_openie_provenance(model, stream_batches)
                idx_cache["openie"] = (og_graphs, og_wldg)
                idx_pkl.write_bytes(pickle.dumps(idx_cache))
            else:
                og_graphs, og_wldg = idx_cache["openie"]

            for arm, r_role, ret_fn in [
                ("ACTIONRAG_DIFFUSION", "v4_t2_actionrag_r", "actionrag"),
                ("HIPPORAG2_PPR", "v4_t2_hippo2", "hippo2"),
                ("MEMORAI_DWPR", "v4_t2_memorai_r", "memorai"),
            ]:
                if arm in mres:
                    continue
                id_r0 = _max_ledger_id(main_db)

                def eval_graph_arm(i: int, _ret=ret_fn, _role=r_role) -> dict[str, Any]:
                    db = _db()
                    it = items[i]
                    sk, cut = item_stream[i]
                    turns = [f for f in streams[sk]["facts"][:cut]]
                    # Turn embeddings are prefix of the full stream's embs_map entry
                    full_embs = embs_map[it["id"]]
                    t_embs = full_embs[:cut]
                    og = og_graphs[sk]
                    if _ret == "actionrag":
                        ctx = retrieve_actionrag_diffusion(it["question"], turns, t_embs, og, cut, k=8)
                    elif _ret == "hippo2":
                        ctx = retrieve_hipporag2(db, model, it["question"], turns, t_embs, og, cut, k=8)
                    else:
                        ctx = retrieve_memorai_dwpr(it["question"], turns, t_embs, og, cut, k=8)
                    ans, ok = _call_retry(db, model, f"Context:\n{_fmt(ctx)}\n\nQuestion: {it['question']}\nAnswer:", _role, 48, GEN_QA_SYS)
                    em, f1 = rt.score_prediction(ans, it) if ok else (0.0, 0.0)
                    return {"em": em, "f1": f1, "failed": int(not ok)}

                with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                    rows = list(ex.map(eval_graph_arm, range(len(items))))
                r_ldg = _ledger_delta(main_db, id_r0, model, r_role)
                ems = [r["em"] for r in rows]
                mres[arm] = {
                    "overall_em": round(sum(ems) / len(ems), 4),
                    "mab6k_em": round(sum(ems[:120]) / 120, 4),
                    "halumem_u4_em": round(sum(ems[120:]) / 54, 4),
                    "n_failed_calls": sum(r["failed"] for r in rows),
                    "write_calls": og_wldg["calls"],
                    "write_pt": og_wldg["pt"],
                    "write_ct": og_wldg["ct"],
                    "write_cost_usd": og_wldg["cost_usd"],
                    "read_calls": r_ldg["calls"],
                    "read_pt": r_ldg["pt"],
                    "read_ct": r_ldg["ct"],
                    "read_cost_usd": r_ldg["cost_usd"],
                    "total_cost_usd": round(og_wldg["cost_usd"] + r_ldg["cost_usd"], 4),
                    "per_item_em": ems,
                }
                ckpt_json.write_text(json.dumps(mres, indent=2), encoding="utf-8")
                print(f"  [{mshort}] {arm:19s}: EM={mres[arm]['overall_em']:.4f} (MAB6k={mres[arm]['mab6k_em']:.4f}, HMu4={mres[arm]['halumem_u4_em']:.4f}) write$={og_wldg['cost_usd']:.4f} read$={r_ldg['cost_usd']:.4f}", flush=True)

            # 4. 70B zero-write controls + QCTS_ABC + QCTS_1CALL_ONLY
            if model == MODEL_70B:
                if "BM25_CHRONO" not in mres or "BGE_RERANKER_V2_M3" not in mres:
                    reranker = TextCrossEncoder("BAAI/bge-reranker-v2-m3-int8", threads=4)
                    for z_arm in ("BM25_CHRONO", "BGE_RERANKER_V2_M3"):
                        if z_arm in mres:
                            continue
                        id_r0 = _max_ledger_id(main_db)
                        ctxs_z: list[list[dict[str, Any]]] = []
                        for it in items:
                            fs = it["facts"]
                            embs = embs_map[it["id"]]
                            if z_arm == "BM25_CHRONO":
                                ctxs_z.append(rt.rrf_rank(it["question"], fs, embs, mode="bm25", k=8, chrono=True))
                            else:
                                top16 = rt.rrf_rank(it["question"], fs, embs, mode="rrf", k=min(16, len(fs)), chrono=False)
                                scs = list(reranker.rerank(it["question"], [f["text"] for f in top16], batch_size=16))
                                top8 = [f for _, f in sorted(zip(scs, top16), key=lambda x: -x[0])][:8]
                                ctxs_z.append(sorted(top8, key=lambda x: x["ts"]))

                        def eval_z(i: int, _c=ctxs_z, _a=z_arm) -> dict[str, Any]:
                            db = _db()
                            it = items[i]
                            ans, ok = _call_retry(db, model, f"Context:\n{_fmt(_c[i])}\n\nQuestion: {it['question']}\nAnswer:", f"v4_t2_{_a.lower()}", 48, GEN_QA_SYS)
                            em, f1 = rt.score_prediction(ans, it) if ok else (0.0, 0.0)
                            return {"em": em, "f1": f1, "failed": int(not ok)}

                        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                            rows = list(ex.map(eval_z, range(len(items))))
                        r_ldg = _ledger_delta(main_db, id_r0, model, f"v4_t2_{z_arm.lower()}")
                        ems = [r["em"] for r in rows]
                        mres[z_arm] = {
                            "overall_em": round(sum(ems) / len(ems), 4),
                            "mab6k_em": round(sum(ems[:120]) / 120, 4),
                            "halumem_u4_em": round(sum(ems[120:]) / 54, 4),
                            "n_failed_calls": sum(r["failed"] for r in rows),
                            "write_cost_usd": 0.0,
                            "read_calls": r_ldg["calls"],
                            "read_cost_usd": r_ldg["cost_usd"],
                            "total_cost_usd": r_ldg["cost_usd"],
                            "per_item_em": ems,
                        }
                        ckpt_json.write_text(json.dumps(mres, indent=2), encoding="utf-8")
                        print(f"  [{mshort}] {z_arm:19s}: EM={mres[z_arm]['overall_em']:.4f} (MAB6k={mres[z_arm]['mab6k_em']:.4f}, HMu4={mres[z_arm]['halumem_u4_em']:.4f}) cost=${r_ldg['cost_usd']:.4f}", flush=True)

                for q_mode, q_arm in [("1call", "QCTS_1CALL_ONLY"), ("full", "QCTS_ABC")]:
                    if q_arm in mres:
                        continue
                    id_q0 = _max_ledger_id(main_db)

                    def eval_q70(i: int, _m=q_mode, _a=q_arm) -> dict[str, Any]:
                        db = _db()
                        it = items[i]
                        gk = (it["cluster_id"], len(it["facts"]), it["facts"][-1]["id"])
                        st = st_cache[gk]
                        embs = embs_map[it["id"]]
                        memo: dict[tuple[str, str], tuple[str, bool]] = {}

                        def ask(p: str, role: str, mt: int, sys_m: str) -> tuple[str, bool]:
                            k = (sys_m, p)
                            if k not in memo:
                                t, ok = _call_retry(db, model, p, f"v4_t2_{_a.lower()}_{role}", mt, sys_m)
                                memo[k] = (t, ok)
                            return memo[k]

                        sv, fl, cl, _ = run_qcts_abc(ask, it, embs, st, GEN_QA_SYS, _m)
                        em, f1 = sv if sv is not None else (0.0, 0.0)
                        return {"em": em, "f1": f1, "calls": cl, "failed": fl}

                    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
                        rows = list(ex.map(eval_q70, range(len(items))))
                    q_ldg = _ledger_delta(main_db, id_q0, model, f"v4_t2_{q_arm.lower()}")
                    ems = [r["em"] for r in rows]
                    mres[q_arm] = {
                        "overall_em": round(sum(ems) / len(ems), 4),
                        "mab6k_em": round(sum(ems[:120]) / 120, 4),
                        "halumem_u4_em": round(sum(ems[120:]) / 54, 4),
                        "calls_per_turn": round(sum(r["calls"] for r in rows) / len(rows), 4),
                        "n_failed_calls": sum(r["failed"] for r in rows),
                        "write_cost_usd": 0.0,
                        "read_calls": q_ldg["calls"],
                        "read_pt": q_ldg["pt"],
                        "read_ct": q_ldg["ct"],
                        "read_cost_usd": q_ldg["cost_usd"],
                        "total_cost_usd": q_ldg["cost_usd"],
                        "per_item_em": ems,
                    }
                    ckpt_json.write_text(json.dumps(mres, indent=2), encoding="utf-8")
                    print(f"  [{mshort}] {q_arm:19s}: EM={mres[q_arm]['overall_em']:.4f} (MAB6k={mres[q_arm]['mab6k_em']:.4f}, HMu4={mres[q_arm]['halumem_u4_em']:.4f}) cost=${q_ldg['cost_usd']:.4f}", flush=True)

            # 5. Paired bootstrap + Holm-Bonferroni stats vs QCTS_ABC
            q_ems = mres["QCTS_ABC"]["per_item_em"]
            comp_arms = [
                a for a in (
                    "SIMPLEMEM_OFFICIAL", "ACTIONRAG_DIFFUSION", "HIPPORAG2_PPR",
                    "MEMORAI_DWPR", "MEM0_CAUSAL", "BGE_RERANKER_V2_M3", "BM25_CHRONO", "QCTS_1CALL_ONLY"
                ) if a in mres
            ]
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

    def _latest_n_ledger(db: ResearchDB, model: str, role: str, n: int = 213) -> dict[str, Any]:
        with _DB_LOCK:
            row = db.conn.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(pt), 0), COALESCE(SUM(ct), 0), COALESCE(SUM(c), 0.0)
                FROM (
                    SELECT prompt_tokens AS pt, completion_tokens AS ct, cost_usd AS c
                    FROM api_call_ledger
                    WHERE campaign_id = ? AND model = ? AND role = ?
                    ORDER BY rowid DESC LIMIT ?
                )
                """,
                (CAMPAIGN_ID, model, role, n),
            ).fetchone()
        return {
            "calls": int(row[0]),
            "pt": int(row[1]),
            "ct": int(row[2]),
            "cost_usd": round(float(row[3]), 4),
        }

    # Merge all 4 models with normalized single-pass 213-batch write costs
    merged_models: dict[str, Any] = {}
    single_pass_total = 0.0
    for model in ALL_MODELS:
        cp = PROBES / f"v4_t2_ckpt_{model.split('/')[1]}.json"
        if cp.exists():
            mdata = json.loads(cp.read_text(encoding="utf-8"))
            sm_sp = _latest_n_ledger(main_db, model, "v4_t2_simplemem_w", 213)
            og_sp = _latest_n_ledger(main_db, model, "v4_t2_openie_w", 213)
            if "SIMPLEMEM_OFFICIAL" in mdata and sm_sp["calls"] == 213:
                a = mdata["SIMPLEMEM_OFFICIAL"]
                a["write_calls"] = sm_sp["calls"]
                a["write_pt"] = sm_sp["pt"]
                a["write_ct"] = sm_sp["ct"]
                a["write_cost_usd"] = sm_sp["cost_usd"]
                a["total_cost_usd"] = round(sm_sp["cost_usd"] + float(a["read_cost_usd"]), 4)
                single_pass_total += sm_sp["cost_usd"] + float(a["read_cost_usd"])
            if og_sp["calls"] == 213:
                single_pass_total += og_sp["cost_usd"]  # shared OpenIE ingestion paid once per model
            for og_arm in ("ACTIONRAG_DIFFUSION", "HIPPORAG2_PPR", "MEMORAI_DWPR"):
                if og_arm in mdata and og_sp["calls"] == 213:
                    a = mdata[og_arm]
                    a["write_calls"] = og_sp["calls"]
                    a["write_pt"] = og_sp["pt"]
                    a["write_ct"] = og_sp["ct"]
                    a["write_cost_usd"] = og_sp["cost_usd"]
                    a["total_cost_usd"] = round(og_sp["cost_usd"] + float(a["read_cost_usd"]), 4)
                    single_pass_total += float(a["read_cost_usd"])
            if model == MODEL_70B:
                for z_arm in ("BM25_CHRONO", "BGE_RERANKER_V2_M3", "QCTS_1CALL_ONLY", "QCTS_ABC"):
                    if z_arm in mdata:
                        single_pass_total += float(mdata[z_arm]["total_cost_usd"])
            merged_models[model] = mdata

    # Exact incremental wallet spend logged by this v4 script (including any aborted pre-checkpoint retries)
    with _DB_LOCK:
        row = main_db.conn.execute(
            "SELECT COALESCE(SUM(cost_usd), 0.0) FROM api_call_ledger WHERE campaign_id = ? AND role LIKE 'v4_t2_%'",
            (CAMPAIGN_ID,),
        ).fetchone()
    v4_t2_actual_spend = round(float(row[0]), 4)

    out = {
        "n_items": len(items),
        "max_batch": 15,
        "max_tokens_write": 1024,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "v4_track2_single_pass_spend_usd": round(single_pass_total, 4),
        "v4_track2_actual_wallet_spend_usd": v4_t2_actual_spend,
        "models": merged_models,
    }
    out_path = PROBES / "v4_track2_faithful_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} | single_pass=${single_pass_total:.4f} | actual_wallet=${v4_t2_actual_spend:.4f}", flush=True)


if __name__ == "__main__":
    main()
