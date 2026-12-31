"""$0.00 v4 CPU Audit: 6k -> 32k -> 64k -> 256k (18,332 Facts) Warm-Cache Scaling & Adaptive tau_df(n).

Evaluates both fixed tau_df = 45 and scale-adaptive tau_df(n) = max(45, ceil(0.01 * n))
across MAB_CR 6k (455 facts), 32k (2,310 facts), 64k (4,580 facts), and 256k (18,332 facts)
using strictly non-Test-overlapping queries (or structural Dev/held-out slices) and zero LLM calls.
"""

from __future__ import annotations

import collections
import json
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pyarrow.parquet as pq
from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[3]
PROBES = Path(__file__).resolve().parent
for p in (str(ROOT), str(PROBES), str(PROBES.parent / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import _public_bench_io as pb
from qcts_abc import retrieval as rt


def fact_matches_gold(fact_text: str, answers: list[str]) -> bool:
    fn = rt.norm_text(fact_text)
    for ans in answers:
        an = rt.norm_text(str(ans))
        if not an or an in ("yes", "no", "unknown"):
            continue
        if an in fn:
            return True
        atoks = [t for t in an.split() if len(t) > 2]
        if atoks and all(t in fn for t in atoks):
            return True
    return False


def build_sparse_graph(
    fs: list[dict[str, Any]],
    embs: np.ndarray,
    k_sal: int = 6,
    lambda_e: float = 0.6,
    df_cap: int | None = 45,
) -> dict[str, Any]:
    """O(n * d_bar) graph construction without allocating an O(n^2) dense similarity matrix."""
    n = len(fs)
    toks = [{t for t in rt.content_tokens(f["text"]) if not t.isdigit()} for f in fs]
    df = collections.Counter(w for s in toks for w in s)
    idf = {w: math.log((n + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
    bm = BM25Okapi([rt.tokenize(f["text"]) for f in fs]) if fs else None

    inv: dict[str, list[int]] = {}
    for i, s in enumerate(toks):
        for w in sorted(s, key=idf.get, reverse=True)[:k_sal]:
            if df_cap is None or df[w] <= df_cap:
                inv.setdefault(w, []).append(i)

    adj: list[set[int]] = [set() for _ in range(n)]
    for ix in inv.values():
        for a in ix:
            adj[a].update(b for b in ix if b != a)

    tot_idf = [sum(idf[w] for w in toks[i]) + 1e-6 for i in range(n)]
    g = nx.Graph()
    g.add_nodes_from(range(n))
    pairs: list[tuple[int, int]] = []
    for i in range(n):
        ti = tot_idf[i]
        ei = embs[i]
        tki = toks[i]
        for j in adj[i]:
            if i < j:
                sim_ij = float(max(0.0, float(ei @ embs[j])))
                un = sum(idf[w] for w in tki | toks[j]) + 1e-6
                sh = sum(idf[w] for w in tki & toks[j])
                g.add_edge(i, j, weight=float(lambda_e * (sh / un) + (1.0 - lambda_e) * sim_ij))
                # Check both temporal directions on the undirected edge once
                if fs[j]["ts"] > fs[i]["ts"] and fs[j]["timestamp"] != fs[i]["timestamp"]:
                    if sim_ij >= 0.72 and sh / min(ti, tot_idf[j]) >= 0.58:
                        pairs.append((i, j))
                elif fs[i]["ts"] > fs[j]["ts"] and fs[i]["timestamp"] != fs[j]["timestamp"]:
                    if sim_ij >= 0.72 and sh / min(ti, tot_idf[j]) >= 0.58:
                        pairs.append((j, i))

    return {
        "fs": fs,
        "idf": idf,
        "toks": toks,
        "bm": bm,
        "adj": adj,
        "g": g,
        "pairs": pairs,
        "n_edges": g.number_of_edges(),
    }


def count_unpruned_edges(toks: list[set[str]], idf: dict[str, float], k_sal: int = 6) -> int:
    n = len(toks)
    inv: dict[str, list[int]] = {}
    for i, s in enumerate(toks):
        for w in sorted(s, key=idf.get, reverse=True)[:k_sal]:
            inv.setdefault(w, []).append(i)
    adj: list[set[int]] = [set() for _ in range(n)]
    for ix in inv.values():
        for a in ix:
            adj[a].update(b for b in ix if b != a)
    return sum(len(a) for a in adj) // 2


def eval_warm_queries(
    bg: dict[str, Any],
    embs: np.ndarray,
    mh_items: list[dict[str, Any]],
    sh_items: list[dict[str, Any]],
) -> dict[str, Any]:
    fs = bg["fs"]
    n = len(fs)
    _ = rt.embed_texts(["warmup query"])

    # 10-query warmup (Hop-1 + Hop-2)
    warmup_qs = [it["question"] for it in (mh_items[:5] + sh_items[:5])]
    for q in warmup_qs:
        _ = rt.embed_texts([q])[0]
        _ = bg["bm"].get_scores(rt.tokenize(q))
        _ = nx.pagerank(bg["g"], alpha=0.85, max_iter=20, tol=1e-3)

    h1_ms: list[float] = []
    h2_ms: list[float] = []
    mh_h2_hits = 0
    sh_hits = 0

    for idx_m, it in enumerate(mh_items):
        q = it["question"]
        tq0 = time.perf_counter()
        q_emb = rt.embed_texts([q])[0]
        bs = np.array(bg["bm"].get_scores(rt.tokenize(q)), np.float32)
        bn = bs / (float(np.max(bs)) + 1e-6)
        ds = np.maximum(0.0, embs @ q_emb)
        rq = 0.95 * bn + 0.05 * ds
        r2 = 0.70 * bn + 0.30 * ds
        qa = np.ones(n, dtype=np.float32)
        for i, j in bg["pairs"]:
            if rq[j] >= rq[i] - 0.15:
                qa[i] = 0.05
        _ = np.argsort(-(rq * qa))[:8]
        tq1 = time.perf_counter()
        h1_ms.append((tq1 - tq0) * 1000.0)

        tp0 = time.perf_counter()
        anc = [int(i) for i in np.argsort(-(r2 * qa)) if qa[int(i)] >= 0.5][:3]
        gq = nx.Graph()
        gq.add_nodes_from(range(n))
        for u, v, d in bg["g"].edges(data=True):
            gq.add_edge(u, v, weight=float(d["weight"]) * float(qa[u] * qa[v]))
        try:
            ppr = nx.pagerank(gq, alpha=0.85, personalization={a: 1.0 / max(1, len(anc)) for a in anc}, max_iter=100, tol=1e-4)
        except Exception:
            ppr = {}
        q_tk = {t for t in rt.content_tokens(q) if not t.isdigit()}
        vis, used, cur = set(anc), set(q_tk), list(anc[:2])
        for _ in range(2):
            cs: dict[int, float] = {}
            for u in cur:
                nt = bg["toks"][u] - used
                for v in bg["adj"][u]:
                    if v not in vis and qa[v] >= 0.5:
                        bi = sum(bg["idf"][w] for w in nt & bg["toks"][v])
                        if bi > 0:
                            cs[v] = max(cs.get(v, 0.0), bi + 20.0 * ppr.get(v, 0.0) + 1.5 * float(rq[v]))
            for u in cur:
                used |= bg["toks"][u]
            cur = [k for k, _ in sorted(cs.items(), key=lambda x: -x[1])[:3]]
            for x in cur:
                if len(vis) < 8:
                    vis.add(x)
        for x in np.argsort(-(rq * qa)):
            if len(vis) >= 8:
                break
            if qa[int(x)] >= 0.5:
                vis.add(int(x))
        tp1 = time.perf_counter()
        h2_ms.append((tp1 - tp0) * 1000.0)

        h2_texts = [fs[i]["text"] for i in list(vis)[:8]]
        if any(fact_matches_gold(tx, it["answers"]) for tx in h2_texts):
            mh_h2_hits += 1

    # Single-hop structural Recall@8 (no extra timing distortion)
    for it in sh_items:
        q = it["question"]
        q_emb = rt.embed_texts([q])[0]
        bs = np.array(bg["bm"].get_scores(rt.tokenize(q)), np.float32)
        bn = bs / (float(np.max(bs)) + 1e-6)
        ds = np.maximum(0.0, embs @ q_emb)
        rq = 0.95 * bn + 0.05 * ds
        qa = np.ones(n, dtype=np.float32)
        for i, j in bg["pairs"]:
            if rq[j] >= rq[i] - 0.15:
                qa[i] = 0.05
        top8 = [fs[int(i)]["text"] for i in np.argsort(-(rq * qa))[:8]]
        if any(fact_matches_gold(tx, it["answers"]) for tx in top8):
            sh_hits += 1

    return {
        "h1_p50_ms": round(float(np.percentile(h1_ms, 50)), 2),
        "h1_mean_ms": round(float(np.mean(h1_ms)), 2),
        "h1_p95_ms": round(float(np.percentile(h1_ms, 95)), 2),
        "h2_p50_ms": round(float(np.percentile(h2_ms, 50)), 2),
        "h2_mean_ms": round(float(np.mean(h2_ms)), 2),
        "h2_p95_ms": round(float(np.percentile(h2_ms, 95)), 2),
        "mh_h2_rec8": round(mh_h2_hits / max(1, len(mh_items)), 4),
        "sh_rec8": round(sh_hits / max(1, len(sh_items)), 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    pq_path = pb.CACHE_DIR / "ai-hyz__MemoryAgentBench" / "data" / "Conflict_Resolution-00000-of-00001.parquet"
    tbl = pq.read_table(pq_path)

    # (label, mh_row, mh_slice, sh_row, sh_slice) - strictly disjoint from N=560 Test slices!
    specs = [
        ("6k", 0, (0, 30), 4, (0, 10)),
        ("32k", 1, (40, 70), 5, (40, 70)),
        ("64k", 2, (30, 60), 6, (30, 60)),
        ("256k", 3, (0, 30), 7, (0, 30)),
    ]

    emb_cache_path = pb.CACHE_DIR / "v4_scaling_embs.pkl"
    emb_cache: dict[str, tuple[np.ndarray, float]] = pickle.loads(emb_cache_path.read_bytes()) if emb_cache_path.exists() else {}

    _ = rt.embed_texts(["warmup embedder"])
    rows: list[dict[str, Any]] = []

    for label, mh_r, (mh_s, mh_e), sh_r, (sh_s, sh_e) in specs:
        fs = pb._mab_facts_from_row(tbl["context"][mh_r].as_py())
        n = len(fs)
        if label in emb_cache:
            embs, t_emb = emb_cache[label]
        else:
            te0 = time.perf_counter()
            embs = rt.embed_texts([f["text"] for f in fs])
            t_emb = round((time.perf_counter() - te0) * 1000.0, 1)
            emb_cache[label] = (embs, t_emb)
            emb_cache_path.write_bytes(pickle.dumps(emb_cache))

        mh_qs = tbl["questions"][mh_r].as_py()[mh_s:mh_e]
        mh_as = tbl["answers"][mh_r].as_py()[mh_s:mh_e]
        mh_items = [{"question": q, "answers": a if isinstance(a, list) else [str(a)]} for q, a in zip(mh_qs, mh_as)]

        sh_qs = tbl["questions"][sh_r].as_py()[sh_s:sh_e]
        sh_as = tbl["answers"][sh_r].as_py()[sh_s:sh_e]
        sh_items = [{"question": q, "answers": a if isinstance(a, list) else [str(a)]} for q, a in zip(sh_qs, sh_as)]

        # Unpruned edge count once per scale
        toks_tmp = [{t for t in rt.content_tokens(f["text"]) if not t.isdigit()} for f in fs]
        df_tmp = collections.Counter(w for s in toks_tmp for w in s)
        idf_tmp = {w: math.log((n + 1.0) / (c + 1.0)) + 1.0 for w, c in df_tmp.items()}
        n_edges_unpruned = count_unpruned_edges(toks_tmp, idf_tmp, k_sal=6)

        adaptive_cap = max(45, math.ceil(0.01 * n))
        policies = [("fixed_45", 45)]
        if adaptive_cap != 45:
            policies.append(("adaptive_1pct", adaptive_cap))

        for pol_name, df_cap in policies:
            tg0 = time.perf_counter()
            bg = build_sparse_graph(fs, embs, k_sal=6, lambda_e=0.6, df_cap=df_cap)
            t_graph = round((time.perf_counter() - tg0) * 1000.0, 1)
            qres = eval_warm_queries(bg, embs, mh_items, sh_items)
            rec = {
                "scale": label,
                "policy": pol_name,
                "tau_df": df_cap,
                "n_facts": n,
                "emb_build_ms": t_emb,
                "graph_build_ms": t_graph,
                "total_index_ms": round(t_emb + t_graph, 1),
                "n_edges_pruned": bg["n_edges"],
                "n_edges_unpruned": n_edges_unpruned,
                "edge_reduction_pct": round(100.0 * (1.0 - bg["n_edges"] / max(1, n_edges_unpruned)), 1),
                "n_sup_pairs": len(bg["pairs"]),
                **qres,
            }
            rows.append(rec)
            print(
                f"  [{label:4s} | {pol_name:13s} df<={df_cap:3d}] "
                f"|V|={n:5d} |E|={bg['n_edges']:6d}/{n_edges_unpruned:7d} ({rec['edge_reduction_pct']:4.1f}% red) "
                f"idx={rec['total_index_ms']:8.1f}ms (graph={t_graph:6.1f}ms) "
                f"H1={rec['h1_p50_ms']}/{rec['h1_mean_ms']}/{rec['h1_p95_ms']}ms "
                f"H2={rec['h2_p50_ms']}/{rec['h2_mean_ms']}/{rec['h2_p95_ms']}ms "
                f"SH={rec['sh_rec8']:.4f} MH_H2={rec['mh_h2_rec8']:.4f}",
                flush=True,
            )

    out = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "api_cost_usd": 0.0,
        "rows": rows,
    }
    out_path = PROBES / "v4_adaptive_scaling_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
