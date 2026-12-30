"""$0.00 v3 CPU Audits: Warm-Cache Scaling, 7 Secondary Constant Sweeps, Prop. 2 Degenerate-Node Incidence, & Cost Calibration.

Strictly operates on Dev (N=178) + structural MAB_CR contexts (rows 0, 1, 2) + cached s2_precomp_560.pkl context lengths.
Zero Test question/answer peeking; zero LLM API calls.
"""

from __future__ import annotations

import collections
import json
import math
import pickle
import sqlite3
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
from qcts_abc.api import CAMPAIGN_ID, cache_all_item_embs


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


def build_base_graph(
    fs: list[dict[str, Any]],
    embs: np.ndarray,
    k_sal: int = 6,
    lambda_e: float = 0.6,
    df_cap: int | None = 45,
) -> dict[str, Any]:
    n = len(fs)
    toks = [{t for t in rt.content_tokens(f["text"]) if not t.isdigit()} for f in fs]
    df = collections.Counter(w for s in toks for w in s)
    idf = {w: math.log((n + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
    bm = BM25Okapi([rt.tokenize(f["text"]) for f in fs]) if fs else None
    sim = np.maximum(0.0, embs @ embs.T)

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
        for j in adj[i]:
            un = sum(idf[w] for w in toks[i] | toks[j]) + 1e-6
            sh = sum(idf[w] for w in toks[i] & toks[j])
            if i < j:
                g.add_edge(i, j, weight=float(lambda_e * (sh / un) + (1.0 - lambda_e) * sim[i, j]))
            if (
                fs[j]["ts"] > fs[i]["ts"]
                and fs[j]["timestamp"] != fs[i]["timestamp"]
                and sim[i, j] >= 0.72
                and sh / min(ti, tot_idf[j]) >= 0.58
            ):
                pairs.append((i, j))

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


def eval_secondary_config(
    dev_cached: list[dict[str, Any]],
    base_graphs: dict[str, dict[str, Any]],
    eta2: float = 0.70,
    gamma: float = 0.05,
    d_ppr: float = 0.85,
    n_anc: int = 3,
    beam_b: int = 3,
    w_ppr: float = 20.0,
    w_r: float = 1.5,
) -> dict[str, Any]:
    mab_sh_hits, mab_sh_tot = 0, 0
    mab_mh_h1_hits, mab_mh_h2_hits, mab_mh_tot = 0, 0, 0
    hm_upd_hits, hm_upd_tot = 0, 0
    hm_basic_hits, hm_basic_tot = 0, 0
    fsr_basic_damped, fsr_basic_tot = 0, 0

    # For Prop 2 W_u^+ = 0 audit
    deg_active_nodes, tot_active_nodes = 0, 0
    deg_seeds, tot_seeds = 0, 0

    for entry in dev_cached:
        it = entry["item"]
        st = base_graphs[entry["graph_key"]]
        fs, idf, tk = st["fs"], st["idf"], st["toks"]
        n = len(fs)
        bn, ds = entry["bn"], entry["ds"]
        rq = 0.95 * bn + 0.05 * ds
        r2 = eta2 * bn + (1.0 - eta2) * ds
        qa = np.ones(n, dtype=np.float32)
        for i, j in st["pairs"]:
            if rq[j] >= rq[i] - 0.15:
                qa[i] = gamma

        raw8 = {int(i) for i in np.argsort(-rq)[:8]}
        trig = any(i in raw8 and rq[j] >= rq[i] - 0.15 for i, j in st["pairs"])
        top8_h1 = [int(i) for i in np.argsort(-(rq * qa))[:8]]
        top8_h1_texts = [fs[i]["text"] for i in top8_h1]

        qt = it["q_type"]
        if qt == "single_hop_conflict":
            mab_sh_tot += 1
            if any(fact_matches_gold(tx, it["answers"]) for tx in top8_h1_texts):
                mab_sh_hits += 1
        elif qt == "Dynamic Update":
            hm_upd_tot += 1
            if any(fact_matches_gold(tx, it["answers"]) for tx in top8_h1_texts):
                hm_upd_hits += 1
        elif qt == "Basic Fact Recall":
            hm_basic_tot += 1
            if any(fact_matches_gold(tx, it["answers"]) for tx in top8_h1_texts):
                hm_basic_hits += 1
            for idx_f, f in enumerate(fs):
                if fact_matches_gold(f["text"], it["answers"]):
                    fsr_basic_tot += 1
                    if qa[idx_f] < 0.5:
                        fsr_basic_damped += 1
        elif qt == "multi_hop_conflict":
            mab_mh_tot += 1
            if any(fact_matches_gold(tx, it["answers"]) for tx in top8_h1_texts):
                mab_mh_h1_hits += 1

        if trig:
            # Measure W_u^+ = 0 incidence among active nodes with >=1 neighbor
            for u in range(n):
                if qa[u] >= 0.5 and st["adj"][u]:
                    tot_active_nodes += 1
                    if all(qa[v] < 0.5 for v in st["adj"][u]):
                        deg_active_nodes += 1
            anc = [int(i) for i in np.argsort(-(r2 * qa)) if qa[int(i)] >= 0.5][:n_anc]
            for a in anc:
                if st["adj"][a]:
                    tot_seeds += 1
                    if all(qa[v] < 0.5 for v in st["adj"][a]):
                        deg_seeds += 1

            if qt == "multi_hop_conflict":
                gq = nx.Graph()
                gq.add_nodes_from(range(n))
                for u, v, d in st["g"].edges(data=True):
                    gq.add_edge(u, v, weight=float(d["weight"]) * float(qa[u] * qa[v]))
                try:
                    ppr = nx.pagerank(gq, alpha=d_ppr, personalization={a: 1.0 / max(1, len(anc)) for a in anc}, max_iter=100, tol=1e-4)
                except Exception:
                    ppr = {}
                q_tk = {t for t in rt.content_tokens(it["question"]) if not t.isdigit()}
                # Oracle-bridge-free Hop-2 structural expansion (no answer peeking)
                vis, used, cur = set(anc), set(q_tk), list(anc[:2])
                for _ in range(2):
                    cs: dict[int, float] = {}
                    for u in cur:
                        nt = tk[u] - used
                        for v in st["adj"][u]:
                            if v not in vis and qa[v] >= 0.5:
                                bi = sum(idf[w] for w in nt & tk[v])
                                if bi > 0:
                                    cs[v] = max(cs.get(v, 0.0), bi + w_ppr * ppr.get(v, 0.0) + w_r * float(rq[v]))
                    for u in cur:
                        used |= tk[u]
                    cur = [k for k, _ in sorted(cs.items(), key=lambda x: -x[1])[:beam_b]]
                    for x in cur:
                        if len(vis) < 8:
                            vis.add(x)
                for x in np.argsort(-(rq * qa)):
                    if len(vis) >= 8:
                        break
                    if qa[int(x)] >= 0.5:
                        vis.add(int(x))
                h2_texts = [fs[i]["text"] for i in list(vis)[:8]]
                if any(fact_matches_gold(tx, it["answers"]) for tx in h2_texts):
                    mab_mh_h2_hits += 1

    return {
        "mab_sh_rec8": round(mab_sh_hits / max(1, mab_sh_tot), 4),
        "mab_mh_h2_rec8": round(mab_mh_h2_hits / max(1, mab_mh_tot), 4),
        "hm_upd_rec8": round(hm_upd_hits / max(1, hm_upd_tot), 4),
        "hm_basic_rec8": round(hm_basic_hits / max(1, hm_basic_tot), 4),
        "fsr_basic_pct": round(100.0 * fsr_basic_damped / max(1, fsr_basic_tot), 2),
        "prop2_deg_active_pct": round(100.0 * deg_active_nodes / max(1, tot_active_nodes), 4),
        "prop2_deg_seed_pct": round(100.0 * deg_seeds / max(1, tot_seeds), 4),
        "prop2_deg_active_counts": [deg_active_nodes, tot_active_nodes],
        "prop2_deg_seed_counts": [deg_seeds, tot_seeds],
    }


def run_warm_scaling(dev_queries: list[str]) -> list[dict[str, Any]]:
    pq_path = pb.CACHE_DIR / "ai-hyz__MemoryAgentBench" / "data" / "Conflict_Resolution-00000-of-00001.parquet"
    tbl = pq.read_table(pq_path)
    scales = [(0, "6k"), (1, "32k"), (2, "64k")]
    _ = rt.embed_texts(["warmup query"])
    rows: list[dict[str, Any]] = []
    for row_idx, label in scales:
        fs = pb._mab_facts_from_row(tbl["context"][row_idx].as_py())
        n = len(fs)
        t0 = time.perf_counter()
        embs = rt.embed_texts([f["text"] for f in fs])
        t_emb = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        bg = build_base_graph(fs, embs, k_sal=6, lambda_e=0.6, df_cap=45)
        t_graph = (time.perf_counter() - t1) * 1000.0

        bg_inf = build_base_graph(fs, embs, k_sal=6, lambda_e=0.6, df_cap=None)

        # Warm-up 5 queries (Hop-1 + Hop-2) BEFORE timing to eliminate cold-cache outlier
        for q in dev_queries[:5]:
            _ = rt.embed_texts([q])[0]
            _ = bg["bm"].get_scores(rt.tokenize(q))
            _ = nx.pagerank(bg["g"], alpha=0.85, max_iter=20, tol=1e-3)

        h1_ms: list[float] = []
        h2_ms: list[float] = []
        for q in dev_queries[:30]:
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
            ppr = nx.pagerank(gq, alpha=0.85, personalization={a: 1.0 / len(anc) for a in anc}, max_iter=100, tol=1e-4)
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
            tp1 = time.perf_counter()
            h2_ms.append((tp1 - tp0) * 1000.0)

        rows.append({
            "scale": label,
            "n_facts": n,
            "emb_build_ms": round(t_emb, 1),
            "graph_build_ms": round(t_graph, 1),
            "total_index_ms": round(t_emb + t_graph, 1),
            "n_edges_df45": bg["n_edges"],
            "n_edges_unpruned": bg_inf["n_edges"],
            "edge_reduction_pct": round(100.0 * (1.0 - bg["n_edges"] / max(1, bg_inf["n_edges"])), 1),
            "n_sup_pairs": len(bg["pairs"]),
            "h1_p50_ms": round(float(np.percentile(h1_ms, 50)), 2),
            "h1_mean_ms": round(float(np.mean(h1_ms)), 2),
            "h1_p95_ms": round(float(np.percentile(h1_ms, 95)), 2),
            "h2_p50_ms": round(float(np.percentile(h2_ms, 50)), 2),
            "h2_mean_ms": round(float(np.mean(h2_ms)), 2),
            "h2_p95_ms": round(float(np.percentile(h2_ms, 95)), 2),
        })
        print(f"  [WARM SCALE {label}] h1 p50/mean/p95 = {rows[-1]['h1_p50_ms']}/{rows[-1]['h1_mean_ms']}/{rows[-1]['h1_p95_ms']} ms | h2 = {rows[-1]['h2_p50_ms']}/{rows[-1]['h2_mean_ms']}/{rows[-1]['h2_p95_ms']} ms", flush=True)
    return rows


def compute_cost_calibration() -> dict[str, Any]:
    db_path = ROOT / ".cache" / "index.db"
    c = sqlite3.connect(str(db_path))
    rows = c.execute(
        """
        SELECT model, role, COUNT(*), SUM(prompt_tokens), SUM(completion_tokens), SUM(cost_usd)
        FROM cost_ledger
        WHERE campaign_id = ? AND role LIKE 's2_%'
        GROUP BY model, role
        """,
        (CAMPAIGN_ID,),
    ).fetchall()
    by_model: dict[str, dict[str, Any]] = {}
    for model, role, cnt, pt, ct, cost in rows:
        m = by_model.setdefault(model, {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0, "roles": {}})
        m["calls"] += int(cnt)
        m["prompt_tokens"] += int(pt)
        m["completion_tokens"] += int(ct)
        m["cost_usd"] += float(cost)
        m["roles"][role] = {
            "calls": int(cnt),
            "mean_pt": round(pt / max(1, cnt), 1),
            "mean_ct": round(ct / max(1, cnt), 1),
            "cost_usd": round(float(cost), 4),
        }
    for m, d in by_model.items():
        d["cost_usd"] = round(d["cost_usd"], 4)
        d["mean_pt_per_call"] = round(d["prompt_tokens"] / max(1, d["calls"]), 1)
        d["mean_ct_per_call"] = round(d["completion_tokens"] / max(1, d["calls"]), 1)
        d["mean_usd_per_call"] = round(d["cost_usd"] / max(1, d["calls"]), 6)

    # Also compute exact Stage-2 fire rates from stage2_3family_results.json
    s2 = json.loads((PROBES / "stage2_3family_results.json").read_text(encoding="utf-8"))
    unmemo_est = {}
    for m, d in by_model.items():
        ms = s2["models"][m]
        fire = float(ms["QCTS_ABC"]["fire_rate"])
        r = d["roles"]
        # Un-memoized per-query token/cost estimate for key arms
        for arm_lbl, r_keys in [
            ("BM25_CHRONO", [("s2_BM25_CHRONO", 1.0)]),
            ("DENSE_BGE", [("s2_DENSE_BGE", 1.0)]),
            ("ACTIONRAG_PPR", [("s2_ACTIONRAG_PPR", 1.0)]),
            ("EQUAL_CALL_SELF_REFINE", [("s2_eq1", 1.0), ("s2_eq2", 1.0)]),
            ("QCTS_1CALL_ONLY", [("s2_1call_1", 1.0)]),
            ("QCTS_ABC", [("s2_full_e1", fire), ("s2_full_2", fire), ("s2_full_1", 1.0 - fire)]),
        ]:
            pt_q = sum(r.get(rk, {}).get("mean_pt", d["mean_pt_per_call"]) * w for rk, w in r_keys)
            ct_q = sum(r.get(rk, {}).get("mean_ct", d["mean_ct_per_call"]) * w for rk, w in r_keys)
            usd_q = (pt_q + ct_q * 3.0) / (d["mean_pt_per_call"] + d["mean_ct_per_call"] * 3.0) * d["mean_usd_per_call"]
            unmemo_est.setdefault(arm_lbl, {})[m] = {
                "mean_pt": round(pt_q, 1),
                "mean_ct": round(ct_q, 1),
                "est_usd_per_1k_queries": round(usd_q * 1000.0, 4),
            }
    return {"memoized_db_by_model": by_model, "unmemoized_per_query_estimates": unmemo_est}


def main() -> int:
    t0 = time.perf_counter()
    dev = pb.load_mab_cr_dev(30, 10) + pb.load_halumem_dev_v2(17, 15, 14, 14) + pb.load_stale_dev(20)
    emb_map = cache_all_item_embs(dev, pb.CACHE_DIR / "emb_cache")
    q_embs = rt.embed_texts([it["question"] for it in dev])

    facts_by_ctx: dict[str, list[dict[str, Any]]] = {}
    emb_by_ctx: dict[str, np.ndarray] = {}
    for it in dev:
        ctx_key = f"{it['cluster_id']}_{len(it['facts'])}_{hash(tuple(f['text'] for f in it['facts']))}"
        if ctx_key not in emb_by_ctx:
            facts_by_ctx[ctx_key] = it["facts"]
            emb_by_ctx[ctx_key] = emb_map[it["id"]]

    base_45 = {k: build_base_graph(facts_by_ctx[k], emb_by_ctx[k]) for k in facts_by_ctx}
    dev_cached: list[dict[str, Any]] = []
    for idx, it in enumerate(dev):
        ctx_key = f"{it['cluster_id']}_{len(it['facts'])}_{hash(tuple(f['text'] for f in it['facts']))}"
        st = base_45[ctx_key]
        bs = np.array(st["bm"].get_scores(rt.tokenize(it["question"])), np.float32) if st["bm"] else np.zeros(len(it["facts"]), np.float32)
        bn = bs / (float(np.max(bs)) + 1e-6)
        ds = np.maximum(0.0, emb_by_ctx[ctx_key] @ q_embs[idx])
        dev_cached.append({"item": it, "graph_key": ctx_key, "bn": bn, "ds": ds})

    print("[1/4] Sweeping 7 secondary constants on Dev (N=178)...", flush=True)
    sweeps: dict[str, list[dict[str, Any]]] = {}
    sweeps["k_sal"] = []
    for ks in (3, 6, 10, 15):
        bg = base_45 if ks == 6 else {k: build_base_graph(facts_by_ctx[k], emb_by_ctx[k], k_sal=ks) for k in facts_by_ctx}
        sweeps["k_sal"].append({"k_sal": ks, **eval_secondary_config(dev_cached, bg)})

    sweeps["lambda_e"] = []
    for le in (0.3, 0.6, 0.8, 1.0):
        bg = base_45 if le == 0.6 else {k: build_base_graph(facts_by_ctx[k], emb_by_ctx[k], lambda_e=le) for k in facts_by_ctx}
        sweeps["lambda_e"].append({"lambda_e": le, **eval_secondary_config(dev_cached, bg)})

    sweeps["eta2"] = [{"eta2": e2, **eval_secondary_config(dev_cached, base_45, eta2=e2)} for e2 in (0.50, 0.70, 0.85, 0.95)]
    sweeps["gamma"] = [{"gamma": gm, **eval_secondary_config(dev_cached, base_45, gamma=gm)} for gm in (0.01, 0.05, 0.10, 0.25)]
    sweeps["d_ppr"] = [{"d_ppr": dp, **eval_secondary_config(dev_cached, base_45, d_ppr=dp)} for dp in (0.75, 0.85, 0.92)]
    sweeps["n_anc"] = [{"n_anc": na, **eval_secondary_config(dev_cached, base_45, n_anc=na)} for na in (1, 3, 5)]
    sweeps["beam_weights"] = [
        {"beam_b": bb, "w_ppr": wp, "w_r": wr, **eval_secondary_config(dev_cached, base_45, beam_b=bb, w_ppr=wp, w_r=wr)}
        for bb, wp, wr in [(2, 20.0, 1.5), (3, 20.0, 1.5), (5, 20.0, 1.5), (3, 10.0, 1.0), (3, 30.0, 2.0)]
    ]

    print("[2/4] Running warm-cache 6k/32k/64k scaling...", flush=True)
    dev_queries = [it["question"] for it in pb.load_mab_cr_dev(30, 0)]
    warm_scaling = run_warm_scaling(dev_queries)

    print("[3/4] Calibrating token & USD cost ledger...", flush=True)
    cost_cal = compute_cost_calibration()

    out = {
        "dev_n_total": len(dev),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "secondary_sweeps": sweeps,
        "warm_scaling_6k_32k_64k": warm_scaling,
        "cost_calibration": cost_cal,
    }
    out_path = PROBES / "v3_cpu_sweeps_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[4/4] Saved {out_path} in {out['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
