"""Wave-3 mechanisms: QCTS_COMPONENT (FB-PGI), QCTS_COMPONENT (QCTS-ABC), and QCTS_COMPONENT (QED-PPR)."""
from __future__ import annotations
import json, math
from typing import Any
import networkx as nx
import numpy as np
from rank_bm25 import BM25Okapi
from qcts_abc.api import call_openrouter
from qcts_abc.retrieval import content_tokens, embed_texts, rrf_rank, score_prediction, tokenize

GEN_QA_SYS = "Answer concisely based ONLY on the provided context. For Yes/No questions, start with Yes or No followed by the supporting fact from the context. If the context lacks enough information to answer, output exactly: Unknown."
STALE_QA_SYS = "Based on the chronological conversation history, start your answer with Yes or No, then briefly explain. Assume an earlier stated fact remains true unless a later turn contradicts or implicitly invalidates it."


def _jparse(txt: str) -> dict[str, Any]:
    a, b = txt.find("{"), txt.rfind("}")
    if a >= 0 and b > a:
        try:
            v = json.loads(txt[a:b + 1])
            return v if isinstance(v, dict) else {}
        except Exception:
            pass
    return {}


def _fmt(xs: list[dict[str, Any]], tag: str = "") -> str:
    return "\n".join(f"- [{i}] [t={f['ts']}] {f['text']}" if tag == "idx" else f"- [t={f['ts']}] {f['text']}" for i, f in enumerate(xs)) or "None."


def build_wave3_state(it: dict[str, Any], embs: np.ndarray) -> dict[str, Any]:
    fs = it["facts"]
    n = len(fs)
    toks = [{t for t in content_tokens(f["text"]) if not t.isdigit()} for f in fs]
    df: dict[str, int] = {}
    for ts in toks:
        for w in ts: df[w] = df.get(w, 0) + 1
    idf = {w: math.log((n + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
    sal = [sorted(ts, key=lambda w: idf[w], reverse=True)[:6] for ts in toks]
    bm = BM25Okapi([tokenize(f["text"]) for f in fs]) if fs else None
    ce = embs - embs.mean(axis=0, keepdims=True)
    ce = ce / (np.linalg.norm(ce, axis=1, keepdims=True) + 1e-9)
    sim, csim = np.maximum(0.0, embs @ embs.T), np.maximum(0.0, ce @ ce.T)
    inv: dict[str, list[int]] = {}
    for i, sw in enumerate(sal):
        for w in sw: inv.setdefault(w, []).append(i)
    adj: list[set[int]] = [set() for _ in range(n)]
    for idxs in inv.values():
        if len(idxs) <= 45:
            for a in idxs:
                for b in idxs:
                    if a != b: adj[a].add(b)
    local_alpha = np.ones(n, dtype=np.float32)
    g_qed = nx.Graph()
    for i in range(n):
        g_qed.add_node(i)
        ti_idf = sum(idf[w] for w in toks[i]) + 1e-6
        nbrs = adj[i] | {int(j) for j in np.argsort(-sim[i])[:9] if int(j) != i}
        for j in nbrs:
            un = sum(idf[w] for w in (toks[i] | toks[j])) + 1e-6
            sh = sum(idf[w] for w in (toks[i] & toks[j]))
            g_qed.add_edge(i, j, weight=float(0.6 * (sh / un) + 0.4 * csim[i, j]))
            if j in adj[i] and fs[j]["ts"] > fs[i]["ts"] and fs[j]["timestamp"] != fs[i]["timestamp"] and sim[i, j] >= 0.72 and sh / min(ti_idf, sum(idf[w] for w in toks[j]) + 1e-6) >= 0.58:
                local_alpha[i] = 0.05
    return {"idf": idf, "df": df, "sal": sal, "toks": toks, "bm": bm, "ce": ce, "adj": adj, "local_alpha": local_alpha, "g_qed": g_qed}


def run_fb_pgi(db, model: str, it: dict[str, Any], embs: np.ndarray, st: dict[str, Any], qa_sys: str, use_gate: bool = True) -> tuple[Any, int, int, int]:
    fs, q = it["facts"], it["question"]
    c_base = rrf_rank(q, fs, embs, "bm25", 8, True)
    base_ids = {f["id"] for f in c_base}
    aff1 = rrf_rank(q, fs, embs, "rrf", 1, False)
    t_star = aff1[0]["ts"] if aff1 else 0
    anc_i = next((i for i, f in enumerate(fs) if f["id"] == aff1[0]["id"]), 0) if (aff1 and fs) else 0
    p1 = (f"Context:\n{_fmt(c_base)}\n\nQuestion: {q}\nProvisional answer rule: {qa_sys}\n"
          'Return JSON ONLY: {"provisional_answer": "<concise answer>", "disconfirming_queries": ["<later event that would invalidate anchor>", "<alternative disconfirming event>"]}')
    t1, ok1, _ = call_openrouter(db, model, p1, "w3_fb1", 120, False, "Output valid JSON only.")
    js = _jparse(t1)
    prov = str(js.get("provisional_answer") or t1)
    fqs = [str(x) for x in (js.get("disconfirming_queries") or []) if str(x).strip()][:2] or [q]
    sem = np.max(embs @ embed_texts(fqs).T, axis=1)
    bm_m = np.max(np.array([np.array(st["bm"].get_scores(tokenize(fq)), dtype=np.float32) for fq in fqs]), axis=0) if st["bm"] else np.zeros(len(fs), dtype=np.float32)
    bm_n = bm_m / (float(np.max(bm_m)) + 1e-6)
    s_a, idf, df = set(st["sal"][anc_i]), st["idf"], st["df"]
    denom = sum(idf[w] for w in s_a) + 1e-6
    scores = np.array([float(0.4 * bm_n[j] + 0.6 * sem[j]) * (1.0 + 0.5 * sum((idf[w] ** 2) / max(1, df[w]) for w in (s_a & set(st["sal"][j]))) / denom) for j in range(len(fs))])
    b_sc = [scores[i] for i, f in enumerate(fs) if f["id"] not in base_ids and f["ts"] <= t_star]
    f_idx = [i for i, f in enumerate(fs) if f["id"] not in base_ids and f["ts"] > t_star]
    f_sc = [scores[i] for i in f_idx]
    if not f_idx:
        return score_prediction(prov, it) if ok1 else None, int(not ok1), 1, 0
    max_f = max(f_sc)
    if use_gate:
        if len(b_sc) >= 3:
            b_top = float(np.percentile(b_sc, 95)) if len(b_sc) >= 5 else max(b_sc)
            med_b = float(np.median(b_sc))
            mad_b = float(np.median(np.abs(np.array(b_sc) - med_b)))
            open_g = (max_f - b_top > 0.03) and ((max_f - med_b) / (1.4826 * mad_b + 0.01) > 1.8)
        else:
            open_g = max_f > 0.35
        if not open_g:
            return score_prediction(prov, it) if ok1 else None, int(not ok1), 1, 0
    top_f = [fs[f_idx[k]] for k in np.argsort(-np.array(f_sc))[:2]]
    mg = sorted({f["id"]: f for f in c_base + top_f}.values(), key=lambda x: x["ts"])
    t2, ok2, _ = call_openrouter(db, model, f"Context:\n{_fmt(mg)}\n\nQuestion: {q}\nAnswer:", "w3_fb2", 48, False, qa_sys)
    return score_prediction(t2, it) if ok2 else None, int(not (ok1 and ok2)), 2, 1


def run_qcts_abc(db, model: str, it: dict[str, Any], embs: np.ndarray, st: dict[str, Any], qa_sys: str, use_shadow: bool = True) -> tuple[Any, int, int, int]:
    fs, q = it["facts"], it["question"]
    n = len(fs)
    b_sc = np.array(st["bm"].get_scores(tokenize(q)), dtype=np.float32) if st["bm"] else np.zeros(n, dtype=np.float32)
    b_n = b_sc / (float(np.max(b_sc)) + 1e-6)
    d_sc = np.maximum(0.0, embs @ embed_texts([q])[0])
    base_rrf = 1.0 / (60.0 + np.argsort(np.argsort(-b_sc))) + 0.7 / (60.0 + np.argsort(np.argsort(-d_sc)))
    q_alpha, h2_alpha = np.ones(n, dtype=np.float32), (st["local_alpha"] if use_shadow else np.ones(n, dtype=np.float32))
    if use_shadow and n > 1:
        for i in np.argsort(-b_sc)[:min(40, n)]:
            i = int(i)
            if h2_alpha[i] < 0.5:
                ti_idf = sum(st["idf"][w] for w in st["toks"][i]) + 1e-6
                for j in st["adj"][i]:
                    if fs[j]["ts"] > fs[i]["ts"] and fs[j]["timestamp"] != fs[i]["timestamp"] and embs[i] @ embs[j] >= 0.72:
                        if sum(st["idf"][w] for w in (st["toks"][i] & st["toks"][j])) / min(ti_idf, sum(st["idf"][w] for w in st["toks"][j]) + 1e-6) >= 0.58 and b_n[j] >= b_n[i] - 0.15:
                            q_alpha[i] = 0.05; break
    fired = int(np.any(h2_alpha < 0.99)) if use_shadow else 0
    c1_idx = [int(i) for i in np.argsort(-(b_sc * q_alpha - 1e-7 * (1.0 - q_alpha)))[:8]]
    c1_facts = sorted([fs[i] for i in c1_idx], key=lambda x: x["ts"])
    t1, ok1, _ = call_openrouter(db, model, f"Context:\n{_fmt(c1_facts)}\n\nQuestion: {q}\nAnswer:", "w3_qc1", 48, False, qa_sys)
    if ok1 and "unknown" in t1.lower():
        ancs = [int(i) for i in np.argsort(-(base_rrf * (0.10 + 0.90 * q_alpha))) if (not use_shadow or q_alpha[int(i)] >= 0.5)][:3]
        gd = nx.Graph()
        gd.add_nodes_from(range(n))
        for u, v, d in st["g_qed"].edges(data=True):
            gd.add_edge(u, v, weight=float(d["weight"]) * float(h2_alpha[u]) * float(h2_alpha[v]))
        try: ppr = nx.pagerank(gd, alpha=0.85, personalization={a: 1.0 / len(ancs) for a in ancs}, max_iter=100, tol=1e-4)
        except Exception: ppr = {}
        vis, used, cur = set(ancs), {t for t in content_tokens(q) if not t.isdigit()}, list(ancs[:2])
        for _ in range(2):
            cs: dict[int, float] = {}
            for u in cur:
                nt = st["toks"][u] - used
                for v in st["adj"][u]:
                    if v in vis or (use_shadow and h2_alpha[v] < 0.5): continue
                    bi = sum(st["idf"][w] for w in (nt & st["toks"][v]))
                    if bi > 0: cs[v] = max(cs.get(v, 0.0), bi + 20.0 * ppr.get(v, 0.0) + 1.5 * float(0.5 * b_n[v] + 0.5 * d_sc[v]))
            for u in cur: used |= st["toks"][u]
            nxt = [k for k, _ in sorted(cs.items(), key=lambda x: -x[1])[:3]]
            for x_n in nxt:
                if len(vis) < 8: vis.add(x_n)
            cur = nxt
        c2_facts = sorted([fs[i] for i in vis], key=lambda x: x["ts"])[:8]
        if len(vis) > len(ancs) and {f["id"] for f in c2_facts} != {f["id"] for f in c1_facts}:
            t2, ok2, _ = call_openrouter(db, model, f"Context:\n{_fmt(c2_facts)}\n\nQuestion: {q}\nAnswer:", "w3_qc2", 48, False, qa_sys)
            return (score_prediction(t2, it) if ok2 else None), int(not ok2), 2, fired
    return (score_prediction(t1, it) if ok1 else None), int(not ok1), 1, fired


def run_qed_ppr(db, model: str, it: dict[str, Any], embs: np.ndarray, st: dict[str, Any], qa_sys: str, alpha_del: bool = True, theta_casc: float = 0.30) -> tuple[Any, int, int, int]:
    fs, q = it["facts"], it["question"]
    n = len(fs)
    b_sc = np.array(st["bm"].get_scores(tokenize(q)), dtype=np.float32) if st["bm"] else np.zeros(n)
    b_n = b_sc / (float(np.max(b_sc)) + 1e-6)
    sq_raw = 0.5 * b_n + 0.5 * np.maximum(0.0, embs @ embed_texts([q])[0])
    pers = {i: float(sq_raw[i]) for i in range(n) if sq_raw[i] > 0} or {0: 1.0}
    try: pi_q = nx.pagerank(st["g_qed"], alpha=0.85, personalization=pers, max_iter=20)
    except Exception: pi_q = pers
    bm_top = [int(i) for i in np.argsort(-b_sc)[:min(4, n)]]
    ppr_top = [i for i in sorted(range(n), key=lambda i: pi_q.get(i, 0.0), reverse=True) if i not in bm_top][:max(0, 10 - len(bm_top))]
    sub_idx = sorted(bm_top + ppr_top, key=lambda i: fs[i]["ts"])
    sub_f = [fs[i] for i in sub_idx]
    p1 = f"Question: {q}\nMemories:\n{_fmt(sub_f, 'idx')}\n\n" + 'Return {"invalidated_indices": []} unless a strictly LATER memory [higher t] clearly contradicts or updates an earlier memory about the exact same subject/entity. Return JSON ONLY: {"invalidated_indices": [<ints>]}'
    t1, ok1, _ = call_openrouter(db, model, p1, "w3_qed1", 64, False, "Output valid JSON only.")
    inv_nodes = {sub_idx[p] for p in (_jparse(t1).get("invalidated_indices") or []) if isinstance(p, int) and 0 <= p < len(sub_f)}
    surv = [i for i in sub_idx if i not in inv_nodes]
    casc_nodes: set[int] = set()
    if inv_nodes and surv and theta_casc < 1.0:
        gs = st["g_qed"].subgraph(surv)
        ps = {i: float(sq_raw[i]) for i in surv if sq_raw[i] > 0} or {surv[0]: 1.0}
        try: pi_c = nx.pagerank(gs, alpha=0.85, personalization=ps, max_iter=20)
        except Exception: pi_c = ps
        tot_s = sum(pi_q.get(i, 0.0) for i in surv) + 1e-9
        casc_nodes = {i for i in surv if 1.0 - (pi_c.get(i, 0.0) * tot_s) / (pi_q.get(i, 0.0) + 1e-9) > theta_casc}
    ctx_txt = _fmt([fs[i] for i in surv if i not in casc_nodes] or sub_f) if alpha_del else "\n".join(f"- [{'SUPERSEDED ' if i in (inv_nodes | casc_nodes) else ''}t={fs[i]['ts']}] {fs[i]['text']}" for i in sub_idx)
    t2, ok2, _ = call_openrouter(db, model, f"Context:\n{ctx_txt}\n\nQuestion: {q}\nAnswer:", "w3_qed2", 48, False, qa_sys)
    return score_prediction(t2, it) if ok2 else None, int(not (ok1 and ok2)), 2, int(bool(inv_nodes))
