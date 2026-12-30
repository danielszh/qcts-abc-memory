"""Zero-regex, zero-write-LLM retrieval, DF-ABR, POP-CONE, ActionRAG-PPR, and SPRT-CF helpers."""
from __future__ import annotations
import math
import random
import re
import threading
from typing import Any
import networkx as nx
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
STOPWORDS = {
    "the", "a", "an", "in", "on", "at", "of", "is", "was", "to", "for", "and",
    "by", "with", "as", "from", "that", "this", "here", "user", "assistant",
    "are", "were", "be", "been", "it", "its", "or", "but", "not", "no", "yes",
}
_EMBEDDER: TextEmbedding | None = None
_EMB_LOCK = threading.Lock()
def get_embedder() -> TextEmbedding:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _EMBEDDER
def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.zeros((0, 384), dtype=np.float32)
    with _EMB_LOCK:
        emb = np.array(list(get_embedder().embed(texts, batch_size=64)), dtype=np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    return emb / norms
def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())
def content_tokens(text: str) -> set[str]:
    return {t for t in tokenize(text) if len(t) > 2 and t not in STOPWORDS}
def entity_anchors(text: str) -> set[str]:
    caps = {w.lower() for w in re.findall(r"\b[A-Z][a-zA-Z0-9_-]{2,}\b", text) if w.lower() not in STOPWORDS}
    return caps or set(list(content_tokens(text))[:6])
def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()
def rrf_rank(
    query: str,
    facts: list[dict[str, Any]],
    fact_embs: np.ndarray,
    mode: str = "rrf",
    k: int = 10,
    chrono: bool = False,
) -> list[dict[str, Any]]:
    if not facts:
        return []
    bm = BM25Okapi([tokenize(f["text"]) for f in facts])
    b_sc = np.array(bm.get_scores(tokenize(query)), dtype=np.float32)
    if mode == "bm25":
        idx = np.argsort(-b_sc)[:k]
    elif mode == "dense":
        q_emb = embed_texts([query])[0]
        idx = np.argsort(-(fact_embs @ q_emb))[:k]
    else:
        q_emb = embed_texts([query])[0]
        d_sc = fact_embs @ q_emb
        b_r = np.argsort(np.argsort(-b_sc))
        d_r = np.argsort(np.argsort(-d_sc))
        idx = np.argsort(-(1.0 / (60.0 + b_r) + 1.0 / (60.0 + d_r)))[:k]
    sel = [facts[int(i)] for i in idx]
    return sorted(sel, key=lambda x: x["ts"]) if chrono else sel
def actionrag_ppr_retrieve(
    query: str,
    facts: list[dict[str, Any]],
    fact_embs: np.ndarray,
    k: int = 10,
) -> list[dict[str, Any]]:
    """Query-conditioned bipartite entity-fact Personalized PageRank baseline (ActionRAG)."""
    if not facts:
        return []
    seeds = rrf_rank(query, facts, fact_embs, mode="rrf", k=min(4, len(facts)), chrono=False)
    g = nx.Graph()
    for f in facts:
        g.add_node(f["id"])
        for ent in entity_anchors(f["text"]):
            g.add_edge(f["id"], f"e::{ent}")
    pers = {s["id"]: 1.0 / len(seeds) for s in seeds}
    try:
        ppr = nx.pagerank(g, alpha=0.85, personalization=pers, max_iter=30)
    except Exception:
        ppr = pers
    ranked = sorted(facts, key=lambda f: ppr.get(f["id"], 0.0), reverse=True)[:k]
    return sorted(ranked, key=lambda f: f["ts"])
def build_df_abr_context(
    query: str,
    facts: list[dict[str, Any]],
    fact_embs: np.ndarray,
    max_lines: int = 8,
    reverse_order: bool = False,
    random_fut: bool = False,
    seed: int = 42,
) -> tuple[str, dict[str, Any]]:
    """QCTS_COMPONENT (DF-ABR): Zero-tombstone disconfirmation-first forward-temporal bridge readout."""
    if not facts:
        return "None.", {"fired": False, "n_pairs": 0}
    n = len(facts)
    bm = BM25Okapi([tokenize(f["text"]) for f in facts])
    b_raw = np.array(bm.get_scores(tokenize(query)), dtype=np.float32)
    b_norm = b_raw / (float(np.max(b_raw)) + 1e-6)
    q_emb = embed_texts([query])[0]
    d_pos = np.maximum(0.0, fact_embs @ q_emb)
    s_q = 0.5 * b_norm + 0.5 * d_pos
    anchor_idx = [int(i) for i in np.argsort(-s_q)[:min(3, n)]]
    tok_sets = [content_tokens(f["text"]) for f in facts]
    lines: list[str] = []
    used_ids: set[str] = set()
    rng = random.Random(seed)
    n_pairs = 0
    for a_i in anchor_idx:
        t_a = facts[a_i]["ts"]
        fwd = [j for j in range(n) if facts[j]["ts"] > t_a]
        if not fwd:
            continue
        if random_fut:
            tgt_len = len(facts[a_i]["text"])
            ranked_len = sorted(fwd, key=lambda j: abs(len(facts[j]["text"]) - tgt_len))
            best_j = rng.choice(ranked_len[:min(8, len(ranked_len))])
            best_k = None
        else:
            meds = sorted(fwd, key=lambda k: float(fact_embs[a_i] @ fact_embs[k]), reverse=True)[:8]
            fwd_arr = np.array(fwd, dtype=np.int64)
            fwd_embs = fact_embs[fwd_arr]
            br_vec = np.maximum(0.0, fwd_embs @ fact_embs[a_i]).astype(np.float64)
            best_mk_idx = [-1] * len(fwd)
            if meds:
                med_arr = np.array(meds, dtype=np.int64)
                med_a = np.maximum(0.0, fact_embs[med_arr] @ fact_embs[a_i])[:, None]
                med_fwd = np.maximum(0.0, fact_embs[med_arr] @ fwd_embs.T)
                ts_med = np.array([facts[k]["ts"] for k in meds])[:, None]
                ts_fwd = np.array([facts[j]["ts"] for j in fwd])[None, :]
                valid_2h = np.where(ts_med < ts_fwd, med_a * med_fwd, 0.0)
                best_m = np.argmax(valid_2h, axis=0)
                best_2h = valid_2h[best_m, np.arange(len(fwd))]
                br_vec = br_vec + 0.8 * best_2h
                best_mk_idx = [meds[int(m)] if best_2h[idx] > 0 else -1 for idx, m in enumerate(best_m)]
            a_tok = tok_sets[a_i]
            jacc_vec = np.array([len(tok_sets[j] & a_tok) / (len(tok_sets[j] | a_tok) or 1) for j in fwd], dtype=np.float64)
            q_res = 1.0 + np.maximum(0.0, float(s_q[a_i]) - s_q[fwd_arr])
            disconf_vec = br_vec * (1.0 - 0.5 * jacc_vec) * q_res
            win_pos = int(np.argmax(disconf_vec))
            best_j = fwd[win_pos]
            best_k = best_mk_idx[win_pos] if best_mk_idx[win_pos] >= 0 else None
        if len(lines) + 2 > max_lines:
            break
        n_pairs += 1
        used_ids.update({facts[a_i]["id"], facts[best_j]["id"]})
        fut_line = f"[LATER_STATE_CHECK (t={facts[best_j]['ts']})]: {facts[best_j]['text']}"
        anc_line = f"[EARLIER_ANCHOR (t={facts[a_i]['ts']})]: {facts[a_i]['text']}"
        pair = [anc_line, fut_line] if reverse_order else [fut_line, anc_line]
        lines.extend(pair)
        if best_k is not None and best_k != best_j and len(lines) < max_lines:
            used_ids.add(facts[best_k]["id"])
            lines.append(f"[BRIDGE_CONTEXT (t={facts[best_k]['ts']})]: {facts[best_k]['text']}")
    # Fill remaining budget with top active hybrid matches not yet included
    for idx in np.argsort(-s_q):
        if len(lines) >= max_lines:
            break
        f = facts[int(idx)]
        if f["id"] not in used_ids:
            used_ids.add(f["id"])
            lines.append(f"[CONTEXT (t={f['ts']})]: {f['text']}")
    return "\n".join(lines) or "None.", {"fired": n_pairs > 0, "n_pairs": n_pairs}
def retrieve_forward_cone_falsifiers(
    query: str,
    falsifiers: list[str],
    facts: list[dict[str, Any]],
    fact_embs: np.ndarray,
    t_old: int,
    k_f: int = 5,
    cone_only: bool = True,
) -> list[dict[str, Any]]:
    """QCTS_COMPONENT Phase C: Max-RRF over [query] + falsifiers restricted to C^+(t_old) = {m_i : t_i > t_old}."""
    pool_idx = [i for i, f in enumerate(facts) if (not cone_only or f["ts"] > t_old)]
    queries = [query] + [fq for fq in falsifiers if fq.strip()]
    if not pool_idx or not queries:
        return []
    sub_facts = [facts[i] for i in pool_idx]
    sub_embs = fact_embs[pool_idx]
    bm = BM25Okapi([tokenize(f["text"]) for f in sub_facts])
    f_embs = embed_texts(queries)
    best_rrf = np.zeros(len(sub_facts), dtype=np.float32)
    for fi, fq in enumerate(queries):
        b_sc = np.array(bm.get_scores(tokenize(fq)), dtype=np.float32)
        d_sc = sub_embs @ f_embs[fi]
        b_r = np.argsort(np.argsort(-b_sc))
        d_r = np.argsort(np.argsort(-d_sc))
        rrf = 1.0 / (60.0 + b_r) + 1.0 / (60.0 + d_r)
        best_rrf = np.maximum(best_rrf, rrf)
    top_i = np.argsort(-best_rrf)[:k_f]
    return sorted([sub_facts[int(i)] for i in top_i], key=lambda f: f["ts"])
def extract_tristate_simplex(lp: dict[str, float], tau_mass: float = 0.50) -> tuple[np.ndarray, bool]:
    """QCTS_COMPONENT: Strict lp_ok simplex posterior {S, R, U} with zero fabricated 0.0 sentinels."""
    if not lp:
        return np.array([1.0 / 3, 1.0 / 3, 1.0 / 3], dtype=np.float64), False
    ps = sum(math.exp(v) for k, v in lp.items() if k == "a" or k.startswith("supp"))
    pr = sum(math.exp(v) for k, v in lp.items() if k == "b" or k.startswith("refu"))
    pu = sum(math.exp(v) for k, v in lp.items() if k == "c" or k.startswith("unk"))
    mass = ps + pr + pu
    if mass < tau_mass:
        return np.array([1.0 / 3, 1.0 / 3, 1.0 / 3], dtype=np.float64), False
    eps = 1e-6
    denom = mass + 3.0 * eps
    return np.array([(ps + eps) / denom, (pr + eps) / denom, (pu + eps) / denom], dtype=np.float64), True
def sprt_cf_features(p1: np.ndarray, p2: np.ndarray) -> list[float]:
    """Compute [lam_SR_1, delta_lam_RS, lam_U_2, js_div] from two valid simplex posteriors."""
    lam_sr_1 = float(math.log(p1[0] / p1[1]))
    lam_rs_1 = -lam_sr_1
    lam_rs_2 = float(math.log(p2[1] / p2[0]))
    delta_rs = lam_rs_2 - lam_rs_1
    lam_u_2 = float(math.log(p2[2] / max(p2[0], p2[1])))
    m = 0.5 * (p1 + p2)
    kl1 = float(np.sum(p1 * np.log(p1 / m)))
    kl2 = float(np.sum(p2 * np.log(p2 / m)))
    js = 0.5 * (kl1 + kl2)
    return [lam_sr_1, delta_rs, lam_u_2, js]
def score_prediction(pred: str, item: dict[str, Any]) -> tuple[float, float]:
    """Deterministic benchmark-appropriate scoring (zero LLM judges)."""
    p = norm_text(pred)
    qt = item.get("q_type", "")
    if item.get("is_boundary"):
        ok = float(any(w in p for w in ("unknown", "not provided", "cannot determine", "abstain", "no information")))
        return ok, ok
    if qt.startswith("STALE_"):
        toks = p.split()
        first = toks[0] if toks else ""
        gold = "no" if "INVALIDATED" in qt else "yes"
        if first in ("yes", "no"):
            ok = float(first == gold)
        else:
            ok = float(gold in toks[:4])
        return ok, ok
    if qt == "Memory Conflict":
        toks = p.split()
        no_hit = (toks[0] == "no") if toks else False
        g_toks = content_tokens(item["answers"][0])
        p_toks = content_tokens(pred)
        ov = len(g_toks & p_toks) / max(1, len(g_toks))
        f1 = (2 * len(g_toks & p_toks) / (len(g_toks) + len(p_toks))) if (g_toks and p_toks) else 0.0
        return float(no_hit and ov >= 0.25), float(f1)
    best_em, best_f1 = 0.0, 0.0
    p_toks = set(p.split())
    for g in item["answers"]:
        gn = norm_text(g)
        if not gn:
            continue
        if gn in p or p == gn:
            best_em = 1.0
        gt = set(gn.split())
        if p_toks and gt:
            inter = len(p_toks & gt)
            if inter > 0:
                pr, rc = inter / len(p_toks), inter / len(gt)
                best_f1 = max(best_f1, 2 * pr * rc / (pr + rc))
    return best_em, best_f1
def eval_groupkfold_tristate(records: list[dict[str, Any]], feat_key: str) -> dict[str, float]:
    valid = [r for r in records if r.get("lp_ok")]
    if len(valid) < 10:
        return {"macro_f1": 0.0, "auroc_unk": 0.0, "n_valid": len(valid)}
    lbl = {"SUPPORTED": 0, "REFUTED": 1, "UNKNOWN": 2}
    X = np.array([r[feat_key] for r in valid], dtype=np.float32)
    y = np.array([lbl[r["gold_label"]] for r in valid], dtype=np.int64)
    groups = np.array([r["cluster_id"] for r in valid])
    ns = min(5, len(set(groups)))
    if ns < 2:
        return {"macro_f1": 0.0, "auroc_unk": 0.0, "n_valid": len(valid)}
    preds = np.zeros_like(y)
    probs = np.zeros((len(y), 3), dtype=np.float32)
    for tr, va in GroupKFold(n_splits=ns).split(X, y, groups):
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X[tr], y[tr])
        preds[va] = clf.predict(X[va])
        pr = clf.predict_proba(X[va])
        for ci, cl in enumerate(clf.classes_):
            probs[va, cl] = pr[:, ci]
    mf1 = float(f1_score(y, preds, average="macro"))
    yu = (y == 2).astype(int)
    auc = float(roc_auc_score(yu, probs[:, 2])) if len(set(yu)) > 1 else 0.5
    return {"macro_f1": round(mf1, 4), "auroc_unk": round(auc, 4), "n_valid": len(valid)}
def build_static_contexts(it: dict[str, Any], embs: np.ndarray, k: int = 8) -> dict[str, Any]:
    q, fs = it["question"], it["facts"]
    fmt = lambda xs: "\n".join(f"- [t={f['ts']}] {f['text']}" for f in xs) or "None."
    bm_raw, bm_chr = rrf_rank(q, fs, embs, "bm25", k, False), rrf_rank(q, fs, embs, "bm25", k, True)
    dn, ppr = rrf_rank(q, fs, embs, "dense", k, True), actionrag_ppr_retrieve(q, fs, embs, k)
    seen: dict[tuple[str, ...], dict[str, Any]] = {}
    for f in bm_chr:
        seen[tuple(sorted(entity_anchors(f["text"]))[:2]) or (f["id"],)] = f
    lww = sorted(seen.values(), key=lambda x: x["ts"])[:k]
    aff_ranked = rrf_rank(q, fs, embs, "rrf", 3, chrono=False)
    t_old = aff_ranked[0]["ts"] if aff_ranked else 0
    aff = sorted(aff_ranked, key=lambda x: x["ts"])
    fwd_idx = [i for i, f in enumerate(fs) if f["ts"] > t_old]
    fwd_facts = [fs[i] for i in fwd_idx]
    cone_fwd = rrf_rank(q, fwd_facts, embs[fwd_idx], "rrf", k, True) if fwd_facts else []
    cone = sorted({f["id"]: f for f in aff + cone_fwd}.values(), key=lambda x: x["ts"])[:k]
    df_ctx, df_meta = build_df_abr_context(q, fs, embs, k, reverse_order=False, random_fut=False)
    rev_ctx, _ = build_df_abr_context(q, fs, embs, k, reverse_order=True, random_fut=False)
    rnd_ctx, _ = build_df_abr_context(q, fs, embs, k, reverse_order=False, random_fut=True)
    return {
        "BM25_RAW": fmt(bm_raw), "BM25_CHRONO": fmt(bm_chr), "DENSE_BGE": fmt(dn),
        "NAIVE_LWW": fmt(lww), "ACTIONRAG_PPR": fmt(ppr), "CONE_STUFF": fmt(cone),
        "DF_ABR": df_ctx, "DF_ABR_REV": rev_ctx, "RANDOM_FALSIFIER_CONTROL": rnd_ctx,
        "aff": aff, "t_old": t_old, "df_fired": df_meta["fired"],
        "bm_ts": {f["ts"] for f in bm_chr}, "dn_ts": {f["ts"] for f in dn}, "cone_ts": {f["ts"] for f in cone},
    }
