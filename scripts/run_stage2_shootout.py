"""Stage-2 4-Family Untouched Test Shootout for QCTS_COMPONENT (QCTS-ABC, <5.95KB)."""
import argparse, collections, math, random, sys
from pathlib import Path
import networkx as nx, numpy as np
from rank_bm25 import BM25Okapi

ROOT, PROBES = Path(__file__).resolve().parents[3], Path(__file__).resolve().parent
for p in (str(ROOT), str(PROBES), str(PROBES.parent / "src")):
 if p not in sys.path: sys.path.insert(0, p)
import _public_bench_io as pb, _s2_io as s2
from qcts_abc import retrieval as rt, wave3 as w3

MODELS = ["meta-llama/llama-3.1-8b-instruct", "mistralai/mistral-small-3.2-24b-instruct", "google/gemma-3-27b-it", "qwen/qwen3-32b"]
BASE = ["BM25_RAW", "BM25_CHRONO", "DENSE_BGE", "NAIVE_LWW", "ACTIONRAG_PPR", "EQUAL_CALL_SELF_REFINE"]
QCTS = ["QCTS_ABC", "QCTS_1CALL_ONLY", "QCTS_NO_SHADOW", "QCTS_AGNOSTIC_DECAY", "QCTS_SHUFFLED_TS"]
ABC_EXTRACT_SYS = "State ONLY the latest active (highest-t) fact or entity from the context relevant to the question in one concise sentence."

def build_qcts_graph(raw_fs, embs, shuf=False):
 if shuf:
  pts = [(f["ts"], f["timestamp"]) for f in raw_fs]
  random.Random(42).shuffle(pts)
  fs = [{**f, "ts": pt, "timestamp": pm} for f, (pt, pm) in zip(raw_fs, pts)]
 else:
  fs = raw_fs
 n = len(fs)
 toks = [{t for t in rt.content_tokens(f["text"]) if not t.isdigit()} for f in fs]
 df = collections.Counter(w for s in toks for w in s)
 idf = {w: math.log((n + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
 bm = BM25Okapi([rt.tokenize(f["text"]) for f in fs]) if fs else None
 sim, inv = np.maximum(0.0, embs @ embs.T), {}
 for i, s in enumerate(toks):
  for w in sorted(s, key=idf.get, reverse=True)[:6]:
   if df[w] <= 45: inv.setdefault(w, []).append(i)
 adj = [set() for _ in range(n)]
 for ix in inv.values():
  for a in ix: adj[a].update(b for b in ix if b != a)
 g, pairs = nx.Graph(), []
 g.add_nodes_from(range(n))
 for i in range(n):
  ti = sum(idf[w] for w in toks[i]) + 1e-6
  for j in adj[i]:
   un, sh = sum(idf[w] for w in toks[i] | toks[j]) + 1e-6, sum(idf[w] for w in toks[i] & toks[j])
   if i < j: g.add_edge(i, j, weight=float(0.6 * (sh / un) + 0.4 * sim[i, j]))
   if fs[j]["ts"] > fs[i]["ts"] and fs[j]["timestamp"] != fs[i]["timestamp"] and sim[i, j] >= 0.72 and sh / min(ti, sum(idf[w] for w in toks[j]) + 1e-6) >= 0.58:
    pairs.append((i, j))
 return {"fs": fs, "idf": idf, "toks": toks, "bm": bm, "adj": adj, "g": g, "pairs": pairs}

def run_qcts_abc(ask, it, embs, st, sm, mode):
 fs, q, idf, tk = st["fs"], it["question"], st["idf"], st["toks"]
 n = len(fs)
 bs = np.array(st["bm"].get_scores(rt.tokenize(q)), np.float32) if st["bm"] else np.zeros(n, np.float32)
 bn, ds = bs / (float(np.max(bs)) + 1e-6), np.maximum(0.0, embs @ rt.embed_texts([q])[0])
 rq, r2 = 0.95 * bn + 0.05 * ds, 0.70 * bn + 0.30 * ds
 qa = np.ones(n, np.float32)
 if mode == "agnostic" and n > 1:
  mx = max(max(f["ts"] for f in fs), 1)
  qa = np.array([0.2 + 0.8 * (f["ts"] / mx) for f in fs], np.float32)
 elif mode != "no_shadow":
  for i, j in st["pairs"]:
   if rq[j] >= rq[i] - 0.15: qa[i] = 0.05
 raw8 = {int(i) for i in np.argsort(-rq)[:8]}
 trig = any(i in raw8 and rq[j] >= rq[i] - 0.15 for i, j in st["pairs"])
 c1 = sorted([fs[int(i)] for i in np.argsort(-(rq * qa))[:8]], key=lambda x: x["ts"])
 if mode == "1call" or not trig:
  t1, ok1 = ask(f"Context:\n{w3._fmt(c1)}\n\nQuestion: {q}\nAnswer:", f"s2_{mode}_1", 48, sm)
  return (rt.score_prediction(t1, it) if ok1 else None), int(not ok1), 1, int(trig)
 t1, ok1 = ask(f"Context:\n{w3._fmt(c1)}\n\nQuestion: {q}\nActive fact:", f"s2_{mode}_e1", 40, ABC_EXTRACT_SYS)
 q_tk = {t for t in rt.content_tokens(q) if not t.isdigit()}
 e_tk = ({t for t in rt.content_tokens(t1) if not t.isdigit()} - q_tk) if ok1 else set()
 unsc = mode in ("no_shadow", "agnostic")
 anc = [int(i) for i in np.argsort(-(r2 * qa)) if unsc or qa[int(i)] >= 0.5][:3]
 gq = nx.Graph(); gq.add_nodes_from(range(n))
 for u, v, d in st["g"].edges(data=True): gq.add_edge(u, v, weight=float(d["weight"]) * float(qa[u] * qa[v]))
 try: ppr = nx.pagerank(gq, alpha=0.85, personalization={a: 1.0 / len(anc) for a in anc}, max_iter=100, tol=1e-4)
 except Exception: ppr = {}
 vis, used, cur = set(anc), set(q_tk), list(anc[:2])
 for _ in range(2):
  cs = {}
  for u in cur:
   nt = (tk[u] | e_tk) - used
   for v in st["adj"][u]:
    if v not in vis and (unsc or qa[v] >= 0.5):
     bi = sum(idf[w] for w in nt & tk[v])
     if bi > 0: cs[v] = max(cs.get(v, 0.0), bi + 20.0 * ppr.get(v, 0.0) + 1.5 * float(rq[v]))
  for u in cur: used |= tk[u]
  cur = [k for k, _ in sorted(cs.items(), key=lambda x: -x[1])[:3]]
  for x in cur:
   if len(vis) < 8: vis.add(x)
 for x in np.argsort(-(rq * qa)):
  if len(vis) >= 8: break
  if unsc or qa[int(x)] >= 0.5: vis.add(int(x))
 c2 = sorted([fs[i] for i in vis], key=lambda x: x["ts"])[:8]
 t2, ok2 = ask(f"Context:\n{w3._fmt(c2)}\n\nQuestion: {q}\nAnswer:", f"s2_{mode}_2", 48, sm)
 return (rt.score_prediction(t2, it) if ok2 else None), int(not (ok1 and ok2)), 2, 1

def main():
 assert Path(__file__).stat().st_size < 5950
 assert "call_openrouter" not in build_qcts_graph.__code__.co_names
 cli = argparse.ArgumentParser(); cli.add_argument("--smoke", action="store_true"); cli.add_argument("--model", default=""); ag = cli.parse_args()
 dev = pb.load_mab_cr_dev(2, 2) + pb.load_halumem_dev_v2(1, 1, 1, 1) + pb.load_stale_dev(1)
 items = dev if ag.smoke else (pb.load_mab_cr_balanced_test(60, 40, 60, 40) + pb.load_halumem_test(50, 50, 50, 50) + pb.load_stale_test(40))
 if not ag.smoke: assert len(items) == 560 and not ({x["id"] for x in items} & {x["id"] for x in dev})
 return s2.execute_suite(ROOT, PROBES, MODELS, BASE, QCTS, items, ag.smoke, ag.model, build_qcts_graph, run_qcts_abc)

if __name__ == "__main__": raise SystemExit(main())
