"""OpenRouter API client with 3x retry, Wallet Guard, and CPU embedding cache."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

from core.db import ResearchDB
from qcts_abc.retrieval import embed_texts

CAMPAIGN_ID = "008_stateful_kg_agent_memory_sci_q1"
API_URL = "https://openrouter.ai/api/v1/chat/completions"
_DB_LOCK = threading.Lock()


def get_cached_fact_embs(facts: list[dict[str, Any]], cache_dir: Path) -> np.ndarray:
    if not facts:
        return np.zeros((0, 384), dtype=np.float32)
    key = hashlib.sha256("\n".join(f["text"] for f in facts).encode("utf-8")).hexdigest()[:16]
    p = cache_dir / f"emb_{key}_{len(facts)}.npy"
    if p.exists():
        return np.load(p)
    cache_dir.mkdir(parents=True, exist_ok=True)
    embs = embed_texts([f["text"] for f in facts])
    np.save(p, embs)
    return embs


def cache_all_item_embs(items: list[dict[str, Any]], cache_dir: Path) -> dict[str, np.ndarray]:
    """Embed shared prefixes (e.g., HaluMem users, MAB-CR contexts) ONCE and slice per item."""
    by_user: dict[str, list[dict[str, Any]]] = {}
    out: dict[str, np.ndarray] = {}
    for it in items:
        uid = it.get("user_id") or it.get("cluster_id") if str(it.get("benchmark", "")).startswith("MAB_CR") else it.get("user_id")
        if uid:
            by_user.setdefault(str(uid), []).append(it)
        else:
            out[it["id"]] = get_cached_fact_embs(it["facts"], cache_dir)
    for uid, grp in by_user.items():
        longest = max(grp, key=lambda x: len(x["facts"]))
        full_embs = get_cached_fact_embs(longest["facts"], cache_dir)
        for it in grp:
            out[it["id"]] = full_embs[:len(it["facts"])]
    return out


def call_openrouter(
    db: ResearchDB,
    model: str,
    prompt: str,
    role: str,
    max_tokens: int = 32,
    want_logprobs: bool = False,
    sys_msg: str = "Answer concisely based ONLY on the provided context. For Yes/No questions, start with Yes or No. If unsupported, output exactly: Unknown.",
) -> tuple[str, bool, dict[str, float]]:
    with _DB_LOCK:
        camp = db.get_campaign(CAMPAIGN_ID)
        if camp and db.get_campaign_spend(CAMPAIGN_ID) >= float(camp["budget_cap_usd"]):
            raise RuntimeError("Wallet Guard cap reached!")
    key = os.environ.get("OPENROUTER_API_KEY", "")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": max_tokens,
    }
    if want_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = 10
        payload["provider"] = {"require_parameters": True}
    if "qwen3" in model:
        payload["reasoning"] = {"enabled": False}
    req = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/qcts-abc-memory",
            "X-Title": "qcts-abc-memory",
        },
    )
    data: dict[str, Any] | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=35) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as e:
            print(f"[WARN openrouter {model} {role} att={attempt}] {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            if attempt == 2:
                return "", False, {}
            time.sleep(1.5 * (attempt + 1))
    if data is None:
        return "", False, {}
    usage = data.get("usage") or {}
    pt, ct = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
    cost = float(usage.get("cost") or (pt * 0.10 + ct * 0.30) / 1_000_000.0)
    with _DB_LOCK:
        db.record_cost(CAMPAIGN_ID, role, model, model.split("/")[0], pt, ct, 0, cost)
    ch = data["choices"][0]
    txt = (ch["message"].get("content") or "").strip()
    lp_map: dict[str, float] = {}
    clp = (ch.get("logprobs") or {}).get("content") or []
    if clp:
        for it in (clp[0].get("top_logprobs") or []):
            lp_map[str(it.get("token", "")).strip().lower()] = float(it.get("logprob", -99.0))
    return txt, bool(txt or lp_map), lp_map


def paired_bootstrap_ci(a: list[float], b: list[float], seed: int = 42, n_boot: int = 500) -> list[float]:
    if not a or len(a) != len(b):
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    diff = np.array(a) - np.array(b)
    means = [float(np.mean(diff[rng.integers(0, len(diff), size=len(diff))])) for _ in range(n_boot)]
    return [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]
