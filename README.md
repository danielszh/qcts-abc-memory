# Query-Conditioned Conductance Shadowing and Frontier-Triggered Active-Bridge Consolidation for Stateful Agent Memory

Official reference implementation and evaluation artifacts for:

> **Query-Conditioned Conductance Shadowing and Frontier-Triggered Active-Bridge Consolidation for Stateful Agent Memory**  
> Daniel Shen (2026)

## Overview

`QCTS-ABC` is a training-free, zero-write-LLM retrieval architecture for mutable, multi-hop episodic agent memory. Instead of invoking an LLM at ingestion time (which incurs high write-time token costs and destructive tombstoning), `QCTS-ABC` maintains a lossless CPU salient-token graph (`df <= 45`, or scale-adaptive `max(45, ceil(0.01*n))`) and resolves state supersession dynamically at read time via:

1. **Query-Conditioned Conductance Shadowing (QCTS):** Asymmetric IDF-weighted conductance damping (`alpha_i(q) in {0.05, 1.0}`) that suppresses superseded facts when a query-relevant newer update exists, while preserving co-existing additive facts and attenuating stale multi-hop paths quadratically (`gamma^2 = 0.0025`).
2. **Frontier-Triggered Active-Bridge Consolidation (ABC):** A two-call active-bridge loop triggered only when a damped node enters the raw top-8 frontier (`1.35` mean calls/turn across `N = 560` test queries), with hard active-node filtering (`alpha_v(q) >= 0.5`).

## Summary of `v4` Benchmarks & Fidelity Taxonomy

- **Track 1 (`N = 560`, 4 open-weight families 8B–32B):** Outperforms all 11 zero-write-LLM external baselines across 4/4 families (`+13.5` to `+27.0 pp` on `MAB_CR_Test`, `p_Holm <= 2.5e-5`), including prompt-parity `IRCOT_2CALL` (`1.10` calls/turn), `BGE-Reranker-v2-m3`, `GC-Mem-Inf*`, and `G3RAG-Diff*`.
- **Track 2 (`N = 174`, 4 open-weight families 24B–70B incl. `Llama-3.3-70B-Instruct`):** Outperforms official-protocol ports (`SIMPLEMEM_OFFICIAL`, `HIPPORAG2_PPR`) and equation-faithful re-implementations (`ACTIONRAG_DIFFUSION*`, `MEMORAI_DWPR*`, `MEM0_CAUSAL*`) plus `BGE-Reranker-v2-m3` by `+8.05` to `+35.63 pp` (`p_Holm <= 0.0385`, `2,000`-resample paired bootstrap) at `4.4x–11.3x` lower single-pass API cost.
- **CPU Scaling (`6k -> 256k` tokens, up to `18,332` facts):** Hub pruning (`df <= 45`) reduces graph edges by `94.1%` at `64k` (`37.68 ms` Hop-1 / `321.01 ms` Hop-2) and `98.6%` at `256k` (`129.12 ms` Hop-1 / `1.50 s` Hop-2), matching adaptive `tau_df(n) = 184` Recall@8 while running Hop-2 `4.4x` faster.

## Repository Structure

- `src/qcts_abc/`: Standalone implementation of the QCTS graph builder, read-time conductance retriever, ABC controller, deterministic scorer, and baseline comparators.
- `scripts/`: Reproducible evaluation scripts:
  - `run_stage2_shootout.py`: 4-family (`8B–32B`) `N = 560` Track-1 evaluation (`MAB_CR_Test`, `HaluMem_Medium_Test`, `STALE_Test`).
  - `run_zero_write_sota.py` & `run_v4_ircot_parity.py`: Track-1 zero-write-LLM SOTA baselines + prompt-parity `IRCOT_2CALL`.
  - `run_v4_faithful_comparators_and_70b.py`: Track-2 (`N = 174`, `24B–70B`) official/equation-faithful write-time comparators + `Llama-3.3-70B-Instruct` generalization.
  - `run_v4_adaptive_scaling.py` & `run_cpu_sweeps.py`: Warm-cache `6k -> 256k` CPU latency scaling (fixed `df <= 45` vs. adaptive `tau_df(n)`) and 7-constant 1D sensitivity sweeps.
  - `build_manuscript_figures.py`: Vector PDF figure & `.tsv` data table generator.
- `results/`: JSON summary artifacts backing all manuscript tables and figures (`v4_*`, `v3_*`, `stage2_*`).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY="your-key-here"
```

## License

MIT License. See [LICENSE](LICENSE).
