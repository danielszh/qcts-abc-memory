# QCTS-ABC: Query-Conditioned Temporal Supersession and Adaptive Bridge Chaining

Official reference implementation and evaluation artifacts for:

> **Zero-Write-LLM Read-Time Conductance for Stateful Agent Memory: Query-Conditioned Temporal Supersession and Adaptive Bridge Chaining**  
> Daniel Shen (2026)

## Overview

`QCTS-ABC` is a zero-write-LLM, read-time memory retrieval and reasoning mechanism for mutable, multi-hop episodic agent memory. Instead of invoking an LLM during memory ingestion (which incurs linear write-time token costs and irreversible destructive tombstoning), `QCTS-ABC` maintains a lossless CPU-side salient-token index (`df <= 45`) and resolves state supersession dynamically at read time via:

1. **Query-Conditioned Temporal Supersession (QCTS):** Asymmetric IDF-weighted conductance attenuation (`gamma = 0.05`) that suppresses superseded facts when the query-relevant newer state is present, while preserving co-existing additive facts and preventing stale-branch diffusion.
2. **Adaptive Bridge Chaining (ABC):** Frontier-triggered two-call bridge extraction (`mean 1.35 LLM calls/turn` across `N = 560` test queries) with hard active-node filtering (`alpha_q(v) >= 0.5`).

## Repository Structure

- `src/qcts_abc/`: Standalone implementation of the QCTS graph builder, read-time conductance retriever, ABC controller, deterministic scorer, and baseline comparators.
- `scripts/`: Reproducible evaluation scripts for:
  - `run_stage2_shootout.py`: 4-family (`Llama-3.1-8B`, `Mistral-Small-3.2-24B`, `Gemma-3-27B`, `Qwen3-32B`) `N = 560` test suite (`MAB_CR_Test`, `HaluMem_Medium_Test`, `STALE_Test`).
  - `run_zero_write_sota.py`: Track-1 zero-write-LLM SOTA baselines (`HYBRID_RRF_CHRONO`, `BGE_RERANKER_V2_M3`, `G3RAG_DIFFUSION`, `GC_MEM_INFERENCE`, `IRCOT_2CALL`).
  - `run_write_time_comparators.py`: Track-2 write-time LLM head-to-head (`MEM0_WRITE_LLM`, `SIMPLEMEM_WRITE_LLM`, `ACTIONRAG_FULL_LLM`, `BGE_RERANKER_V2_M3`, `QCTS_ABC`).
  - `run_cpu_sweeps.py`: Warm-cache `6k/32k/64k` latency scaling and 7-constant 1D sensitivity sweeps.
  - `build_figures.py`: Vector PDF figure & `.tsv` data table generator.
- `results/`: Scrubbed JSON summary artifacts backing all manuscript tables and figures.

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export OPENROUTER_API_KEY="your-key-here"
```

## License

MIT License. See [LICENSE](LICENSE).
