"""Build 6 publication-grade vector PDF + PNG figures (+ .tsv data tables) for v3 KBS manuscript.

Zero generative AI (ADR-11); all data-driven plots backed by stage2_3family_results.json,
v3_zero_write_sota_results.json, v3_write_time_comparators_results.json,
cpu_sensitivity_and_scaling_results.json, and v3_cpu_sweeps_results.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

CAMP = Path(__file__).resolve().parents[1]
PROBES = CAMP / "probes"
FIG_DIR = CAMP / "manuscript" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

S2 = json.loads((PROBES / "stage2_3family_results.json").read_text(encoding="utf-8"))
T1 = json.loads((PROBES / "v3_zero_write_sota_results.json").read_text(encoding="utf-8"))
T2 = json.loads((PROBES / "v4_track2_faithful_results.json").read_text(encoding="utf-8"))
CPU_OLD = json.loads((PROBES / "cpu_sensitivity_and_scaling_results.json").read_text(encoding="utf-8"))
CPU_V3 = json.loads((PROBES / "v3_cpu_sweeps_results.json").read_text(encoding="utf-8"))
CPU_V4 = json.loads((PROBES / "v4_adaptive_scaling_results.json").read_text(encoding="utf-8"))

MODELS = [
    ("meta-llama/llama-3.1-8b-instruct", "Llama-3.1-8B"),
    ("mistralai/mistral-small-3.2-24b-instruct", "Mistral-24B"),
    ("google/gemma-3-27b-it", "Gemma-3-27B"),
    ("qwen/qwen3-32b", "Qwen3-32B"),
]

MODELS_24B = [
    ("mistralai/mistral-small-3.2-24b-instruct", "Mistral-24B"),
    ("google/gemma-3-27b-it", "Gemma-3-27B"),
    ("qwen/qwen3-32b", "Qwen3-32B"),
]

MODELS_T2_4 = MODELS_24B + [
    ("meta-llama/llama-3.3-70b-instruct", "Llama-3.3-70B"),
]

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREEN = "#009E73"
C_PURPLE = "#CC79A7"
C_SKY = "#56B4E9"
C_AMBER = "#E69F00"
C_GRAY = "#6E7781"
C_DARK = "#24292F"


def _save(fig, stem: str) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[FIG] {pdf_p} (+ .png)")


def _box(ax, x, y, w, h, title, body="", fc="#F6F8FA", ec="#57606A", lw=1.0, title_color=C_DARK, fontsize=7.6):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", fontsize=fontsize - 0.8, color=C_DARK, linespacing=1.2)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)


def _get_t1_or_s2(mk: str, aid: str, key: str = "em"):
    if aid in S2["models"][mk]:
        return S2["models"][mk][aid][key]
    return T1["models"][mk][aid][key]


def _get_t1_or_s2_bench(mk: str, aid: str, bench: str):
    if aid in S2["models"][mk]:
        return S2["models"][mk][aid]["by_bench"][bench]
    return T1["models"][mk][aid]["by_bench"][bench]


def build_fig1():
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.1), gridspec_kw={"width_ratios": [1.0, 1.0, 1.25]})
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    ax = axes[0]
    ax.set_title("(a) Write-Time Tombstoning\n(RAW-TOMB / LWW)", fontweight="bold", color=C_ORANGE, pad=6)
    _box(ax, 0.05, 0.78, 0.90, 0.16, "Additive Episodic Turns (t=10, t=20)",
         "f1: User likes sushi (cos sim=0.78)\nf2: User likes Thai food", fc="#FFF8F3", ec=C_ORANGE)
    ax.annotate("", xy=(0.50, 0.57), xytext=(0.50, 0.76), arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.4))
    _box(ax, 0.08, 0.41, 0.84, 0.15, "Cosine Tombstone Gate (cos ≥ 0.76)",
         "Deletes f1 at write time without IDF check", fc="#FFE8DF", ec=C_ORANGE)
    ax.annotate("", xy=(0.50, 0.24), xytext=(0.50, 0.39), arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.4))
    _box(ax, 0.05, 0.05, 0.90, 0.18, "FAILURE: Additive Fact Collapse",
         "56.15% Basic-Fact False Shadowing (Dev)\n-41.7 pp recall drop on co-existing prefs", fc="#FFD6CC", ec="#B33A00", title_color="#992200")

    ax = axes[1]
    ax.set_title("(b) Unpruned Graph Diffusion\n(ActionRAG-PPR / G3RAG)", fontweight="bold", color=C_AMBER, pad=6)
    _box(ax, 0.05, 0.78, 0.90, 0.16, "Query q: Spouse birthplace of\nOur Mutual Friend author?",
         "Matches superseded node (t=10) directly", fc="#FFFDF5", ec=C_AMBER)
    ax.annotate("", xy=(0.50, 0.57), xytext=(0.50, 0.76), arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.4))
    _box(ax, 0.06, 0.40, 0.88, 0.16, "Stale Branch High-Conductance Walk",
         "Dickens (t=10, α=1.0) → Catherine → UK\nOut-competes Darwin (t=100) → Emma → Maer", fc="#FFF3CD", ec=C_AMBER)
    ax.annotate("", xy=(0.50, 0.24), xytext=(0.50, 0.38), arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.4))
    _box(ax, 0.05, 0.05, 0.90, 0.18, "FAILURE: Stale Multi-Hop Drift",
         "Multi-hop accuracy capped at 1%–9%\n(no frontier bridge or stale edge damping)", fc="#FCE5B6", ec="#996300", title_color="#7A4F00")

    ax = axes[2]
    ax.set_title("(c) QCTS-ABC (Ours, 0 Write LLM Calls)", fontweight="bold", color=C_BLUE, pad=6)
    _box(ax, 0.04, 0.78, 0.92, 0.16, "Lossless CPU Salient-Token Graph (df ≤ 45)",
         "94.1% fewer edges at 64k; retains ALL facts\nAsymmetric IDF overlap + cos ≥ 0.72 → P_sup", fc="#F0F7FF", ec=C_BLUE)
    ax.annotate("", xy=(0.50, 0.57), xytext=(0.50, 0.76), arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.4))
    _box(ax, 0.04, 0.40, 0.92, 0.16, "Query-Conditioned Conductance α_i(q)",
         "Dickens [t=10] damped: α=0.05 → edge ×0.0025\nDarwin [t=100] & additive prefs: α=1.00", fc="#E1F0FF", ec=C_BLUE)
    ax.annotate("", xy=(0.50, 0.24), xytext=(0.50, 0.38), arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.4))
    _box(ax, 0.04, 0.05, 0.92, 0.18, "Frontier-Triggered ABC (1.35 calls/turn)",
         "τ_ABC(q)=1 → Extract Darwin → PPR + Beam\nRecover Emma Wedgwood → Maer (+13.5 to +28.5 pp)", fc="#E6F7F0", ec=C_GREEN, title_color="#005A40")

    fig.tight_layout(w_pad=1.0)
    _save(fig, "fig1_architecture_schematic")


def build_fig2():
    arms = [
        ("IDEA_814_QCTSABC", "QCTS_ABC", "QCTS-ABC (Ours)", C_BLUE),
        ("GC_MEM_INFERENCE", "GC_MEM_INFERENCE", "GC-Mem-Inf*", C_SKY),
        ("BGE_RERANKER_V2_M3", "BGE_RERANKER_V2_M3", "BGE-Reranker-v2-m3", C_GREEN),
        ("HYBRID_RRF_CHRONO", "HYBRID_RRF_CHRONO", "Hybrid-RRF-Chrono", C_PURPLE),
        ("G3RAG_DIFFUSION", "G3RAG_DIFFUSION", "G3RAG-Diff*", C_AMBER),
        ("ACTIONRAG_PPR", "ACTIONRAG_PPR", "ActionRAG-PPR*", C_GRAY),
        ("IRCOT_2CALL", "IRCOT_2CALL", "IRCoT-2Call", C_ORANGE),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
    x = np.arange(len(MODELS))
    w = 0.115
    tsv_rows = ["panel\tmodel\tarm\tvalue"]

    ax = axes[0]
    for k, (aid, clean_aid, lbl, col) in enumerate(arms):
        vals = [_get_t1_or_s2(mk, aid, "em") for mk, _ in MODELS]
        for (_, mname), v in zip(MODELS, vals):
            tsv_rows.append(f"overall_560\t{mname}\t{clean_aid}\t{v:.4f}")
        ax.bar(x + (k - 3.0) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in MODELS])
    ax.set_ylim(0.30, 0.70)
    ax.set_ylabel("Exact-Match / Accuracy (N=560)")
    ax.set_title("(a) Overall Untouched Test Accuracy (N=560)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=2, frameon=False, loc="upper left", fontsize=7.0)

    ax = axes[1]
    mab_arms = [
        ("IDEA_814_QCTSABC", "QCTS_ABC", "QCTS-ABC (Ours)", C_BLUE),
        ("GC_MEM_INFERENCE", "GC_MEM_INFERENCE", "GC-Mem-Inf*", C_SKY),
        ("BGE_RERANKER_V2_M3", "BGE_RERANKER_V2_M3", "BGE-Reranker-v2-m3", C_GREEN),
        ("NAIVE_LWW", "NAIVE_LWW", "Naive-LWW", C_PURPLE),
        ("G3RAG_DIFFUSION", "G3RAG_DIFFUSION", "G3RAG-Diff*", C_AMBER),
    ]
    w2 = 0.15
    for k, (aid, clean_aid, lbl, col) in enumerate(mab_arms):
        vals = [_get_t1_or_s2_bench(mk, aid, "MAB_CR_Test") for mk, _ in MODELS]
        for (_, mname), v in zip(MODELS, vals):
            tsv_rows.append(f"mab_cr_200\t{mname}\t{clean_aid}\t{v:.4f}")
        bars = ax.bar(x + (k - 2.0) * w2, vals, width=w2, label=lbl, color=col, edgecolor="white", linewidth=0.4)
        if clean_aid == "QCTS_ABC":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in MODELS])
    ax.set_ylim(0.15, 0.74)
    ax.set_ylabel("MAB_CR_Test Accuracy (N=200)")
    ax.set_title("(b) Mutable Conflict Resolution (MAB_CR_Test, N=200)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=2, frameon=False, loc="upper left", fontsize=7.0)

    fig.tight_layout()
    _save(fig, "fig2_4family_test_shootout")
    (FIG_DIR / "fig2_4family_test_shootout.tsv").write_text("\n".join(tsv_rows) + "\n", encoding="utf-8")


def build_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    x = np.arange(len(MODELS))
    w = 0.15
    tsv_rows = ["panel\tmodel\tarm\tvalue"]

    fac_arms = [
        ("IDEA_814_QCTSABC", "QCTS_ABC", "Full QCTS-ABC", C_BLUE),
        ("QCTS_1CALL_ONLY", "QCTS_1CALL_ONLY", "1-Call Only (no ABC)", C_SKY),
        ("QCTS_NO_SHADOW", "QCTS_NO_SHADOW", "No Shadow (alpha=1)", C_ORANGE),
        ("QCTS_AGNOSTIC_DECAY", "QCTS_AGNOSTIC_DECAY", "Agnostic Decay", C_AMBER),
        ("QCTS_SHUFFLED_TS", "QCTS_SHUFFLED_TS", "Shuffled TS (CF)", C_PURPLE),
    ]
    ax = axes[0]
    for k, (aid, clean_aid, lbl, col) in enumerate(fac_arms):
        vals = [S2["models"][mk][aid]["by_bench"]["MAB_CR_Test"] for mk, _ in MODELS]
        for (_, mname), v in zip(MODELS, vals):
            tsv_rows.append(f"mab_factorial\t{mname}\t{clean_aid}\t{v:.4f}")
        ax.bar(x + (k - 2.0) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in MODELS])
    ax.set_ylim(0.15, 0.72)
    ax.set_ylabel("MAB_CR_Test Accuracy (N=200)")
    ax.set_title("(a) 2x2 Factorial & Shuffled-TS Counterfactual", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=2, frameon=False, loc="upper left")

    ax = axes[1]
    sv_arms = [
        ("IDEA_814_QCTSABC", "QCTS_ABC", "QCTS-ABC", C_BLUE),
        ("BM25_CHRONO", "BM25_CHRONO", "BM25-Chrono", C_GRAY),
        ("QCTS_AGNOSTIC_DECAY", "QCTS_AGNOSTIC_DECAY", "Agnostic Decay", C_ORANGE),
    ]
    w2 = 0.25
    for k, (aid, clean_aid, lbl, col) in enumerate(sv_arms):
        vals = [S2["models"][mk][aid]["stale_valid"] for mk, _ in MODELS]
        for (_, mname), v in zip(MODELS, vals):
            tsv_rows.append(f"stale_still_valid\t{mname}\t{clean_aid}\t{v:.4f}")
        bars = ax.bar(x + (k - 1.0) * w2, vals, width=w2, label=lbl, color=col, edgecolor="white", linewidth=0.4)
        dy = 0.026 if k == 1 else 0.010
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + dy, f"{v*100:.1f}%", ha="center", va="bottom", fontsize=6.4)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in MODELS])
    ax.set_ylim(0.15, 0.93)
    ax.set_ylabel("STALE STILL_VALID Retention (N=80)")
    ax.set_title("(b) Non-Conflicting Memory Retention (STALE STILL_VALID)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    _save(fig, "fig3_factorial_and_counterfactuals")
    (FIG_DIR / "fig3_factorial_and_counterfactuals.tsv").write_text("\n".join(tsv_rows) + "\n", encoding="utf-8")


def build_fig4():
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.2))
    tsv_rows = ["panel\tmodel\tarm\tem\ttotal_cost_usd"]
    # (arm_id, label, color, marker, (dx_pt, dy_pt), ha)
    wt_arms_7 = [
        ("QCTS_ABC", "QCTS-ABC", C_BLUE, "o", (7, 3), "left"),
        ("BGE_RERANKER_V2_M3", "BGE-Reranker-v2-m3", C_GREEN, "^", (7, -3), "left"),
        ("MEM0_CAUSAL", "Mem0-Causal*", C_ORANGE, "s", (0, 8), "center"),
        ("HIPPORAG2_PPR", "HippoRAG 2", "#1B9E77", "P", (7, 6), "left"),
        ("MEMORAI_DWPR", "MemORAI-DWPR*", "#8B4513", "D", (7, -3), "left"),
        ("ACTIONRAG_DIFFUSION", "ActionRAG-Diff*", C_AMBER, "<", (7, -11), "left"),
        ("SIMPLEMEM_OFFICIAL", "SimpleMem", C_PURPLE, "v", (-6, 8), "right"),
    ]

    # Panel (a): 3-Model (24B-32B) Mean Accuracy vs Single-Pass End-to-End Cost (USD for N=174)
    ax = axes[0]
    for aid, lbl, col, mk, (dx, dy), ha in wt_arms_7:
        mean_em = float(np.mean([T2["models"][m][aid]["overall_em"] for m, _ in MODELS_24B]))
        mean_cost = float(np.mean([T2["models"][m][aid]["total_cost_usd"] for m, _ in MODELS_24B]))
        tsv_rows.append(f"pareto_mean\tALL_24B_32B\t{aid}\t{mean_em:.4f}\t{mean_cost:.4f}")
        ax.scatter(mean_cost, mean_em, c=col, marker=mk, s=86, label=lbl, zorder=4, edgecolors="white", linewidth=0.6)
        ax.annotate(
            lbl,
            (mean_cost, mean_em),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.1,
            color=col,
            fontweight="bold" if aid == "QCTS_ABC" else "normal",
        )
    ax.set_xlim(0.0, 0.112)
    ax.set_ylim(0.22, 0.68)
    ax.set_xlabel("3-Model (24B–32B) Mean Single-Pass API Cost (USD, N=174)")
    ax.set_ylabel("3-Model Mean Accuracy (EM, N=174)")
    ax.set_title("(a) Track-2 Accuracy vs. Write+Read Cost Pareto", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel (b): Per-Model Head-to-Head Bars across 24B-70B (N=174)
    ax = axes[1]
    wt_arms_6 = [
        ("QCTS_ABC", "QCTS-ABC", C_BLUE),
        ("BGE_RERANKER_V2_M3", "BGE-Reranker-v2-m3", C_GREEN),
        ("HIPPORAG2_PPR", "HippoRAG 2", "#1B9E77"),
        ("MEMORAI_DWPR", "MemORAI-DWPR*", "#8B4513"),
        ("ACTIONRAG_DIFFUSION", "ActionRAG-Diff*", C_AMBER),
        ("SIMPLEMEM_OFFICIAL", "SimpleMem", C_PURPLE),
    ]
    x = np.arange(len(MODELS_T2_4))
    w = 0.132
    for k, (aid, lbl, col) in enumerate(wt_arms_6):
        vals = [T2["models"][mk][aid]["overall_em"] for mk, _ in MODELS_T2_4]
        costs = [T2["models"][mk][aid]["total_cost_usd"] for mk, _ in MODELS_T2_4]
        for (_, mname), v, c in zip(MODELS_T2_4, vals, costs):
            tsv_rows.append(f"per_model\t{mname}\t{aid}\t{v:.4f}\t{c:.4f}")
        bars = ax.bar(x + (k - 2.5) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.4)
        if aid == "QCTS_ABC":
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.011, f"{v:.3f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=C_BLUE)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in MODELS_T2_4])
    ax.set_ylim(0.15, 0.76)
    ax.set_ylabel("Track-2 Accuracy (N=174: MAB_6k + HaluMem_u4)")
    ax.set_title("(b) Official & Equation-Faithful Head-to-Head (24B–70B)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(ncol=2, frameon=False, loc="upper right", fontsize=6.6)

    fig.tight_layout()
    _save(fig, "fig4_write_time_pareto")
    (FIG_DIR / "fig4_write_time_pareto.tsv").write_text("\n".join(tsv_rows) + "\n", encoding="utf-8")


def build_fig5():
    grid = CPU_OLD["grid_2d_tau_cos_x_tau_ovl"]
    tcos = sorted({r["tau_cos"] for r in grid})
    tovl = sorted({r["tau_ovl"] for r in grid})
    mat_fsr = np.zeros((len(tcos), len(tovl)))
    mat_rec = np.zeros((len(tcos), len(tovl)))
    tsv_rows = ["panel\ttau_cos\ttau_ovl\tmab_all_rec8\tfsr_basic_pct"]
    for r in grid:
        i = tcos.index(r["tau_cos"])
        j = tovl.index(r["tau_ovl"])
        mat_fsr[i, j] = r["fsr_basic_pct"]
        mat_rec[i, j] = r["mab_all_recall8"]
        tsv_rows.append(f"grid2d\t{r['tau_cos']:.2f}\t{r['tau_ovl']:.2f}\t{r['mab_all_recall8']:.4f}\t{r['fsr_basic_pct']:.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))

    ax = axes[0]
    im = ax.imshow(mat_fsr, cmap="Blues", vmin=0.0, vmax=3.2, aspect="auto")
    ax.set_xticks(range(len(tovl)))
    ax.set_xticklabels([f"{v:.2f}" for v in tovl])
    ax.set_yticks(range(len(tcos)))
    ax.set_yticklabels([f"{v:.2f}" for v in tcos])
    ax.set_xlabel(r"Asymmetric IDF Overlap Threshold $\tau_{\mathrm{ovl}}$")
    ax.set_ylabel(r"Cosine Similarity Threshold $\tau_{\cos}$")
    ax.set_title("(a) Dev Sensitivity: False-Shadowing % (Recall@8 SH=1.00)", fontweight="bold")
    for i in range(len(tcos)):
        for j in range(len(tovl)):
            col_txt = "white" if mat_fsr[i, j] > 1.8 else C_DARK
            star = "*" if (abs(tcos[i] - 0.72) < 1e-6 and abs(tovl[j] - 0.58) < 1e-6) else ""
            ax.text(j, i, f"{mat_fsr[i,j]:.2f}%{star}\n({mat_rec[i,j]:.2f})",
                    ha="center", va="center", fontsize=7.0, color=col_txt, fontweight="bold" if star else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Basic-Fact False Shadowing (%)")

    ax = axes[1]
    sc_fixed = [r for r in CPU_V4["rows"] if r["policy"] == "fixed_45"]
    sc_adapt_256 = [r for r in CPU_V4["rows"] if r["scale"] == "256k" and r["policy"] == "adaptive_1pct"][0]
    xs = np.arange(len(sc_fixed))
    h1_mean = [r["h1_mean_ms"] for r in sc_fixed]
    h2_p50 = [r["h2_p50_ms"] for r in sc_fixed]
    h2_mean = [r["h2_mean_ms"] for r in sc_fixed]
    h2_p95 = [r["h2_p95_ms"] for r in sc_fixed]
    red = [r["edge_reduction_pct"] for r in sc_fixed]
    for r in CPU_V4["rows"]:
        tsv_rows.append(f"warm_scaling_{r['policy']}\t{r['scale']}\t{r['n_facts']}\t{r['h1_mean_ms']}\t{r['h2_mean_ms']}")

    ax.plot(xs, h1_mean, marker="o", lw=2.0, color=C_BLUE, label="Hop-1 QCTS Mean (df≤45)")
    ax.plot(xs, h2_p50, marker="s", linestyle=":", lw=1.5, color=C_SKY, label="Hop-2 p50 (df≤45)")
    ax.plot(xs, h2_mean, marker="s", lw=2.0, color=C_GREEN, label="Hop-2 Mean (df≤45)")
    ax.fill_between(xs, h2_p50, h2_p95, color=C_GREEN, alpha=0.14, label="Hop-2 p50–p95 (df≤45)")
    ax.scatter([xs[-1]], [sc_adapt_256["h2_mean_ms"]], marker="*", s=110, color=C_PURPLE, zorder=6,
               label=f"256k Hop-2 Adaptive (df≤{sc_adapt_256['tau_df']})")
    ax.annotate(f"{sc_adapt_256['h2_mean_ms']/1000:.2f}s (4.4x)", (xs[-1], sc_adapt_256["h2_mean_ms"]),
                textcoords="offset points", xytext=(-10, 6), ha="right", fontsize=6.9, color=C_PURPLE, fontweight="bold")

    for x0, y1, y2 in zip(xs, h1_mean, h2_mean):
        ax.annotate(f"{y1:.1f}ms", (x0, y1), textcoords="offset points", xytext=(0, -11), ha="center", fontsize=6.8, color=C_BLUE)
        lbl2 = f"{y2:.1f}ms" if y2 < 1000 else f"{y2/1000:.2f}s"
        ax.annotate(lbl2, (x0, y2), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=6.8, color=C_GREEN)

    ax.set_yscale("log")
    ax.set_ylim(8, 16000)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(xs, red, marker="^", linestyle="--", lw=1.6, color=C_ORANGE, label="Edge Reduction (%)")
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Graph Edge Reduction via df ≤ 45 (%)", color=C_ORANGE)
    ax2.tick_params(axis="y", colors=C_ORANGE)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"{r['scale']}\n({r['n_facts']:,})" for r in sc_fixed])
    ax.set_ylabel("Warm-Cache CPU Latency (ms/query, log)")
    ax.set_title("(b) Warm-Cache Latency & Edge Sparsity (6k → 256k)", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, loc="upper left", fontsize=6.4)

    fig.tight_layout()
    _save(fig, "fig5_sensitivity_and_scaling")
    (FIG_DIR / "fig5_sensitivity_and_scaling.tsv").write_text("\n".join(tsv_rows) + "\n", encoding="utf-8")


def build_fig6():
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1))
    tsv_rows = ["panel\tarm\tx\ty"]

    ax = axes[0]
    # (id, clean_id, label, color, marker, size, (dx_pt, dy_pt), ha)
    all_arms = [
        ("IDEA_814_QCTSABC", "QCTS_ABC", "QCTS-ABC (1.35 calls)", C_BLUE, "o", 90, (-8, -15), "right"),
        ("QCTS_1CALL_ONLY", "QCTS_1CALL_ONLY", "1-Call Only (1.00)", C_SKY, "^", 62, (0, -14), "center"),
        ("GC_MEM_INFERENCE", "GC_MEM_INFERENCE", "GC-Mem-Inf* (1.00)", C_GREEN, "s", 60, (8, 5), "left"),
        ("HYBRID_RRF_CHRONO", "HYBRID_RRF_CHRONO", "Hybrid-RRF-Chrono (1.00)", C_PURPLE, "P", 60, (-7, -14), "center"),
        ("BGE_RERANKER_V2_M3", "BGE_RERANKER_V2_M3", "BGE-Reranker-v2-m3 (1.00)", C_AMBER, "D", 60, (7, 5), "left"),
        ("IRCOT_2CALL", "IRCOT_2CALL", "IRCoT-2Call (1.10)", "#CC79A7", "*", 80, (-6, 7), "center"),
        ("G3RAG_DIFFUSION", "G3RAG_DIFFUSION", "G3RAG-Diff* (1.00)", "#8B4513", "<", 55, (7, -11), "left"),
        ("ACTIONRAG_PPR", "ACTIONRAG_PPR", "ActionRAG-PPR* (1.00)", C_GRAY, "v", 60, (6, 6), "left"),
        ("NAIVE_LWW", "NAIVE_LWW", "Naive-LWW (1.00)", C_ORANGE, "X", 60, (7, -4), "left"),
    ]
    for aid, clean_aid, lbl, col, mk, sz, (ox, oy), ha in all_arms:
        mx = float(np.mean([_get_t1_or_s2_bench(m, aid, "MAB_CR_Test") for m, _ in MODELS]))
        my = float(np.mean([_get_t1_or_s2_bench(m, aid, "HaluMem_Medium_Test") for m, _ in MODELS]))
        tsv_rows.append(f"pareto\t{clean_aid}\t{mx:.4f}\t{my:.4f}")
        ax.scatter(mx, my, c=col, marker=mk, s=sz, label=lbl, zorder=4, edgecolors="white", linewidth=0.5)
        ax.annotate(
            lbl.split(" (")[0],
            (mx, my),
            textcoords="offset points",
            xytext=(ox, oy),
            ha=ha,
            fontsize=6.8,
            color=col,
            fontweight="bold" if clean_aid == "QCTS_ABC" else "normal",
            arrowprops={"arrowstyle": "-", "color": col, "lw": 0.5, "alpha": 0.6},
        )

    ax.set_xlim(0.245, 0.580)
    ax.set_ylim(0.515, 0.630)
    ax.set_xlabel("4-Family Mean MAB_CR_Test Accuracy (N=200)")
    ax.set_ylabel("4-Family Mean HaluMem-Medium Accuracy (N=200)")
    ax.set_title("(a) Cross-Benchmark Pareto Frontier (4-Family Mean)", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)

    ax = axes[1]
    x = np.arange(len(MODELS))
    w = 0.24
    st_arms = [
        ("DENSE_BGE", "DENSE_BGE", "Dense-BGE (STALE)", C_GREEN),
        ("IDEA_814_QCTSABC", "QCTS_ABC", "QCTS-ABC (STALE)", C_BLUE),
        ("BM25_CHRONO", "BM25_CHRONO", "BM25-Chrono (STALE)", C_GRAY),
    ]
    for k, (aid, clean_aid, lbl, col) in enumerate(st_arms):
        vals = [S2["models"][mk][aid]["by_bench"]["STALE_Test"] for mk, _ in MODELS]
        for (_, mname), v in zip(MODELS, vals):
            tsv_rows.append(f"stale_boundary\t{mname}_{clean_aid}\t{k}\t{v:.4f}")
        bars = ax.bar(x + (k - 1.0) * w, vals, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.4)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in MODELS])
    ax.set_ylim(0.40, 0.72)
    ax.set_ylabel("STALE_Test Accuracy (N=160)")
    ax.set_title("(b) Honest Boundary: Zero-Overlap Commonsense Conflicts", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    _save(fig, "fig6_pareto_and_failure_boundary")
    (FIG_DIR / "fig6_pareto_and_failure_boundary.tsv").write_text("\n".join(tsv_rows) + "\n", encoding="utf-8")


def main():
    # Clean old fig5_pareto* if present before regenerating fig1..fig6
    for old in FIG_DIR.glob("fig5_pareto_and_failure_boundary.*"):
        old.unlink()
    build_fig1()
    build_fig2()
    build_fig3()
    build_fig4()
    build_fig5()
    build_fig6()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
