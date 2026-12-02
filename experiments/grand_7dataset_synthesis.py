#!/usr/bin/env python3
"""Grand 7-Dataset Cross-Scale Synthesis Engine (3.6K to 8.84M Documents).

Aggregates verified results across all 7 benchmark datasets spanning 4 orders of
corpus magnitude:
  - Compact/Specialized: NFCorpus (3.6K), SciFact (5.2K), FiQA (57.6K), TREC-COVID (171K)
  - Multimillion Scale:  BEIR NQ (2.68M), BEIR FEVER (5.42M), MS MARCO Passage (8.84M)

Preserves all Phase 7 (4-dataset) `cross_dataset_*` artifacts untouched while producing
new `grand_7dataset_*` tables and figures.

Artifacts Generated:
- results/metrics/grand_7dataset_T1_macro_results.csv
- results/metrics/grand_7dataset_T2_transfer_synthesis.csv
- results/metrics/grand_7dataset_T3_significance_summary.csv
- results/metrics/grand_7dataset_scale_summary.csv
- results/plots/grand_7dataset_Figure_1_ndcg10_compression.png
- results/plots/grand_7dataset_Figure_2_depth_curves.png
- results/plots/grand_7dataset_Figure_3_recall_transfer_scatter.png
- results/plots/grand_7dataset_Figure_4_scale_laws.png
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sys
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

os.environ.setdefault("JAVA_HOME", "/usr/lib/jvm/java-21-openjdk-amd64")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("grand_7dataset_synthesis")

DATASETS = ["nfcorpus", "scifact", "fiqa", "trec-covid", "nq", "fever", "msmarco"]
DATASET_DOCS: Dict[str, int] = {
    "nfcorpus": 3633,
    "scifact": 5183,
    "fiqa": 57638,
    "trec-covid": 171332,
    "nq": 2681468,
    "fever": 5416568,
    "msmarco": 8841823,
}
DATASET_LABELS: Dict[str, str] = {
    "nfcorpus": "NFCorpus (3.6K)",
    "scifact": "SciFact (5.2K)",
    "fiqa": "FiQA (57.6K)",
    "trec-covid": "TREC-COVID (171K)",
    "nq": "BEIR NQ (2.68M)",
    "fever": "BEIR FEVER (5.42M)",
    "msmarco": "MS MARCO (8.84M)",
}
FEEDBACK_CONDS = ["F0", "F1", "F2", "F3", "F4", "F5", "F6"]


def build_macro_results_table(cfg: dict) -> pd.DataFrame:
    """Compute 7-dataset macro-averages across all conditions, retrievers, and metrics."""
    metrics_dir = Path(cfg["paths"]["results"]) / "metrics"
    all_aggs = []

    for ds in DATASETS:
        agg_file = metrics_dir / f"{ds}_aggregate.csv"
        if not agg_file.exists():
            raise FileNotFoundError(f"Missing aggregate file: {agg_file}")
        all_aggs.append(pd.read_csv(agg_file))

    combined = pd.concat(all_aggs, ignore_index=True)
    group_cols = ["retriever", "feedback", "reranked", "depth", "metric"]
    macro_df = combined.groupby(group_cols, as_index=False)["value"].mean()
    macro_df.insert(0, "dataset", "macro_average_7ds")

    out_file = metrics_dir / "grand_7dataset_T1_macro_results.csv"
    macro_df.to_csv(out_file, index=False)
    logger.info("Saved 7-dataset macro results to %s", out_file)
    return macro_df


def build_transfer_synthesis_table(cfg: dict) -> pd.DataFrame:
    """Combine T2 Recall-to-nDCG transfer and oracle ceiling tables across all 7 datasets."""
    metrics_dir = Path(cfg["paths"]["results"]) / "metrics"
    t2_frames = []

    for ds in DATASETS:
        t2_file = metrics_dir / f"{ds}_T2_recall_ndcg_transfer.csv"
        if t2_file.exists():
            t2_frames.append(pd.read_csv(t2_file))

    combined_t2 = pd.concat(t2_frames, ignore_index=True)
    out_file = metrics_dir / "grand_7dataset_T2_transfer_synthesis.csv"
    combined_t2.to_csv(out_file, index=False)
    logger.info("Saved 7-dataset transfer synthesis to %s", out_file)
    return combined_t2


def build_significance_summary_table(cfg: dict) -> pd.DataFrame:
    """Combine planned hypothesis testing tables across all 7 datasets."""
    sig_dir = Path(cfg["paths"]["results"]) / "significance"
    sig_frames = []

    for ds in DATASETS:
        sig_file = sig_dir / f"{ds}_planned.csv"
        if sig_file.exists():
            sig_frames.append(pd.read_csv(sig_file))

    combined_sig = pd.concat(sig_frames, ignore_index=True)
    out_file = Path(cfg["paths"]["results"]) / "metrics" / "grand_7dataset_T3_significance_summary.csv"
    combined_sig.to_csv(out_file, index=False)
    logger.info("Saved 7-dataset significance summary to %s", out_file)
    return combined_sig


def build_scale_summary_table(cfg: dict) -> pd.DataFrame:
    """Build per-dataset corpus scale, spread compression, and survival summary (BM25)."""
    metrics_dir = Path(cfg["paths"]["results"]) / "metrics"
    rows = []

    for ds in DATASETS:
        df = pd.read_csv(metrics_dir / f"{ds}_aggregate.csv")
        fs = df[(df["retriever"] == "bm25") & (df["reranked"] == False) & (df["metric"] == "nDCG@10")].set_index("feedback")["value"]
        d20 = df[(df["retriever"] == "bm25") & (df["reranked"] == True) & (df["depth"] == 20) & (df["metric"] == "nDCG@10")].set_index("feedback")["value"]
        d50 = df[(df["retriever"] == "bm25") & (df["reranked"] == True) & (df["depth"] == 50) & (df["metric"] == "nDCG@10")].set_index("feedback")["value"]
        d100 = df[(df["retriever"] == "bm25") & (df["reranked"] == True) & (df["depth"] == 100) & (df["metric"] == "nDCG@10")].set_index("feedback")["value"]
        r100 = df[(df["retriever"] == "bm25") & (df["reranked"] == False) & (df["metric"] == "R@100")].set_index("feedback")["value"]

        fs_vals = [float(fs[c]) for c in FEEDBACK_CONDS]
        rr_vals = [float(d100[c]) for c in FEEDBACK_CONDS]
        fs_spread = max(fs_vals) - min(fs_vals)
        rr_spread = max(rr_vals) - min(rr_vals)
        compression_pct = (1.0 - (rr_spread / max(1e-9, fs_spread))) * 100.0

        best_fs_cond = fs.idxmax()
        best_rr_cond = d100.idxmax()
        depth_means = {20: float(d20[best_rr_cond]), 50: float(d50[best_rr_cond]), 100: float(d100[best_rr_cond])}
        best_depth = max(depth_means, key=depth_means.get)

        rows.append({
            "dataset": ds,
            "num_docs": DATASET_DOCS[ds],
            "log10_docs": round(np.log10(DATASET_DOCS[ds]), 3),
            "fs_F0_nDCG10": round(float(fs["F0"]), 4),
            "fs_best_cond": best_fs_cond,
            "fs_best_nDCG10": round(float(fs[best_fs_cond]), 4),
            "rr100_F0_nDCG10": round(float(d100["F0"]), 4),
            "rr100_best_cond": best_rr_cond,
            "rr100_best_nDCG10": round(float(d100[best_rr_cond]), 4),
            "survival_delta_nDCG10": round(float(d100[best_rr_cond] - d100["F0"]), 4),
            "R100_F0": round(float(r100["F0"]), 4),
            "R100_best_rr_cond": round(float(r100[best_rr_cond]), 4),
            "fs_spread": round(fs_spread, 4),
            "rr100_spread": round(rr_spread, 4),
            "compression_pct": round(compression_pct, 2),
            "optimal_depth_for_best_cond": best_depth,
        })

    scale_df = pd.DataFrame(rows)
    out_file = metrics_dir / "grand_7dataset_scale_summary.csv"
    scale_df.to_csv(out_file, index=False)
    logger.info("Saved 7-dataset scale summary to %s", out_file)
    return scale_df


def generate_grand_plots(cfg: dict, macro_df: pd.DataFrame, t2_df: pd.DataFrame, scale_df: pd.DataFrame):
    """Generate 4 high-resolution publication plots across all 7 datasets."""
    plots_dir = Path(cfg["paths"]["results"]) / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir = Path(cfg["paths"]["results"]) / "metrics"

    # -------------------------------------------------------------
    # Figure 1: Spread Compression across all 7 datasets + Macro (2x4 Grid)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(20, 9.5), sharey=False)
    axes = axes.flatten()

    panels = DATASETS + ["macro_average_7ds"]
    for idx, panel_key in enumerate(panels):
        ax = axes[idx]
        if panel_key == "macro_average_7ds":
            df = macro_df
            title_prefix = "7-DATASET MACRO AVG"
        else:
            df = pd.read_csv(metrics_dir / f"{panel_key}_aggregate.csv")
            title_prefix = DATASET_LABELS[panel_key]

        fs_df = df[(df["retriever"] == "bm25") & (df["reranked"] == False) & (df["metric"] == "nDCG@10")].set_index("feedback")["value"]
        rr_df = df[(df["retriever"] == "bm25") & (df["reranked"] == True) & (df["depth"] == 100) & (df["metric"] == "nDCG@10")].set_index("feedback")["value"]

        x = np.arange(len(FEEDBACK_CONDS))
        width = 0.36
        fs_vals = [float(fs_df.get(c, 0.0)) for c in FEEDBACK_CONDS]
        rr_vals = [float(rr_df.get(c, 0.0)) for c in FEEDBACK_CONDS]

        fs_spread = max(fs_vals) - min(fs_vals)
        rr_spread = max(rr_vals) - min(rr_vals)
        compression = (1.0 - (rr_spread / max(1e-9, fs_spread))) * 100.0

        ax.bar(x - width / 2, fs_vals, width, label="First-Stage (BM25)", color="#2b5c8f", alpha=0.92)
        ax.bar(x + width / 2, rr_vals, width, label="Reranked (Depth 100)", color="#d95f02", alpha=0.92)
        ax.set_title(f"{title_prefix}\nSpread: {fs_spread:.3f} → {rr_spread:.3f} ({compression:.1f}% comp.)", fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(FEEDBACK_CONDS, fontsize=9)
        ax.set_ylabel("nDCG@10", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    plt.suptitle("Grand 7-Dataset Synthesis (3.6K → 8.84M Docs): Method Spread Compression (BM25)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig1_path = plots_dir / "grand_7dataset_Figure_1_ndcg10_compression.png"
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    logger.info("Saved %s", fig1_path)

    # -------------------------------------------------------------
    # Figure 2: Depth Curves (F0 vs F3 vs F4 vs F5) across 7 Datasets + Macro
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 4, figsize=(20, 9), sharey=False)
    axes = axes.flatten()
    depth_labels = ["No RR", "Depth 20", "Depth 50", "Depth 100"]

    for idx, panel_key in enumerate(panels):
        ax = axes[idx]
        if panel_key == "macro_average_7ds":
            df = macro_df
            title_prefix = "7-DATASET MACRO AVG"
        else:
            df = pd.read_csv(metrics_dir / f"{panel_key}_aggregate.csv")
            title_prefix = DATASET_LABELS[panel_key]

        for cond, col, marker in [("F0", "#333333", "o"), ("F3", "#1f77b4", "s"), ("F4", "#d95f02", "^"), ("F5", "#2ca02c", "D")]:
            vals = []
            d0 = df[(df["retriever"] == "bm25") & (df["feedback"] == cond) & (df["reranked"] == False) & (df["metric"] == "nDCG@10")]
            vals.append(float(d0["value"].values[0]) if not d0.empty else 0.0)
            for d in [20, 50, 100]:
                dr = df[(df["retriever"] == "bm25") & (df["feedback"] == cond) & (df["reranked"] == True) & (df["depth"] == d) & (df["metric"] == "nDCG@10")]
                vals.append(float(dr["value"].values[0]) if not dr.empty else 0.0)
            ax.plot(range(4), vals, label=cond, marker=marker, color=col, linewidth=2)

        ax.set_title(title_prefix, fontsize=10.5, fontweight="bold")
        ax.set_xticks(range(4))
        ax.set_xticklabels(depth_labels, fontsize=8.5)
        ax.set_ylabel("nDCG@10", fontsize=9)
        ax.grid(True, linestyle="--", alpha=0.45)
        if idx == 0:
            ax.legend(fontsize=8.5)

    plt.suptitle("Impact of Neural Reranking Candidate Depth Across All 7 Domains & Scales", fontsize=14, fontweight="bold")
    plt.tight_layout()
    fig2_path = plots_dir / "grand_7dataset_Figure_2_depth_curves.png"
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    logger.info("Saved %s", fig2_path)

    # -------------------------------------------------------------
    # Figure 3: Recall@100 vs. Reranked nDCG@10 Scatter (All 7 Datasets)
    # -------------------------------------------------------------
    plt.figure(figsize=(10.5, 7))
    markers = {
        "nfcorpus": "s",
        "scifact": "o",
        "fiqa": "^",
        "trec-covid": "D",
        "nq": "P",
        "fever": "*",
        "msmarco": "X",
    }
    colors = {
        "F0": "#666666", "F1": "#1f77b4", "F2": "#7fb3d5",
        "F3": "#ff7f0e", "F4": "#2ca02c", "F5": "#82e0aa", "F6": "#d62728"
    }

    for _, row in t2_df[t2_df["retriever"] == "bm25"].iterrows():
        ds = row["dataset"]
        cond = row["feedback"]
        plt.scatter(
            row["first_stage_R@100"], row["reranked_nDCG@10"],
            marker=markers.get(ds, "o"),
            color=colors.get(cond, "#333333"),
            s=130 if ds == "fever" else 95,
            alpha=0.88,
            edgecolors="k",
            linewidth=0.5,
        )

    ds_handles = [plt.Line2D([0], [0], marker=m, color="w", markerfacecolor="#555555", markersize=9, label=DATASET_LABELS[d]) for d, m in markers.items()]
    cond_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markersize=9, label=cond) for cond, c in colors.items()]

    leg1 = plt.legend(handles=ds_handles, title="Dataset (Corpus Scale)", loc="lower right", framealpha=0.92, fontsize=8.5)
    plt.gca().add_artist(leg1)
    plt.legend(handles=cond_handles, title="Feedback Strategy", loc="upper left", framealpha=0.92, fontsize=8.5)

    plt.title("Candidate Coverage (Recall@100) vs. Reranked nDCG@10 Across 7 Datasets (BM25)", fontsize=12.5, fontweight="bold")
    plt.xlabel("First-Stage Candidate Recall@100", fontsize=11)
    plt.ylabel("Reranked nDCG@10 (Depth 100)", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.45)
    plt.tight_layout()
    fig3_path = plots_dir / "grand_7dataset_Figure_3_recall_transfer_scatter.png"
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    logger.info("Saved %s", fig3_path)

    # -------------------------------------------------------------
    # Figure 4: Corpus Scale Laws (Log Corpus Size vs Compression % & Survival Gain)
    # -------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    x_log = scale_df["log10_docs"].values
    short_names = ["NFCorpus\n(3.6K)", "SciFact\n(5.2K)", "FiQA\n(57.6K)", "COVID\n(171K)", "NQ\n(2.68M)", "FEVER\n(5.42M)", "MS MARCO\n(8.84M)"]

    # Left panel: Method Spread Compression (%) across Corpus Scale
    ax1.plot(x_log, scale_df["compression_pct"], marker="o", color="#2b5c8f", linewidth=2.2, markersize=8)
    left_offsets = [(0, -22), (10, 8), (0, 10), (0, -20), (0, -22), (0, 8), (-8, 10)]
    for i, txt in enumerate(short_names):
        ax1.annotate(txt, (x_log[i], scale_df["compression_pct"].iloc[i]), xytext=left_offsets[i],
                     textcoords="offset points", ha="center", fontsize=8)
    ax1.set_title("Neural Spread Compression (%) vs. Corpus Scale", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel(r"Corpus Scale ($\log_{10}$ Documents)", fontsize=10.5)
    ax1.set_ylabel("Method Spread Compression (%)", fontsize=10.5)
    ax1.set_ylim(15, 102)
    ax1.grid(True, linestyle="--", alpha=0.45)

    # Right panel: Post-Reranking Survival Gain (Best Hybrid Feedback vs F0) vs Classical F1
    metrics_dir = Path(cfg["paths"]["results"]) / "metrics"
    deltas_f1, deltas_f4, deltas_f5 = [], [], []
    for ds in DATASETS:
        df = pd.read_csv(metrics_dir / f"{ds}_aggregate.csv")
        d100 = df[(df["retriever"] == "bm25") & (df["reranked"] == True) & (df["depth"] == 100) & (df["metric"] == "nDCG@10")].set_index("feedback")["value"]
        deltas_f1.append(float(d100["F1"] - d100["F0"]))
        deltas_f4.append(float(d100["F4"] - d100["F0"]))
        deltas_f5.append(float(d100["F5"] - d100["F0"]))

    ax2.axhline(0.0, color="#333333", linestyle="-", linewidth=1)
    ax2.plot(x_log, deltas_f1, marker="v", linestyle="--", color="#1f77b4", linewidth=1.8, label="F1 (Classical Rocchio) vs F0")
    ax2.plot(x_log, deltas_f4, marker="^", color="#d95f02", linewidth=2.2, label="F4 (HyDE + Rocchio) vs F0")
    ax2.plot(x_log, deltas_f5, marker="D", color="#2ca02c", linewidth=2.0, label="F5 (HyDE + RM3) vs F0")
    right_offsets = [(-4, 10), (14, -14), (0, -14), (0, -16), (-12, 6), (12, 6), (-18, 8)]
    for i, txt in enumerate(short_names):
        ax2.annotate(txt.replace("\n", " "), (x_log[i], deltas_f4[i]), xytext=right_offsets[i],
                     textcoords="offset points", ha="center", fontsize=7.5, color="#b34700")
    ax2.set_title("Post-Reranking Feedback Survival ($\Delta$nDCG@10 vs F0)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel(r"Corpus Scale ($\log_{10}$ Documents)", fontsize=10.5)
    ax2.set_ylabel("Reranked Depth-100 $\Delta$nDCG@10", fontsize=10.5)
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.suptitle("Scaling Laws of Feedback Survival Across 4 Orders of Magnitude (3.6K → 8.84M Docs)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    fig4_path = plots_dir / "grand_7dataset_Figure_4_scale_laws.png"
    plt.savefig(fig4_path, dpi=300)
    plt.close()
    logger.info("Saved %s", fig4_path)


def main():
    with open("configs/experiment_config.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    logger.info("=================================================================")
    logger.info(" EXECUTING GRAND 7-DATASET SYNTHESIS (3.6K TO 8.84M DOCUMENTS)")
    logger.info("=================================================================")

    macro_df = build_macro_results_table(cfg)
    t2_df = build_transfer_synthesis_table(cfg)
    build_significance_summary_table(cfg)
    scale_df = build_scale_summary_table(cfg)
    generate_grand_plots(cfg, macro_df, t2_df, scale_df)

    print("\n" + "=" * 95)
    print(" 7-DATASET SCALE SUMMARY (BM25)")
    print("=" * 95)
    print(scale_df.to_string(index=False))

    print("\n" + "=" * 95)
    print(" 7-DATASET MACRO-AVERAGE RESULTS (nDCG@10 Across All 7 Datasets)")
    print("=" * 95)
    for stage_label, reranked_flag in [("First-Stage (No Rerank)", False), ("Reranked Depth 100", True)]:
        sub = macro_df[(macro_df["metric"] == "nDCG@10") & (macro_df["reranked"] == reranked_flag)]
        if reranked_flag:
            sub = sub[sub["depth"] == 100]
        p = sub.pivot(index="retriever", columns="feedback", values="value")[FEEDBACK_CONDS]
        print(f"\n--- {stage_label} ---")
        print(p.round(4))


if __name__ == "__main__":
    main()
