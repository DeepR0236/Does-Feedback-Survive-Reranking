# Does Feedback Survive Reranking?

**Classical (Rocchio, RM3) versus LLM-Generated (HyDE) Query Feedback in Retrieve-then-Rerank Search**

**Course:** IT550 Information Retrieval · Dhirubhai Ambani University (DAU / DA-IICT)  
**Author:** Deep Raval (Student ID: `202303058`)  
**Full Research Report:** [report/FINAL_REPORT.md](report/FINAL_REPORT.md)

---

## Overview

Modern production search pipelines use a two-stage **retrieve-then-rerank** architecture: a fast first-stage lexical retriever (`BM25` or `QLD`) fetches top-$k$ candidate documents ($k \in \{20, 50, 100\}$), followed by a neural cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) that scores candidates against the **original user query**.

This project investigates whether classical pseudo-relevance feedback (**Rocchio**, **RM3**) and generative LLM feedback (**HyDE** via `qwen2.5:3b-instruct`, plus hybrid combinations) **survive neural reranking** across **7 benchmark datasets** spanning 4 orders of corpus scale (`3,633` to `8,841,823` documents; **~17.2M total indexed documents**).

---

## Key Findings (392 Experimental Configurations)

1. **Feedback Survives Reranking (RQ1):** Across all 7 datasets, macro-average `nDCG@10` improves from **0.5476** (BM25 baseline $F_0$ reranked at Depth 100) to **0.5639** for **HyDE + Rocchio ($F_4$)** and **0.5637** for **HyDE + RM3 ($F_5$)**. On **BEIR NQ (2.68M docs)**, $F_4$ lifts reranked `nDCG@10` from **0.5061** to **0.5683** ($+0.0623$, Holm-Bonferroni $p = 0.0011$).
2. **Scale-Dependent Spread Compression (RQ2):** Neural reranking compresses first-stage feedback spread by **68.7%** on macro average (`0.0765 -> 0.0239`), but compression drops sharply at million scale — from **86.2%** (`SciFact`) and **81.4%** (`NFCorpus`) down to **49.9%** (`NQ`) and **30.1%** (`MS MARCO`). At web scale, cross-encoders cannot recover from weak first-stage candidate pools.
3. **The Candidate Depth Paradox & 5x Compute Savings (RQ4):** Compact corpora (`SciFact`, `NFCorpus`) and high-precision verification with $F_4$ (`FEVER`) peak at **Depth 20**, whereas large/diffuse corpora (`FiQA`, `TREC-COVID`, `NQ`, `MS MARCO`) require **Depth 100**. Across 7 datasets, shallow reranking with LLM feedback (**$F_4$ Depth 20 = 0.5513**) beats deep baseline reranking (**$F_0$ Depth 100 = 0.5476**) at **1/5th** the cross-encoder scoring cost.
4. **Universal Topic Drift Repair (RQ5):** Because the cross-encoder scores candidates strictly against the uncorrupted original query, reranking repairs **100.0% (61/61)** of drifted `HyDE + RM3 ($F_5$)` queries and **94%–100%** of drifted `Rocchio` queries on 6 of 7 benchmarks.

---

## Experimental Matrix

### Benchmark Datasets (4 Orders of Corpus Scale)

| Dataset | Domain | Documents | Queries Evaluated |
| :--- | :--- | :---: | :---: |
| **NFCorpus** | Consumer Medical & Nutrition IR | 3,633 | 323 |
| **SciFact** | Scientific Claim Verification | 5,183 | 300 |
| **FiQA** | Financial QA & Opinion | 57,638 | 200 (sampled) |
| **TREC-COVID** | Pandemic Biomedical Literature | 171,332 | 50 |
| **BEIR NQ** | Wikipedia Web Search QA | 2,681,468 | 200 (sampled) |
| **BEIR FEVER** | Wikipedia Fact Verification | 5,416,568 | 200 (sampled) |
| **MS MARCO v1** | Bing Web Passage Ranking | 8,841,823 | 200 (dev sampled) |

### Evaluated Conditions

* **First-Stage Retrievers (2):** BM25 ($k_1 = 0.9, b = 0.4$), Query Likelihood with Dirichlet smoothing ($\mu = 1000$).
* **Feedback Conditions (7):**
  * `F0`: Raw query baseline
  * `F1`: Classical Rocchio ($\alpha=1.0, \beta=0.75$, top 8 corpus docs)
  * `F2`: Classical RM3 ($\lambda=0.5$, top 8 corpus docs; softmax $T=1.0$ for QLD)
  * `F3`: Generative HyDE Centroid ($N=4$ passages from `qwen2.5:3b-instruct`)
  * `F4`: HyDE + Rocchio
  * `F5`: HyDE + RM3
  * `F6`: Naive query + HyDE concatenation
* **Reranking Depths (3):** $k \in \{20, 50, 100\}$ using `cross-encoder/ms-marco-MiniLM-L-6-v2` (373,814 cached pairs in `cache/rerank_scores.sqlite`).

---

## Repository Structure

```text
├── configs/
│   └── experiment_config.yaml      # Hyperparameters, dataset indexes, feedback & reranker config
├── data/                           # Sampled query splits, qrels, and local lookup sets
├── expansions/
│   ├── hyde/                       # Cached Qwen2.5-3B HyDE passages (.jsonl + .meta.json)
│   └── expanded_queries/           # Saved expanded query terms across conditions
├── src/
│   ├── data_loader.py              # Pyserini index/text loaders & query/qrel readers
│   ├── retriever.py                # BM25 and QLD top-1000 TREC run executor
│   ├── feedback.py                 # Rocchio, RM3, HyDE centroid, and BooleanQuery builders
│   ├── hyde_generator.py           # Deterministic Ollama LLM passage generator
│   ├── reranker.py                 # Cross-encoder reranker with SQLite cache & depth pruning
│   ├── evaluator.py                # ir_measures evaluation engine (12 metrics)
│   └── statistics.py               # Paired permutation (B=10k), Wilcoxon, bootstrap CI, Holm-Bonferroni
├── experiments/
│   ├── baseline.py                 # Execute F0 raw query retrieval
│   ├── feedback_comparison.py      # Execute F1-F6 classical and generative feedback runs
│   ├── reranking.py                # Execute cross-encoder reranking at depths 20, 50, 100
│   ├── ablations.py                # Per-dataset statistical tests, tables T1-T5, figures 1-4
│   ├── cross_dataset_synthesis.py  # Original 4-dataset BEIR synthesis
│   └── grand_7dataset_synthesis.py # Full 7-dataset cross-scale synthesis (3.6K to 8.84M docs)
├── results/
│   ├── metrics/                    # Per-dataset & 7-dataset CSV result tables
│   ├── plots/                      # Publication-grade figures (per-dataset & grand synthesis)
│   └── significance/               # Planned hypothesis test CSVs per dataset
├── report/
│   └── FINAL_REPORT.md             # Complete research paper & empirical analysis
├── tests/                          # Acceptance & invariant test suite (A1-A10)
├── env.sh                          # Environment variables (JAVA_HOME, PYSERINI_CACHE, HF_HOME)
└── requirements.txt                # Python dependencies
```

---

## Reproducibility & Running

### 1. Environment Setup
```bash
source env.sh
source .venv/bin/activate
```

### 2. Run Full Verification Suite
```bash
# Acceptance tests verifying environment, index access, feedback math, reranking invariants, and cache determinism
python tests/test_a1.py
python tests/test_a7_a8.py
python tests/test_a9_a10.py
```

### 3. Re-generate Synthesis Tables & Figures from Results
```bash
python experiments/grand_7dataset_synthesis.py
```
