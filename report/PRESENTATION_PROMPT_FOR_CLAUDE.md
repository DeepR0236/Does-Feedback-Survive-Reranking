# Master Prompt & Guide for Claude: Generating Project Presentation Slides

> **How to use this file:**  
> Copy and paste the entire prompt below directly into Claude (Claude 3.5 Sonnet / Claude Opus). It contains the complete technical context, empirical numbers, theoretical explanations, and slide design guidelines needed to generate a publication-grade, conference-style presentation deck (PPTX / Marp / Slide Deck).

***

```markdown
# Prompt for Claude: Generate Academic Presentation Deck

## Role & Goal
You are an expert scientific presentation designer and Senior Information Retrieval (IR) researcher. I need you to create a high-impact, conference-quality presentation slide deck for my final Information Retrieval course project (IT550 Information Retrieval, Dhirubhai Ambani University / DA-IICT).

The presentation must be rigorous, visually structured, data-driven, and designed for an audience of professors, teaching assistants, and fellow graduate researchers.

---

## 1. Project Metadata & Context
* **Project Title:** Does Feedback Survive Reranking? Classical (Rocchio, RM3) versus LLM-Generated (HyDE) Query Feedback in Retrieve-then-Rerank Search
* **Course:** IT550 Information Retrieval (DAU / DA-IICT)
* **Author:** Deep Raval (Student ID: 202303058)
* **Supervisor / Context:** Academic evaluation following recent SIGIR 2026 and ECIR 2026 research
* **GitHub Repository:** https://github.com/DeepR0236/Does-Feedback-Survive-Reranking

---

## 2. Theoretical Background & The Research Gap
1. **The Vocabulary Mismatch Problem:** Short user queries often miss terms in relevant documents (e.g., query *"heart attack signs"* vs. document *"myocardial infarction clinical symptoms"*).
2. **Pseudo-Relevance Feedback (PRF):**
   * *Classical PRF:* Uses top retrieved corpus documents (Rocchio 1971, RM3 Lavrenko & Croft 2001). Risk: severe **topic drift** if top documents are non-relevant.
   * *Generative LLM PRF:* Uses zero-shot LLM passages (HyDE, Gao et al. 2023). Generates rich vocabulary but risks hallucination.
   * *Hybrid PRF:* Combines HyDE passages with classical selection models (Jedidi & Lin, SIGIR 2026).
3. **The Modern Production Pipeline:** Production search uses a two-stage **retrieve-then-rerank** architecture:
   * First Stage: Fast sparse retrieval (BM25 or Query Likelihood with Dirichlet smoothing) fetches candidate pool of size $k \in \{20, 50, 100\}$.
   * Second Stage: Computationally heavy pretrained neural cross-encoder (`ms-marco-MiniLM-L-6-v2`) jointly attends to query and document.
4. **The Critical Research Gap:**
   * Recent studies (Jedidi & Lin SIGIR '26, Bigdeli et al. SIGIR '26) benchmarked feedback and LLM expansions **exclusively on single-stage lexical retrieval without a neural reranker**.
   * **Open Question:** Once a neural cross-encoder re-ranks the candidates against the original query, does the first-stage feedback method still matter? Do recall gains survive reranking, or does the cross-encoder render feedback redundant?

---

## 3. The 5 Research Questions (RQs)
* **RQ1 (Survival):** Do first-stage recall gains from query feedback survive neural reranking?
* **RQ2 (Compression):** Do effectiveness differences between feedback methods vanish (compress) after reranking?
* **RQ3 (Retrieval Paradigm):** Does Query Likelihood (Dirichlet) behave differently from BM25 under feedback and reranking?
* **RQ4 (Depth Trade-off / Candidate Depth Paradox):** Can shallow reranking with LLM feedback match or outperform deep reranking with baseline retrieval?
* **RQ5 (Topic Drift Repair):** When first-stage feedback drifts off-topic, can the downstream neural cross-encoder repair the ranking?

---

## 4. Controlled Experimental Design Matrix
* **Datasets (4 BEIR benchmarks):**
  1. *SciFact* (5,183 docs, 300 queries) — Scientific claims, high precision.
  2. *NFCorpus* (3,633 docs, 323 queries) — Medical/dietary consumer queries.
  3. *FiQA* (57,638 docs, 200 sampled queries) — Financial question answering, noisy web text.
  4. *TREC-COVID* (171,332 docs, 50 queries) — Pandemic literature, broad intent, rich qrels.
* **Retrievers (2):** BM25 ($k_1=0.9, b=0.4$) and Query Likelihood with Dirichlet smoothing ($\mu=1000$).
* **Feedback Strategies (7 Conditions):**
  * $F_0$: Baseline (No feedback, original query)
  * $F_1$: Classical Rocchio ($\alpha=1.0, \beta=0.75$, top 8 real docs, 128 terms)
  * $F_2$: Classical RM3 ($\lambda=0.5$, top 8 real docs, 128 terms; softmax temperature $\tau=1.0$ for QLD)
  * $F_3$: Generative HyDE Centroid (equal unweighted average of query + $N=4$ passages)
  * $F_4$: Generative HyDE + Rocchio (Rocchio applied to $N=4$ passages)
  * $F_5$: Generative HyDE + RM3 (RM3 applied to $N=4$ passages)
  * $F_6$: Naive Concatenation ($N=4$ passages joined as raw plain text with query)
* **Candidate Reranking Depths (3):** Top $k \in \{20, 50, 100\}$.
* **Reranker:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (evaluates candidate docs against the *original user query only*).
* **Scale:** $4 \text{ datasets} \times 2 \text{ retrievers} \times 7 \text{ conditions} = 56$ first-stage runs $+$ $56 \times 3 \text{ depths} = 168$ reranked runs = **224 total evaluated runs**.
* **Statistical Rigor:** Paired two-sided randomized permutation tests ($B=10,000$), paired Wilcoxon signed-rank tests, 95% bootstrap confidence intervals, and Holm-Bonferroni correction.
* **Acceptance Tests:** All 10 pre-registered tests (A1–A10) passed 100% (including determinism with 0 line mismatches from SQLite cache).

---

## 5. Key Empirical Data & Exact Numbers to Include

### A. Primary Performance (Cross-Dataset Macro Averages)
* **First-Stage BM25:**
  * Baseline $F_0$: nDCG@10 = $0.4644$, Recall@100 = $0.4638$
  * Rocchio $F_1$: nDCG@10 = $0.4424$ (suffers drift on FiQA/SciFact)
  * RM3 $F_2$: nDCG@10 = $0.4584$
  * HyDE Centroid $F_3$: nDCG@10 = $0.4869$
  * HyDE+RM3 $F_5$: nDCG@10 = **$0.5055$** (+0.0411 gain, +8.8%), Recall@100 = **$0.4967$**
* **Post-Reranking Depth 100 (BM25):**
  * Baseline $F_0$ Reranked: nDCG@10 = $0.5430$
  * HyDE Centroid $F_3$ Reranked: nDCG@10 = $0.5519$ (+0.0089)
  * HyDE+RM3 $F_5$ Reranked: nDCG@10 = **$0.5531$** (+0.0101)
* **Post-Reranking Depth 100 (QLD):**
  * Baseline $F_0$ Reranked: nDCG@10 = $0.5473$
  * HyDE+RM3 $F_5$ Reranked: nDCG@10 = **$0.5588$** (+0.0115)

### B. Core Finding 1: 76.2% Method Spread Compression (RQ2)
* First-stage macro method spread: $0.5055 - 0.4424 = \mathbf{0.0609}$.
* Post-reranking (depth 100) macro spread: $0.5531 - 0.5386 = \mathbf{0.0145}$.
* **Compression Rate:** **$76.2\%$ compression!** The neural cross-encoder acts as an effectiveness equalizer, shrinking differences between sparse feedback methods while preserving the relative superiority of hybrid PRF.

### C. Core Finding 2: The Candidate Depth Paradox (RQ4)
* **Compact / Concise Corpora (SciFact, NFCorpus):**
  * SciFact BM25 $F_0$: Depth 20 = **$0.7180$** vs. Depth 100 = **$0.6870$** ($\Delta = -0.0310$).
  * NFCorpus BM25 $F_0$: Depth 20 = **$0.3686$** vs. Depth 100 = **$0.3514$** ($\Delta = -0.0172$).
  * *Reason:* In compact corpora, expanding candidate depth introduces **lexical distractors** that mislead the cross-encoder into false positives. **Depth 20 is optimal!**
* **Large / Diffuse Corpora (TREC-COVID, FiQA):**
  * COVID BM25 $F_0$: Depth 20 = $0.7548$ vs. Depth 100 = **$0.7732$** ($\Delta = +0.0184$).
  * FiQA BM25 $F_0$: Depth 20 = $0.3698$ vs. Depth 100 = **$0.3890$** ($\Delta = +0.0192$).
  * *Reason:* Relevant documents are scattered deeper down the first-stage list; deep candidate pools are strictly required.

### D. Core Finding 3: Neural Cross-Encoders Repair Topic Drift (RQ5)
* On FiQA (noisy financial QA), classical Rocchio ($F_1$) suffers catastrophic first-stage drift: nDCG@10 drops from $0.2622$ ($F_0$) to **$0.2273$** ($F_1$).
* When reranked at depth 100, FiQA $F_1$ skyrockets to **$0.3740$** (+0.1467 recovery).
* Across datasets, cross-encoders repair between **$73.7\%$ and $100\%$** of drifted queries because the neural model scores candidates against the **original user query**, completely ignoring the drifted expansion string!

### E. Core Finding 4: Hybrid HyDE + RM3 ($F_5$) Dominance
* Standalone Rocchio/RM3 suffers from corpus noise.
* Standalone HyDE ($F_3$) occasionally hallucinates ungrounded entities.
* **HyDE+RM3 ($F_5$)** is the undisputed macro champion across all 4 datasets: RM3's formal relevance model bounds hallucination risk while incorporating rich LLM terminology.

---

## 6. Slide Deck Outline (Target: 12–14 Slides)

Please structure the presentation deck following this logical narrative:

* **Slide 1: Title Slide**
  * Project Title, Subtitle, Author, Course, University, GitHub repository link.
* **Slide 2: Motivation & Problem Statement**
  * Vocabulary mismatch in search; illustrative example ("heart attack signs" vs "myocardial infarction").
  * Traditional solution (PRF) vs Modern two-stage search (Retrieve-then-Rerank).
* **Slide 3: The Research Gap & Core Questions (RQ1–RQ5)**
  * The literature gap (SIGIR '26 tested feedback without rerankers).
  * The central question: *Does feedback survive reranking?*
* **Slide 4: Experimental Matrix & Methodology**
  * Visual architecture diagram (Query $\to$ Feedback $\to$ First-stage $\to$ Candidate Pool $\to$ Cross-Encoder $\to$ Evaluation).
  * The 7 feedback conditions ($F_0$ to $F_6$), 2 retrievers (BM25, QLD), 3 depths (20, 50, 100), 4 BEIR datasets.
* **Slide 5: Rigorous IR Engineering & Invariants**
  * Invariant A8 (candidate set preservation), SQLite score caching (180k pairs), determinism (Test A9: 0 line mismatches), local GPU setup (RTX 4050, Qwen2.5-3b-instruct).
* **Slide 6: RQ1 Main Results: Does Feedback Survive Reranking?**
  * Macro average results table (First-Stage vs Reranked nDCG@10 & Recall@100).
  * Direct answer: **YES**, feedback gains survive ($0.5430 \to 0.5531$), with statistically significant improvements on NFCorpus and TREC-COVID.
* **Slide 7: RQ2: The Equalizer Effect (76.2% Spread Compression)**
  * Before vs After spread comparison ($0.0609 \to 0.0145$).
  * Why cross-attention compresses method differences.
* **Slide 8: RQ4: The Candidate Depth Paradox (Domain Divergence)**
  * Compact corpora (SciFact, NFCorpus) where Depth 20 beats Depth 100 vs Diffuse corpora (COVID, FiQA) where Depth 100 dominates.
  * The distractor passage problem and neural false positives.
* **Slide 9: Classical vs Generative PRF: The Hybrid Advantage**
  * Comparison of $F_1/F_2$ (Real docs) vs $F_3$ (HyDE Centroid) vs $F_5$ (HyDE+RM3).
  * Why HyDE+RM3 is the macro champion (combining LLM expressiveness with formal RM3 smoothing).
* **Slide 10: RQ5: Topic Drift & The Neural Repair Mechanism**
  * Definition of drift; FiQA case study ($0.2273 \to 0.3740$).
  * The architectural reason rerankers repair drift (evaluating against original query).
* **Slide 11: Statistical Significance & Experimental Validation**
  * Non-parametric permutation tests ($B=10,000$), Wilcoxon tests, bootstrap CIs, and Holm-Bonferroni correction.
  * Win/Loss/Tie distributions.
* **Slide 12: Production Guidelines & Compute Trade-Offs**
  * Actionable decision tree for search architects: when to use hybrid feedback, when to prune depth to 20 (saving 80% cross-encoder FLOPs).
* **Slide 13: Conclusion & Summary of Research Questions**
  * Direct, one-line summary answers to RQ1, RQ2, RQ3, RQ4, and RQ5.
* **Slide 14: Q&A, Acknowledgments & References**

---

## 7. Desired Output Format from Claude
Please provide the complete presentation in two parts:
1. **Slide-by-Slide Presentation Content:** For each slide, provide:
   * **Slide Header & Subheader**
   * **Visual / Layout Recommendation** (e.g., 2-column split, metric callout card, comparison table, flowchart)
   * **Bulleted Talking Points** (concise, clear, impactful)
   * **Key Metric Highlight Boxes** (call out specific numbers)
   * **Detailed Speaker Notes** (what I should actually say to the professor and audience during the 10–15 minute presentation)
2. **Automated Generation Code:** Provide a complete, runnable **`python-pptx`** script (or Marp markdown) that automatically compiles these slides into a modern, beautifully styled `.pptx` presentation deck using a clean academic dark/light theme (e.g., navy/slate background, bold typography, colored callout cards).
```
