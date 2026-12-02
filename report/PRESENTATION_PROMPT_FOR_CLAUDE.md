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
* **Datasets (7 benchmarks across 4 orders of corpus scale; ~17.2M total docs):**
  1. *NFCorpus* (3,633 docs, 323 queries) — Compact medical/consumer nutrition queries.
  2. *SciFact* (5,183 docs, 300 queries) — Compact scientific claim verification.
  3. *FiQA* (57,638 docs, 200 sampled queries) — Medium financial QA, noisy web text.
  4. *TREC-COVID* (171,332 docs, 50 queries) — Pandemic clinical literature, rich qrels.
  5. *BEIR Natural Questions (NQ)* (**2,681,468 docs**, 200 sampled queries) — Multimillion Wikipedia web QA.
  6. *BEIR FEVER* (**5,416,568 docs**, 200 sampled queries) — Multimillion claim verification (1,000x SciFact scale).
  7. *MS MARCO Passage v1* (**8,841,823 passages**, 200 dev sampled queries; `msmarco-v1-passage-full` index with docvectors + raw text) — Web passage ranking.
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
* **Scale:** $7 \text{ datasets} \times 2 \text{ retrievers} \times 7 \text{ conditions} = 98$ first-stage runs $+$ $98 \times 3 \text{ depths} = 294$ reranked runs = **392 total evaluated runs**, backed by **5,892 cached LLM passages** and **373,814 SQLite cached cross-encoder pair scores** (84.12 MB).
* **Statistical Rigor:** Paired two-sided randomized permutation tests ($B=10,000$), paired Wilcoxon signed-rank tests, 95% bootstrap confidence intervals, and Holm-Bonferroni correction.
* **Acceptance Tests:** All 10 pre-registered tests (A1–A10) passed 100% across all 7 datasets (including determinism with 0 line mismatches from cache).

---

## 5. Key Empirical Data & Exact Numbers to Include

### A. Primary Performance (7-Dataset Macro Averages)
* **First-Stage BM25 (7-DS Macro):**
  * Baseline $F_0$: nDCG@10 = $0.4298$, Recall@100 = $0.5923$
  * Rocchio $F_1$: nDCG@10 = $0.4177$ (hurt by web/noisy drift)
  * RM3 $F_2$: nDCG@10 = $0.4335$
  * HyDE Centroid $F_3$: nDCG@10 = $0.4686$, Recall@100 = $0.6304$
  * **HyDE+Rocchio $F_4$:** nDCG@10 = **$0.4942$** (+15.0% over $F_0$), Recall@100 = **$0.6419$**
  * HyDE+RM3 $F_5$: nDCG@10 = $0.4855$, Recall@100 = $0.6337$
* **Post-Reranking Depth 100 (7-DS Macro BM25):**
  * Baseline $F_0$ Reranked: nDCG@10 = $0.5476$
  * Classical Rocchio $F_1$ Reranked: nDCG@10 = $0.5400$ (trails $F_0$)
  * HyDE Centroid $F_3$ Reranked: nDCG@10 = $0.5599$ ($+0.0123$)
  * **HyDE+Rocchio $F_4$ Reranked:** nDCG@10 = **$0.5639$** ($+0.0163$)
  * **HyDE+RM3 $F_5$ Reranked:** nDCG@10 = **$0.5637$** ($+0.0161$)
* **Post-Reranking Depth 100 (7-DS Macro QLD):**
  * Baseline $F_0$ Reranked: nDCG@10 = $0.5475$
  * **HyDE+Rocchio $F_4$ Reranked:** nDCG@10 = **$0.5626$** ($+0.0151$)

### B. Multimillion-Scale Highlights (2.68M → 8.84M Documents)
* **BEIR NQ (2.68M docs):** BM25 $F_0$ Depth 100 = $0.5061$ (R@100 = $0.7533$) vs. **$F_4$ HyDE+Rocchio** = **$0.5683$** (R@100 = **$0.8783$**; **$+0.0623$**, Holm **$p = 0.0011^{***}$**).
* **BEIR FEVER (5.42M docs):** BM25 First-stage leaps from $0.6008$ ($F_0$) to **$0.7428$ ($F_3$)**; Post-rerank **$F_4$** achieves **$0.7761$ at Depth 20** and **$0.7734$ at Depth 100** (beating classical Rocchio $F_1$ by $+0.0364$, Holm $p = 0.0319^*$).
* **MS MARCO Passage (8.84M passages):** Classical PRF fails (`F1 = 0.3811`, `F2 = 0.3932` vs `F0 = 0.4045`), and naive concat collapses (`F6 = 0.3566`), whereas grounded **$F_4$ HyDE+Rocchio** lifts R@100 to **$0.6900$** and leads post-rerank at **$0.4121$** (beating $F_6$ by $+0.0555$, Holm $p = 0.0011^{***}$).

### C. Core Finding 1: Corpus Scale Laws & Spread Compression (RQ2)
* Across all 7 datasets, first-stage macro spread ($0.0765$) compresses by **$68.7\%$** down to $0.0239$ post-reranking.
* **New Multimillion Insight:** Compression is **scale-dependent**, dropping steadily from **$86.2\%$** (SciFact 5.2K) and **$81.4\%$** (NFCorpus 3.6K) to **$67.9\%$** (FiQA 57.6K), **$60.7\%$** (COVID 171K), **$49.9\%$** (NQ 2.68M), and **$30.1\%$** (MS MARCO 8.84M). At web scale, cross-encoders *cannot* erase bad candidate pools!

### D. Core Finding 2: The Candidate Depth Paradox & Shallow Efficiency (RQ4)
* **Compact / High-Precision Corpora (SciFact, NFCorpus, FEVER $F_4$):** Depth 20 beats Depth 100 (`0.7180` vs `0.6942` on SciFact $F_3$; `0.3686` vs `0.3591` on NFCorpus $F_3$; `0.7761` vs `0.7734` on FEVER $F_4$) because deeper pools inject **lexical distractors**.
* **Large / Diffuse Web Corpora (FiQA, COVID, NQ, MS MARCO):** Depth 100 is strictly required (NQ $F_4$: `0.5040 -> 0.5683`; MS MARCO $F_4$: `0.3638 -> 0.4121`).
* **Compute Efficiency Milestone:** Across all 7 datasets, shallow reranking with LLM feedback (**$F_4$ Depth 20 = $0.5513$ macro**) **beats deep baseline reranking ($F_0$ Depth 100 = $0.5476$ macro)** at **5x fewer** cross-encoder scoring passes!

### E. Core Finding 3: Neural Cross-Encoders Repair Topic Drift (RQ5)
* On noisy/web datasets, standalone classical Rocchio ($F_1$) and ungrounded HyDE ($F_3$) suffer heavy first-stage drift (e.g., 17.5% on FiQA, 19.0% on FEVER, 13.5% on MS MARCO).
* Because MiniLM scores candidates against the **original user query**, neural reranking repairs **$94\%$–$100\%$** of drifted queries (including **100.0% = 61/61 queries across all 7 datasets** for $F_5$ HyDE+RM3).

### F. Core Finding 4: Scale Crossover ($F_4$ vs $F_5$)
* While `HyDE+RM3 ($F_5$)` leads on small/medium noisy sets (`FiQA`), **`HyDE+Rocchio ($F_4$)` overtakes $F_5$ across all multimillion-scale datasets** (`NQ`, `FEVER`, `MS MARCO`) because Rocchio's positive centroid amplification sustains the highest candidate Recall@100 at million-document scale ($0.6419$ macro R@100).

---

## 6. Slide Deck Outline (Target: 13–15 Slides)

Please structure the presentation deck following this logical narrative:

* **Slide 1: Title Slide**
  * Project Title, Subtitle, Author, Course, University, GitHub repository link.
* **Slide 2: Motivation & Problem Statement**
  * Vocabulary mismatch in search; illustrative example ("heart attack signs" vs "myocardial infarction").
  * Traditional solution (PRF) vs Modern two-stage search (Retrieve-then-Rerank).
* **Slide 3: The Research Gap & Core Questions (RQ1–RQ5)**
  * Literature gap (SIGIR '26 studies evaluated feedback without neural rerankers, and mostly on small corpora).
  * The central question: *Does feedback survive reranking from 3.6K to 8.84M documents?*
* **Slide 4: Experimental Matrix Across 4 Orders of Scale**
  * Visual architecture diagram (`Query -> Feedback -> BM25/QLD -> Depth k Pool -> MiniLM Reranker -> Eval`).
  * 7 datasets (3.6K → 8.84M docs, ~17.2M docs total), 7 feedback conditions ($F_0$–$F_6$), 2 retrievers, 3 depths = **392 evaluated runs**.
* **Slide 5: Rigorous IR Engineering & Reproducibility**
  * Invariant A8, MS MARCO full docvector index setup, SQLite cache (373,814 pairs, 84.1 MB), deterministic Qwen2.5-3B HyDE cache (5,892 passages), Test A9 (0 mismatches).
* **Slide 6: RQ1 Main Results: Feedback Survives Reranking Across All 7 Datasets**
  * 7-dataset macro results table ($0.5476 \to 0.5639$ BM25, $0.5475 \to 0.5626$ QLD).
  * Highlight multimillion NQ win ($+0.0623$, Holm $p = 0.0011^{***}$).
* **Slide 7: Multimillion-Scale Deep Dive (NQ 2.7M, FEVER 5.4M, MS MARCO 8.8M)**
  * Per-dataset results across NQ, FEVER, and MS MARCO; showing why classical PRF ($F_1, F_2$) fails at MS MARCO web scale while grounded HyDE+Rocchio ($F_4$) leads all three.
* **Slide 8: RQ2 & Scaling Laws: Method Spread Compression Drops With Corpus Size**
  * 68.7% macro compression, dropping monotonically from **86.2%** (SciFact 5.2K) down to **30.1%** (MS MARCO 8.84M).
  * Takeaway: neural rerankers *cannot* equalize poor retrieval at web scale!
* **Slide 9: RQ4: The Candidate Depth Paradox & 5x Compute Efficiency**
  * Compact corpora (SciFact, NFCorpus, FEVER $F_4$) peak at Depth 20 vs web/diffuse corpora requiring Depth 100.
  * **$F_4$ Depth 20 ($0.5513$) > $F_0$ Depth 100 ($0.5476$)** at 80% lower reranker cost.
* **Slide 10: Hybrid Scale Crossover ($F_4$ HyDE+Rocchio vs $F_5$ HyDE+RM3)**
  * Why RM3 stabilization wins on noisy compact sets while Rocchio's centroid boost pushes higher R@100 ($0.8783$ NQ, $0.6900$ MS MARCO) at million scale.
* **Slide 11: RQ5: Topic Drift & The Neural Repair Mechanism**
  * Cross-encoders repair **100% (61/61)** of `HyDE+RM3` drifted queries across all 7 datasets because scoring is anchored strictly on the original query.
* **Slide 12: Statistical Validation**
  * Non-parametric permutation tests ($B=10,000$), Wilcoxon, bootstrap CIs, Holm-Bonferroni correction across 7 datasets.
* **Slide 13: Production Search Guidelines & Latency Trade-Offs**
  * Actionable architecture playbook by corpus size & SLA.
* **Slide 14: Conclusion, Key Takeaways & References**
  * Direct summary answers to RQ1–RQ5.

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
