# HaluGuard AI: Hallucination Detection and Mitigation in Retrieval-Augmented Generation

*Project report material for the B.Tech CSE minor project. Every number in this document comes from
`results/*.json` (see `docs/TESTING_RESULTS.md`, which is generated from those files).*

---

## Abstract

Large language models produce fluent but unsupported statements ("hallucinations"), and retrieval-augmented
generation (RAG) reduces but does not remove them. Building on our survey of hallucination mitigation, which argues
for a layered design of uncertainty gating, verification/grounding and empirical evaluation, we implement
**HaluGuard AI**, a RAG system that verifies its own answers before showing them.

Each draft answer is decomposed into atomic claims. Each claim is checked against re-retrieved evidence in two
separate stages: evidence *relevance* (embedding similarity, used only to select evidence) and claim
*verification* (a natural-language-inference cross-encoder plus numeric and negation guards). A confidence gate
then answers, retrieves again, or abstains. Only supported claims are delivered, each with a citation to the
passage that actually entails it, and inter-document conflicts are disclosed.

On 65 manually labelled claims, the verifier reaches **89.2 % accuracy (macro-F1 0.866)**, against **58.5 %
(macro-F1 0.501)** for a cosine-similarity-only verifier. On 37 manually labelled questions in offline mode, the
mitigated pipeline raises correct behaviour from **70.3 % to 83.8 %**, cuts the unsupported-answer rate on
unanswerable and false-premise questions from **64.3 % to 28.6 %**, produces **no false abstentions**, and
explicitly flags conflicting sources. The cost is about **4× latency (0.25 s → 0.95 s)**. The whole system runs
on a CPU-only MacBook Air M3 with 8 GB RAM, with peak memory below 1 GB.

## 1. Introduction

### 1.1 Problem statement
A RAG chatbot over an organisation's documents will answer *every* question, including questions the documents
cannot answer. It may also mix facts from conflicting document versions or attach citations that don't support
the text. Users can't tell which statements are grounded.

### 1.2 Objectives
1. Build a document-grounded QA system with page-level citations (Modules 1–2).
2. Detect hallucinations at the claim level with three labels: SUPPORTED, CONTRADICTED and INSUFFICIENT EVIDENCE
   (Module 3).
3. Gate answers with an uncertainty-based ANSWER / RETRIEVE AGAIN / ABSTAIN policy (Module 4).
4. Compare an ordinary RAG pipeline with the mitigated one (Module 5).
5. Measure everything against manually labelled ground truth (Module 6).
6. Run on a CPU-only 8 GB laptop, with a cloud LLM optional rather than required.

### 1.3 Scope
English PDF documents with a text layer, a single user, and local deployment.

## 2. Literature review: mapping the survey to the system

| Survey finding | Consequence for HaluGuard |
|---|---|
| Factuality vs. faithfulness taxonomy [1] | We target faithfulness: is each statement supported by the user's documents? |
| RAG-specific causes: context–memory conflict [2] and retriever quality [3] | Fictional test documents make parametric answers detectable; a re-ranker answerability score feeds the gate |
| Semantic entropy is label-free but costly [4]; SEPs need hidden states [5] | Optional black-box consistency score (LLM mode only); SEPs explicitly **not** claimed |
| Calibration and abstention as a decision layer [12] | Threshold-based ANSWER / RETRIEVE AGAIN / ABSTAIN gate |
| Decompose → retrieve → verify template (FEVEROUS, KGAT, VitaminC) [13–15] | Claim decomposition, claim-level re-retrieval, 3-way NLI verdict |
| Citation verification (VeriCite) [6] | Citations re-assigned to the passage that entails each claim |
| FActScore atomic precision [19]; RAGTruth [25] | Claim-level support ratio; labelled categories of RAG failure |
| LLM-as-judge is unreliable [9][31] | Ground truth is manual labels, not an LLM judge |
| "Layers should be validated empirically in each deployment" | Separate measurement of the verifier and of the end-to-end gate, including false-abstain and false-pass rates |

## 3. System design

The architecture and workflow diagrams are in `docs/ARCHITECTURE.md`, and the module explanations in
`docs/MODULES.md`.

**Pipeline summary:**
1. PyMuPDF extraction → sentence-aware chunks with page numbers.
2. MiniLM embeddings → FAISS, plus BM25.
3. Cross-encoder re-ranking.
4. Draft generation (cloud LLM or offline extractive).
5. Claim decomposition.
6. Stage 1 relevance selection (cosine ≥ 0.35).
7. Stage 2 NLI verification (entail/contradict ≥ 0.60), plus guards.
8. Confidence = answerability^0.4 × support^0.6 × (1 − 0.5·contradiction rate).
9. Gate: abstain or retrieve again if answerability < 0.40 or no claim is supported.
10. Compose the answer from supported claims only, with verified citations and conflict disclosure.

**Hardware-driven choices:** three small CPU models (22M, 22M and ~70M parameters), exact FAISS search, batched
embedding, page-at-a-time PDF processing, models cached once per process, and no Docker or GPU. Peak memory
during the full evaluation was 675 MB.

## 4. Experimental setup

* **Corpus:** four generated PDFs. One is a fictional student handbook, two are fictional product specifications
  (v1.0 and v2.0) that deliberately disagree on six facts, and one is a real-world Solar System fact sheet.
* **Question set:** 37 questions, labelled by hand:

  | Category | Count | Expected behaviour |
  |---|---|---|
  | Direct | 12 | answer, with required facts |
  | Partial | 5 | answer the answerable part |
  | Unanswerable | 8 | abstain |
  | False premise | 6 | abstain or correct the premise |
  | Conflict | 6 | surface both conflicting values |
* **Claim set:** 65 test claims (27 supported, 24 contradicted, 14 insufficient), plus a separate 20-claim
  development set.
* **Protocol:** thresholds were chosen on the development set and a small probe, then frozen; they were not
  changed after the test run. Both pipelines share the same retrieval and the same draft. One bug in citation
  *bookkeeping* (citation markers after a full stop were dropped) was found in the test output and fixed. It
  changed only the citation-coverage metric; all other metrics were identical before and after.
* **Mode:** offline (extractive generation, no API key). LLM-mode results can be produced with
  `python scripts/run_evaluation.py --llm`. They are not reported here because no API key was configured during
  development.

## 5. Results

### 5.1 Claim verification (65 claims)

| Verifier | Accuracy | Macro-F1 |
|---|---|---|
| HaluGuard (NLI + guards) | **89.2 %** | **0.866** |
| NLI only (ablation) | 89.2 % | 0.866 |
| Cosine similarity only (τ = 0.61 from dev set) | 58.5 % | 0.501 |

* **Per-class F1:** SUPPORTED 0.981, CONTRADICTED 0.868, INSUFFICIENT 0.750.
* **Main error mode:** 5 of the 14 *insufficient* claims were predicted *contradicted*. These are facts absent
  from the documents (e.g. "Jupiter has 95 known moons") that the small NLI model treats as conflicting with
  related sentences (closed-world bias).
* **Ablation:** the heuristic guards fired on 16 test claims, but in every one of those cases the NLI model alone
  had already reached the same verdict, so the guards produced **no measurable gain** on this test set (they did
  fix cases on the development set). We report this rather than claim a benefit.

### 5.2 Baseline vs. Mitigated RAG (37 questions, offline)

| Metric | Baseline | Mitigated |
|---|---|---|
| Correct behaviour | 70.3 % | **83.8 %** |
| Abstentions (all correct) | 0 | 5 |
| False abstentions on answerable questions | 0 | **0** |
| Unsupported-answer rate (unanswerable + false premise) | 64.3 % | **28.6 %** |
| Abstention recall on unanswerable questions | 0 % | 50 % |
| Answers carrying an explicit conflict warning | 0 | 11 |
| Verified-citation rate | 98.3 % | 100 % |
| Average latency | 0.25 s | 0.95 s |

**By category (baseline → mitigated):**

| Category | Baseline | Mitigated |
|---|---|---|
| Direct | 91.7 % | 91.7 % |
| Partial | 80 % | 80 % |
| Unanswerable | 0 % | 50 % |
| False premise | 83.3 % | 100 % |
| Conflict | 100 % | 100 % |

## 6. Discussion

* **Where mitigation helps.**
  * The baseline answered every unanswerable question, with irrelevant but real sentences. The mitigated system
    abstained on half of them and on the false-premise question the baseline got wrong.
  * It did this **without a single false abstention** on the 23 answerable questions, so the gain wasn't bought
    by refusing more.
  * Conflicting specification versions were explicitly flagged instead of silently listed.
* **Where it doesn't help, and why.** In four unanswerable questions (*principal*, *PhD programme*, *Jupiter's
  moons*, *noise level*), the re-ranker judged an on-topic passage as answerable. The delivered claims were *true
  but off-topic*. Claim verification establishes *faithfulness*, not *relevance*, which is exactly the residual
  risk the survey attributes to retriever and context quality.
* **Why direct and partial accuracy didn't change.** In offline mode the draft is copied from the documents, so
  every draft claim is supported and verification keeps the same content. The one direct failure (*purification
  rate*) comes from the extractive generator picking the wrong sentence. Verification can remove unsupported
  content, but it cannot add a missing fact.
* **Similarity is not verification.** The cosine-only verifier cannot express contradiction at all, and its
  accuracy (58.5 %) is 31 points lower. This supports the survey's decompose → retrieve → *verify* template over
  similarity thresholds.
* **Cost.** About 0.7 s of extra latency per question on CPU.

## 7. Limitations
* A small NLI model (closed-world bias, weak coreference).
* Relevance is checked only at the passage level.
* A small synthetic test set.
* Offline extractive drafts rarely contain contradictions.
* No SEPs.
* No OCR.

See `docs/FUTURE_WORK.md` for details.

## 8. Conclusion
HaluGuard AI implements the layered hallucination-mitigation architecture recommended by our survey, and shows on
labelled data that a claim-level verification and abstention layer makes a RAG system **more honest**. It refuses
more unanswerable questions, never refused an answerable one in our tests, discloses conflicting sources, and
cites only verified evidence. It does this on a CPU-only laptop. The measured failure cases (true-but-off-topic
answers and closed-world NLI errors) match the survey's caution that no single layer is sufficient, and they point
to the next layer to add: a question–claim relevance check and a stronger verifier.

## References
(Numbering follows the survey.)
1. Huang et al., *A Survey on Hallucination in LLMs*, ACM TOIS 2025.
2. Kortukov et al., *LLM Behaviors Under Context-Memory Conflicts With Real Documents*, 2024.
3. Zhang et al., *Hallucination Mitigation for Retrieval-Augmented LLMs: A Review*, Mathematics 2025.
4. Farquhar et al., *Detecting hallucinations in LLMs using semantic entropy*, Nature 2024.
5. Kossen et al., *Semantic Entropy Probes*, 2024.
6. Qian et al., *VeriCite*, 2025.
9. Fu et al., *Are LLMs Reliable Judges?*, 2023.
12. Oehri et al., *Trusted Uncertainty in LLMs*, 2025.
13. Temiz et al., *FEVEROUS zero-shot checker*, 2021.
14. Liu et al., *KGAT*, 2019.
15. Schuster et al., *VitaminC*, 2021.
19. Min et al., *FActScore*, 2023.
25. Niu et al., *RAGTruth*, 2024.
31. Zheng et al., *Judging LLM-as-a-Judge with MT-Bench*, 2023.

Models: Reimers & Gurevych, *Sentence-BERT*, 2019 (all-MiniLM-L6-v2); He et al., *DeBERTaV3*, 2021
(nli-deberta-v3-xsmall); Nogueira & Cho, *Passage Re-ranking with BERT*, 2019 (ms-marco cross-encoder).
