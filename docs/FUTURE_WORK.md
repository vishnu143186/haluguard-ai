# Limitations and Future Enhancements

## Current limitations (measured or known)

1. **Verification ≠ relevance.** Claim verification guarantees that delivered claims are *supported by the
   documents*, not that they *answer the question*. The re-ranker's answerability score is the only defence, and
   it can be fooled (for example, *"Who is the principal?"* against a passage describing the college).
2. **Small NLI model.** `nli-deberta-v3-xsmall` shows two weaknesses:
   * **Closed-world bias:** it labels facts that are absent from the documents (*"Jupiter has 95 moons"*) as
     contradicted.
   * **Weak coreference:** it doesn't link *"the purifier"* with *"the Pure X1"*.
3. **Heuristic guards** are simple lexical rules. They are restricted to single sentences to avoid false hits,
   and they can still miss paraphrased numbers (*"two years"* vs *"24 months"*).
4. **Offline drafts are extractive.** They rarely contain contradictions, so offline results mainly show the
   abstention and conflict benefits. Contradiction removal is demonstrated on pasted or LLM answers (the
   Hallucination Detection page).
5. **Small, synthetic evaluation:** 37 questions and 65 claims over 4 short documents.
6. **No OCR**, so scanned PDFs are rejected. Tables and multi-column layouts are extracted as plain text.
7. **No Semantic Entropy Probes** (they need hidden-state access). The semantic-consistency signal costs N extra
   LLM calls.

## Future enhancements

### Verification quality
* A larger or better-calibrated verifier: DeBERTa-v3-base/large NLI, AlignScore, or MiniCheck-style fact-checkers.
* **Question–claim relevance check:** drop supported claims that don't address the question (e.g. a re-ranker or
  QA model scoring each claim against the question). This directly targets limitation 1.
* An **LLM verifier as a second opinion**, used only when NLI is uncertain (0.3 < P < 0.7). That keeps cost low,
  and LLM-judge bias is limited to ambiguous cases.
* **Coreference resolution** and entity linking before NLI.
* Calibrated thresholds with **conformal prediction**, giving a guaranteed maximum error rate for accepted claims
  (Oehri et al., 2025).

### Uncertainty
* With an open-weights model running locally (e.g. a small Llama/Qwen via `llama.cpp`), hidden states become
  available, so **real Semantic Entropy Probes** could be trained.
* Kernel Language Entropy instead of hard clusters.

### Retrieval and scale
* HNSW / IVF indexes, SQLite metadata, background ingestion jobs, and incremental BM25.
* Table-aware PDF parsing, OCR (Tesseract) for scanned documents, and DOCX/HTML support.
* Document **versioning and recency**: prefer the newest version when specs conflict, while still disclosing the
  older value.

### Evaluation
* Evaluate on public benchmarks: **RAGTruth** (span-level RAG hallucinations), **HaluEval**, **FActScore**.
* A larger, multi-annotator test set with inter-annotator agreement (Cohen's κ).
* Report AUROC of the confidence score for predicting correct answers, and risk–coverage curves for abstention.

### Product
* Streaming answers, multi-turn conversational memory, user accounts, exportable PDF audit reports, and a REST API
  (FastAPI) so other applications can use the verifier.
