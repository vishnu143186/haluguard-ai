# Explanation of Every Major Module

## Module 1 — Document processing (`document_processor.py`, `embedding_engine.py`, `vector_store.py`)

**What it does.** Turns uploaded PDFs into searchable, citable chunks.

1. **Deduplication.** The SHA-256 hash of the file bytes is the document's identity, so the same PDF uploaded
   under another name is detected and skipped.
2. **Extraction.** PyMuPDF reads one page at a time, text block by text block. A block that does not end in
   punctuation (a heading or table cell) gets a full stop, so it isn't glued onto the next sentence.
3. **Chunking.** A rule-based sentence splitter (it handles abbreviations such as *a.m.* and *Dr.* and decimals)
   packs whole sentences into chunks of at most `chunk_size` characters (default 600). One sentence of overlap is
   carried into the next chunk so facts on a boundary stay retrievable. Every chunk keeps `doc_id`, `filename` and
   the 1-based `page` number, which is what makes citations possible.
4. **Embedding.** `all-MiniLM-L6-v2` (22M parameters, 384 dimensions) on CPU, in batches of 32, L2-normalised so
   inner product equals cosine similarity.
5. **Storage.** A FAISS `IndexFlatIP`, plus `chunks.json`, `documents.json` and `embeddings.npy` in
   `data/vector_store/`. Keeping the raw embeddings lets a document be deleted by rebuilding the index without
   re-embedding everything. The original PDFs are kept in `data/documents/` so the corpus can be re-chunked with
   new settings.

**Memory.** One page is processed at a time, embeddings are batched, and `gc.collect()` runs after each document.

## Module 2 — RAG question answering (`retrieval_engine.py`, `cross_encoders.py`, `llm_provider.py`, `answer_generator.py`)

**Retrieval** has three steps:
1. **Dense candidates** come from FAISS.
2. **Lexical candidates** come from BM25. BM25 keeps exact tokens such as *X1*, *CGPA* or numbers, which small
   embedding models blur.
3. **Hybrid ranking** (`0.7·dense + 0.3·BM25`) picks a pool. A **cross-encoder re-ranker** then reads question and
   passage together and scores how well the passage *answers* the question (`answerability`, 0–1), using the best
   sentence window of each passage.

**Generation:**
* **LLM mode.** Numbered passages `[S1]…[Sn]` and a strict system prompt: use only the passages, cite every
  sentence, reply `INSUFFICIENT_CONTEXT` when the answer isn't there, and report disagreements. Citations to
  sources that don't exist are **removed and counted**, so fabricated citations are never displayed.
* **Offline extractive mode.** Picks the sentences the re-ranker scores highest and cites their passages. Like a
  typical extractive QA system, it *always* returns its best guess; it has no notion of "not answerable".
* **Fail-soft.** Any provider error (authentication, rate limit, network, refusal) becomes an `LLMError`, and the
  pipeline falls back to extractive mode with a visible notice.

## Module 3 — Hallucination detection (`claim_extractor.py`, `evidence_verifier.py`, `hallucination_detector.py`)

**Claim decomposition.**
* Sentences are split first, then clauses on `;` and contrastive conjunctions (*but*, *while*, *whereas*).
* Hedges such as *"According to the documents,"* are stripped, and questions and meta-sentences are dropped.
* Citation markers become sentence boundaries.
* When an LLM is configured, it can optionally produce the atomic claims instead, with pronouns resolved.

**Two-stage verification** (the core of the project):

| Stage | Question it answers | Method | Can it decide the verdict? |
|---|---|---|---|
| 1. Evidence relevance | *Which sentences are worth reading?* | Cosine between the claim and every sentence (and sentence pair) of the question's passages **plus passages re-retrieved with the claim itself**; keep ≥ 0.35, top 8 | **No.** Selection only. |
| 2. Verification | *Do those sentences support it?* | NLI cross-encoder `nli-deberta-v3-xsmall`: P(entailment), P(contradiction), P(neutral) per (evidence, claim) pair | Yes |
| Guards | *Did NLI miss an obvious mismatch?* | On single sentences with ≥ 60 % content-word overlap: different numbers (*1-year* vs *2-year*), flipped negation (*permitted* vs *not permitted*) | Yes (contradiction only) |

**Verdict rules:**
* **SUPPORTED** — the best entailment is ≥ 0.60, from evidence with no numeric conflict. If evidence from a
  *different document* contradicts the claim, it is also flagged as a **conflict**.
* **CONTRADICTED** — the contradiction probability is ≥ 0.60, or a guard fired.
* **INSUFFICIENT EVIDENCE** — everything else, including the case where no evidence passes Stage 1.

The **detector** aggregates claim verdicts into an answer-level report: counts, the share of claims not supported,
and an overall verdict (*fully supported*, *partially unsupported*, *hallucination detected*, *supported with
conflicts*).

## Module 4 — Uncertainty and abstention (`confidence_engine.py`)

**Signals:**
* **Evidence answerability**: the best re-ranker score among retrieved passages. It answers *"do the documents
  address this question at all?"*.
* **Claim support**: the fraction of draft claims that are SUPPORTED.
* **Contradiction rate.**
* **Semantic consistency** (optional, LLM only). N answers are sampled and clustered by *bidirectional*
  entailment, and the score is `1 − normalised entropy` over the clusters. This is a black-box approximation of
  semantic entropy (Farquhar et al., 2024). It is **not** a Semantic Entropy Probe.

**Confidence** is a weighted geometric mean:
`answerability^0.4 × support^0.6` (or `^0.35 / ^0.45 / consistency^0.2` with consistency), multiplied by
`(1 − 0.5 × contradiction rate)`. The labels are HIGH ≥ 0.75 and MEDIUM ≥ 0.5.

**Decision policy:**
* If answerability is below 0.40, or no claim is supported:
  * **RETRIEVE AGAIN** if retrieval rounds remain (wider k, more BM25 weight, new passages only, regenerate);
  * otherwise **ABSTAIN**.
* Otherwise **ANSWER**.
* Every threshold can be adjusted in the UI.

## Module 5 — Mitigation (`pipelines.py`)

* **Baseline RAG:** retrieve, generate, return.
* **Mitigated RAG:** starts from the *same draft*, then decompose → verify → gate → (retrieve again) → compose.
  The final answer:
  * contains **only SUPPORTED claims**;
  * gives each claim a citation to the passage that actually **entails** it (a VeriCite-style citation check);
  * adds an explicit **"the documents disagree"** note when sources conflict;
  * states how many unverified claims were removed.

  Otherwise it abstains and explains why. A step-by-step trace is kept for the UI.

## Module 6 — Evaluation (`evaluation_engine.py`, `scripts/run_evaluation.py`)

* **Verifier evaluation** covers 65 claims labelled by hand. It compares three verifiers:
  * HaluGuard (NLI with the heuristic guards);
  * NLI without the guards (ablation);
  * a cosine-only verifier whose threshold is tuned on the development set.

  It reports accuracy, per-class precision, recall and F1, macro-F1 and the confusion matrix (scikit-learn).
* **End-to-end evaluation** covers 37 labelled questions in five categories: direct, partial, unanswerable,
  false premise and conflict. Behaviour is scored by matching the labelled required facts, abstention
  expectations and conflict values. Claim-level counts are labelled *verifier-judged*, because their reliability
  is bounded by the verifier accuracy measured above.
* All outputs are saved to `results/`, and `docs/TESTING_RESULTS.md` is generated from them, so no number is typed
  by hand.

## User interface (`app.py`, `ui/`)

* Streamlit multipage app (`st.navigation`) with a light and a dark theme (`.streamlit/config.toml`; switch under
  ⋮ → Settings).
* Shared rendering is in `ui/common.py`: verdict badges in green, red, amber and purple, confidence meters and
  claim cards.
* The models are loaded once per process with `st.cache_resource`.
* The sidebar shows the answer mode, a privacy notice, the document and chunk counts, and live memory use.
