# System Architecture

The same diagrams are rendered interactively on the app's **System Architecture** page. The Mermaid blocks below
render on GitHub and in VS Code (with a Mermaid preview extension), and can be exported as images for the report
with https://mermaid.live.

## 1. Layered architecture

The design follows the survey's recommendation of complementary layers: root-cause controls, an uncertainty gate,
verification/grounding, and an evaluation gate.

```mermaid
flowchart LR
  subgraph UI["Streamlit UI · 8 pages"]
    U[Dashboard · Documents · Chatbot<br/>Detection · Verification<br/>Evaluation · Architecture · About]
  end
  subgraph M1["Module 1 · Document processing"]
    P[PDF upload<br/>SHA-256 dedup] --> X[PyMuPDF<br/>page text] --> C[Sentence-aware chunks<br/>+ page metadata]
  end
  subgraph M2["Module 2 · Retrieval"]
    E[MiniLM-L6-v2<br/>384-d embeddings] --> F[(FAISS IndexFlatIP<br/>+ JSON metadata)]
    B[BM25] --> R[Cross-encoder re-ranker<br/>answerability]
    F --> R
  end
  subgraph G["Generation"]
    L[Cloud LLM - optional<br/>Claude / OpenAI-compatible]
    XT[Extractive fallback<br/>offline]
  end
  subgraph M35["Modules 3–5 · Verification & mitigation"]
    CL[Claim decomposition] --> S1[Stage 1: evidence relevance<br/>cosine, selection only]
    S1 --> S2[Stage 2: NLI verdict<br/>+ numeric / negation guards]
    S2 --> CE[Confidence engine<br/>answerability · support · consistency]
    CE --> GT{Gate}
  end
  subgraph M6["Module 6 · Evaluation"]
    D[Labelled questions 37<br/>claims 65 test / 20 dev] --> MT[Accuracy · P/R/F1<br/>confusion matrix · latency]
  end
  U --> P
  C --> E
  U -- question --> R
  R --> L & XT
  L --> CL
  XT --> CL
  GT -- retrieve again --> R
  GT -- verified answer + citations / abstain --> U
  GT -.-> MT
```

## 2. Question-answering workflow (Baseline vs. Mitigated)

```mermaid
flowchart TD
  Q([User question]) --> RT[Hybrid retrieval: FAISS + BM25<br/>→ cross-encoder re-rank top-k]
  RT --> GEN[Generate draft with S# citations<br/>citations to non-existent sources are stripped]
  GEN -. Baseline RAG .-> BA([Return draft as-is])
  GEN --> DEC[Decompose draft into atomic claims]
  DEC --> VER[For each claim: re-retrieve with the claim,<br/>select relevant sentences, run NLI + guards]
  VER --> SC[Signals: answerability, claim support,<br/>contradiction rate, optional consistency]
  SC --> D1{Evidence weak or<br/>no supported claim?}
  D1 -- no --> ANS([ANSWER: supported claims only,<br/>verified citations, conflict disclosure])
  D1 -- yes --> D2{Retrieval round < max?}
  D2 -- yes --> RA[Retrieve again: wider k,<br/>more lexical weight, regenerate] --> DEC
  D2 -- no --> AB([ABSTAIN with reason])
```

## 3. Claim-verification detail

```mermaid
flowchart LR
  CLM[Claim] --> POOL[Candidate passages =<br/>question passages ∪ claim re-retrieval]
  POOL --> WIN[Split into sentences<br/>and adjacent pairs]
  WIN --> REL[Stage 1: cosine claim↔sentence<br/>keep ≥ 0.35, top 8]
  REL --> NLI[Stage 2: NLI cross-encoder<br/>P entail / contradict / neutral]
  REL --> HG[Guards on single sentences:<br/>numeric mismatch, negation mismatch]
  NLI --> V{Verdict}
  HG --> V
  V -->|entail ≥ 0.60 and no numeric conflict| SUP[SUPPORTED<br/>+ conflict flag if another document disagrees]
  V -->|contradict ≥ 0.60 or guard fired| CON[CONTRADICTED]
  V -->|otherwise| INS[INSUFFICIENT EVIDENCE]
```

## 4. Key design decisions

| Decision | Why |
|---|---|
| Separate *relevance* (Stage 1) from *verification* (Stage 2) | Cosine similarity measures topic, not truth. *"Attendance must be 60 %"* is almost identical to the true 75 % sentence (cosine > 0.75), yet false. A unit test enforces this (`test_similarity_alone_is_not_support`). |
| Cross-encoder re-ranker as the answerability signal | Bi-encoder cosine gave 0.61 to an unanswerable question (*placement rate*) because the passages were about the same college. The re-ranker gave it 0.013. |
| Mitigated pipeline starts from the **baseline's exact draft** | Any measured difference is caused only by verification and gating, not by different retrieval or generation. |
| Weighted **geometric** mean for confidence | With a weighted sum, a true-but-off-topic answer (support = 1, answerability ≈ 0) scored 0.6. The geometric mean requires every signal to be high. |
| Citations re-assigned to the entailing passage | Follows VeriCite: the generator's citation is checked and replaced with the passage that actually entails the claim. |
| FAISS `IndexFlatIP` (exact search) | A student-sized corpus is small, so exact search is instant, uses about 1.5 KB per chunk, and avoids tuning an approximate index. |
| Torch imported before FAISS | Both ship an OpenMP runtime on macOS; importing FAISS first crashes PyTorch (exit 139). |
| Thresholds fixed **before** the test run | Chosen on a separate development set (`claims_dev.json`) and a 6-question probe, then frozen. |
| No Semantic Entropy Probes | SEPs need hidden states and a trained probe, which cloud APIs don't expose. A black-box sampling approximation of semantic entropy is offered instead, clearly labelled. |
