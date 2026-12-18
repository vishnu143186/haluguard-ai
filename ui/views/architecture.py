import pandas as pd
import streamlit as st

from ui.common import hero

hero("🏗️ System Architecture", "A layered design that follows the survey: root-cause controls → uncertainty "
                               "gate → verification/grounding → evaluation gate.")

ARCH = """
digraph G {
  rankdir=LR; bgcolor="transparent"; nodesep=0.35; ranksep=0.5;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#6366f1", fillcolor="#eef2ff"];
  edge [color="#64748b", fontname="Helvetica", fontsize=9];
  subgraph cluster_ui { label="Streamlit UI (8 pages)"; style="rounded,dashed"; color="#94a3b8"; fontname="Helvetica";
    ui [label="Dashboard · Documents · Chatbot\\nDetection · Verification\\nEvaluation · Architecture · About"]; }
  subgraph cluster_ingest { label="Module 1 · Document processing"; style="rounded"; color="#0ea5e9"; fontname="Helvetica";
    pdf [label="PDF upload\\n(SHA-256 dedup)"]; mupdf [label="PyMuPDF\\npage text"]; chunk [label="Sentence-aware\\nchunks + page metadata"]; }
  subgraph cluster_index { label="Module 2 · Retrieval"; style="rounded"; color="#0ea5e9"; fontname="Helvetica";
    emb [label="MiniLM-L6-v2\\nembeddings (384-d)"]; faiss [label="FAISS IndexFlatIP\\n+ JSON metadata"]; bm25 [label="BM25"]; rr [label="Cross-encoder\\nre-ranker"]; }
  subgraph cluster_gen { label="Generation"; style="rounded"; color="#16a34a"; fontname="Helvetica";
    llm [label="Cloud LLM (optional)\\nAnthropic / OpenAI-compatible"]; ext [label="Extractive fallback\\n(offline)"]; }
  subgraph cluster_ver { label="Modules 3–5 · Verification & mitigation"; style="rounded"; color="#dc2626"; fontname="Helvetica";
    claims [label="Claim\\ndecomposition"]; s1 [label="Stage 1: evidence\\nrelevance (cosine)"]; s2 [label="Stage 2: NLI verdict\\n+ numeric/negation guards"];
    conf [label="Confidence engine\\nanswerability · support\\n(· semantic consistency)"]; gate [label="Gate: ANSWER /\\nRETRIEVE AGAIN / ABSTAIN", fillcolor="#fee2e2", color="#dc2626"]; }
  subgraph cluster_eval { label="Module 6 · Evaluation"; style="rounded"; color="#7c3aed"; fontname="Helvetica";
    data [label="Labelled questions (37)\\n+ claims (65 test / 20 dev)"]; metrics [label="Accuracy · P/R/F1\\nconfusion matrix · latency"]; }
  ui -> pdf; pdf -> mupdf -> chunk -> emb -> faiss;
  ui -> rr [label="question"]; faiss -> rr; bm25 -> rr;
  rr -> llm; rr -> ext; llm -> claims; ext -> claims;
  claims -> s1 -> s2 -> conf -> gate;
  gate -> faiss [label="retrieve again", style=dashed, color="#dc2626"];
  gate -> ui [label="verified answer\\n+ citations"];
  data -> metrics; gate -> metrics [style=dotted];
}
"""

FLOW = """
digraph F {
  rankdir=TB; bgcolor="transparent";
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, fillcolor="#f1f5f9", color="#64748b"];
  q [label="User question", shape=oval, fillcolor="#e0e7ff"];
  r [label="Hybrid retrieval → re-rank top-k"];
  g [label="Generate draft answer with [S#] citations\\n(invalid citations stripped)"];
  base [label="BASELINE RAG\\nreturn draft as-is", fillcolor="#e2e8f0"];
  d [label="Decompose draft into atomic claims"];
  v [label="For each claim: re-retrieve with the claim,\\nselect relevant sentences, run NLI"];
  c [label="Score: answerability, claim support,\\ncontradictions, (consistency)"];
  dec [label="Evidence weak or\\nno supported claim?", shape=diamond, fillcolor="#fef3c7"];
  again [label="Round < max?", shape=diamond, fillcolor="#fef3c7"];
  rr [label="Retrieve again: wider k,\\nmore lexical weight, regenerate"];
  ab [label="ABSTAIN\\n(explain why)", fillcolor="#e2e8f0"];
  ans [label="ANSWER with SUPPORTED claims only,\\nverified citations, conflict disclosure", fillcolor="#dcfce7"];
  q -> r -> g; g -> base [style=dashed]; g -> d -> v -> c -> dec;
  dec -> ans [label="no"]; dec -> again [label="yes"]; again -> rr [label="yes"]; rr -> d; again -> ab [label="no"];
}
"""

t1, t2, t3 = st.tabs(["Architecture diagram", "Workflow diagram", "Modules"])
with t1:
    st.graphviz_chart(ARCH, use_container_width=True)
with t2:
    st.graphviz_chart(FLOW, use_container_width=True)
with t3:
    mods = [
        ("document_processor.py", "Module 1", "PyMuPDF extraction per page, sentence-aware chunking, SHA-256 dedup"),
        ("embedding_engine.py", "Module 1/2", "all-MiniLM-L6-v2 sentence embeddings on CPU, normalised"),
        ("vector_store.py", "Module 1/2", "FAISS IndexFlatIP + JSON metadata, persisted, supports delete/rebuild"),
        ("retrieval_engine.py", "Module 2", "FAISS dense + BM25 candidates → cross-encoder re-ranking (answerability)"),
        ("llm_provider.py", "Module 2", "Optional Anthropic / OpenAI-compatible LLM, fail-soft, privacy notice"),
        ("answer_generator.py", "Module 2", "Grounded prompt with [S#] citations, citation sanitising, extractive fallback"),
        ("claim_extractor.py", "Module 3", "Rule-based (or optional LLM) atomic claim decomposition"),
        ("evidence_verifier.py", "Module 3", "Stage 1 relevance selection → Stage 2 NLI + numeric/negation guards → verdict"),
        ("hallucination_detector.py", "Module 3", "Answer-level report: counts, hallucination rate, verdict"),
        ("confidence_engine.py", "Module 4", "Answerability, support, consistency → ANSWER / RETRIEVE AGAIN / ABSTAIN"),
        ("pipelines.py", "Module 5", "Baseline RAG vs. Mitigated RAG with verified citations and conflict disclosure"),
        ("evaluation_engine.py", "Module 6", "Labelled-data metrics: accuracy, P/R/F1, confusion matrix, latency"),
    ]
    st.dataframe(pd.DataFrame(mods, columns=["File (src/)", "Module", "Responsibility"]), hide_index=True,
                 use_container_width=True)
    st.markdown("#### Survey concept → implementation")
    st.dataframe(pd.DataFrame([
        ("Faithfulness vs. factuality hallucination [1]", "Answers restricted to retrieved passages; verifier checks faithfulness to documents"),
        ("Retriever/context quality as a root cause [3]", "Hybrid retrieval + cross-encoder answerability score feeds the gate"),
        ("Context-memory conflict [2]", "Fictional sample documents; LLM told to use passages only; unsupported claims removed"),
        ("Semantic entropy [4]", "Optional black-box consistency over N sampled answers, clustered by bidirectional NLI"),
        ("Semantic Entropy Probes [5]", "NOT implemented — needs hidden states + trained probe (documented limitation)"),
        ("Calibration & abstention [12]", "Threshold-based ANSWER / RETRIEVE AGAIN / ABSTAIN policy"),
        ("Decompose → retrieve → verify (FEVEROUS, KGAT, VitaminC) [13–15]", "Claim decomposition, claim-level re-retrieval, 3-way verdict"),
        ("Citation verification (VeriCite) [6]", "Citations re-assigned to the passage that actually entails each claim"),
        ("FActScore atomic facts [19]", "Claim-level support ratio as a core metric"),
        ("LLM-as-judge reliability concerns [9][31]", "Metrics computed against manual labels, not an LLM judge"),
    ], columns=["Survey concept", "HaluGuard implementation"]), hide_index=True, use_container_width=True)
