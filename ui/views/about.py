import streamlit as st

from ui.common import hero

hero("🎓 About the Project", "B.Tech Computer Science minor project")

c1, c2 = st.columns([1.4, 1])
with c1:
    st.markdown("""
### Hallucination Mitigation in Large Language Models and RAG Systems
HaluGuard AI is the software implementation accompanying the survey
*“Hallucination Mitigation in Large Language Models and RAG Systems: A State-of-the-Art Survey.”*
The survey concludes that no single technique is sufficient and recommends a **layered design**:
an uncertainty gate, a verification/grounding pass, and an evaluation gate measured against real data.
This application builds that design end-to-end and measures, on labelled data, how it changes
behaviour compared with an ordinary RAG pipeline.

### What it demonstrates
* **Ordinary RAG answers everything** — including questions the documents cannot answer.
* **Mitigated RAG** decomposes each answer into claims, verifies every claim against evidence with an
  NLI model (not just similarity), discloses conflicting sources, re-retrieves when evidence is weak and
  abstains when it is still insufficient.
* The difference is **measured**, not asserted (see *Performance Evaluation*).
""")
with c2:
    st.markdown("""
### Technology
| Layer | Choice |
|---|---|
| UI | Streamlit |
| PDF | PyMuPDF |
| Embeddings | all-MiniLM-L6-v2 |
| Vector store | FAISS (CPU) |
| Lexical | BM25 |
| Re-ranker | ms-marco-MiniLM-L-6-v2 |
| Verifier | nli-deberta-v3-xsmall |
| LLM (optional) | Claude / OpenAI-compatible |
| Metrics | scikit-learn |

Runs fully offline on a MacBook Air M3 (8 GB); peak memory ≈ 1 GB.
""")

st.markdown("### Honest limitations")
st.markdown("""
* **Verification ≠ relevance.** A claim can be true *and* off-topic. The gate relies on the re-ranker's
  answerability score to catch this, and it is sometimes fooled (e.g. *“Who is the principal?”* matched to a
  passage describing the college).
* **Small NLI model.** `nli-deberta-v3-xsmall` (~70M parameters) misses some paraphrases/coreference
  (*“the purifier”* vs *“the Pure X1”*) and sometimes labels facts that are simply *absent* from the documents
  as *contradicted* (closed-world bias).
* **Heuristic guards** (numeric and negation mismatch) are simple rules; they can misfire when two
  unrelated sentences share vocabulary.
* **No Semantic Entropy Probes.** SEPs require model hidden states and a trained probe; a cloud API does not
  expose these. The optional *semantic consistency* signal is a black-box sampling approximation of
  semantic entropy, available only when an LLM is configured.
* **Small, synthetic test set.** 37 questions and 65 claims over 4 documents is enough to show behaviour
  differences, not to make general claims. Three of the four documents are fictional by design.
* **Offline mode** uses extractive answers (copied sentences), so contradictions mostly arise in pasted or
  LLM-generated answers rather than in the offline drafts.
""")

st.markdown("### Key references (from the survey)")
st.markdown("""
1. Huang et al., *A Survey on Hallucination in LLMs*, ACM TOIS 2025.
2. Kortukov et al., *LLM Behaviors Under Context-Memory Conflicts With Real Documents*, 2024.
3. Zhang et al., *Hallucination Mitigation for Retrieval-Augmented LLMs: A Review*, Mathematics 2025.
4. Farquhar et al., *Detecting hallucinations in LLMs using semantic entropy*, Nature 2024.
5. Kossen et al., *Semantic Entropy Probes*, 2024.
6. Qian et al., *VeriCite*, 2025.
12. Oehri et al., *Trusted Uncertainty in LLMs: Calibration and Risk-Controlled Refusal*, 2025.
13–15. FEVEROUS zero-shot checker; KGAT (Liu et al. 2019); VitaminC (Schuster et al. 2021).
19. Min et al., *FActScore*, 2023.  25. Niu et al., *RAGTruth*, 2024.  26. Manakul et al., *SelfCheckGPT*, 2023.
""")
