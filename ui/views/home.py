import streamlit as st

from src.evaluation_engine import load_results
from src.system import memory_mb
from ui.common import APP_NAME, TAGLINE, cards, esc, get_system, hero

system = get_system()
hero(f"🛡️ {APP_NAME}", TAGLINE + " — document-grounded answers that are checked claim by claim before you see them.")

pipe = load_results("pipeline_eval_offline")
ver = load_results("verifier_eval")

cards([
    ("Documents", len(system.store.documents), f"{len(system.store)} indexed chunks"),
    ("Answer mode", "Cloud LLM" if system.provider.available else "Offline", system.provider.model or "extractive, no API key"),
    ("Verifier macro-F1", f"{ver['systems']['haluguard']['macro_f1']:.2f}" if ver else "—",
     f"{ver['n_claims']} labelled test claims" if ver else "run an evaluation"),
    ("Memory in use", f"{memory_mb():.0f} MB", "of 8 GB on MacBook Air M3"),
])

st.write("")
if pipe:
    b, m = pipe["summary"]["baseline"], pipe["summary"]["mitigated"]
    st.subheader("Latest evaluation: Baseline RAG vs. Mitigated RAG")
    st.caption(f"{pipe['n_questions']} manually labelled questions · offline mode · generated {pipe['generated_at']}")
    cards([
        ("Correct behaviour", f"{m['behaviour_accuracy']:.0%}", f"baseline {b['behaviour_accuracy']:.0%}"),
        ("Unsupported answers", f"{m['unsupported_answer_rate']:.0%}",
         f"baseline {b['unsupported_answer_rate']:.0%} (unanswerable + false-premise)"),
        ("False abstentions", f"{m['false_abstention_rate']:.0%}", f"baseline {b['false_abstention_rate']:.0%}"),
        ("Avg. latency", f"{m['avg_latency_s']:.2f}s", f"baseline {b['avg_latency_s']:.2f}s"),
    ])
    st.page_link("ui/views/evaluation.py", label="Open the full evaluation dashboard →", icon="📊")
else:
    st.info("No evaluation results yet — open **Performance Evaluation** and run one.")

st.write("")
st.subheader("How the mitigated pipeline works")
steps = ["Retrieve (FAISS + BM25)", "Re-rank (cross-encoder)", "Generate draft", "Decompose into claims",
         "Verify each claim (NLI)", "Confidence gate", "Answer · Retrieve again · Abstain"]
cols = st.columns(len(steps))
for i, (c, s) in enumerate(zip(cols, steps)):
    c.markdown(f'<div class="hg-step"><b>{i + 1}</b><br>{esc(s)}</div>', unsafe_allow_html=True)

st.write("")
c1, c2 = st.columns(2)
with c1:
    st.markdown("#### Quick start")
    st.markdown("1. **Document Management** → upload PDFs or load the sample corpus\n"
                "2. **RAG Chatbot** → ask a question, compare baseline vs. mitigated\n"
                "3. **Hallucination Detection** → paste any AI answer and check it\n"
                "4. **Performance Evaluation** → reproduce the measured results")
with c2:
    st.markdown("#### What each verdict means")
    st.markdown("- 🟢 **Supported** – an evidence sentence *entails* the claim\n"
                "- 🔴 **Contradicted** – evidence conflicts with the claim\n"
                "- 🟠 **Insufficient evidence** – the documents do not establish it\n"
                "- 🟣 **Sources conflict** – supported by one document, contradicted by another")
