import pandas as pd
import streamlit as st

from ui.common import cards, get_system, hero, render_claim, require_documents, settings_panel, status_badge

system = get_system()
hero("🔎 Hallucination Detection", "Paste any AI-generated answer (from ChatGPT, Claude, Gemini or this app). "
                                   "HaluGuard splits it into claims and checks each one against your documents.")
if not require_documents():
    st.stop()
s = settings_panel()

EXAMPLES = {
    "— choose an example —": ("", ""),
    "Hallucinated: Northbridge rules": (
        "What are the attendance and library rules at Northbridge?",
        "Students must maintain at least 60 percent attendance to write the end-semester examination. "
        "The central library is open on Sundays from 9 a.m. to 5 p.m. Undergraduates may borrow up to 4 books "
        "at a time. Northbridge has a placement rate of 92 percent."),
    "Hallucinated: Solar System": (
        "Tell me about the planets.",
        "Mercury is the hottest planet because it is closest to the Sun. Mars has two moons named Phobos and "
        "Deimos. Saturn is the largest planet in the Solar System. Pluto was reclassified as a dwarf planet in 2006."),
    "Faithful: AquaSense specification": (
        "Describe the AquaSense Pure X1.",
        "The AquaSense Pure X1 is a smart water purifier manufactured by Lumora Appliances. "
        "Its purification rate is 15 litres per hour and it consumes 36 watts of power. "
        "Installation must be performed by an authorised Lumora technician."),
}
choice = st.selectbox("Load an example", list(EXAMPLES))
q0, a0 = EXAMPLES[choice]
question = st.text_input("Question (used to retrieve evidence)", value=q0)
answer = st.text_area("AI-generated answer to check", value=a0, height=150)

if st.button("🔎 Detect hallucinations", type="primary", disabled=not answer.strip()):
    with st.spinner("Decomposing and verifying claims…"):
        passages = system.retriever.retrieve(question or answer, s.top_k, s.hybrid_alpha)
        for i, p in enumerate(passages, 1):
            p.source_label = f"S{i}"
        report = system.detector.detect(answer, passages, s)
    st.session_state.detect = report

report = st.session_state.get("detect")
if report:
    st.markdown(f"### Verdict &nbsp; {status_badge(report.verdict)}", unsafe_allow_html=True)
    cards([("Claims", report.n, "atomic statements"),
           ("Supported", report.supported, "entailed by evidence"),
           ("Contradicted", report.contradicted, "conflict with evidence"),
           ("Insufficient", report.insufficient, "not established"),
           ("Unsupported share", f"{report.hallucination_rate:.0%}", "contradicted + insufficient")])
    st.write("")
    for v in report.claims:
        render_claim(v)
    df = pd.DataFrame([{"Claim": v.claim, "Verdict": v.label, "P(entail)": round(v.support_score, 3),
                        "P(contradict)": round(v.contradiction_score, 3), "Conflict": v.conflict,
                        "Evidence": v.best_evidence.citation() if v.best_evidence else ""} for v in report.claims])
    st.download_button("⬇️ Download report (CSV)", df.to_csv(index=False), "hallucination_report.csv", "text/csv")
    st.caption("Verdicts come from a small NLI model plus heuristic guards; see Performance Evaluation for its "
               "measured accuracy and known failure modes.")
