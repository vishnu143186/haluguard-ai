import altair as alt
import pandas as pd
import streamlit as st

from ui.common import get_system, hero, render_claim, require_documents, settings_panel

system = get_system()
hero("⚖️ Claim Verification", "Inspect the two-stage verifier on a single claim: which evidence was selected "
                             "(Stage 1, relevance) and how the NLI model judged it (Stage 2, verification).")
if not require_documents():
    st.stop()
s = settings_panel()

st.info("**Why two stages?** Similarity is not truth. *\"Students need 60 percent attendance\"* is almost "
        "identical to the handbook sentence about 75 percent, so its cosine similarity is very high, yet it is false. "
        "Stage 1 only picks *which* sentences to read; Stage 2 decides *whether* they support the claim.", icon="💡")

samples = ["Students need at least 60 percent attendance to sit the exam.",
           "The library is closed on Sundays.",
           "The Pure X1 comes with a 2-year comprehensive warranty.",
           "Jupiter has 95 known moons."]
c1, c2 = st.columns([3, 1])
claim = c1.text_input("Claim to verify", value=st.session_state.get("vclaim", samples[0]))
pick = c2.selectbox("…or pick a sample", ["—"] + samples)
if pick != "—" and pick != claim:
    st.session_state.vclaim = pick
    st.rerun()

if st.button("⚖️ Verify claim", type="primary") and claim.strip():
    with st.spinner("Running Stage 1 (relevance) and Stage 2 (NLI)…"):
        st.session_state.vresult = system.verifier.verify_claim(claim.strip(), [], s)

v = st.session_state.get("vresult")
if v:
    st.markdown("### Final verdict")
    render_claim(v, show_evidence=True)
    if v.evidence:
        rows = [{"Evidence": e.text[:90] + ("…" if len(e.text) > 90 else ""),
                 "Source": f"{e.filename} p.{e.page}", "Stage 1 relevance": round(e.relevance, 3),
                 "Entailment": round(e.entailment, 3), "Contradiction": round(e.contradiction, 3),
                 "Neutral": round(e.neutral, 3), "Numeric mismatch": e.numeric_conflict,
                 "Negation mismatch": e.negation_conflict} for e in v.evidence]
        df = pd.DataFrame(rows)
        st.markdown("### Stage 1 → Stage 2 for the top evidence sentences")
        st.dataframe(df, hide_index=True, use_container_width=True)
        long = df.melt(id_vars=["Evidence"], value_vars=["Entailment", "Contradiction", "Neutral"],
                       var_name="NLI class", value_name="Probability")
        chart = alt.Chart(long).mark_bar().encode(
            y=alt.Y("Evidence:N", sort=None, title=None, axis=alt.Axis(labelLimit=380)),
            x=alt.X("Probability:Q", stack="normalize", title="NLI probability"),
            color=alt.Color("NLI class:N", scale=alt.Scale(domain=["Entailment", "Contradiction", "Neutral"],
                                                           range=["#16a34a", "#dc2626", "#94a3b8"])),
            tooltip=["Evidence", "NLI class", alt.Tooltip("Probability:Q", format=".3f")],
        ).properties(height=40 * len(rows) + 30)
        st.altair_chart(chart, use_container_width=True)
    st.caption(f"Thresholds: Stage 1 similarity ≥ {s.evidence_relevance_threshold:.2f}; SUPPORTED if entailment ≥ "
               f"{s.support_threshold:.2f}; CONTRADICTED if contradiction ≥ {s.contradiction_threshold:.2f} or a "
               "heuristic guard fires on a closely matching sentence.")
