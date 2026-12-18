import streamlit as st

from ui.common import (badge, esc, get_system, hero, meter, render_claim, require_documents, settings_panel,
                       status_badge, use_llm)

system = get_system()
hero("💬 RAG Chatbot", "Ask questions about your documents. Every answer is decomposed into claims, verified "
                      "against the evidence, and gated before it is shown.")
if not require_documents():
    st.stop()

s = settings_panel()
c1, c2, c3 = st.columns([1.3, 1, 1])
compare = c1.toggle("Show Baseline RAG side-by-side", value=True)
llm_on = use_llm()
consistency = c2.toggle("Semantic consistency check", value=False, disabled=not llm_on,
                        help="Samples extra LLM answers and measures agreement in meaning "
                             "(black-box semantic-entropy approximation). Requires an LLM; costs extra API calls.")
llm_decomp = c3.toggle("LLM claim decomposition", value=False, disabled=not llm_on,
                       help="Use the LLM to split answers into atomic claims instead of the rule-based splitter.")

if "chat" not in st.session_state:
    st.session_state.chat = []
if st.session_state.chat and st.button("🧹 Clear conversation"):
    st.session_state.chat = []
    st.rerun()


def render_passages(passages):
    for p in passages:
        st.markdown(f'<div class="hg-ev"><b>[{esc(p.source_label)}]</b> {esc(p.text[:400])}'
                    f'<div class="hg-src">📄 {esc(p.filename)} · page {p.page} · answerability {p.answerability:.2f}'
                    f' · cosine {p.relevance:.2f}</div></div>', unsafe_allow_html=True)


def render_mitigated(m):
    st.markdown(f"{status_badge(m.status)} &nbsp; {badge('Decision: ' + m.decision, '#334155')} &nbsp; "
                f"{badge(f'Confidence {m.confidence.level}', '#4f46e5')} &nbsp; "
                f"<span class='hg-src'>{m.rounds} retrieval round(s) · {m.latency_s:.2f}s · {esc(m.draft.mode)} mode</span>",
                unsafe_allow_html=True)
    if m.draft.fallback_reason:
        st.caption(f"ℹ️ {m.draft.fallback_reason}")
    with st.container(border=True):
        st.markdown(m.final_answer.replace("\n", "  \n"))
        for c in m.citations:
            st.markdown(f'<div class="hg-src">[{c["ref"]}] 📄 {esc(c["filename"])}, page {c["page"]} — '
                        f'verified by NLI (P(entail)={c["entailment"]:.2f})</div>', unsafe_allow_html=True)
    cf = m.confidence
    cols = st.columns(4)
    cols[0].markdown(meter("Answerability", cf.evidence_relevance, "#0ea5e9"), unsafe_allow_html=True)
    cols[1].markdown(meter("Claim support", cf.claim_support, "#16a34a"), unsafe_allow_html=True)
    cols[2].markdown(meter("Consistency", cf.semantic_consistency, "#7c3aed"), unsafe_allow_html=True)
    cols[3].markdown(meter("Confidence", cf.confidence, "#4f46e5"), unsafe_allow_html=True)
    for r in cf.reasons:
        st.caption("• " + r)
    with st.expander(f"Claim verification ({m.report.n} claims in the draft: {m.report.supported} supported, "
                     f"{m.report.contradicted} contradicted, {m.report.insufficient} insufficient)",
                     expanded=m.report.n > 0 and m.status != "VERIFIED"):
        if m.draft.text:
            st.markdown(f"**Draft answer (before verification):** {esc(m.draft.text)}", unsafe_allow_html=True)
        for v in m.report.claims:
            render_claim(v)
        if not m.report.claims:
            st.caption("The draft contained no checkable claims.")
    with st.expander("Pipeline trace"):
        for t in m.trace:
            st.markdown(f"- {t}")
    with st.expander("Retrieved passages"):
        render_passages(m.passages)


def render_baseline(b):
    st.markdown(f"{badge('Baseline RAG', '#475569')} <span class='hg-src'>{b.latency_s:.2f}s · "
                f"{esc(b.generated.mode)} mode · no verification</span>", unsafe_allow_html=True)
    with st.container(border=True):
        st.markdown(b.answer)
    if b.generated.invalid_citations_removed:
        st.caption(f"{b.generated.invalid_citations_removed} citation(s) to non-existent sources were stripped.")
    with st.expander("Retrieved passages"):
        render_passages(b.passages)


for turn in st.session_state.chat:
    with st.chat_message("user"):
        st.write(turn["q"])
    with st.chat_message("assistant", avatar="🛡️"):
        if turn["compare"]:
            l, r = st.columns(2)
            with l:
                render_baseline(turn["b"])
            with r:
                render_mitigated(turn["m"])
        else:
            render_mitigated(turn["m"])

examples = ["What is the minimum attendance required to write the end-semester examination?",
            "What is the warranty period of the AquaSense Pure X1?",
            "What is the placement rate of Northbridge graduates?",
            "Why is Mercury the hottest planet in the Solar System?"]
if not st.session_state.chat:
    st.caption("Try one of these:")
    ec = st.columns(len(examples))
    for c, e in zip(ec, examples):
        if c.button(e, use_container_width=True):
            st.session_state.pending_q = e
            st.rerun()

q = st.chat_input("Ask a question about your documents…") or st.session_state.pop("pending_q", None)
if q:
    with st.spinner("Retrieving, generating, verifying…"):
        b = system.pipelines.run_baseline(q, s, use_llm=llm_on)
        m = system.pipelines.run_mitigated(q, s, use_llm=llm_on, draft=b, consistency_check=consistency,
                                           llm_decomposition=llm_decomp)
    st.session_state.chat.append({"q": q, "b": b, "m": m, "compare": compare})
    st.rerun()
