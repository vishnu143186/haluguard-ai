"""Shared UI helpers: cached system, settings, styling and reusable renderers."""
from __future__ import annotations

import html

import streamlit as st

from src.config import Settings
from src.evidence_verifier import CONTRADICTED, INSUFFICIENT, SUPPORTED, ClaimVerdict
from src.system import HaluGuardSystem, memory_mb

APP_NAME = "HALUGUARD AI"
TAGLINE = "Intelligent Hallucination Detection & Mitigation System"

VERDICT_STYLE = {
    SUPPORTED: ("Supported", "#16a34a", "✔"),
    CONTRADICTED: ("Contradicted", "#dc2626", "✖"),
    INSUFFICIENT: ("Insufficient evidence", "#d97706", "?"),
}
STATUS_STYLE = {
    "VERIFIED": ("Verified", "#16a34a"),
    "PARTIALLY_VERIFIED": ("Partially verified", "#d97706"),
    "CONFLICTING_EVIDENCE": ("Conflicting evidence", "#7c3aed"),
    "ABSTAINED": ("Abstained", "#64748b"),
    "FULLY_SUPPORTED": ("Fully supported", "#16a34a"),
    "PARTIALLY_UNSUPPORTED": ("Partially unsupported", "#d97706"),
    "HALLUCINATION_DETECTED": ("Hallucination detected", "#dc2626"),
    "SUPPORTED_WITH_CONFLICTS": ("Supported, sources conflict", "#7c3aed"),
    "NO_CLAIMS": ("No checkable claims", "#64748b"),
}


@st.cache_resource(show_spinner="Loading AI models (first run downloads ~400 MB, later runs take seconds)…")
def get_system() -> HaluGuardSystem:
    return HaluGuardSystem()


def get_settings() -> Settings:
    if "settings" not in st.session_state:
        st.session_state.settings = Settings()
    return st.session_state.settings


def use_llm() -> bool:
    return bool(st.session_state.get("use_llm", True)) and get_system().provider.available


CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.hg-hero {padding: 1.4rem 1.6rem; border-radius: 16px;
  background: linear-gradient(135deg, rgba(79,70,229,.16), rgba(14,165,233,.10));
  border: 1px solid rgba(99,102,241,.25); margin-bottom: 1.2rem;}
.hg-hero h1 {margin: 0; font-size: 2.0rem;}
.hg-hero p {margin: .35rem 0 0 0; opacity: .8;}
.hg-card {padding: 1rem 1.1rem; border-radius: 14px; border: 1px solid rgba(128,128,128,.22);
  background: rgba(128,128,128,.06); height: 100%;}
.hg-card .k {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; opacity: .7;}
.hg-card .v {font-size: 1.7rem; font-weight: 700; margin-top: .15rem;}
.hg-card .s {font-size: .82rem; opacity: .7;}
.hg-badge {display:inline-block; padding: .14rem .6rem; border-radius: 999px; font-size: .78rem;
  font-weight: 600; color: white; white-space: nowrap;}
.hg-claim {padding: .75rem .9rem; border-radius: 12px; margin: .45rem 0;
  border: 1px solid rgba(128,128,128,.2); border-left: 5px solid var(--c); background: rgba(128,128,128,.05);}
.hg-claim .t {font-weight: 600;}
.hg-claim .r {font-size: .85rem; opacity: .8; margin-top: .25rem;}
.hg-ev {font-size: .84rem; padding: .45rem .7rem; border-radius: 8px; background: rgba(128,128,128,.09);
  margin-top: .4rem; border-left: 3px solid rgba(128,128,128,.4);}
.hg-src {font-size: .75rem; opacity: .75;}
.hg-step {padding:.6rem .8rem; border-radius:10px; border:1px dashed rgba(99,102,241,.45);
  text-align:center; font-size:.85rem; background: rgba(99,102,241,.06);}
.hg-meter {height: 8px; border-radius: 6px; background: rgba(128,128,128,.2); overflow: hidden;}
.hg-meter > div {height: 100%; border-radius: 6px;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def hero(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="hg-hero"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)


def card(label: str, value, sub: str = "") -> str:
    return f'<div class="hg-card"><div class="k">{esc(label)}</div><div class="v">{esc(value)}</div><div class="s">{esc(sub)}</div></div>'


def cards(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.markdown(card(*it), unsafe_allow_html=True)


def badge(text: str, color: str) -> str:
    return f'<span class="hg-badge" style="background:{color}">{esc(text)}</span>'


def status_badge(status: str) -> str:
    label, color = STATUS_STYLE.get(status, (status, "#64748b"))
    return badge(label, color)


def meter(label: str, value: float | None, color: str = "#4f46e5") -> str:
    if value is None:
        return f'<div class="hg-src">{esc(label)}: <b>n/a</b></div>'
    pct = max(0, min(100, value * 100))
    return (f'<div class="hg-src" style="margin-top:.35rem">{esc(label)}: <b>{value:.2f}</b></div>'
            f'<div class="hg-meter"><div style="width:{pct:.0f}%;background:{color}"></div></div>')


def render_claim(v: ClaimVerdict, show_evidence: bool = True) -> None:
    label, color, icon = VERDICT_STYLE[v.label]
    extra = " " + badge("Sources conflict", "#7c3aed") if v.conflict else ""
    flags = "".join(" " + badge(f.replace("_", " "), "#475569") for f in v.heuristic_flags)
    body = (f'<div class="hg-claim" style="--c:{color}">'
            f'{badge(f"{icon} {label}", color)}{extra}{flags}'
            f'<div class="t" style="margin-top:.35rem">{esc(v.claim)}</div>'
            f'<div class="r">{esc(v.reason)} &nbsp;·&nbsp; P(entail)={v.support_score:.2f} · '
            f'P(contradict)={v.contradiction_score:.2f}</div>')
    if show_evidence and v.best_evidence:
        ev = v.best_evidence
        body += (f'<div class="hg-ev">“{esc(ev.text)}”<div class="hg-src">📄 {esc(ev.filename)} · page {ev.page}'
                 f' · relevance {ev.relevance:.2f}</div></div>')
    if show_evidence and v.conflict and v.conflicting_evidence:
        ce = v.conflicting_evidence
        body += (f'<div class="hg-ev" style="border-left-color:#7c3aed">Conflicting: “{esc(ce.text)}”'
                 f'<div class="hg-src">📄 {esc(ce.filename)} · page {ce.page}</div></div>')
    st.markdown(body + "</div>", unsafe_allow_html=True)


def sidebar_status() -> None:
    system = get_system()
    with st.sidebar:
        st.markdown(f"### 🛡️ {APP_NAME}")
        st.caption(TAGLINE)
        p = system.provider
        if p.available:
            st.success(f"LLM: **{p.name}** · `{p.model}`", icon="☁️")
            st.toggle("Use cloud LLM for answers", value=True, key="use_llm",
                      help="When on, the question and retrieved passages are sent to the provider.")
            if st.session_state.get("use_llm", True):
                st.caption("🔒 Privacy: your question and the retrieved passages (not whole PDFs) "
                           f"are sent to **{p.name}**.")
        else:
            st.info("Offline mode — extractive answers, no data leaves this Mac. "
                    "Set an API key in `.env` to enable an LLM.", icon="💻")
        st.session_state["_status_slot"] = st.empty()


def fill_sidebar_counts() -> None:
    """Called after the page has run, so the counts reflect uploads/deletes made on this run."""
    slot = st.session_state.get("_status_slot")
    if slot is not None:
        system = get_system()
        slot.caption(f"📚 {len(system.store.documents)} documents · {len(system.store)} chunks  \n"
                     f"🧠 Memory: {memory_mb():.0f} MB")


def settings_panel() -> Settings:
    s = get_settings()
    with st.expander("⚙️ Retrieval, verification & abstention thresholds"):
        c1, c2, c3 = st.columns(3)
        s.top_k = c1.slider("Passages retrieved (top-k)", 2, 10, s.top_k)
        s.evidence_relevance_threshold = c1.slider("Stage 1: min claim–evidence similarity", 0.1, 0.8,
                                                   s.evidence_relevance_threshold, 0.05)
        s.support_threshold = c2.slider("Stage 2: entailment threshold (SUPPORTED)", 0.3, 0.95, s.support_threshold, 0.05)
        s.contradiction_threshold = c2.slider("Stage 2: contradiction threshold", 0.3, 0.95,
                                              s.contradiction_threshold, 0.05)
        s.abstain_relevance_threshold = c3.slider("Gate: min evidence answerability", 0.05, 0.9,
                                                  s.abstain_relevance_threshold, 0.05)
        s.answer_support_threshold = c3.slider("Gate: claim-support ratio for full answer", 0.1, 1.0,
                                               s.answer_support_threshold, 0.05)
        s.use_heuristic_checks = c1.checkbox("Numeric / negation mismatch guards", s.use_heuristic_checks)
        s.max_retrieval_rounds = c2.selectbox("Retrieval rounds (incl. retrieve-again)", [1, 2, 3],
                                              index=[1, 2, 3].index(s.max_retrieval_rounds))
        if st.button("Reset to defaults"):
            st.session_state.settings = Settings()
            st.rerun()
        st.caption("Defaults were chosen on a separate development set before the test evaluation.")
    return s


def require_documents() -> bool:
    if len(get_system().store) == 0:
        st.warning("No documents indexed yet. Go to **Document Management** to upload PDFs or load the sample corpus.")
        if st.button("📥 Load the 4 sample PDFs now"):
            with st.spinner("Indexing sample PDFs…"):
                get_system().load_sample_documents(get_settings())
            st.rerun()
        return False
    return True
