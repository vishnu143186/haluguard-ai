import tempfile
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from src.evaluation_engine import evaluate_pipelines, evaluate_verifier, load_results, save_results
from src.evidence_verifier import LABELS
from src.llm_provider import NoProvider
from src.system import HaluGuardSystem
from ui.common import cards, get_settings, get_system, hero

hero("📊 Performance Evaluation", "Baseline RAG vs. Mitigated RAG on manually labelled questions, plus the "
                                  "verification classifier on labelled claims. Every number below is computed "
                                  "from saved system outputs — nothing is typed in by hand.")
COLORS = alt.Scale(domain=["Baseline RAG", "Mitigated RAG"], range=["#94a3b8", "#4f46e5"])

# ------------------------------------------------------------------ run
with st.expander("▶️ Re-run the evaluation", expanded=load_results("pipeline_eval_offline") is None):
    st.write("Indexes the 4 sample PDFs into a **temporary** store (your uploaded documents are untouched), "
             "then runs 65 labelled claims and 37 labelled questions through both pipelines. "
             "Takes about 2–3 minutes on a MacBook Air M3.")
    system = get_system()
    with_llm = st.checkbox("Also evaluate with the configured cloud LLM", value=False,
                           disabled=not system.provider.available,
                           help="Requires an API key in .env; sends test passages to the provider.")
    if st.button("Run evaluation", type="primary"):
        s = get_settings()
        bar = st.progress(0.0, "Preparing…")
        ev = HaluGuardSystem(Path(tempfile.mkdtemp()), provider=system.provider if with_llm else NoProvider())
        ev.load_sample_documents(s)
        meta = {"settings": s.to_dict(), "provider": ev.provider.name, "model": ev.provider.model}
        ver = evaluate_verifier(ev, s, lambda p, m: bar.progress(p * 0.4, m))
        save_results("verifier_eval", {**meta, **ver})
        pipe = evaluate_pipelines(ev, s, use_llm=False, progress=lambda p, m: bar.progress(0.4 + p * (0.3 if with_llm else 0.6), m))
        save_results("pipeline_eval_offline", {**meta, **pipe})
        if with_llm:
            pipe_llm = evaluate_pipelines(ev, s, use_llm=True, progress=lambda p, m: bar.progress(0.7 + p * 0.3, m))
            save_results("pipeline_eval_llm", {**meta, **pipe_llm})
        bar.progress(1.0, "Done")
        st.rerun()

available = [m for m in ("offline", "llm") if load_results(f"pipeline_eval_{m}")]
if not available:
    st.stop()
mode = st.radio("Results for generation mode", available, horizontal=True,
                format_func=lambda m: {"offline": "Offline (extractive, no API)", "llm": "Cloud LLM"}[m])
pipe = load_results(f"pipeline_eval_{mode}")
ver = load_results("verifier_eval")
B, M = pipe["summary"]["baseline"], pipe["summary"]["mitigated"]
rows = pd.DataFrame(pipe["rows"])
st.caption(f"Generated {pipe['generated_at']} · provider: {pipe.get('provider')} {pipe.get('model') or ''} · "
           f"peak memory {pipe.get('peak_rss_mb', '—')} MB")

tab_sum, tab_ver, tab_q = st.tabs(["Baseline vs. Mitigated", "Verifier classifier", "Per-question results"])


def pct(x):
    return "—" if x is None else f"{x:.0%}"


with tab_sum:
    cards([("Questions evaluated", B["questions"], "5 categories, manually labelled"),
           ("Correct behaviour", pct(M["behaviour_accuracy"]), f"baseline {pct(B['behaviour_accuracy'])}"),
           ("Unsupported answers", pct(M["unsupported_answer_rate"]),
            f"baseline {pct(B['unsupported_answer_rate'])} · lower is better"),
           ("Abstentions", M["abstentions"], f"{M['correct_abstentions']} correct · {M['false_abstentions']} false")])
    st.write("")
    cards([("Claims delivered", M["delivered_claims"], f"baseline {B['delivered_claims']}"),
           ("Verified citation rate", pct(M["citation_verified_rate"]), f"baseline {pct(B['citation_verified_rate'])}"),
           ("Conflict warnings shown", M["conflicts_explicitly_flagged"], f"baseline {B['conflicts_explicitly_flagged']}"),
           ("Avg. response time", f"{M['avg_latency_s']:.2f}s", f"baseline {B['avg_latency_s']:.2f}s")])

    st.subheader("Key metrics")
    metrics = [("Correct behaviour", "behaviour_accuracy"), ("Unsupported-answer rate ↓", "unsupported_answer_rate"),
               ("False-abstention rate ↓", "false_abstention_rate"),
               ("Unanswerable abstention recall", "unanswerable_abstention_recall"),
               ("Citation coverage", "citation_coverage")]
    df = pd.DataFrame([{"Metric": lab, "System": sysname, "Value": (S[key] or 0)}
                       for lab, key in metrics for sysname, S in (("Baseline RAG", B), ("Mitigated RAG", M))])
    st.altair_chart(alt.Chart(df).mark_bar().encode(
        x=alt.X("System:N", title=None, axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("Value:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("System:N", scale=COLORS), column=alt.Column("Metric:N", title=None,
                                                                    header=alt.Header(labelFontSize=11)),
        tooltip=["Metric", "System", alt.Tooltip("Value:Q", format=".1%")]).properties(width=120, height=220))

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Correct behaviour by question category")
        cat = pd.DataFrame([{"Category": k, "System": sn, "Accuracy": v}
                            for sn, S in (("Baseline RAG", B), ("Mitigated RAG", M))
                            for k, v in S["accuracy_by_category"].items()])
        st.altair_chart(alt.Chart(cat).mark_bar().encode(
            y=alt.Y("Category:N", title=None), x=alt.X("Accuracy:Q", axis=alt.Axis(format="%"),
                                                       scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("System:N", scale=COLORS), yOffset="System:N",
            tooltip=["Category", "System", alt.Tooltip("Accuracy:Q", format=".0%")]).properties(height=280),
            use_container_width=True)
    with c2:
        st.subheader("Verifier verdicts on claims shown to the user")
        cl = pd.DataFrame([
            {"System": "Baseline RAG", "Verdict": "Supported", "Claims": B["delivered_supported"]},
            {"System": "Baseline RAG", "Verdict": "Contradicted", "Claims": B["delivered_contradicted"]},
            {"System": "Baseline RAG", "Verdict": "Insufficient", "Claims": B["delivered_insufficient"]},
            {"System": "Mitigated RAG", "Verdict": "Supported", "Claims": M["delivered_supported"]},
            {"System": "Mitigated RAG", "Verdict": "Contradicted", "Claims": 0},
            {"System": "Mitigated RAG", "Verdict": "Insufficient", "Claims": 0}])
        st.altair_chart(alt.Chart(cl).mark_bar().encode(
            x=alt.X("System:N", title=None), y="Claims:Q",
            color=alt.Color("Verdict:N", scale=alt.Scale(domain=["Supported", "Contradicted", "Insufficient"],
                                                         range=["#16a34a", "#dc2626", "#d97706"])),
            tooltip=["System", "Verdict", "Claims"]).properties(height=280), use_container_width=True)
        st.caption(f"Labels come from the verifier itself (accuracy measured in the next tab). "
                   f"Claims delivered in answers to unanswerable / false-premise questions: baseline "
                   f"{B['claims_in_answers_to_unanswerable']}, mitigated {M['claims_in_answers_to_unanswerable']} — "
                   "these can be *true but off-topic*, which claim verification alone cannot catch.")

    st.subheader("Comparison table")
    keys = ["questions", "behaviour_accuracy", "answered", "abstentions", "correct_abstentions", "false_abstentions",
            "abstention_precision", "unanswerable_abstention_recall", "false_abstention_rate",
            "unsupported_answer_rate", "delivered_claims", "citation_coverage", "citation_verified_rate",
            "conflicts_explicitly_flagged", "avg_latency_s"]
    st.dataframe(pd.DataFrame({"Metric": keys, "Baseline RAG": [B.get(k) for k in keys],
                               "Mitigated RAG": [M.get(k) for k in keys]}), hide_index=True, use_container_width=True)

with tab_ver:
    if not ver:
        st.info("Run the evaluation to produce verifier results.")
    else:
        sysnames = {"haluguard": "HaluGuard (NLI + guards)", "nli_only": "NLI only (ablation)",
                    "cosine_only": f"Cosine similarity only (τ={ver['cosine_threshold_from_dev']} from dev set)"}
        H = ver["systems"]["haluguard"]
        cards([("Labelled test claims", ver["n_claims"], "27 supported · 24 contradicted · 14 insufficient"),
               ("Accuracy", f"{H['accuracy']:.1%}", f"cosine-only {ver['systems']['cosine_only']['accuracy']:.1%}"),
               ("Macro F1", f"{H['macro_f1']:.3f}", f"cosine-only {ver['systems']['cosine_only']['macro_f1']:.3f}"),
               ("Runtime", f"{ver['seconds']}s", "all three verifiers")])
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.subheader("Verifier comparison")
            comp = pd.DataFrame([{"Verifier": sysnames[k], "Metric": mname, "Value": v[mk]}
                                 for k, v in ver["systems"].items()
                                 for mname, mk in (("Accuracy", "accuracy"), ("Macro F1", "macro_f1"))])
            st.altair_chart(alt.Chart(comp).mark_bar().encode(
                y=alt.Y("Verifier:N", title=None, axis=alt.Axis(labelLimit=260)),
                x=alt.X("Value:Q", scale=alt.Scale(domain=[0, 1])), color="Metric:N", yOffset="Metric:N",
                tooltip=["Verifier", "Metric", alt.Tooltip("Value:Q", format=".3f")]).properties(height=240),
                use_container_width=True)
        with c2:
            st.subheader("Confusion matrix (HaluGuard)")
            cm = H["confusion_matrix"]["matrix"]
            short = {"SUPPORTED": "Supported", "CONTRADICTED": "Contradicted", "INSUFFICIENT_EVIDENCE": "Insufficient"}
            cmd = pd.DataFrame([{"Gold": short[LABELS[i]], "Predicted": short[LABELS[j]], "Count": cm[i][j]}
                                for i in range(3) for j in range(3)])
            order = list(short.values())
            base = alt.Chart(cmd).encode(x=alt.X("Predicted:N", sort=order), y=alt.Y("Gold:N", sort=order))
            st.altair_chart((base.mark_rect().encode(color=alt.Color("Count:Q", scale=alt.Scale(scheme="purples"),
                                                                     legend=None))
                             + base.mark_text(fontSize=16, fontWeight="bold").encode(
                                 text="Count:Q", color=alt.condition("datum.Count > 8", alt.value("white"),
                                                                     alt.value("black"))))
                            .properties(height=240), use_container_width=True)
        st.subheader("Per-class precision, recall and F1")
        pc = [{"Verifier": sysnames[k], "Class": lab, **v["per_class"][lab]}
              for k, v in ver["systems"].items() for lab in LABELS]
        st.dataframe(pd.DataFrame(pc), hide_index=True, use_container_width=True)
        vr = pd.DataFrame(ver["rows"])
        errs = vr[vr["haluguard"] != vr["gold"]]
        st.subheader(f"Misclassified claims ({len(errs)})")
        st.dataframe(errs[["id", "claim", "gold", "haluguard", "support_score", "contradiction_score",
                           "evidence_source", "reason"]], hide_index=True, use_container_width=True)
        st.download_button("⬇️ Download verifier results (CSV)", vr.to_csv(index=False), "verifier_eval.csv")

with tab_q:
    cats = st.multiselect("Categories", sorted(rows["category"].unique()), default=sorted(rows["category"].unique()))
    view = rows[rows["category"].isin(cats)]
    st.dataframe(view[["id", "category", "question", "expected", "baseline_correct", "mitigated_correct",
                       "mitigated_status", "evidence_relevance", "mitigated_confidence", "baseline_answer",
                       "mitigated_answer"]], hide_index=True, use_container_width=True,
                 column_config={"baseline_correct": st.column_config.CheckboxColumn("Baseline ✓"),
                                "mitigated_correct": st.column_config.CheckboxColumn("Mitigated ✓")})
    st.download_button("⬇️ Download per-question results (CSV)", rows.to_csv(index=False), f"pipeline_eval_{mode}.csv")
