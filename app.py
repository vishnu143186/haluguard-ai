"""HALUGUARD AI — Streamlit entry point.

Run:  streamlit run app.py
"""
import src  # noqa: F401  (must be first: fixes torch/faiss OpenMP import order on macOS)

import streamlit as st

st.set_page_config(page_title="HaluGuard AI", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

from ui.common import fill_sidebar_counts, inject_css, sidebar_status  # noqa: E402

inject_css()

pages = {
    "Overview": [
        st.Page("ui/views/home.py", title="Home Dashboard", icon="🏠", default=True),
        st.Page("ui/views/documents.py", title="Document Management", icon="📚"),
    ],
    "Hallucination Mitigation": [
        st.Page("ui/views/chatbot.py", title="RAG Chatbot", icon="💬"),
        st.Page("ui/views/detection.py", title="Hallucination Detection", icon="🔎"),
        st.Page("ui/views/verification.py", title="Claim Verification", icon="⚖️"),
    ],
    "Research": [
        st.Page("ui/views/evaluation.py", title="Performance Evaluation", icon="📊"),
        st.Page("ui/views/architecture.py", title="System Architecture", icon="🏗️"),
        st.Page("ui/views/about.py", title="About Project", icon="🎓"),
    ],
}
nav = st.navigation(pages)
sidebar_status()
try:
    nav.run()
finally:
    fill_sidebar_counts()
