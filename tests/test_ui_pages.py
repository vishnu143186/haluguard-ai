"""Headless smoke test of every Streamlit page (Streamlit AppTest): each page must render without exceptions,
and the main interactive flows (ask a question, detect hallucinations, verify a claim) must work."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["home", "documents", "chatbot", "detection", "verification", "evaluation", "architecture", "about"]

def _app(page: str) -> AppTest:
    """Run the real entry point (app.py, with st.navigation) and switch to one page."""
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
    at.switch_page(f"ui/views/{page}.py")
    return at


def _needs_documents():
    from src.config import VECTOR_STORE_DIR
    import json
    docs = VECTOR_STORE_DIR / "documents.json"
    if not docs.exists() or not json.loads(docs.read_text()):
        pytest.skip("No documents in the app's vector store - load the sample PDFs in the app first")


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = _app(page).run()
    assert not at.exception, [e.value for e in at.exception]


def test_detection_flow():
    _needs_documents()
    at = _app("detection").run()
    next(sb for sb in at.selectbox if sb.label == "Load an example").select("Hallucinated: Solar System").run()
    next(b for b in at.button if "Detect" in b.label).click().run()
    assert not at.exception
    md = " ".join(m.value for m in at.markdown)
    assert "Contradicted" in md and "Supported" in md


def test_verification_flow():
    _needs_documents()
    at = _app("verification").run()
    next(b for b in at.button if "Verify claim" in b.label).click().run()
    assert not at.exception
    assert "Contradicted" in " ".join(m.value for m in at.markdown)   # default claim: 60% attendance (false)


def test_chat_flow():
    _needs_documents()
    at = _app("chatbot").run()
    at.chat_input[0].set_value("What is the placement rate of Northbridge graduates?").run()
    assert not at.exception
    assert "Abstained" in " ".join(m.value for m in at.markdown)
