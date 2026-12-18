"""Shared fixtures: one HaluGuard system (offline mode) over the sample corpus in a temp store."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import SAMPLE_PDF_DIR, Settings  # noqa: E402
from src.llm_provider import NoProvider  # noqa: E402


@pytest.fixture(scope="session")
def system(tmp_path_factory):
    from src.system import HaluGuardSystem
    if not list(SAMPLE_PDF_DIR.glob("*.pdf")):
        import subprocess
        subprocess.run([sys.executable, str(ROOT / "scripts" / "make_sample_pdfs.py")], check=True)
    s = HaluGuardSystem(tmp_path_factory.mktemp("store"), provider=NoProvider())
    s.load_sample_documents()
    return s


@pytest.fixture
def settings():
    return Settings()
