from src.vector_store import VectorStore


def test_index_matches_metadata(system):
    assert system.store.index.ntotal == len(system.store.chunks) == len(system.store.embeddings)
    assert len(system.store.documents) == 4


def test_relevant_page_ranked_first(system, settings):
    cases = {
        "What is the minimum attendance required?": ("northbridge_student_handbook_2025.pdf", 1),
        "When is the library open on Saturdays?": ("northbridge_student_handbook_2025.pdf", 3),
        "Which planet is the hottest?": ("solar_system_fact_sheet.pdf", 1),
        "How much does the purifier weigh?": ("aquasense_x1_spec_v1_2024.pdf", 2),
    }
    for q, (fname, page) in cases.items():
        top = system.retriever.retrieve(q, settings.top_k)[0]
        assert (top.filename, top.page) == (fname, page), q


def test_answerability_separates_unanswerable(system, settings):
    good = system.retriever.retrieve("How many moons does Mars have?", 3)[0].answerability
    bad = system.retriever.retrieve("What is the placement rate of Northbridge graduates?", 3)[0].answerability
    assert good > 0.9 and bad < settings.abstain_relevance_threshold


def test_persistence_roundtrip(system):
    reloaded = VectorStore(system.store.dir)
    assert len(reloaded) == len(system.store)
    assert reloaded.documents.keys() == system.store.documents.keys()


def test_exclude_ids(system):
    first = system.retriever.retrieve("warranty", 2)
    again = system.retriever.retrieve("warranty", 2, exclude_ids={p.chunk_id for p in first})
    assert not {p.chunk_id for p in first} & {p.chunk_id for p in again}
