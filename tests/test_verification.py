from src.answer_generator import sanitize_citations
from src.claim_extractor import extract_claims
from src.evidence_verifier import CONTRADICTED, INSUFFICIENT, SUPPORTED, negation_conflict, numeric_conflict


def test_claim_extraction():
    claims = extract_claims("According to the documents, the fee is 500 rupees [S1]; the curfew is 9:30 p.m. [S2] "
                            "Is that clear?")
    assert [c.text for c in claims] == ["The fee is 500 rupees.", "The curfew is 9:30 p.m."]
    assert claims[0].cited_labels == ["S1", "S2"]


def test_fabricated_citations_removed():
    text, cited, removed = sanitize_citations("A [S1]. B [S9]. C [S2].", {"S1", "S2"})
    assert removed == 1 and cited == ["S1", "S2"] and "[S9]" not in text


def test_heuristic_guards():
    assert numeric_conflict("The Pure X1 comes with a 3-year warranty.", "The Pure X1 comes with a 2-year comprehensive warranty.")
    assert not numeric_conflict("The library has 200 chairs.", "Mars has two small moons.")
    assert negation_conflict("Mobile phones are permitted inside examination halls.",
                             "Mobile phones and smart watches are not permitted inside examination halls.")


def test_three_way_verdicts(system, settings):
    v = system.verifier
    assert v.verify_claim("The library is closed on Sundays.", [], settings).label == SUPPORTED
    assert v.verify_claim("Mars has three moons.", [], settings).label == CONTRADICTED
    assert v.verify_claim("Jupiter is the smallest planet in the Solar System.", [], settings).label == CONTRADICTED
    assert v.verify_claim("Northbridge has a placement rate of 95 percent.", [], settings).label == INSUFFICIENT


def test_cross_document_conflict_flagged(system, settings):
    r = system.verifier.verify_claim("The Pure X1 comes with a 2-year comprehensive warranty.", [], settings)
    assert r.label == SUPPORTED and r.conflict
    assert r.best_evidence.filename != r.conflicting_evidence.filename


def test_similarity_alone_is_not_support(system, settings):
    """A claim can be highly similar to evidence and still be contradicted."""
    r = system.verifier.verify_claim("Students must maintain a minimum attendance of 60 percent in every course.",
                                     [], settings)
    assert r.label == CONTRADICTED
    assert max(e.relevance for e in r.evidence) > 0.75   # very similar, still false


def test_citation_after_full_stop_stays_with_its_sentence():
    claims = extract_claims("Mars has two small moons. [S1] Venus is the hottest planet. [S2][S3]")
    assert [c.cited_labels for c in claims] == [["S1"], ["S2", "S3"]]
    assert [c.text for c in claims] == ["Mars has two small moons.", "Venus is the hottest planet."]
