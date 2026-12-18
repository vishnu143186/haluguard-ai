def test_answerable_question_verified(system, settings):
    q = "How many moons does Mars have?"
    b = system.pipelines.run_baseline(q, settings, use_llm=False)
    m = system.pipelines.run_mitigated(q, settings, use_llm=False, draft=b)
    assert m.decision == "ANSWER" and m.status == "VERIFIED"
    assert "Phobos" in m.final_answer and m.citations[0]["filename"] == "solar_system_fact_sheet.pdf"


def test_unanswerable_question_abstains_but_baseline_answers(system, settings):
    q = "What is the placement rate of Northbridge graduates?"
    b = system.pipelines.run_baseline(q, settings, use_llm=False)
    m = system.pipelines.run_mitigated(q, settings, use_llm=False, draft=b)
    assert not b.abstained            # baseline always produces something
    assert m.decision == "ABSTAIN" and m.rounds == 2   # tried retrieving again first


def test_conflict_disclosed(system, settings):
    q = "What is the warranty period of the AquaSense Pure X1?"
    m = system.pipelines.run_mitigated(q, settings, use_llm=False)
    assert m.status == "CONFLICTING_EVIDENCE" and "disagree" in m.final_answer


def test_contradicted_claims_removed_from_hallucinated_answer(system, settings):
    passages = system.retriever.retrieve("library opening hours", 5)
    rep = system.detector.detect("The library is open on Sundays. The library is closed on Sundays.", passages, settings)
    assert rep.contradicted == 1 and rep.supported == 1 and rep.verdict == "HALLUCINATION_DETECTED"
