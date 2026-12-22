"""Checks retrieval and the safety rules around the AI.

The AI is replaced by a stand-in here, so these tests are free and offline.
Real answers are measured by evaluation/evaluate.py.
"""
import pytest

import rag
from llm import BackendError, Citation, ModelAnswer

ATTENDANCE = "85% attendance is required for course promotion and appearing for the semester-end exam."


def reply(monkeypatch, status, answer, quotes):
    def fake(prompt):
        fake.prompt = prompt
        return ModelAnswer(evidence_status=status, answer=answer,
                           citations=[Citation(passage_id="P1", quote=q) for q in quotes])
    monkeypatch.setattr(rag, "call_llm", fake)
    return fake


@pytest.mark.parametrize("question, evidence", [
    ("Can I skip classes if my CGPA is above 9?", ["9.00 or higher"]),
    ("What does 72% get, and when is relative grading used?", ["70 - 79", "equal to 25"]),
    ("What is the credit limit in a semester and in the summer term?", ["per semester is 30", "summer term is 12"]),
    ("What happens if someone else writes my exam?", ["Impersonation during"]),
    ("Does betterment affect an Honors degree?", ["if they opt for the betterment option"]),
])
def test_retrieval_finds_the_rule(question, evidence):
    texts = [p["text"] for p in rag.get_retriever().search(rag.split_question(question))]
    for needed in evidence:
        assert any(needed in t for t in texts), needed


def test_answer_has_the_agreed_format(monkeypatch):
    fake = reply(monkeypatch, "supported", "You need **85%** attendance [P1] (P1, P7).", [ATTENDANCE])
    out = rag.answer_question("What is the minimum attendance?")
    assert out["evidence_status"] == "supported" and out["evidence_coverage"] == "strong"
    assert out["answer"] == "You need **85%** attendance."
    source = out["sources"][0]
    assert source["page"] in (11, 27) and ATTENDANCE in source["excerpt"] and source["section"]
    assert ATTENDANCE in fake.prompt


def test_invented_quote_is_refused(monkeypatch):
    reply(monkeypatch, "supported", "You need 60%.", ["60% attendance is enough for every student."])
    out = rag.answer_question("What is the minimum attendance?")
    assert out["answer"] == rag.NOT_AVAILABLE and out["sources"] == []
    assert out["evidence_status"] == "insufficient"


def test_partly_invented_quotes_lower_the_trust(monkeypatch):
    reply(monkeypatch, "supported", "You need 85%.", [ATTENDANCE, "Parents must sign a form."])
    out = rag.answer_question("What is the minimum attendance?")
    assert len(out["sources"]) == 1 and out["evidence_coverage"] == "partial" and out["notes"]


def test_unprinted_number_lowers_the_trust(monkeypatch):
    reply(monkeypatch, "supported", "You need 85% and pay Rs. 7777.", [ATTENDANCE])
    out = rag.answer_question("What is the minimum attendance?")
    assert out["evidence_coverage"] == "partial" and "7777" in out["notes"][0]


def test_unsupported_question_has_exact_message_and_no_sources(monkeypatch):
    reply(monkeypatch, "insufficient", "Paris", [ATTENDANCE])
    out = rag.answer_question("What is the capital of France?")
    assert out == dict(answer=rag.NOT_AVAILABLE, sources=[], evidence_status="insufficient",
                       evidence_coverage="insufficient")


def test_quote_page_is_correct_when_a_rule_crosses_pages():
    chunk = next(c for c in rag.get_retriever().chunks.values() if "Clause 3: Copying" in c["text"])
    assert rag.locate_quote("Copying from any unauthorized material", chunk)[0][0] == 20
    assert rag.locate_quote("cancellation of the exam performance in that subject, and a fine of Rs. 1000", chunk)[0][0] == 21


@pytest.mark.parametrize("kind", ["no_key", "quota", "network"])
def test_api_failure_is_reported_not_guessed(monkeypatch, kind):
    def broken(prompt):
        raise BackendError(kind, "Service problem.")
    monkeypatch.setattr(rag, "call_llm", broken)
    out = rag.answer_question("What is the minimum attendance?")
    assert out["error"] == kind and out["sources"] == [] and out["related"]
    assert out["evidence_status"] == "insufficient"


def test_empty_question():
    assert rag.answer_question("   ")["error"] == "empty"


def test_comparison_sends_evidence_for_both_sides(monkeypatch):
    fake = reply(monkeypatch, "supported", "They differ.", ["Double Major degree can be awarded if student earns 40 additional credits"])
    out = rag.compare_rules("Minor degree", "Double Major degree")
    assert "earn an additional 20 credits" in fake.prompt and "earns 40 additional credits" in fake.prompt
    assert out["sources"][0]["page"] == 4


def test_scenario_uses_the_backend(monkeypatch):
    fake = reply(monkeypatch, "partial", "It depends.", ["Up to 10% condonation by Principal, College of Engineering"])
    out = rag.analyze_scenario("I have 78% attendance due to a medical emergency.")
    assert "What still needs confirming" in fake.prompt and out["sources"][0]["page"] == 11


def test_quote_over_a_page_break_is_shown_with_both_pages():
    chunk = next(c for c in rag.get_retriever().chunks.values() if "Clause 3: Copying" in c["text"])
    found = rag.locate_quote("palm computers) during the exam. Penalty: Expulsion from the examination hall, "
                             "cancellation of the exam performance in that subject, and a fine of Rs. 1000.", chunk)
    assert [page for page, _ in found] == [20, 21]
    assert "Clause 3" in found[0][1] and "Rs. 1000" in found[1][1] and "Rs. 1000" not in found[0][1]


def test_shortened_table_row_is_matched_but_a_wrong_one_is_not():
    chunk = next(c for c in rag.get_retriever().chunks.values() if "Percentage of marks: 70 - 79" in c["text"])
    assert "Very Good" in rag.locate_quote("Very Good | A | 8 | 70 - 79", chunk)[0][1]
    assert rag.locate_quote("Very Good | A | 9 | 70 - 79", chunk) == []


def test_citation_notes_are_removed_from_the_text():
    text = ("Top 1% may change【P2】 (P3, \u201cTop 1% (based on CGPA) students\u201d). Seats matter (P1).\n"
            "**P2 Clause (e)** applies.\n\n**Citations**:\n- P1: \"text\"")
    assert rag.tidy(text) == "Top 1% may change. Seats matter.\n**Clause (e)** applies."


def test_answer_without_quotes_gets_a_second_attempt(monkeypatch):
    drafts = [ModelAnswer(evidence_status="supported", answer="85%", citations=[]),
              ModelAnswer(evidence_status="supported", answer="85%", citations=[Citation(passage_id="P1", quote=ATTENDANCE)])]
    monkeypatch.setattr(rag, "call_llm", lambda prompt: drafts.pop(0))
    assert rag.answer_question("What is the minimum attendance?")["evidence_status"] == "supported"


def test_invented_figure_is_replaced_by_a_clean_second_attempt(monkeypatch):
    quote = [Citation(passage_id="P1", quote=ATTENDANCE)]
    drafts = [ModelAnswer(evidence_status="supported", answer="85% and below 8.75", citations=quote),
              ModelAnswer(evidence_status="supported", answer="85%", citations=quote)]
    monkeypatch.setattr(rag, "call_llm", lambda prompt: drafts.pop(0))
    out = rag.answer_question("What is the minimum attendance?")
    assert out["answer"] == "85%" and out["evidence_coverage"] == "strong"
