"""A verified failing calculation decides the case over a conditional handed back to the user."""

import pytest

from rag_baseline.citation_contracts import Calculation, CitationAudit, CitedAnswer, ClaimVerdict
from rag_baseline.cited_generation import _evaluate, conditional_to_user
from rag_baseline.entailment_rescue import eligible
from rag_baseline.evidence_spans import segment_chunk
from tests.rag_baseline.test_citation_verifier import claim
from tests.rag_baseline.test_evidence_spans import chunk

CONDITIONAL = ("Você pode ser dispensado do Estágio Docência, desde que comprove experiência "
               "prévia pelo período mínimo de dois semestres.")
FAILING = ("A sua experiência de um semestre não atende ao requisito mínimo de dois semestres "
           "para o doutorado.")
RULE = "No doutorado, a dispensa exige experiência prévia mínima de dois semestres."


@pytest.mark.parametrize("text,expected", [
    (CONDITIONAL, True),
    ("Sim, você pode trancar o curso se estiver dentro do prazo.", True),
    (RULE, False),  # a rule, not addressed to the user
    ("Você pode ser dispensado do estágio.", False),  # no condition
    (FAILING, False),  # no positive modal
])
def test_conditional_to_user(text, expected):
    assert conditional_to_user(text) is expected


def calc_claim(text=FAILING):
    c = claim(text=text, quote="dois semestres (Doutorado)")
    return c.model_copy(update={"basis": "calculation", "calculation": Calculation(
        operation="compare", user_values=[1], norm_value=2, result=None)})


def run(claims, statuses, enabled=True):
    answer = CitedAnswer(claims=claims, answer_type="answer", missing_user_fact=None)
    verdicts = [ClaimVerdict(index=i, status=s, codes=[] if s == "supported" else ["x"], span_ids=[])
                for i, s in enumerate(statuses)]
    audit = CitationAudit()
    spans = {sp.span_id: sp for sp in segment_chunk(chunk("Art. 68. " + RULE), "ufpi-177-2012")}
    out, _, _ = _evaluate(answer, spans, [], lambda *_: [], audit, "first", "",
                          prepared_verdicts=verdicts, infer_calculation=False,
                          calculation_precedence=enabled)
    return out, audit


def user_fact(text):
    return claim(text=text, quote=text).model_copy(update={"basis": "user_fact"})


def test_failing_calculation_drops_the_positive_conditional():
    out, audit = run([user_fact(CONDITIONAL), calc_claim()], ["supported", "supported"])
    assert out[0].status == "rejected" and out[0].codes == ["superseded_by_calculation"]
    assert out[1].status == "supported"
    assert audit.superseded[0]["text"] == CONDITIONAL


@pytest.mark.parametrize("statuses", [["supported", "rejected"]])
def test_rejected_calculation_decides_nothing(statuses):
    out, audit = run([user_fact(CONDITIONAL), calc_claim()], statuses)
    assert out[0].status == "supported" and audit.superseded == []


def test_meeting_calculation_keeps_the_conditional():
    meets = calc_claim("A sua experiência de dois semestres atende ao requisito mínimo.")
    out, _ = run([user_fact(CONDITIONAL), meets], ["supported", "supported"])
    assert out[0].status == "supported"


def test_rules_not_addressed_to_the_user_are_kept():
    out, _ = run([claim(text=RULE, quote=RULE), calc_claim()], ["supported", "supported"])
    assert out[0].status == "supported"


def test_disabled_changes_nothing():
    out, audit = run([user_fact(CONDITIONAL), calc_claim()], ["supported", "supported"], enabled=False)
    assert out[0].status == "supported" and audit.superseded == []


def test_checked_calculation_is_eligible_for_rescue_only_when_enabled():
    rejected = ClaimVerdict(index=0, status="rejected", codes=["quote_too_short", "negation_added"],
                            span_ids=[])
    assert not eligible(rejected, calc_claim())
    assert eligible(rejected, calc_claim(), calculation=True)
    unchecked = rejected.model_copy(update={"codes": ["negation_added", "calculation_threshold_unsupported"]})
    assert not eligible(unchecked, calc_claim(), calculation=True)


QUESTION = ("Sou doutorando e já lecionei por um semestre como professor do ensino superior. "
            "Posso ser dispensado do estágio docência?")


@pytest.mark.parametrize("text,expected", [
    (CONDITIONAL, True),
    ("Você pode ser dispensado, desde que comprove 2 (dois) semestres de experiência.", True),
    (RULE, False),
    ("Você pode trancar o curso se estiver dentro do prazo do calendário.", False),
])
def test_settled_condition(text, expected):
    from rag_baseline.cited_generation import settled_condition

    assert settled_condition(text, QUESTION) is expected


def test_settled_conditional_is_rejected_with_an_actionable_code():
    from rag_baseline.cited_generation import REPAIR_HINTS

    answer = CitedAnswer(claims=[user_fact(CONDITIONAL)], answer_type="answer", missing_user_fact=None)
    verdicts = [ClaimVerdict(index=0, status="supported", codes=[], span_ids=[])]
    audit = CitationAudit()
    spans = {sp.span_id: sp for sp in segment_chunk(chunk("Art. 68. " + RULE), "ufpi-177-2012")}
    out, _, _ = _evaluate(answer, spans, [], lambda *_: [], audit, "first", QUESTION,
                          prepared_verdicts=verdicts, infer_calculation=False,
                          calculation_precedence=True)
    assert out[0].status == "rejected" and out[0].codes == ["condition_settled_by_user"]
    assert "condition_settled_by_user" in REPAIR_HINTS
