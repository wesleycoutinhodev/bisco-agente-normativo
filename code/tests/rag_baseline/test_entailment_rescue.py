"""Rescue-only entailment check for claims rejected as literal-inference mismatches."""

import json
from types import SimpleNamespace

import pytest

from rag_baseline.citation_contracts import CitationAudit, CitedAnswer
from rag_baseline.citation_verifier import verify_claim
from rag_baseline.entailment_rescue import eligible, grounded
from rag_baseline.evidence_spans import segment_chunk
from tests.rag_baseline.test_citation_verifier import claim
from tests.rag_baseline.test_cited_generation import grounding, payload, service
from tests.rag_baseline.test_evidence_spans import chunk

QUESTION = "Meu curso reserva os dois últimos períodos para estágio; preciso esperar chegar neles?"
QUOTE = ("Nos cursos que reservam os dois últimos períodos para estágio, serão considerados os "
         "períodos letivos imediatamente anteriores.")
TEXT = ("Não é necessário esperar chegar aos dois últimos períodos, pois serão considerados os "
        "períodos letivos imediatamente anteriores.")
DECISIVE = "serão considerados os períodos letivos imediatamente anteriores"


class Judge:
    def __init__(self, votes=("decorre",) * 3, excerpt=DECISIVE, responses=()):
        self.votes, self.excerpt = list(votes), excerpt
        self.responses = list(responses)
        self.calls = []

    async def structured_chat(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["schema_name"] == "CitedAnswer":
            return self.responses.pop(0)
        assert kwargs["schema_name"] == "Entailment"
        return json.dumps(dict(trecho=self.excerpt, justificativa="regra do caput",
                               veredito=self.votes.pop(0)))


def evidence():
    c = chunk("Art. 40. " + QUOTE)
    return c, {s.span_id: s for s in segment_chunk(c, "ufpi-177-2012")}


async def evaluate(client, item=None, enabled=True):
    from rag_baseline.cited_generation import _evaluate_async

    _, spans = evidence()
    answer = CitedAnswer(claims=[item or claim(text=TEXT, quote=QUOTE)],
                         answer_type="answer", missing_user_fact=None)
    audit = CitationAudit()
    verdicts, _, _ = await _evaluate_async(
        SimpleNamespace(openrouter=client, llm_model="llm"), answer, spans, [],
        lambda *_: [], audit, "first", QUESTION, modulo_enabled=False,
        entailment_enabled=enabled, infer_calculation=False)
    return verdicts[0], audit


def test_premise_the_claim_is_rejected_only_for_the_added_negation():
    _, spans = evidence()
    verdict = verify_claim(claim(text=TEXT, quote=QUOTE), spans, question=QUESTION,
                           infer_calculation=False)
    assert verdict.status == "rejected" and verdict.codes == ["negation_added"]
    assert eligible(verdict, claim(text=TEXT, quote=QUOTE))


@pytest.mark.asyncio
async def test_unanimous_grounded_entailment_rescues_and_is_audited():
    client = Judge()
    verdict, audit = await evaluate(client)
    assert verdict.status == "supported" and verdict.codes == []
    entry = audit.entailment[0]
    assert entry["accepted"] is True and entry["codes"] == ["negation_added"]
    assert len(client.calls) == 3
    assert {c["temperature"] for c in client.calls} == {0.7}
    prompt = client.calls[0]["user_prompt"]
    assert f"PERGUNTA:\n{QUESTION}" in prompt and QUOTE in prompt and TEXT in prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("votes", [("decorre", "decorre", "nao_decorre"),
                                   ("decorre", "contradiz", "decorre")])
async def test_one_dissenting_sample_keeps_the_rejection(votes):
    verdict, audit = await evaluate(Judge(votes=votes))
    assert verdict.status == "rejected" and verdict.codes == ["negation_added"]
    assert audit.entailment[0]["accepted"] is False


@pytest.mark.asyncio
async def test_ungrounded_excerpt_keeps_the_rejection():
    verdict, _ = await evaluate(Judge(excerpt="o aluno pode solicitar a qualquer tempo"))
    assert verdict.status == "rejected"


@pytest.mark.asyncio
async def test_other_codes_are_not_eligible_and_make_no_call():
    client = Judge()
    bad = claim(text="O prazo é de 99 dias.", quote=QUOTE)
    verdict, audit = await evaluate(client, bad)
    assert verdict.status == "rejected" and "number_not_in_quotes" in verdict.codes
    assert client.calls == [] and audit.entailment == []


@pytest.mark.asyncio
async def test_supported_claims_are_never_judged():
    client = Judge()
    verdict, audit = await evaluate(client, claim(text=QUOTE, quote=QUOTE))
    assert verdict.status == "supported"
    assert client.calls == [] and audit.entailment == []


@pytest.mark.asyncio
async def test_disabled_makes_no_call():
    client = Judge()
    verdict, audit = await evaluate(client, enabled=False)
    assert verdict.status == "rejected" and client.calls == [] and audit.entailment == []


@pytest.mark.asyncio
async def test_provider_error_keeps_the_rejection():
    class Broken(Judge):
        async def structured_chat(self, **kwargs):
            raise RuntimeError("offline")

    verdict, audit = await evaluate(Broken())
    assert verdict.status == "rejected"
    assert audit.entailment[0]["accepted"] is False


def test_grounding_needs_three_words_inside_the_cited_text():
    assert grounded(DECISIVE, [QUOTE])
    assert not grounded("serão considerados", [QUOTE])
    assert not grounded("períodos podem ser antecipados livremente", [QUOTE])


@pytest.mark.asyncio
async def test_pipeline_flag_enables_the_rescue(monkeypatch):
    monkeypatch.setenv("ENTAILMENT_RESCUE", "true")
    c, _ = evidence()
    client = Judge(responses=[payload(claim(text=TEXT, quote=QUOTE))])
    result = await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert result.citation_audit["entailment"][0]["accepted"] is True
    assert result.citation_audit["action"] == "accepted"


def test_an_excerpt_may_run_across_the_displayed_lines_of_the_provision():
    head, item = "Compete ao Colegiado Simples:", "apreciar e deliberar sobre recursos em primeira instância;"
    assert grounded(f"{head} {item}", [head, item])
    assert not grounded(f"{head} julgar sozinho qualquer recurso", [head, item])


def test_repair_hints_cover_observed_codes_and_skip_unknown():
    from rag_baseline.cited_generation import REPAIR_HINTS, repair_hints

    observed = ["negation_added", "guard:absence_claim", "guard:deadline_mismatch",
                "guard:dropped_scope_condition", "comparison_side_missing", "number_not_in_quotes"]
    assert all(code in REPAIR_HINTS for code in observed)
    assert repair_hints(["negation_added", "negation_added", "codigo_novo"]) == [REPAIR_HINTS["negation_added"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_repair_request_carries_hints_only_when_enabled(monkeypatch, enabled):
    monkeypatch.setenv("REPAIR_FEEDBACK", str(enabled).lower())
    c, _ = evidence()
    bad = claim(text="O prazo é de 99 dias.", quote=QUOTE)
    good = claim(text=QUOTE, quote=QUOTE)
    client = Judge(responses=[payload(bad), payload(good)])
    result = await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    rejected = result.citation_audit["repair"]["request"]["rejected_claims"][0]
    assert ("como_corrigir" in rejected) is enabled
    if enabled:
        assert any("número" in hint for hint in rejected["como_corrigir"])


def test_near_copy_cannot_flip_polarity_or_numbers():
    source = ["O aluno poderá solicitar o cancelamento da matrícula no prazo de 30 dias."]
    assert grounded("O aluno poderá solicitar o cancelamento da matricula no prazo de 30 dias", source)
    assert not grounded("O aluno não poderá solicitar o cancelamento da matrícula no prazo de 30 dias", source)
    assert not grounded("O aluno poderá solicitar o cancelamento da matrícula no prazo de 60 dias", source)


def test_rescue_never_erases_a_code_added_after_eligibility():
    from rag_baseline.cited_generation import _deterministic_verdicts, _evaluate

    _, spans = evidence()
    answer = CitedAnswer(claims=[claim(text=TEXT, quote=QUOTE)], answer_type="answer",
                         missing_user_fact=None)
    audit = CitationAudit()
    verdicts = _deterministic_verdicts(answer, spans, audit, "first", QUESTION, None,
                                       infer_calculation=False)
    verdicts[0].codes.append("modulo_contradiction")
    out, _, _ = _evaluate(answer, spans, [], lambda *_: [], audit, "first", QUESTION,
                          prepared_verdicts=verdicts, infer_calculation=False,
                          rescue_results={0: dict(accepted=True, votes=[{}, {}, {}])})
    assert out[0].status == "rejected" and "modulo_contradiction" in out[0].codes
    assert audit.entailment[0]["text"] == TEXT and audit.judge_calls == 3
