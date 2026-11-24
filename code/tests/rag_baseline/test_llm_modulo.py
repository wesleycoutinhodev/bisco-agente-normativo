"""Numeric and temporal verification uses grounded, independent readings."""

import asyncio
import importlib
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from rag_baseline.citation_contracts import CitationAudit, CitedAnswer, Support
from rag_baseline.citation_verifier import verify_claim
from rag_baseline.evidence_spans import segment_chunk
from rag_baseline.openrouter import OpenRouterClient, OpenRouterError
from tests.rag_baseline.test_citation_verifier import ROOT, claim
from tests.rag_baseline.test_cited_generation import grounding, payload, service
from tests.rag_baseline.test_evidence_spans import chunk

QUESTION = "Minha nota final foi 6,8. Fui aprovado?"
TEXT = "Não foi aprovado, pois a nota final de 6,8 é inferior ao mínimo de sete."
QUOTE = "Será aprovado o aluno com nota final igual ou superior a sete."
CONDITION = dict(user_value=6.8, user_measure="nota final", norm_value=7,
                 norm_low=None, norm_high=None, norm_measure="nota final",
                 limit_type="minimum", same_quantity=True,
                 user_words="nota final foi 6,8", limit_words="igual ou superior a sete")


class Client:
    def __init__(self, *, reading="fails", conditions=None, route=(False, False),
                 words="Não foi aprovado", error=False, responses=None):
        self.reading, self.conditions, self.route = reading, conditions, route
        self.words, self.error = words, error
        self.responses = list(responses or [])
        self.calls = []
        self.active = self.peak = 0

    async def structured_chat(self, **kwargs):
        self.calls.append(kwargs)
        name = kwargs["schema_name"]
        if name == "CitedAnswer":
            return self.responses.pop(0)
        self.active += 1
        self.peak = max(self.peak, self.active)
        await asyncio.sleep(0)
        self.active -= 1
        if self.error:
            raise OpenRouterError("offline")
        if name == "Reading":
            reading = self.reading.pop(0) if isinstance(self.reading, list) else self.reading
            out = dict(outcome_words=self.words, about_case=True, conclusion=reading)
        elif name == "Conditions":
            out = dict(conditions=self.conditions if self.conditions is not None else [CONDITION])
        elif name == "Route":
            out = dict(version_claim=self.route[0], historical_applied=self.route[1],
                       evidence_words=self.words if any(self.route) else "")
        else:
            raise AssertionError(name)
        return json.dumps(out)


def modulo():
    return importlib.import_module("rag_baseline.llm_modulo")


def evidence():
    c = chunk("Art. 68. " + QUOTE)
    return c, {s.span_id: s for s in segment_chunk(c, "ufpi-177-2012")}


async def evaluate(client, item=None, check=lambda *_: [], **kwargs):
    from rag_baseline.cited_generation import _evaluate_async

    _, spans = evidence()
    answer = CitedAnswer(claims=[item or claim(text=TEXT, quote=QUOTE)],
                         answer_type="answer", missing_user_fact=None)
    audit = CitationAudit()
    verdicts, _, _ = await _evaluate_async(
        SimpleNamespace(openrouter=client, llm_model="llm"), answer, spans, [],
        check, audit, "first", QUESTION, infer_calculation=False, **kwargs)
    return verdicts[0], audit


@pytest.mark.asyncio
async def test_p01_rescues_and_records_original_verdict_and_seven_calls():
    _, spans = evidence()
    original = verify_claim(claim(text=TEXT, quote=QUOTE), spans, question=QUESTION,
                            infer_calculation=False)
    assert {"negation_added", "number_not_in_quotes"} <= set(original.codes)
    client = Client()
    verdict, audit = await evaluate(client)
    assert verdict.status == "supported"
    assert verdict.codes == []
    entry = audit.modulo[0]
    assert entry["decision"]["rescued"] is True
    assert entry["deterministic"]["codes"] == original.codes
    assert entry["reading"] == entry["outcome"] == "fails"
    assert entry["conditions"] == {"conditions": [CONDITION]}
    assert entry["cited_norms"] == ["ufpi-177-2012"]
    assert len(client.calls) == 7
    assert client.peak >= 3
    assert sorted(c["temperature"] for c in client.calls) == [0, .7, .7, .7, .7, .7, .7]
    assert {c["model"] for c in client.calls} == {"llm"}
    extraction = next(c for c in client.calls if c["schema_name"] == "Conditions")
    assert extraction["user_prompt"] == f"PERGUNTA:\n{QUESTION}\n\nCITAÇÃO:\n{QUOTE}\n\nAFIRMAÇÃO:\n{TEXT}"


@pytest.mark.asyncio
async def test_contradiction_rejects():
    verdict, _ = await evaluate(Client(reading="meets", words="foi aprovado"))
    assert verdict.status == "rejected"
    assert "modulo_contradiction" in verdict.codes


@pytest.mark.asyncio
async def test_version_claim_requires_two_cited_norms():
    text = "A norma mantém a nota final igual ou superior a sete."
    verdict, _ = await evaluate(Client(reading="none", conditions=[], route=(True, False),
                                      words="mantém"), claim(text=text, quote=QUOTE))
    assert verdict.status == "rejected"
    assert "modulo_version_side_missing" in verdict.codes


@pytest.mark.asyncio
async def test_ambiguous_reading_keeps_deterministic_verdict():
    verdict, audit = await evaluate(Client(reading=["fails", "meets", "fails"]))
    assert audit.modulo[0]["reading"] == "ambiguous"
    assert verdict.model_dump() == audit.modulo[0]["deterministic"]


@pytest.mark.asyncio
async def test_missing_quote_never_rescued():
    item = claim(text=TEXT, quote="Uma passagem inexistente sobre o aluno.")
    verdict, audit = await evaluate(Client(), item)
    assert verdict.status == "rejected"
    assert "quote_not_found" in verdict.codes
    assert audit.modulo[0]["outcome"] == "fails"
    assert audit.modulo[0]["decision"]["rescued"] is False


@pytest.mark.asyncio
async def test_provider_error_is_indecisive_and_audited():
    client = Client(error=True)
    verdict, audit = await evaluate(client)
    assert verdict.model_dump() == audit.modulo[0]["deterministic"]
    assert audit.modulo[0]["error"] == "OpenRouterError"
    assert len(client.calls) == 7


@pytest.mark.asyncio
async def test_disabled_makes_no_extra_calls(monkeypatch):
    monkeypatch.setenv("LLM_MODULO_VERIFIER", "False")
    item = claim()
    client = Client(responses=[payload(item)])
    c = chunk("Art. 68. O recurso deve ser apresentado em 10 dias úteis.")
    result = await service(client, generation_mode="cited_v3").generate(
        "Como apresentar recurso?", [c], temporal_grounding=grounding(c))
    assert result.citation_audit["action"] == "accepted"
    assert result.citation_audit["modulo"] == []
    assert [c["schema_name"] for c in client.calls] == ["CitedAnswer"]


@pytest.mark.asyncio
async def test_pipeline_runs_first_and_repair(monkeypatch):
    monkeypatch.setenv("LLM_MODULO_VERIFIER", "True")
    bad = claim(text="A nota final é 99.", quote=QUOTE)
    good = claim(text="A nota final é igual ou superior a sete.", quote=QUOTE)
    client = Client(reading="none", conditions=[], responses=[payload(bad), payload(good)])
    c, _ = evidence()
    result = await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert result.citation_audit["action"] == "repaired"
    assert [e["phase"] for e in result.citation_audit["modulo"]] == ["first", "repair"]
    assert len(client.calls) == 16
    assert result.generation_attempts == 2


@pytest.mark.asyncio
async def test_rescue_cannot_override_later_guard_rejection():
    from rag_baseline.output_contracts import GuardViolation

    def check(body, _):
        return [GuardViolation(code="unsupported_current_validity", start=0, end=len(body),
                               excerpt=body)] if body else []

    verdict, audit = await evaluate(Client(), check=check)
    assert audit.modulo[0]["decision"]["rescued"] is True
    assert verdict.status == "rejected"
    assert "guard:unsupported_current_validity" in verdict.codes


@pytest.mark.parametrize("codes,rescued", [
    (["quote_too_short"], True), (["calculation_missing"], True),
    (["quote_not_found"], False), (["unknown_span"], False),
])
def test_rescuable_codes(codes, rescued):
    decision = modulo().decide("rejected", codes, "fails", "fails", None, [])
    assert decision["rescued"] is rescued
    assert decision["status"] == ("supported" if rescued else "rejected")


@pytest.mark.parametrize("reading,result,route,code", [
    ("meets", None, None, "modulo_unbacked_conclusion"),
    ("none", None, (False, True), "modulo_historical_applied"),
    ("ambiguous", "fails", None, None),
])
def test_combination_policies(reading, result, route, code):
    decision = modulo().decide("supported", [], reading, result, route, ["a", "b"])
    assert decision["status"] == ("rejected" if code else "supported")
    assert decision["codes"] == ([code] if code else [])


def test_limits_ground_in_full_cited_span_and_atomic_conditions():
    m = modulo()
    row = dict(question=QUESTION, quotes=["Art. 68. " + QUOTE])
    assert m.outcome({"conditions": [CONDITION]}, row) == ("fails", "ok")
    assert m.outcome({"conditions": [{**CONDITION, "same_quantity": False}]}, row)[0] is None
    assert m.outcome({"conditions": [{**CONDITION, "user_value": 99}]}, row)[0] is None
    assert m.locate("texto sem relação", QUOTE) is None


@pytest.mark.asyncio
async def test_structured_temperature_override_and_default():
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]})

    client = OpenRouterClient(api_key="fake", embedding_model="embed", llm_model="llm",
                              llm_temperature=.25, transport=httpx.MockTransport(respond))
    args = dict(system_prompt="s", user_prompt="u", schema={}, model="llm")
    await client.structured_chat(**args)
    await client.structured_chat(**args, temperature=.7)
    await client.structured_chat(**args, temperature=0)
    assert [p["temperature"] for p in sent] == [.25, .7, 0]


@pytest.mark.asyncio
async def test_reader_and_router_require_copied_words():
    client = Client(words="palavras ausentes", route=(True, True))
    verifier = modulo().LLMModuloVerifier(SimpleNamespace(openrouter=client, llm_model="llm"))
    assert await verifier.read_conclusion(TEXT) == "ungrounded"
    assert await verifier.route(TEXT) is None


@pytest.mark.asyncio
async def test_non_case_reading_is_none():
    class GenericClient(Client):
        async def structured_chat(self, **kwargs):
            raw = await super().structured_chat(**kwargs)
            out = json.loads(raw)
            out["about_case"] = False
            return json.dumps(out)

    client = GenericClient()
    verifier = modulo().LLMModuloVerifier(SimpleNamespace(openrouter=client, llm_model="llm"))
    assert await verifier.read_conclusion(TEXT) == "none"


@pytest.mark.asyncio
async def test_all_non_absence_claims_run_concurrently(monkeypatch):
    monkeypatch.setenv("LLM_MODULO_VERIFIER", "True")
    item = claim(text="A nota final é igual ou superior a sete.", quote=QUOTE)
    absent = item.model_copy(update={"basis": "absence", "role": "context"})
    client = Client(reading="none", conditions=[], responses=[payload(item, item, absent)])
    c, _ = evidence()
    result = await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert [e["index"] for e in result.citation_audit["modulo"]] == [0, 1]
    assert len(client.calls) == 15
    assert client.peak >= 6


@pytest.mark.asyncio
async def test_only_addressed_non_fact_spans_supply_limits_and_norms():
    from rag_baseline.cited_generation import _evaluate_async
    from rag_baseline.evidence_spans import EvidenceSpan

    _, spans = evidence()
    alien = replace(spans[ROOT], span_id="alien", norm_id="ufpi-999-2025",
                    text="A nota final mínima é nove.")
    fact = EvidenceSpan(span_id="fact", chunk_id="fact", norm_id="ufpi-888-2025",
                        article="", kind="fact", label="", parent_id=None,
                        text="Fato sobre a norma.")
    spans.update(alien=alien, fact=fact)
    item = claim(text=TEXT, quote=QUOTE).model_copy(update={"support": [
        Support(span_id=ROOT, quote=QUOTE), Support(span_id="fact", quote=fact.text)]})
    answer = CitedAnswer(claims=[item], answer_type="answer", missing_user_fact=None)
    client = Client(conditions=[{**CONDITION, "norm_value": 9,
                                 "limit_words": "nota final mínima é nove"}])
    audit = CitationAudit()
    await _evaluate_async(SimpleNamespace(openrouter=client, llm_model="llm"), answer, spans,
                          [], lambda *_: [], audit, "first", QUESTION, infer_calculation=False)
    assert audit.modulo[0]["outcome"] is None
    assert audit.modulo[0]["cited_norms"] == ["ufpi-177-2012"]


@pytest.mark.parametrize("patch,question,expected", [
    ({"limit_type": "maximum"}, QUESTION, (None, "tipo de limite")),
    ({"limit_words": "valor não citado"}, QUESTION, (None, "trecho não encontrado")),
    ({"user_value": 99}, QUESTION, (None, "valor fora do trecho")),
    ({"norm_value": 99}, QUESTION, (None, "limite fora do trecho")),
])
def test_grounding_rejects_unbacked_condition_fields(patch, question, expected):
    assert modulo().outcome({"conditions": [{**CONDITION, **patch}]},
                            dict(question=question, quotes=[QUOTE])) == expected


def test_atomic_comparisons_and_incompatible_quantity():
    m = modulo()
    good = {**CONDITION, "user_value": 7, "user_words": "nota final foi 7"}
    row = dict(question="Minha nota final foi 7.", quotes=[QUOTE])
    assert m.outcome({"conditions": [good]}, row) == ("meets", "ok")
    assert m.outcome({"conditions": [good, {**good, "same_quantity": False}]}, row)[0] is None
    assert m.outcome({"conditions": [CONDITION, {**CONDITION, "same_quantity": False}]},
                     dict(question=QUESTION, quotes=[QUOTE])) == ("fails", "ok")


def test_second_path_is_opt_in_and_enabled_by_environment(monkeypatch):
    # Off by default so existing call sequences are unchanged; evaluation runs enable it.
    from rag_baseline.config import BaselineSettings

    assert BaselineSettings.model_fields["LLM_MODULO_VERIFIER"].default is False
    monkeypatch.setenv("LLM_MODULO_VERIFIER", "true")
    assert BaselineSettings().LLM_MODULO_VERIFIER is True
