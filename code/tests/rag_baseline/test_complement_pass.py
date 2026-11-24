"""Coverage pass: verified claims may be added to a delivered answer, never removed."""

import json

import pytest

from rag_baseline.evidence_spans import segment_chunk
from tests.rag_baseline.test_citation_verifier import claim
from tests.rag_baseline.test_cited_generation import grounding, payload, service
from tests.rag_baseline.test_evidence_spans import chunk

QUESTION = "Posso pedir ensino individual e quem aprecia o pedido?"
FIRST = "O ensino individual atende alunos regulares nos dois últimos períodos."
SECOND = "O pedido de ensino individual será apreciado pelo coordenador do curso."


class Client:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    async def structured_chat(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def evidence():
    c = chunk(f"Art. 40. {FIRST}\nParágrafo único. {SECOND}")
    return c, {s.span_id: s for s in segment_chunk(c, "ufpi-177-2012")}


def first_answer():
    return payload(claim(text=FIRST, quote=FIRST))


def complement(*items):
    return json.dumps(dict(claims=[json.loads(payload(i))["claims"][0] for i in items],
                           answer_type="answer", missing_user_fact=None))


async def run(client, monkeypatch, enabled=True):
    monkeypatch.setenv("COMPLEMENT_PASS", str(enabled).lower())
    c, _ = evidence()
    return await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))


@pytest.mark.asyncio
async def test_verified_complement_claim_is_added(monkeypatch):
    client = Client(first_answer(), complement(claim(text=SECOND, quote=SECOND)))
    result = await run(client, monkeypatch)
    audit = result.citation_audit
    assert audit["complement"]["added"] == [SECOND]
    assert FIRST in result.answer and SECOND in result.answer
    assert len(client.calls) == 2
    prompt = client.calls[1]["user_prompt"]
    assert "[COMPLEMENTO]" in prompt and FIRST in prompt
    assert client.calls[1]["schema"]["properties"]["answer_type"]["enum"] == ["answer"]


@pytest.mark.asyncio
async def test_unverified_complement_claim_is_dropped_and_answer_kept(monkeypatch):
    invented = claim(text="O pedido pode ser feito a qualquer tempo por e-mail.", quote="pedido a qualquer tempo por e-mail")
    result = await run(Client(first_answer(), complement(invented)), monkeypatch)
    assert result.citation_audit["complement"]["added"] == []
    assert FIRST in result.answer and "e-mail" not in result.answer


@pytest.mark.asyncio
async def test_repeated_claim_is_not_added_twice(monkeypatch):
    result = await run(Client(first_answer(), complement(claim(text=FIRST, quote=FIRST))), monkeypatch)
    assert result.citation_audit["complement"]["added"] == []
    assert result.answer.count(FIRST) == 1


@pytest.mark.asyncio
async def test_disabled_makes_no_extra_call(monkeypatch):
    client = Client(first_answer())
    result = await run(client, monkeypatch, enabled=False)
    assert len(client.calls) == 1 and result.citation_audit["complement"] is None


@pytest.mark.asyncio
async def test_provider_failure_in_complement_keeps_the_answer(monkeypatch):
    client = Client(first_answer(), "{not json")
    result = await run(client, monkeypatch)
    assert result.citation_audit["complement"]["error"] == "ValidationError"
    assert FIRST in result.answer


class VettingClient(Client):
    def __init__(self, *responses, relevant=(True, True, True), excerpt=SECOND):
        super().__init__(*responses)
        self.relevant, self.excerpt = list(relevant), excerpt

    async def structured_chat(self, **kwargs):
        if kwargs["schema_name"] == "Vet":
            self.calls.append(kwargs)
            return json.dumps(dict(trecho=self.excerpt, relevante=self.relevant.pop(0),
                                   veredito="decorre"))
        return await super().structured_chat(**kwargs)


async def vetted(client, monkeypatch, max_added=3):
    monkeypatch.setenv("COMPLEMENT_VETTING", "true")
    monkeypatch.setenv("COMPLEMENT_MAX_ADDED", str(max_added))
    return await run(client, monkeypatch)


@pytest.mark.asyncio
async def test_vetting_adds_only_a_unanimously_relevant_and_faithful_claim(monkeypatch):
    client = VettingClient(first_answer(), complement(claim(text=SECOND, quote=SECOND)))
    result = await vetted(client, monkeypatch)
    assert result.citation_audit["complement"]["added"] == [SECOND]
    assert [c["schema_name"] for c in client.calls].count("Vet") == 3
    assert "RESPOSTA JÁ ENTREGUE" in client.calls[-1]["user_prompt"]


@pytest.mark.asyncio
async def test_vetting_drops_a_claim_one_sample_finds_irrelevant(monkeypatch):
    client = VettingClient(first_answer(), complement(claim(text=SECOND, quote=SECOND)),
                           relevant=(True, False, True))
    result = await vetted(client, monkeypatch)
    assert result.citation_audit["complement"]["added"] == []
    assert SECOND not in result.answer and FIRST in result.answer


@pytest.mark.asyncio
async def test_vetting_drops_an_ungrounded_excerpt(monkeypatch):
    client = VettingClient(first_answer(), complement(claim(text=SECOND, quote=SECOND)),
                           excerpt="texto que não está no dispositivo citado")
    result = await vetted(client, monkeypatch)
    assert result.citation_audit["complement"]["added"] == []


@pytest.mark.asyncio
async def test_cap_limits_the_number_of_added_claims(monkeypatch):
    client = VettingClient(first_answer(), complement(claim(text=SECOND, quote=SECOND)))
    result = await vetted(client, monkeypatch, max_added=0)
    assert result.citation_audit["complement"]["added"] == []


def test_question_words_must_come_from_the_question():
    from rag_baseline.entailment_rescue import asks

    assert asks("quem aprecia o pedido", QUESTION)
    assert not asks("o pedido", QUESTION)  # one content word only
    assert not asks("qual o prazo do recurso", QUESTION)


class GroundedClient(VettingClient):
    def __init__(self, *responses, answered):
        super().__init__(*responses)
        self.answered = answered

    async def structured_chat(self, **kwargs):
        if kwargs["schema_name"] == "Vet":
            self.calls.append(kwargs)
            return json.dumps(dict(pergunta_respondida=self.answered, trecho=SECOND,
                                   relevante=True, veredito="decorre"))
        return await super().structured_chat(**kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("answered,added", [("quem aprecia o pedido", True), ("", False),
                                            ("qual o prazo do recurso", False)])
async def test_grounded_relevance_requires_copied_question_words(monkeypatch, answered, added):
    monkeypatch.setenv("COMPLEMENT_GROUNDED_RELEVANCE", "true")
    client = GroundedClient(first_answer(), complement(claim(text=SECOND, quote=SECOND)), answered=answered)
    result = await vetted(client, monkeypatch)
    assert (result.citation_audit["complement"]["added"] == [SECOND]) is added
