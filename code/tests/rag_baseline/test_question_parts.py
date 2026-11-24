"""Planning the distinct questions before writing claims (opt-in)."""

import json

import pytest

from rag_baseline.citation_contracts import CitedAnswer, cited_answer_schema
from tests.rag_baseline.test_citation_verifier import claim
from tests.rag_baseline.test_cited_generation import grounding, payload, service
from tests.rag_baseline.test_entailment_rescue import QUESTION, QUOTE, evidence


def test_schema_has_parts_first_only_when_enabled():
    assert "question_parts" not in cited_answer_schema(["s"])["properties"]
    schema = cited_answer_schema(["s"], question_parts=True)
    assert list(schema["properties"])[0] == "question_parts"
    assert "question_parts" in schema["required"]


def test_old_records_without_parts_still_validate():
    answer = CitedAnswer.model_validate(dict(claims=[], answer_type="insufficient", missing_user_fact=None))
    assert answer.question_parts == []


class Client:
    def __init__(self, response):
        self.response, self.calls = response, []

    async def structured_chat(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_flag_controls_prompt_and_schema(monkeypatch, enabled):
    monkeypatch.setenv("QUESTION_PARTS", str(enabled).lower())
    c, _ = evidence()
    body = json.loads(payload(claim(text=QUOTE, quote=QUOTE)))
    if enabled:
        body = {"question_parts": [QUESTION], **body}
    client = Client(json.dumps(body))
    await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    first = client.calls[0]
    assert ("question_parts" in first["system_prompt"]) is enabled
    assert ("question_parts" in first["schema"]["properties"]) is enabled
