"""Citation metadata isolates comparison sides before verification and repair."""

import pytest

from rag_baseline.citation_contracts import CitationAudit, CitedAnswer, Support
from rag_baseline.citation_verifier import disposition
from rag_baseline.cited_generation import _evaluate
from rag_baseline.evidence_spans import segment_chunk, temporal_fact_spans
from tests.rag_baseline.test_citation_temporal import (
    BASE,
    LATER,
    QUOTE,
    chunk,
    claim,
    generate,
    grounding,
    relation,
)
from tests.rag_baseline.test_cited_generation import Client, payload


def context():
    chunks = [chunk(), chunk(LATER, "15", rank=2)]
    temporal = grounding(chunks, [relation()], ["historical", "posterior"]).model_copy(
        update={"temporal_intent": "comparison",
                "requested_time_context": {"norm_ids": [BASE, LATER]}})
    spans = {s.span_id: s for c in chunks for s in segment_chunk(c, c.norm_id)}
    spans.update(temporal_fact_spans(temporal))
    return chunks, temporal, spans


def evaluate(items, mode="comparison"):
    _, temporal, spans = context()
    temporal = temporal.model_copy(update={"temporal_intent": mode})
    answer = CitedAnswer(claims=items, answer_type="answer", missing_user_fact=None)
    audit = CitationAudit()
    verdicts, _, _ = _evaluate(answer, spans, [], lambda *args: [], audit,
                               "first", "Compare as redações.", temporal)
    return answer, verdicts, audit, spans


def test_derived_side_overrides_model_and_preserves_other_side_group():
    old = claim(text="A coordenação recebia o pedido.").model_copy(update={"side": LATER})
    bad = claim(text="A coordenação nunca recebe o pedido.")
    new = claim(span_id=f"{LATER}:art15")
    answer, verdicts, audit, spans = evaluate([old, bad, new])
    assert [c.side for c in answer.claims] == [BASE, BASE, LATER]
    assert verdicts[0].status == verdicts[2].status == "supported"
    assert "negation_added" in verdicts[1].codes
    final = disposition(answer, verdicts, spans=spans)
    assert final.approved_indices == [2]
    assert final.action == "partial"
    assert [d["side"] for d in audit.derived_sides] == [BASE, BASE, LATER]


def test_two_norms_form_separate_comparative_unit():
    both = claim().model_copy(update={"side": BASE})
    both.support.append(Support(span_id=f"{LATER}:art15", quote=QUOTE))
    answer, verdicts, _, spans = evaluate([claim(text="Nunca recebe o pedido."), both])
    assert answer.claims[1].side is None
    assert answer.claims[1].basis == "comparison"
    assert disposition(answer, verdicts, spans=spans).approved_indices == [1]


def test_fact_spans_do_not_create_a_comparative_claim():
    _, _, spans = context()
    fact = next(s for s in spans.values() if s.kind == "fact")
    item = claim()
    item.support.append(Support(span_id=fact.span_id, quote=fact.text))
    answer, _, _, _ = evaluate([item])
    assert answer.claims[0].side == BASE
    assert answer.claims[0].basis == "norm"


def test_noncomparison_does_not_derive_sides():
    answer, _, audit, _ = evaluate([claim()], mode="historical")
    assert answer.claims[0].side is None
    assert audit.model_dump().get("derived_sides", []) == []


@pytest.mark.asyncio
async def test_generation_audits_metadata_sides_even_with_null_model_sides():
    chunks, temporal, _ = context()
    client = Client(payload(claim(text="A coordenação recebia o pedido."),
                            claim(span_id=f"{LATER}:art15")))
    result = await generate(client, chunks, temporal, question="Compare as redações.")
    assert result.citation_audit["action"] == "accepted"
    assert [c["side"] for c in result.citation_audit["approved_claims"]] == [BASE, LATER]
    assert [d["side"] for d in result.citation_audit["derived_sides"]] == [BASE, LATER]


P04_TEXT = (
    "Sim, é necessário que você comprove proficiência em duas línguas estrangeiras "
    "para o Doutorado na UFPI, conforme a redação histórica da Resolução 658/2024, "
    "art. 3º, inciso II."
)
PROFICIENCY_QUOTE = (
    "O discente deve comprovar proficiência em duas línguas estrangeiras para o Doutorado."
)


def evaluate_wording(text, *, role="historical", mode="comparison", comparative=False,
                     quote=PROFICIENCY_QUOTE):
    norms = ["ufpi-658-2024", "ufpi-956-2025"]
    chunks = [chunk(n, "3", f"\nII - {quote}", rank=i + 1) for i, n in enumerate(norms)]
    roles = ["historical", "posterior" if role == "historical" else role]
    temporal = grounding(chunks, roles=roles).model_copy(
        update={"temporal_intent": mode, "requested_time_context": {"norm_ids": norms}})
    spans = {s.span_id: s for c in chunks for s in segment_chunk(c, c.norm_id)}
    source_norms = norms if comparative else [norms[0] if role == "historical" else norms[1]]
    supports = [Support(span_id=f"{n}:art3:caput:incII", quote=quote) for n in source_norms]
    item = claim(text=text).model_copy(
        update={"support": supports, "side": norms[1] if mode == "comparison" else None})
    answer = CitedAnswer(claims=[item], answer_type="answer", missing_user_fact=None)
    verdicts, _, _ = _evaluate(answer, spans, [], lambda *args: [], CitationAudit(),
                               "first", "Isso vale para mim?", temporal)
    return verdicts[0]


def test_p04_historical_rule_cannot_answer_user_despite_historical_framing():
    verdict = evaluate_wording(P04_TEXT)
    assert verdict.status == "rejected"
    assert verdict.codes == ["historical_claim_addresses_user"]


@pytest.mark.parametrize("address", [
    "Sim,", "Não:", "sim.", "não;", "SIM", "você", "vocês", "seu", "sua",
    "seus", "suas", "te", "para mim", "meu", "minha",
])
def test_historical_claim_rejects_user_address(address):
    verdict = evaluate_wording(f"{address} na redação histórica, a norma previa proficiência.")
    assert "historical_claim_addresses_user" in verdict.codes


def test_historical_present_tense_requires_historical_framing():
    verdict = evaluate_wording("A Resolução 658/2024 exige duas línguas.")
    assert verdict.status == "rejected"
    assert verdict.codes == ["historical_claim_not_framed"]


def test_historical_ped_wording_is_accepted():
    text = (
        "Na Resolução 658/2024, o discente de mestrado podia ser dispensado do Estágio "
        "Docência mediante comprovação de participação no PED..."
    )
    verdict = evaluate_wording(text, quote=(
        "O discente de mestrado pode ser dispensado do Estágio Docência mediante "
        "comprovação de participação no PED."
    ))
    assert verdict.status == "supported"
    assert verdict.codes == []


@pytest.mark.parametrize("framing", [
    "previa", "exigia", "podia", "poderia", "permitia", "estabelecia", "determinava",
    "dispunha", "era", "eram", "exigiam", "determinavam", "poderiam",
    "redação anterior", "redação histórica", "norma revogada", "na redação revogada",
])
def test_historical_framing_is_accepted(framing):
    verdict = evaluate_wording(f"A norma {framing} duas línguas estrangeiras.")
    assert verdict.status == "supported"
    assert verdict.codes == []


@pytest.mark.parametrize("role", ["posterior", "eligible"])
def test_user_address_on_nonhistorical_side_is_unchanged(role):
    verdict = evaluate_wording(P04_TEXT.replace("658/2024", "956/2025"), role=role)
    assert verdict.status == "supported"
    assert verdict.codes == []


@pytest.mark.parametrize("mode", ["current", "historical", "validity", "indeterminate"])
def test_historical_wording_checks_do_not_apply_outside_comparison(mode):
    verdict = evaluate_wording(P04_TEXT, mode=mode)
    assert verdict.status == "supported"
    assert verdict.codes == []


def test_comparative_claim_user_address_is_unchanged():
    verdict = evaluate_wording("Sim, você deve comprovar proficiência.", comparative=True)
    assert verdict.status == "supported"
    assert verdict.codes == []


def test_historical_role_is_read_from_metadata_for_other_norm_ids():
    _, verdicts, _, _ = evaluate([claim(text="Sim, a coordenação recebia o pedido.")])
    assert verdicts[0].codes == ["historical_claim_addresses_user"]


def test_fact_only_claim_with_model_historical_side_is_unchanged():
    _, _, spans = context()
    fact = next(s for s in spans.values() if s.kind == "fact")
    item = claim(text="O registro descreve a alteração.").model_copy(update={
        "side": BASE, "support": [Support(span_id=fact.span_id, quote=fact.text)]})
    _, verdicts, audit, _ = evaluate([item])
    assert audit.derived_sides == []
    assert verdicts[0].status == "supported"
    assert verdicts[0].codes == []
