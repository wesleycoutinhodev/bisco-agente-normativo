"""Typed numeric reasoning has bounded exceptions and preserves literal checks."""

import pytest
from pydantic import ValidationError

from rag_baseline.citation_contracts import CitedAnswer, Claim, Support, cited_answer_schema
from rag_baseline.citation_verifier import INSUFFICIENT_BODY, disposition, verify_claim
from rag_baseline.evidence_spans import segment_chunk
from rag_baseline.normative_output import FALLBACK_BODY
from tests.rag_baseline.test_citation_verifier import claim
from tests.rag_baseline.test_cited_generation import Client, generate, grounding, payload, service
from tests.rag_baseline.test_evidence_spans import chunk

QUOTE = "A aprovação exige média mínima de 7 pontos."
SPANS = {s.span_id: s for s in segment_chunk(chunk("Art. 68. " + QUOTE), "ufpi-177-2012")}
QUESTION = "Minhas notas foram 6,6 e 7,0. Fui aprovado?"


def typed(basis="calculation", *, text="A média 6,8 é menor que 7; portanto, não foi aprovado.",
          quote=QUOTE, **changes):
    data = claim(text=text, quote=quote).model_dump()
    data.update(basis=basis, calculation=dict(operation="mean", user_values=[6.6, 7.0],
                                            result=6.8, norm_value=7))
    if basis != "calculation":
        data["calculation"] = None
    data.update(changes)
    return Claim.model_validate(data)


def test_read_compatibility_and_strict_output_schema():
    item = claim()
    assert item.model_dump().get("basis") == "norm"
    assert item.model_dump().get("calculation", "missing") is None
    schema = cited_answer_schema()
    assert list(schema["properties"])[0] == "claims"
    for model in [schema, *schema["$defs"].values()]:
        assert set(model["required"]) == set(model["properties"])
        assert model["additionalProperties"] is False
    assert set(schema["$defs"]["Claim"]["properties"]) >= {"basis", "calculation"}
    fields = schema["$defs"]["Calculation"]["properties"]
    assert set(fields) == {"operation", "user_values", "norm_value", "result"}
    assert fields["user_values"]["items"]["type"] == "number"
    assert fields["norm_value"]["type"] == "number"
    assert fields["result"]["anyOf"] == [{"type": "number"}, {"type": "null"}]


def test_calculation_approves_user_numbers_result_and_verified_negative_conclusion():
    assert verify_claim(typed(), SPANS, question=QUESTION).codes == []


@pytest.mark.parametrize("field,value,code", [
    ("calculation", None, "calculation_missing"),
    ("user_values", [6.4, 7.0], "calculation_operand_unsupported"),
    ("user_values", [], "calculation_without_user_value"),
    ("norm_value", 8, "calculation_threshold_unsupported"),
    ("result", 6.5, "calculation_mismatch"),
])
def test_calculation_rejects_unsupported_inputs_and_false_results(field, value, code):
    item = typed()
    if field == "calculation":
        item.calculation = value
    else:
        setattr(item.calculation, field, value)
    assert code in verify_claim(item, SPANS, question=QUESTION).codes


@pytest.mark.parametrize("operation,user_values,result,question", [
    ("compare", [6.8], None, "Minha média foi 6,8."),
    ("sum", [3, 4], 7, "Obtive 3 e 4."),
    ("difference", [10, 3], 7, "Obtive 10 e 3."),
    ("mean", [6.99, 7], 7, "Obtive 6,99 e 7."),
    ("compare", [7], None, "Obtive sete pontos."),
])
def test_operations_decimal_tolerance_and_word_numerals(operation, user_values, result, question):
    text = ("O resultado não atende ao mínimo." if user_values == [6.8]
            else "O resultado está dentro do limite.")
    item = typed(text=text, calculation=dict(
        operation=operation, user_values=user_values, result=result, norm_value=7))
    assert verify_claim(item, SPANS, question=question).codes == []


def test_recompute_can_be_disabled_but_conclusion_check_cannot(monkeypatch):
    monkeypatch.setenv("CALCULATION_RECOMPUTE", "false")
    item = typed()
    item.calculation.result = 6.5
    assert "calculation_mismatch" not in verify_claim(item, SPANS, question=QUESTION).codes
    item.text = "Foi aprovado."
    assert "calculation_conclusion_mismatch" in verify_claim(item, SPANS, question=QUESTION).codes


@pytest.mark.parametrize("text,quote,code", [
    ("O resultado 99 é menor que o limite.", QUOTE, "number_not_in_quotes"),
    ("O art. 69 define o limite.", QUOTE, "locator_mismatch"),
    ("O resultado atende à graduação.", "Outra frase que não consta.", "quote_not_found"),
    ("O resultado atende ao limite.", "mínima de 7", "quote_too_short"),
])
def test_calculation_keeps_other_checks(text, quote, code):
    assert code in verify_claim(typed(text=text, quote=quote), SPANS, question=QUESTION).codes


def test_calculation_keeps_deadline_qualification():
    quote = "O recurso deve ser apresentado em 7 dias úteis."
    spans = {s.span_id: s for s in segment_chunk(chunk("Art. 68. " + quote), "ufpi-177-2012")}
    item = typed(text="A diferença é 7 dias corridos.", quote=quote,
                 calculation=dict(operation="difference", user_values=[10, 3],
                                  result=7, norm_value=7))
    assert "deadline_qualifier_mismatch" in verify_claim(item, spans, question="10 e 3").codes


@pytest.mark.parametrize("basis", ["norm", "user_fact"])
def test_norm_and_user_fact_do_not_gain_calculation_exemptions(basis):
    codes = verify_claim(typed(basis), SPANS, question=QUESTION).codes
    assert "number_not_in_quotes" in codes
    assert "negation_added" in codes


def test_comparison_requires_two_named_norms_and_keeps_negation():
    item = typed("comparison", text="O requisito mudou.")
    assert "comparison_side_missing" in verify_claim(
        item, SPANS, norm_ids=["ufpi-177-2012", "ufpi-956-2025"]).codes
    other = {s.span_id: s for s in segment_chunk(chunk("Art. 68. " + QUOTE), "ufpi-956-2025")}
    spans = {**SPANS, **other}
    item.support.append(Support(span_id="ufpi-956-2025:art68", quote=QUOTE))
    assert verify_claim(item, spans, norm_ids=["ufpi-177-2012", "ufpi-956-2025"]).codes == []
    item.text = "O requisito não mudou."
    assert "negation_added" in verify_claim(item, spans,
        norm_ids=["ufpi-177-2012", "ufpi-956-2025"]).codes
    assert "comparison_side_missing" in verify_claim(item, spans,
        norm_ids=["ufpi-177-2012", "ufpi-658-2024"]).codes


@pytest.mark.parametrize("keep_norm", [True, False])
def test_absence_is_removed_from_body_and_empty_answer_is_insufficient(keep_norm):
    absent = typed("absence", text="Os trechos não tratam da aprovação.")
    items = ([claim(text="Existe limite mínimo.", quote=QUOTE)] if keep_norm else []) + [absent]
    answer = CitedAnswer(claims=items, answer_type="answer", missing_user_fact=None)
    verdicts = [verify_claim(c, SPANS, i) for i, c in enumerate(items)]
    final = disposition(answer, verdicts, spans=SPANS)
    assert absent.text not in final.body
    assert "absence_claims_removed" in final.codes
    if keep_norm:
        assert final.approved_indices == [0]
    else:
        assert final.action == "insufficient"
        assert final.body == INSUFFICIENT_BODY


@pytest.mark.asyncio
async def test_calculation_and_absence_in_generation_and_repair():
    c = chunk("Art. 68. " + QUOTE)
    bad = typed(text="O art. 69 define o limite.")
    fixed = typed()
    client = Client(payload(bad), payload(fixed))
    result = await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert result.citation_audit["action"] == "repaired"
    approved = result.citation_audit["approved_claims"][0]
    assert approved["basis"] == "calculation"
    assert approved["calculation"]["result"] == 6.8
    changed_basis = Client(payload(bad), payload(claim(text="Existe limite mínimo.", quote=QUOTE)))
    rejected = await service(changed_basis, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert rejected.citation_audit["action"] == "fallback"
    absent = await generate(Client(payload(typed("absence"))), c=c)
    assert absent.citation_audit["action"] == "insufficient"
    assert "absence_claims_removed" in absent.citation_audit["notes"]


def test_noncompare_requires_result():
    with pytest.raises(ValidationError):
        typed(calculation=dict(operation="sum", user_values=[3, 4],
                               result=None, norm_value=7))


@pytest.mark.asyncio
@pytest.mark.parametrize("text_value", ["6,8", "6,80", "6.8", "6.80"])
async def test_guard_accepts_equivalent_verified_numeric_spellings(text_value):
    item = typed(text=f"A média {text_value} é menor que 7; portanto, não foi aprovado.")
    assert verify_claim(item, SPANS, question=QUESTION).status == "supported"
    c = chunk("Art. 68. " + QUOTE)
    client = Client(payload(item), payload(item))
    result = await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert result.citation_audit["action"] == "accepted"
    assert result.generation_attempts == 1
    assert item.text in result.answer


@pytest.mark.parametrize("text,expected_codes", [
    ("Foi aprovado, com nota 6,8.", ["calculation_conclusion_mismatch"]),
    ("Não foi aprovado, com nota 6,8.", []),
])
def test_calculation_conclusion_follows_minimum_in_quote(text, expected_codes):
    quote = "A aprovação exige nota mínima sete pontos."
    spans = {s.span_id: s for s in segment_chunk(chunk("Art. 68. " + quote), "ufpi-177-2012")}
    item = typed(text=text, quote=quote, calculation=dict(
        operation="compare", user_values=[6.8], result=None, norm_value=7))
    assert verify_claim(item, spans, question="Obtive nota 6,8.").codes == expected_codes


def test_calculation_infers_minimum_from_question_when_quote_has_no_type():
    quote = "A composição no Doutorado: quatro membros titulares."
    spans = {s.span_id: s for s in segment_chunk(chunk("Art. 68. " + quote), "ufpi-177-2012")}
    item = typed(text="Três titulares não atende ao mínimo.", quote=quote, calculation=dict(
        operation="compare", user_values=[3], result=None, norm_value=4))
    verdict = verify_claim(item, spans, question="Tenho três titulares; essa composição atende ao mínimo?")
    assert verdict.codes == []


def test_calculation_validity_is_a_maximum_boundary():
    # A validity period accepts up to its length, so four years exceed three.
    quote = "Os certificados apresentados têm validade de três anos."
    spans = {s.span_id: s for s in segment_chunk(chunk("Art. 68. " + quote), "ufpi-177-2012")}
    item = typed(text="O certificado com quatro anos não é válido.", quote=quote, calculation=dict(
        operation="compare", user_values=[4], result=None, norm_value=3))
    verdict = verify_claim(item, spans, question="Meu certificado tem quatro anos; é válido?")
    assert verdict.codes == []
    wrong = item.model_copy(update={"text": "O certificado com quatro anos é válido."})
    assert "calculation_conclusion_mismatch" in verify_claim(
        wrong, spans, question="Meu certificado tem quatro anos; é válido?").codes


def test_calculation_rejects_norm_value_as_user_input_without_question_support():
    item = typed(text="Não foi aprovado.", calculation=dict(
        operation="compare", user_values=[7], result=None, norm_value=7))
    assert "calculation_operand_unsupported" in verify_claim(
        item, SPANS, question="Qual é o requisito de aprovação?").codes


@pytest.mark.asyncio
async def test_repair_can_correct_calculation_conclusion():
    c = chunk("Art. 68. " + QUOTE)
    bad = typed()
    bad.text = "Foi aprovado, com média 6,8."
    fixed = typed()
    client = Client(payload(bad), payload(fixed))
    result = await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert "calculation_conclusion_mismatch" in result.citation_audit["first_verdicts"][0]["codes"]
    assert result.citation_audit["action"] == "repaired"
    assert result.citation_audit["repair"]["unmatched_rejected"] == []
    approved = result.citation_audit["approved_claims"][0]
    assert approved["calculation"] == {
        "operation": "mean", "user_values": [6.6, 7.0], "norm_value": 7, "result": 6.8}
    assert fixed.text in result.answer


@pytest.mark.parametrize("marker", [
    "mínimo", "mínima", "pelo menos", "no mínimo", "igual ou superior", "não inferior",
])
def test_minimum_markers_reject_positive_conclusion_below_threshold(marker):
    quote = f"O requisito exige {marker} sete pontos."
    spans = {s.span_id: s for s in segment_chunk(chunk("Art. 68. " + quote), "ufpi-177-2012")}
    item = typed(text="Foi aprovado.", quote=quote, calculation=dict(
        operation="compare", user_values=[6.8], result=None, norm_value=7))
    assert "calculation_conclusion_mismatch" in verify_claim(
        item, spans, question="Obtive 6,8 pontos; está dentro do máximo?").codes


@pytest.mark.parametrize("marker", [
    "máximo", "máxima", "no máximo", "até", "não superior", "igual ou inferior", "limite",
])
@pytest.mark.parametrize("value,text", [
    (8, "Não atende ao requisito."),
    (7, "Atende ao requisito."),
    (6, "Atende ao requisito."),
])
def test_maximum_markers_and_inclusive_boundary(marker, value, text):
    quote = f"O requisito admite {marker} sete pontos."
    spans = {s.span_id: s for s in segment_chunk(chunk("Art. 68. " + quote), "ufpi-177-2012")}
    item = typed(text=text, quote=quote, calculation=dict(
        operation="compare", user_values=[value], result=None, norm_value=7))
    assert verify_claim(item, spans, question=f"Obtive {value} pontos.").codes == []


@pytest.mark.parametrize("text", [
    "Não foi aprovado.", "Foi reprovado.", "Foi reprovada.", "O resultado é insuficiente.",
    "O valor é inferior ao mínimo.", "O valor excede o requisito.", "O valor ultrapassa o requisito.",
])
def test_negative_polarity_rejected_when_minimum_is_met(text):
    item = typed(text=text, calculation=dict(
        operation="compare", user_values=[7], result=None, norm_value=7))
    assert "calculation_conclusion_mismatch" in verify_claim(
        item, SPANS, question="Obtive sete pontos.").codes


@pytest.mark.parametrize("quote", [
    "O requisito de aprovação é sete pontos.",
    "O requisito mínimo tem um máximo de sete pontos.",
])
def test_indeterminate_type_preserves_numeric_exemptions_but_not_negation(quote):
    spans = {s.span_id: s for s in segment_chunk(chunk("Art. 68. " + quote), "ufpi-177-2012")}
    item = typed(text="O resultado é 6,8 e não atende.", quote=quote)
    assert verify_claim(item, spans, question=QUESTION).codes == ["negation_added"]


def test_every_user_value_requires_question_support_even_when_in_citation():
    item = typed(text="A soma atende.", calculation=dict(
        operation="sum", user_values=[3, 7], result=10, norm_value=7))
    assert "calculation_operand_unsupported" in verify_claim(
        item, SPANS, question="Obtive três pontos.").codes


@pytest.mark.asyncio
async def test_repair_can_correct_calculation_result():
    c = chunk("Art. 68. " + QUOTE)
    bad = typed()
    bad.calculation.result = 6.5
    fixed = typed()
    result = await service(Client(payload(bad), payload(fixed)), generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert "calculation_mismatch" in result.citation_audit["first_verdicts"][0]["codes"]
    assert result.citation_audit["action"] == "repaired"
    assert result.citation_audit["approved_claims"][0]["calculation"]["result"] == 6.8


@pytest.mark.asyncio
async def test_generation_reads_recompute_setting_once_across_claims_and_repair(monkeypatch):
    from rag_baseline import citation_verifier, cited_generation
    from rag_baseline.config import BaselineSettings

    calls = []

    def settings():
        calls.append(True)
        return BaselineSettings()

    monkeypatch.setattr(citation_verifier, "BaselineSettings", settings)
    monkeypatch.setattr(cited_generation, "BaselineSettings", settings, raising=False)
    c = chunk("Art. 68. " + QUOTE)
    bad, good, fixed = typed(), typed(group=1), typed()
    bad.calculation.result = 6.5
    result = await service(Client(payload(bad, good), payload(fixed)), generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert len(calls) == 1
    assert result.citation_audit["action"] == "repaired"
    assert len(result.citation_audit["approved_claims"]) == 2


@pytest.mark.parametrize("field,value", [
    ("user_values", ["6,8"]), ("user_values", ["1 semestre"]),
    ("norm_value", "value: 6.0"), ("result", "value: 5.75"),
    ("result", "6,8 é menor que o mínimo de 7"),
    ("user_values", ["5.0", 6.5]), ("norm_value", "6"), ("result", "5.75"),
    ("user_values", [float("nan")]), ("norm_value", float("inf")),
    ("result", float("-inf")),
])
def test_calculation_rejects_non_json_numeric_values(field, value):
    calculation = dict(operation="mean", user_values=[5.0, 6.5], norm_value=6, result=5.75)
    calculation[field] = value
    with pytest.raises(ValidationError):
        typed(calculation=calculation)


@pytest.mark.parametrize("user_value,expected", [
    (6.8, []), (6.801, []), (6.8011, ["calculation_operand_unsupported", "negation_added"]),
])
def test_user_value_support_tolerance(user_value, expected):
    item = typed(text="Não foi aprovado.", calculation=dict(
        operation="compare", user_values=[user_value], norm_value=7, result=None))
    assert verify_claim(item, SPANS, question="Obtive 6,8 pontos.").codes == expected


@pytest.mark.parametrize("result,expected", [
    (6.81, []), (6.8101, ["calculation_mismatch", "negation_added"]),
])
def test_recomputed_result_tolerance(result, expected):
    item = typed(text="Não foi aprovado.")
    item.calculation.result = result
    assert verify_claim(item, SPANS, question=QUESTION).codes == expected


@pytest.mark.parametrize("values", [[6.6, 7.0], [6.8, 7.0]])
def test_compare_requires_exactly_one_user_value(values):
    item = typed(text="Não atende.", calculation=dict(
        operation="compare", user_values=values, norm_value=7, result=None))
    assert "calculation_mismatch" in verify_claim(
        item, SPANS, question="Obtive 6,6, 6,8 e 7,0 pontos.").codes


@pytest.mark.parametrize("keep_rule", [True, False])
def test_rejected_calculation_does_not_drop_verified_rule_in_same_group(keep_rule):
    rule = claim(text="A aprovação exige média mínima de 7 pontos.", quote=QUOTE)
    rejected = rule.model_copy(update={"basis": "calculation", "text": "Foi aprovado."})
    items = ([rule] if keep_rule else []) + [rejected]
    answer = CitedAnswer(claims=items, answer_type="answer", missing_user_fact=None)
    final = disposition(answer, [verify_claim(c, SPANS, i) for i, c in enumerate(items)], spans=SPANS)
    assert "calculation_claim_dropped" in final.codes
    assert rejected.text not in final.body
    if keep_rule:
        assert final.action == "partial"
        assert final.approved_indices == [0]
        assert final.omitted_indices == [1]
        assert rule.text in final.body
        assert "group_without_verified_conclusion" not in final.codes
    else:
        assert final.action == "fallback"
        assert final.body == FALLBACK_BODY


def test_rejected_calculations_do_not_count_against_rule_delivery_threshold():
    rule = claim(text="Existe limite mínimo.", quote=QUOTE)
    rejected = rule.model_copy(update={"basis": "calculation", "text": "Foi aprovado."})
    items = [rule, rejected, rejected.model_copy()]
    answer = CitedAnswer(claims=items, answer_type="answer", missing_user_fact=None)
    final = disposition(answer, [verify_claim(c, SPANS, i) for i, c in enumerate(items)])
    assert final.approved_indices == [0]
    assert "delivery_threshold_not_met" not in final.codes


@pytest.mark.asyncio
@pytest.mark.parametrize("operation,values,norm_value,result,question,text,quote", [
    ("compare", [6.8], 7, None, "Obtive nota 6,8.",
     "A nota 6,8 é menor que o mínimo de sete; portanto, não foi aprovado.",
     "A aprovação exige nota mínima sete pontos."),
    ("mean", [5.0, 6.5], 6, 5.75, "Minhas notas foram 5,0 e 6,5.",
     "A média 5,75 é insuficiente para aprovação.", "A aprovação exige média mínima de seis pontos."),
    ("compare", [1], 2, None, "Cursei 1 semestre.",
     "Um semestre não atende ao mínimo.", "A conclusão exige no mínimo dois semestres."),
])
async def test_real_numeric_payloads_reach_generation_without_fallback(
    operation, values, norm_value, result, question, text, quote
):
    item = typed(text=text, quote=quote, calculation=dict(
        operation=operation, user_values=values, norm_value=norm_value, result=result))
    c = chunk("Art. 68. " + quote)
    result = await service(Client(payload(item)), generation_mode="cited_v3").generate(
        question, [c], temporal_grounding=grounding(c))
    assert result.citation_audit["action"] == "accepted"
    assert text in result.answer


@pytest.mark.asyncio
async def test_generation_delivers_rule_when_calculation_and_repair_are_rejected():
    c = chunk("Art. 68. " + QUOTE)
    rule = claim(text=QUOTE, quote=QUOTE)
    bad = typed()
    bad.calculation.result = 99
    result = await service(Client(payload(rule, bad), payload(bad)), generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=grounding(c))
    assert result.citation_audit["action"] == "partial"
    assert result.citation_audit["approved_claims"][0]["text"] == rule.text
    assert "calculation_claim_dropped" in result.citation_audit["notes"]
    assert rule.text in result.answer
    assert bad.text not in result.answer


@pytest.mark.parametrize("value", ["6,8,0", "6.8.0"])
def test_malformed_numeric_prose_is_rejected_without_raising(value):
    item = typed(text=f"O resultado {value} não atende ao mínimo.")
    verdict = verify_claim(item, SPANS, question=QUESTION)
    assert verdict.status == "rejected"
    assert "number_not_in_quotes" in verdict.codes


def test_dropped_calculation_preserves_conditional_guidance():
    rule = claim(text="Se faltar nota, consulte o limite mínimo.", quote=QUOTE, role="condition")
    rejected = rule.model_copy(update={
        "basis": "calculation", "text": "Foi aprovado.", "role": "conclusion"})
    items = [rule, rejected]
    answer = CitedAnswer(claims=items, answer_type="needs_user_fact", missing_user_fact="Qual é a nota?")
    final = disposition(answer, [verify_claim(c, SPANS, i) for i, c in enumerate(items)])
    assert final.approved_indices == [0]
    assert rule.text in final.body
    assert "Dado necessário:" in final.body


@pytest.mark.asyncio
async def test_dotted_decimal_cannot_borrow_support_from_locator_digits():
    quote = "Art. 68. A aprovação exige média mínima de 7 pontos."
    c = chunk(quote)
    spans = {s.span_id: s for s in segment_chunk(c, "ufpi-177-2012")}
    bad = typed(text="Foi aprovado com nota 6.8.", quote=quote, calculation=dict(
        operation="compare", user_values=[7], norm_value=7, result=None))
    question = "Obtive sete pontos."
    assert "number_not_in_quotes" in verify_claim(bad, spans, question=question).codes
    result = await service(Client(payload(bad), payload(bad)), generation_mode="cited_v3").generate(
        question, [c], temporal_grounding=grounding(c))
    assert result.citation_audit["action"] == "fallback"
    assert bad.text not in result.answer
