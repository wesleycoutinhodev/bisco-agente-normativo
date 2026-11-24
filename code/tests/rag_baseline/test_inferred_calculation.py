"""A rule-typed claim that applies one user value to one cited limit is checked as one."""

import pytest

from rag_baseline.citation_contracts import Claim
from rag_baseline.citation_verifier import verify_claim
from rag_baseline.evidence_spans import segment_chunk
from tests.rag_baseline.test_evidence_spans import chunk

NORM = "ufpi-956-2025"


def spans_for(content, article="50", norm=NORM):
    c = chunk(content, article_number=article, article_label=f"Art. {article}")
    return {s.span_id: s for s in segment_chunk(c, norm)}


BANCA = spans_for(
    "Art. 50. A banca examinadora do Exame de Qualificação é formada por, no mínimo:\n"
    "I - no Mestrado: três membros titulares e um suplente;\n"
    "II - no Doutorado: quatro membros titulares e um suplente."
)
BANCA_Q = (
    "No meu doutorado acadêmico, que não é em rede, propuseram três titulares e um suplente, "
    "todos doutores, para a qualificação; essa composição atende ao mínimo?"
)
REMOCAO = spans_for(
    "Art. 170. A remoção de sede é concedida uma única vez e somente poderá ocorrer caso o "
    "interessado tenha integralizado, pelo menos, 2 (dois) períodos letivos da estrutura "
    "curricular a que esteja vinculado.",
    article="170", norm="ufpi-177-2012",
)
REMOCAO_Q = (
    "Na graduação, integralizei apenas um período letivo e nunca pedi remoção de sede; "
    "já posso conseguir essa remoção ou ainda falta cumprir algum requisito de tempo?"
)
NOTA = spans_for(
    "Art. 20. É considerado aprovado o(a) discente que obtiver nota mínima sete e frequência "
    "igual ou superior a 75% (setenta e cinco por cento).",
    article="20",
)
NOTA_Q = "Sou aluno de mestrado. Numa disciplina tirei nota final 6,8 e tive 90% de frequência. Fui aprovado?"


def rule(text, span_id, quote):
    return Claim.model_validate(dict(
        text=text, role="conclusion", group=1, side=None, basis="norm", calculation=None,
        support=[dict(span_id=span_id, quote=quote)],
    ))


INCII = NORM + ":art50:caput:incII"
QUOTE_INCII = "II - no Doutorado: quatro membros titulares e um suplente."


def test_g3_19_repair_is_verified_as_a_failed_minimum():
    item = rule(
        "A composição proposta de três membros titulares e um suplente para a banca do "
        "Exame de Qualificação no Doutorado acadêmico não atende ao mínimo, que exige "
        "quatro membros titulares e um suplente.",
        INCII, QUOTE_INCII,
    )
    verdict = verify_claim(item, BANCA, question=BANCA_Q)
    assert verdict.status == "supported" and verdict.codes == []
    assert verdict.inferred_calculation.user_values == [3.0]
    assert verdict.inferred_calculation.norm_value == 4.0


def test_g3_19_wrong_direction_stays_rejected():
    item = rule(
        "A composição proposta de três membros titulares e um suplente atende ao mínimo exigido.",
        INCII, QUOTE_INCII,
    )
    verdict = verify_claim(item, BANCA, question=BANCA_Q)
    assert verdict.status == "rejected"
    assert verdict.inferred_calculation is None
    # The rule-level rejection is kept and the contradicted comparison is reported.
    assert verdict.codes == ["number_not_in_quotes", "calculation_conclusion_mismatch"]


def test_g3_06_failed_minimum_is_accepted():
    sid = "ufpi-177-2012:art170:caput"
    item = rule(
        "Na graduação, o aluno que já integralizou apenas um período letivo não atende ao "
        "requisito de integralização mínima para remoção de sede.",
        sid, REMOCAO[sid].text,
    )
    verdict = verify_claim(item, REMOCAO, question=REMOCAO_Q)
    assert verdict.status == "supported"
    assert verdict.inferred_calculation.user_values == [1.0]
    assert verdict.inferred_calculation.norm_value == 2.0


@pytest.mark.parametrize("text,supported", [
    ("Não foi aprovado, pois a nota final de 6,8 está abaixo do mínimo exigido de sete.", True),
    ("Foi aprovado, pois obteve nota final de 6,8, atendendo à nota mínima sete.", False),
])
def test_p01_direction_decides(text, supported):
    sid = NORM + ":art20:caput"
    item = rule(text, sid, NOTA[sid].text)
    verdict = verify_claim(item, NOTA, question=NOTA_Q)
    assert (verdict.status == "supported") is supported


def test_ambiguous_values_are_not_inferred():
    sid = NORM + ":art20:caput"
    # Two user values and two cited values in the text: no unambiguous pair.
    item = rule(
        "Com nota 6,8 e frequência de 90%, frente à nota mínima sete e 75%, não foi aprovado.",
        sid, NOTA[sid].text,
    )
    verdict = verify_claim(item, NOTA, question=NOTA_Q)
    assert verdict.status == "rejected" and verdict.inferred_calculation is None


def test_inference_can_be_disabled(monkeypatch):
    monkeypatch.setenv("INFER_CALCULATION", "False")
    item = rule(
        "A composição de três membros titulares e um suplente não atende ao mínimo de quatro.",
        INCII, QUOTE_INCII,
    )
    verdict = verify_claim(item, BANCA, question=BANCA_Q)
    assert verdict.status == "rejected"
    assert "negation_added" in verdict.codes


@pytest.mark.parametrize("text,supported", [
    ("O certificado com quatro anos não é válido, pois a validade é de três anos.", True),
    ("O certificado com quatro anos ainda é válido, pois a validade é de três anos.", False),
])
def test_validity_period_is_a_maximum(text, supported):
    # POS-06: a four-year-old certificate against a three-year validity.
    spans = spans_for("Art. 34. Os exames de proficiência têm validade de três anos.", article="34")
    sid = NORM + ":art34:caput"
    verdict = verify_claim(
        rule(text, sid, spans[sid].text), spans,
        question="Meu certificado de inglês tem quatro anos. Ainda vale?",
    )
    assert (verdict.status == "supported") is supported


def test_inference_requires_a_known_limit_type():
    # "duracao de N" names no minimum or maximum: the negation rule still applies.
    spans = spans_for("Art. 34. O curso tem duração de três anos.", article="34")
    sid = NORM + ":art34:caput"
    item = rule("O curso com quatro anos não é regular, pois a duração é de três anos.",
                sid, spans[sid].text)
    verdict = verify_claim(item, spans, question="Meu curso tem quatro anos. É regular?")
    assert verdict.status == "rejected" and "negation_added" in verdict.codes


def test_other_rejections_are_never_inferred_away():
    item = rule(
        "A composição de três membros titulares não atende ao mínimo de quatro.",
        INCII, "texto que não está no dispositivo citado",
    )
    verdict = verify_claim(item, BANCA, question=BANCA_Q)
    assert "quote_not_found" in verdict.codes and verdict.inferred_calculation is None


@pytest.mark.parametrize("text,ok", [
    # The article "uma" with the cited span's own wording is stated by the span.
    ("A remoção de sede é concedida uma única vez e somente poderá ocorrer com, pelo "
     "menos, 2 (dois) períodos letivos.", True),
    # "uma" with wording absent from the span stays an unsupported number.
    ("A remoção de sede exige uma declaração e, pelo menos, 2 (dois) períodos letivos.", False),
])
def test_article_um_uma_counts_only_with_the_spans_wording(text, ok):
    sid = "ufpi-177-2012:art170:caput"
    item = rule(text, sid, "integralizado, pelo menos, 2 (dois) períodos letivos")
    verdict = verify_claim(item, REMOCAO, question="Quais os requisitos da remoção de sede?")
    assert ("number_not_in_quotes" not in verdict.codes) is ok


# Regressions found in review: each claim below is false and must not be accepted.
@pytest.mark.parametrize("content,question,text", [
    # No minimum/maximum word anywhere: the direction cannot be checked.
    ("Art. 20. O discente é aprovado quando alcançar a nota sete na disciplina.",
     "Tirei 6,8 em Cálculo. Estou aprovado?",
     "O discente com 6,8 de nota está aprovado pois alcançou a nota sete."),
    # Years against semesters.
    ("Art. 20. A integralização mínima é de 4 semestres letivos.",
     "Já cursei 2 anos. Já integralizei?",
     "O aluno com 2 anos de curso não cumpriu o mínimo de 4 semestres."),
    # Percent of absences against percent of attendance.
    ("Art. 20. É exigida frequência mínima de 75% nas aulas.",
     "Faltei a 25% das aulas. Fui aprovado por frequência?",
     "O aluno com 25% de faltas não atende à frequência mínima de 75%."),
    # An incidental negation must not flip the conclusion.
    ("Art. 20. É considerado aprovado o(a) discente que obtiver nota mínima sete.",
     NOTA_Q,
     "O aluno com nota 6,8 atende à nota mínima sete, não havendo outra exigência."),
    # Two conclusions joined by an adversative.
    ("Art. 20. É considerado aprovado o(a) discente que obtiver nota mínima sete.",
     NOTA_Q,
     "O aluno com 6,8 não atinge a nota mínima sete, mas está aprovado."),
])
def test_false_comparisons_are_not_accepted(content, question, text):
    spans = spans_for(content, article="20")
    sid = NORM + ":art20:caput"
    verdict = verify_claim(rule(text, sid, spans[sid].text), spans, question=question)
    assert verdict.status == "rejected"


@pytest.mark.parametrize("text", [
    # A counted noun keeps "um" a number: one semester is not two.
    "O trancamento é concedido por um semestre.",
    # A function word after "um" does not make it an article.
    "O trancamento pode ser de um ou dois semestres.",
])
def test_um_before_counted_noun_or_function_word_stays_a_number(text):
    spans = spans_for(
        "Art. 20. O trancamento é concedido por dois semestres, desde que o aluno tenha "
        "cursado ao menos um semestre; cabe um ou mais relatores.",
        article="20",
    )
    sid = NORM + ":art20:caput"
    verdict = verify_claim(rule(text, sid, "O trancamento é concedido por dois semestres"),
                           spans, question="Por quanto tempo posso trancar?")
    assert "number_not_in_quotes" in verdict.codes


def test_clean_rule_claim_against_its_own_comparison_is_rejected():
    # "tres titulares" is a user value with the question's own unit, so the rule check
    # alone passes it; the comparison with the cited minimum of four does not.
    wrong = rule(
        "A composição proposta de três titulares e um suplente atende ao mínimo exigido.",
        INCII, "no Doutorado: quatro membros titulares e um suplente.",
    )
    verdict = verify_claim(wrong, BANCA, question=BANCA_Q)
    assert verdict.status == "rejected"
    assert "calculation_conclusion_mismatch" in verdict.codes
    right = rule(
        "A composição proposta de três titulares e um suplente não atende ao mínimo exigido.",
        INCII, "no Doutorado: quatro membros titulares e um suplente.",
    )
    assert verify_claim(right, BANCA, question=BANCA_Q).status == "supported"


def test_clean_rule_claim_without_a_comparison_is_unchanged():
    sid = NORM + ":art20:caput"
    item = rule("É considerado aprovado quem obtiver nota mínima sete.", sid, NOTA[sid].text)
    verdict = verify_claim(item, NOTA, question=NOTA_Q)
    assert verdict.status == "supported" and verdict.inferred_calculation is None


# Second review: correct claims must not be rejected by the comparison check.
@pytest.mark.parametrize("content,question,text", [
    ("Art. 20. O recurso deve ser interposto no prazo máximo de 10 dias.",
     "Fui notificado há 12 dias. Ainda posso recorrer?",
     "O prazo máximo de 10 dias foi ultrapassado, pois a notificação ocorreu há 12 dias."),
    ("Art. 20. O recurso deve ser interposto no prazo máximo de 10 dias.",
     "Fui notificado há 12 dias. Ainda posso recorrer?",
     "Quem foi notificado há 12 dias perdeu o prazo máximo de 10 dias."),
    ("Art. 20. O prazo máximo de integralização é de 12 semestres.",
     "Estou no 14 semestre. Ainda estou no prazo?",
     "Com 14 semestres, o aluno excedeu o prazo máximo de 12 semestres."),
    # Restating the rule next to the user's value states no outcome.
    ("Art. 20. O trancamento pode ser concedido por no máximo dois semestres.",
     "Já tranquei 3 semestres.",
     "O trancamento pode ser concedido por no máximo dois semestres, e o aluno já usou 3 semestres."),
    ("Art. 20. O prazo para recurso é de até 10 dias; a decisão será proferida em 30 dias.",
     "Recorri há 30 dias e ninguém respondeu.",
     "O prazo para recurso é de até 10 dias e a decisão será proferida em 30 dias."),
    # "uma vez" in another clause does not measure "semestre".
    ("Art. 20. O aluno pode trancar o curso até o quarto semestre, uma vez por ano.",
     "Estou no 2 semestre. Posso trancar?",
     "O aluno pode trancar o curso até o quarto semestre."),
    # A weak "ate" in the question does not make a minimum rule a maximum.
    ("Art. 20. A defesa pode ser marcada após o aluno cumprir 24 créditos.",
     "Tenho 30 créditos; posso defender até o fim do ano?",
     "Com 30 créditos, o aluno pode defender, pois cumpriu 24 créditos."),
])
def test_correct_claims_are_not_rejected_by_the_comparison(content, question, text):
    spans = spans_for(content, article="20")
    sid = NORM + ":art20:caput"
    verdict = verify_claim(rule(text, sid, spans[sid].text), spans, question=question)
    assert "calculation_conclusion_mismatch" not in verdict.codes
    assert verdict.status == "supported", verdict.codes


def test_plural_and_singular_units_pair_and_wrong_direction_is_rejected():
    spans = spans_for("Art. 20. O prazo máximo de integralização é de 12 semestres.", article="20")
    sid = NORM + ":art20:caput"
    question = "Estou no 14 semestre. Ainda estou no prazo?"
    wrong = rule("Com 14 semestres, o aluno está dentro do prazo máximo de 12 semestres.",
                 sid, spans[sid].text)
    verdict = verify_claim(wrong, spans, question=question)
    assert verdict.status == "rejected"
    assert "calculation_conclusion_mismatch" in verdict.codes
