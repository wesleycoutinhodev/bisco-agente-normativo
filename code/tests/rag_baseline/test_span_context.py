"""Parent context informs limits without becoming literal quotation evidence."""

from dataclasses import replace
from pathlib import Path

import pytest

from rag_baseline.citation_contracts import Claim, cited_answer_schema
from rag_baseline.citation_verifier import snap_quote, verify_claim
from rag_baseline.config import BaselineSettings
from rag_baseline.corpus import load_corpus
from rag_baseline.evidence_spans import segment_chunk, temporal_fact_spans
from rag_baseline.grounding import KnownRelation
from rag_baseline.models import RetrievedChunk
from tests.rag_baseline.test_citation_verifier import claim
from tests.rag_baseline.test_cited_generation import Client, grounding, payload, service
from tests.rag_baseline.test_evidence_spans import chunk

CODE_ROOT = Path(__file__).resolve().parents[2]
NORM = "ufpi-956-2025"
ROOT = NORM + ":art50"
HEAD = "Art. 50. A banca examinadora do Exame de Qualificação é formada por, no mínimo:"
STRUCTURE = "Capítulo VI — DOS EXAMES E DA DEFESA DE DISSERTAÇÃO OU DE TESE"
QUESTION = "Minha banca de Doutorado tem 3 titulares e um suplente. Atende à regra?"
TEMPORAL = " — elegível; temporal_action=kept"


def real_chunk(article="50", norm=NORM):
    filename = "chunks_resolucao_956_2025_v1.json" if norm == NORM else "chunks_v2.json"
    source = next(
        c for c in load_corpus(CODE_ROOT / "scripts" / filename, id_prefix=norm)
        if c.article_number == article
    )
    return RetrievedChunk(**source.model_dump(), distance=None, rank=1)


def spans_of(c, norm=NORM):
    return {s.span_id: s for s in segment_chunk(c, norm)}


def real_grounding(c, norm=NORM, **state_updates):
    temporal = grounding(c)
    state = temporal.evidence_states[0].model_copy(update=dict(source_norm=norm, **state_updates))
    return temporal.model_copy(update={"evidence_states": [state]})


def calculation_claim(**updates):
    data = claim(
        text="A banca não atende ao mínimo.",
        quote="no Doutorado: quatro membros titulares e um suplente.",
        span_id=ROOT + ":caput:incII",
    ).model_dump()
    data.update(basis="calculation", calculation=dict(
        operation="compare", user_values=[3], norm_value=4, result=None,
    ))
    data.update(updates)
    return Claim.model_validate(data)


async def prompt_for(c, *, norm=NORM, temporal=None, item=None):
    client = Client(payload(*([item] if item else []), answer_type="insufficient"))
    result = await service(client, generation_mode="cited_v3").generate(
        QUESTION, [c], temporal_grounding=temporal or real_grounding(c, norm),
    )
    return client.calls[0], result


def evidence_blocks(prompt):
    evidence = prompt.split("NÍVEL RESOLVIDO PELO PIPELINE:")[-1]
    return evidence.split("\n\nPERGUNTA:\n")[0]


def test_real_article_50_context_head_structure_and_literal_text():
    c = real_chunk()
    spans = spans_of(c)
    caput = spans[ROOT + ":caput"]
    inciso = spans[ROOT + ":caput:incII"]
    assert caput.head == HEAD
    assert caput.context == ()
    assert inciso.head == inciso.text == "- Il -no Doutorado: quatro membros titulares e um suplente."
    assert inciso.context == (HEAD,)
    assert all(s.structure == STRUCTURE for s in spans.values())
    assert caput.text == c.content.split("\n- $ 1º")[0]
    assert spans[ROOT].text == c.content


def test_real_article_34_single_paragraph_complements_caput():
    spans = spans_of(real_chunk("34"))
    head = (
        "Art. 34. A comprovação da proficiência em língua estrangeira, exigida nos Art. 3º "
        "e 4º, obedece às seguintes regras:"
    )
    assert spans[NORM + ":art34:caput"].head == head
    # A paragraph complements the caput; it is not governed by it.
    assert spans[NORM + ":art34:punico"].context == ()
    assert spans[NORM + ":art34:punico"].complements == head


def test_context_orders_caput_paragraph_and_inciso_without_article_or_self():
    c = chunk(
        "Art. 68. Regras gerais para os pedidos:\nI - Pedidos ordinários:\na) Primeiro caso.\n"
        "§ 1º Regras complementares para os pedidos:\nI - Pedidos especiais:\na) Outro caso."
    )
    spans = spans_of(c)
    root = NORM + ":art68"
    caput = "Art. 68. Regras gerais para os pedidos:"
    paragraph = "§ 1º Regras complementares para os pedidos:"
    assert spans[root + ":caput:incI:ala"].context == (caput, "I - Pedidos ordinários:")
    assert spans[root + ":caput:incI:ala"].complements is None
    assert spans[root + ":p1"].context == ()
    assert spans[root + ":p1:incI"].context == (paragraph,)
    assert spans[root + ":p1:incI:ala"].context == (paragraph, "I - Pedidos especiais:")
    assert all(spans[root + k].complements == caput for k in (":p1", ":p1:incI", ":p1:incI:ala"))
    assert spans[root + ":p1:incI"].head == "I - Pedidos especiais:"


@pytest.mark.parametrize("metadata,expected", [
    ({}, None),
    ({"chapter_name": "NOME"}, "Capítulo — NOME"),
    ({"section_number": "II"}, "Seção II"),
    ({"title_number": "X", "title_name": "TÍTULO", "chapter_number": "VI",
      "chapter_name": "CAPÍTULO", "section_number": "I", "section_name": "SEÇÃO",
      "subsection_number": "II", "subsection_name": "SUBSEÇÃO"},
     "Título X — TÍTULO; Capítulo VI — CAPÍTULO; Seção I — SEÇÃO; Subseção II — SUBSEÇÃO"),
])
def test_structure_includes_only_available_levels_in_order(metadata, expected):
    spans = spans_of(chunk("Art. 68. Uma regra sem subdivisões.", **metadata))
    assert all(s.structure == expected for s in spans.values())
    assert all(s.head == s.text for s in spans.values() if s.kind == "caput")


def test_caput_head_can_be_quoted_but_parent_context_cannot_be_quoted_as_child():
    spans = spans_of(real_chunk())
    good = claim(text="A banca tem composição mínima.", quote=HEAD,
                 span_id=ROOT + ":caput")
    assert verify_claim(good, spans).codes == []
    bad = good.model_copy(update={"support": [good.support[0].model_copy(
        update={"span_id": ROOT + ":caput:incII"},
    )]})
    assert "quote_not_found" in verify_claim(bad, spans).codes
    assert snap_quote(HEAD, spans[ROOT + ":caput:incII"].text)[0] is None


@pytest.mark.parametrize("enabled,expected", [(True, []), (False, ["negation_added"])])
def test_g3_19_uses_parent_minimum_only_when_enabled(monkeypatch, enabled, expected):
    monkeypatch.setenv("SPAN_CONTEXT_IN_VERIFIER", str(enabled))
    verdict = verify_claim(calculation_claim(), spans_of(real_chunk()), question=QUESTION)
    assert verdict.codes == expected


@pytest.mark.parametrize("source", ["context", "structure"])
def test_limit_metadata_precedes_question_but_quote_precedes_metadata(source):
    spans = spans_of(real_chunk())
    sid = ROOT + ":caput:incII"
    metadata = dict(context=(), structure=None)
    metadata[source] = ("No máximo:",) if source == "context" else "Seção I — Limite máximo"
    spans[sid] = replace(spans[sid], **metadata)
    item = calculation_claim(text="A banca atende ao limite.")
    assert verify_claim(item, spans, question=QUESTION + " O mínimo é atendido?").codes == []
    spans[sid] = replace(spans[sid], text=spans[sid].text + " No mínimo.")
    item.support[0].quote += " No mínimo."
    assert "calculation_conclusion_mismatch" in verify_claim(item, spans, question=QUESTION).codes


def test_missing_or_conflicting_context_falls_back_to_question():
    spans = spans_of(real_chunk())
    sid = ROOT + ":caput:incII"
    for context in [(), ("Mínimo e máximo:",)]:
        spans[sid] = replace(spans[sid], context=context, structure=None)
        assert verify_claim(calculation_claim(), spans,
                            question=QUESTION + " Há um mínimo?").codes == []


@pytest.mark.parametrize("text,code", [
    ("A banca não atende ao mínimo de 99.", "number_not_in_quotes"),
    ("A banca não atende à graduação.", "level_mismatch"),
])
def test_context_does_not_supply_numbers_or_level(text, code):
    c = real_chunk().model_copy(update={"sector": "pos_graduacao"})
    spans = spans_of(c)
    sid = ROOT + ":caput:incII"
    spans[sid] = replace(spans[sid], context=(HEAD, "99 vagas na graduação."))
    assert code in verify_claim(calculation_claim(text=text), spans, question=QUESTION).codes


def test_context_does_not_supply_negation_to_norm_claim():
    spans = spans_of(real_chunk())
    sid = ROOT + ":caput:incII"
    spans[sid] = replace(spans[sid], context=("Não é permitida banca inferior ao mínimo.",))
    item = calculation_claim(basis="norm", calculation=None)
    assert "negation_added" in verify_claim(item, spans, question=QUESTION).codes


@pytest.mark.asyncio
async def test_prompt_has_address_structure_context_and_preserves_all_schema_ids():
    c = real_chunk()
    call, _ = await prompt_for(c)
    prompt = call["user_prompt"]
    # Structure and the fixture's temporal suffix are stated once, on the article line.
    assert prompt.count("ARTIGO: Resolução 956/2025, art. 50 — " + STRUCTURE + TEMPORAL + "\n") == 1
    assert prompt.count(STRUCTURE) == 1
    block = (
        "art. 50, caput › inciso II\n"
        "[" + ROOT + ":caput:incII]\n"
        "- Il -no Doutorado: quatro membros titulares e um suplente."
    )
    assert block in prompt
    # The caput head is listed right above its incisos, so it is not repeated as context.
    assert "Regido por:" not in prompt
    assert "Formato dos trechos" in call["system_prompt"]
    assert "logo abaixo do span_id" in call["system_prompt"]
    assert "dispositivo superior" in call["system_prompt"]
    # Every span stays addressable, including those the deduplicated prompt does not list.
    facts = list(temporal_fact_spans(real_grounding(c)))
    assert call["schema"] == cited_answer_schema([*spans_of(c), *facts])
    assert f"[{ROOT}]" not in call["user_prompt"]


@pytest.mark.asyncio
async def test_dedup_lists_each_provision_once_and_accepts_caput_head():
    c = real_chunk()
    item = claim(text="A banca tem composição mínima.", quote=HEAD, span_id=ROOT + ":caput")
    call, result = await prompt_for(c, item=item)
    bodies = "\n".join(
        line for line in evidence_blocks(call["user_prompt"]).splitlines()
        if not line.startswith(("Regido por:", "Complementa o caput:"))
    )
    assert bodies.count("formada por, no mínimo") == 1
    assert bodies.count("quatro membros titulares") == 1
    assert result.citation_audit["first_verdicts"][0]["status"] == "supported"


@pytest.mark.asyncio
@pytest.mark.parametrize("context,dedup", [(False, False), (False, True), (True, False)])
async def test_prompt_flags_independently_preserve_legacy_headers_or_listing(monkeypatch, context, dedup):
    monkeypatch.setenv("SPAN_CONTEXT_IN_PROMPT", str(context))
    monkeypatch.setenv("DEDUP_SPAN_BLOCKS", str(dedup))
    c = real_chunk()
    call, _ = await prompt_for(c)
    prompt = call["user_prompt"]
    spans = spans_of(c)
    if not dedup:
        assert f"[{ROOT}]\n{c.content}" in prompt
        assert f"[{ROOT}:caput]\n{spans[ROOT + ':caput'].text}" in prompt
    else:
        assert f"[{ROOT}]" not in prompt
        assert f"[{ROOT}:caput]\n{HEAD}\n\n" in prompt
    if not context:
        assert "Regido por:" not in prompt
        assert "Resolução 956/2025, artigo 50" + TEMPORAL + "\n" in prompt
    if not context and not dedup:
        legacy = "\n\n".join(
            f"Resolução 956/2025, artigo 50{TEMPORAL}\n[{s.span_id}]\n{s.text}"
            for s in spans.values()
        )
        assert legacy in prompt


@pytest.mark.asyncio
async def test_article_without_subdivisions_lists_full_caput_and_structure():
    c = real_chunk("170", "ufpi-177-2012")
    call, _ = await prompt_for(c, norm="ufpi-177-2012")
    assert (
        "ARTIGO: Resolução 177/2012, art. 170 — Título XII — DAS FORMAS DE INGRESSO; "
        "Capítulo I — DAS FORMAS REGULARES DE INGRESSO; Seção V — Da Remoção"
    ) in call["user_prompt"]
    assert f"art. 170, caput\n[ufpi-177-2012:art170:caput]\n{c.content}" in call["user_prompt"]
    assert call["user_prompt"].count("A remoção de sede") == 1


@pytest.mark.asyncio
async def test_nested_context_in_prompt_and_parent_only_shows_head():
    c = chunk("Art. 68. Regras gerais:\n§ 1º Documentos exigidos:\nI - Documentos pessoais:\na) Documento de identificação.")
    call, _ = await prompt_for(c, norm="ufpi-177-2012")
    prompt = call["user_prompt"]
    assert "art. 68, § 1º › inciso I › alínea a\n[ufpi-177-2012:art68:p1:incI:ala]" in prompt
    # Every governing head is listed above its children, so no context line is needed.
    assert "Complementa o caput:" not in prompt and "Regido por:" not in prompt
    assert "[ufpi-177-2012:art68:p1:incI]\nI - Documentos pessoais:\n\n" in prompt
    assert prompt.count("Documento de identificação.") == 1


def test_context_lines_appear_only_when_a_governing_text_is_not_listed():
    from rag_baseline.cited_generation import render_span_blocks
    c = chunk("Art. 68. Regras gerais:\n§ 1º Documentos exigidos:\nI - Documentos pessoais:")
    spans = spans_of(c, "ufpi-177-2012")
    settings = BaselineSettings(_env_file=None)
    assert "Regido por" not in render_span_blocks(spans, {}, settings)
    # When a governing span is missing (e.g. dropped by a duplicate address), context fills in.
    missing = {k: v for k, v in spans.items() if not k.endswith(":p1") and not k.endswith(":caput")}
    text = render_span_blocks(missing, {}, settings)
    assert 'Regido por: "§ 1º Documentos exigidos:"' in text
    assert 'Complementa o caput: "Regras gerais:"' in text


@pytest.mark.asyncio
async def test_temporal_role_and_registry_facts_survive_prompt_changes():
    c = real_chunk()
    temporal = real_grounding(c, temporal_role="historical").model_copy(update={
        "known_relations": [KnownRelation(
            source_norm=NORM, target_norm="ufpi-1056-2026", relation="AMENDED_BY",
            evidence_source="registro", evidence_article="1", target_article="50",
        )],
    })
    call, _ = await prompt_for(c, temporal=temporal)
    assert STRUCTURE + " — redação histórica; temporal_action=kept" in call["user_prompt"]
    for s in temporal_fact_spans(temporal).values():
        assert f"[{s.span_id}]\n{s.text}" in call["user_prompt"]


@pytest.mark.asyncio
async def test_ambiguous_spans_remain_listed_with_full_text():
    c = chunk("Art. 68. Regras gerais:\nI - Primeira lista:\na) Um documento.\nI - Segunda lista:\na) Outro documento.")
    call, _ = await prompt_for(c, norm="ufpi-177-2012")
    spans = spans_of(c, "ufpi-177-2012")
    for s in spans.values():
        if s.ambiguous:
            assert f"[{s.span_id}]\n{s.text}" in call["user_prompt"]


def test_new_flags_default_to_enabled():
    settings = BaselineSettings(_env_file=None)
    assert settings.SPAN_CONTEXT_IN_PROMPT
    assert settings.SPAN_CONTEXT_IN_VERIFIER
    assert settings.DEDUP_SPAN_BLOCKS


def test_paragraph_does_not_inherit_caput_minimum_for_limit_type():
    # Art. 50, § 1º complements a caput that says "no mínimo"; that is not its own limit.
    spans = spans_of(real_chunk())
    sid = ROOT + ":p1"
    assert spans[sid].context == () and "no mínimo" in spans[sid].complements
    spans[sid] = replace(spans[sid], text=spans[sid].text + " Exigem-se quatro membros titulares.")
    item = calculation_claim(support=[dict(span_id=sid, quote="Exigem-se quatro membros titulares.")])
    # The calculation itself is supported; only the limit type is undecided here.
    verdict = verify_claim(item, spans, question=QUESTION)
    assert not any(code.startswith("calculation_") for code in verdict.codes)
    # No limit word in the quote, governing context or question: negation still applies.
    assert verdict.codes == ["negation_added"]


def test_weak_limit_words_in_context_do_not_classify():
    spans = spans_of(real_chunk())
    sid = ROOT + ":caput:incII"
    spans[sid] = replace(spans[sid], context=("Até o fim do semestre:",), structure="Seção — Limites")
    # Weak words are ignored in context, so the question's "mínimo" decides.
    assert verify_claim(calculation_claim(), spans, question=QUESTION + " Há um mínimo?").codes == []
    spans[sid] = replace(spans[sid], context=("No máximo:",))
    assert "calculation_conclusion_mismatch" in verify_claim(
        calculation_claim(), spans, question=QUESTION + " Há um mínimo?").codes


@pytest.mark.asyncio
async def test_ambiguous_span_header_has_no_address():
    c = chunk("Art. 68. Regras gerais:\nI - Primeira lista:\nI - Segunda lista:")
    call, _ = await prompt_for(c, norm="ufpi-177-2012")
    assert "inciso I" not in call["user_prompt"].split("PERGUNTA:")[0].split("[/TEMPORAL GROUNDING]")[-1]


def test_address_ordinals_and_lettered_article_label():
    from rag_baseline.cited_generation import span_address, span_context_lines
    c = chunk("Art. 7º-A. Regras gerais:\n§ 1º Primeira.\n§ 10. Décima regra.", article_number="7")
    spans = spans_of(c, "ufpi-177-2012")
    root = "ufpi-177-2012:art7"
    assert span_address(spans[root + ":p1"], spans) == "§ 1º"
    assert span_address(spans[root + ":p10"], spans) == "§ 10"
    assert span_context_lines(spans[root + ":p1"]) == ['Complementa o caput: "Regras gerais:"']


def test_repair_candidates_carry_context_and_hide_article_span(monkeypatch):
    from rag_baseline.citation_contracts import CitedAnswer, ClaimVerdict
    from rag_baseline.cited_generation import _repair_request
    spans = spans_of(real_chunk())
    answer = CitedAnswer(claims=[calculation_claim()], answer_type="answer", missing_user_fact=None)
    verdicts = [ClaimVerdict(index=0, status="rejected", codes=["negation_added"], span_ids=[])]
    request = _repair_request(answer, verdicts, spans, None, None, BaselineSettings(_env_file=None))
    by_id = {c["span_id"]: c for c in request["candidate_spans"]}
    assert ROOT not in by_id
    inciso = by_id[ROOT + ":caput:incII"]
    assert inciso["dispositivo"] == "Resolução 956/2025, art. 50, caput › inciso II"
    assert inciso["estrutura"] == STRUCTURE
    assert inciso["contexto"] == ['Regido por: "A banca examinadora do Exame de Qualificação é formada por, no mínimo:"']
    legacy = _repair_request(answer, verdicts, spans, None, None, BaselineSettings(
        _env_file=None, SPAN_CONTEXT_IN_PROMPT=False, DEDUP_SPAN_BLOCKS=False))
    assert {"span_id", "text"} == set(legacy["candidate_spans"][0])
    assert ROOT in {c["span_id"] for c in legacy["candidate_spans"]}


@pytest.mark.asyncio
async def test_default_mode_keeps_temporal_role_per_chunk_and_accepts_hidden_article_span():
    old = real_chunk()
    item = claim(text="A banca tem composição mínima.", quote=HEAD, span_id=ROOT)
    temporal = real_grounding(old, temporal_role="historical")
    call, result = await prompt_for(old, temporal=temporal, item=item)
    assert f"[{ROOT}]" not in call["user_prompt"]
    article_lines = [
        line for line in call["user_prompt"].splitlines()
        if line.startswith("ARTIGO: Resolução 956/2025, art. 50")
    ]
    assert len(article_lines) == 1 and "redação histórica" in article_lines[0]
    # The whole-article span is not listed but stays a valid address.
    assert result.citation_audit["first_verdicts"][0]["status"] == "supported"


ART34_IV = "Os exames de proficiência têm validade de três anos."


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_misaddressed_literal_quote_moves_to_its_only_holder(monkeypatch, enabled):
    # Observed: the text of inciso IV copied under the next block's id (parágrafo único).
    monkeypatch.setenv("QUOTE_REATTRIBUTION", str(enabled))
    c = real_chunk("34")
    item = claim(text="Os exames de proficiência têm validade de três anos.", quote=ART34_IV,
                 span_id=NORM + ":art34:punico")
    _, result = await prompt_for(c, item=item)
    audit = result.citation_audit
    if enabled:
        assert audit["first_verdicts"][0]["status"] == "supported"
        assert audit["reattributed_quotes"][0]["span_id"] == NORM + ":art34:caput:incIV"
    else:
        assert "quote_not_found" in audit["first_verdicts"][0]["codes"]
        assert audit["reattributed_quotes"] == []


def test_ambiguous_quote_holder_is_not_reattributed():
    from rag_baseline.cited_generation import _quote_owner
    c = chunk("Art. 68. Regras gerais:\nI - O prazo é de dez dias.\nII - O prazo é de dez dias.")
    spans = spans_of(c, "ufpi-177-2012")
    root = "ufpi-177-2012:art68"
    # Two provisions hold the same wording: the address stays as written.
    assert _quote_owner("O prazo é de dez dias.", spans[root + ":caput"], spans) is None
    # A quote found in the cited span itself needs no correction.
    assert _quote_owner("O prazo é de dez dias.", spans[root + ":caput:incI"], spans) is None


def test_quote_across_two_children_is_not_reattributed_to_their_container():
    from rag_baseline.cited_generation import _quote_owner
    c = chunk("Art. 68. Regras:\nI - por intercâmbio acadêmico;\nII - por até dois semestres.")
    spans = spans_of(c, "ufpi-177-2012")
    root = "ufpi-177-2012:art68"
    quote = "por intercâmbio acadêmico;\nII - por até dois semestres"
    assert _quote_owner(quote, spans[root + ":caput:incI"], spans) is None
    # The container's own wording can still be re-addressed to it.
    assert _quote_owner("Regras:", spans[root + ":caput:incI"], spans).span_id == root + ":caput"
