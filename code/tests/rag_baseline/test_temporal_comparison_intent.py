import pytest

from rag_baseline.agentic import classify_temporal_intent
from rag_baseline.versioning import NormativeRegistry, VersionFilter


@pytest.fixture
def registry():
    return NormativeRegistry.load()


@pytest.mark.parametrize(
    "question,expected,norm_ids",
    [
        (
            "Segundo a Resolução 658/2024, e não a 956/2025, quantas línguas eram "
            "exigidas no doutorado?",
            "historical",
            {"ufpi-658-2024", "ufpi-956-2025"},
        ),
        (
            "A Resolução 658/2024 ainda está vigente ou foi substituída pela 956/2025?",
            "validity",
            {"ufpi-658-2024", "ufpi-956-2025"},
        ),
        (
            "A Resolução 956/2025 revogou a Resolução 658/2024?",
            "indeterminate",
            {"ufpi-658-2024", "ufpi-956-2025"},
        ),
        (
            "Qual a diferença entre a Resolução 658/2024 e a 956/2025 sobre proficiência?",
            "comparison",
            {"ufpi-658-2024", "ufpi-956-2025"},
        ),
        (
            "Na graduação, a Resolução 1.056/2026 manda esperar o semestre seguinte para "
            "aplicar a mudança na coordenação de estágio da 177/2012 ou ela vale desde "
            "a publicação?",
            "indeterminate",
            {"ufpi-177-2012", "ufpi-1056-2026"},
        ),
    ],
    ids=["segundo-nao-sucessora", "validade", "revogacao", "diferenca", "G3-08"],
)
def test_review_regressions(question, expected, norm_ids, registry):
    intent = classify_temporal_intent(question, registry=registry)

    assert intent.mode == expected
    assert set(intent.norm_ids) == norm_ids
    assert len(intent.norm_ids) == len(norm_ids)


@pytest.mark.parametrize(
    "question",
    [
        "No mestrado, o que mudou da Resolução 658/2024 para a 956/2025 na dispensa de "
        "estágio docência por participação anterior no PED ou vínculo docente atual no EBTT?",
        "No doutorado acadêmico, o que mudou da Resolução 658/2024 para a 956/2025 quanto à "
        "formação cultural e à obrigação de cursar componentes culturais específicos?",
        "Vou ingressar num doutorado da UFPI no próximo semestre. Ouvi dizer que é preciso "
        "proficiência em duas línguas estrangeiras. Isso vale para mim? O que mudou em relação "
        "à Resolução 658/2024?",
    ],
    ids=["mestrado-estagio", "doutorado-formacao", "doutorado-proficiencia"],
)
def test_real_change_questions_include_both_norms(question, registry):
    intent = classify_temporal_intent(question, registry=registry)

    assert intent.mode == "comparison"
    assert set(intent.norm_ids) == {"ufpi-658-2024", "ufpi-956-2025"}
    assert len(intent.norm_ids) == 2
    assert intent.needs_history
    assert VersionFilter(registry).excluded_sources(intent) == []


@pytest.mark.parametrize(
    "question,expected,norm_ids",
    [
        (
            "Segundo a Resolução 658/2024, quantas línguas eram exigidas?",
            "historical",
            ["ufpi-658-2024"],
        ),
        ("A Resolução 658/2024 ainda está vigente?", "validity", ["ufpi-658-2024"]),
        ("Mudei de curso, o que acontece com meu histórico?", "indeterminate", []),
        ("O que mudou no meu histórico depois que mudei de curso?", "indeterminate", []),
        ("O que mudou na Resolução 956/2025?", "indeterminate", ["ufpi-956-2025"]),
        ("Quais regras constam da Resolução 658/2024?", "indeterminate", ["ufpi-658-2024"]),
        ("Qual a mudança na Resolução 658/2024?", "indeterminate", ["ufpi-658-2024"]),
        ("Quais as mudanças na Resolução 658/2024?", "indeterminate", ["ufpi-658-2024"]),
        (
            "As regras da Resolução 658/2024 e da Resolução 956/2025?",
            "indeterminate",
            ["ufpi-956-2025", "ufpi-658-2024"],
        ),
    ],
)
def test_non_comparison_intents_are_preserved(question, expected, norm_ids, registry):
    intent = classify_temporal_intent(question, registry=registry)

    assert intent.mode == expected
    assert intent.norm_ids == norm_ids


@pytest.mark.parametrize("status", ["revogada", "substituida"])
@pytest.mark.parametrize(
    "question",
    [
        "O que mudou na Resolução 321/2020?",
        "Mudou a exigência da Resolução 321/2020?",
        "O que muda na Resolução 321/2020?",
        "Como mudou a exigência da Resolução 321/2020?",
        "O que alterou entre a Resolução 321/2020 e a regra nova?",
        "Qual a alteração entre a Resolução 321/2020 e a regra nova?",
        "A exigência em relação à Resolução 321/2020?",
        "A exigência, comparado com a Resolução 321/2020?",
        "A exigência, comparando com a Resolução 321/2020?",
        "Quais as diferenças entre a Resolução 321/2020 e a Resolução 789/2022?",
    ],
)
def test_successor_is_taken_from_registry(question, status):
    registry = NormativeRegistry.model_validate(
        {
            "norms": [
                {
                    "norm_id": "ufpi-321-2020",
                    "sector": "pos_graduacao",
                    "sources": ["Resolução 321/2020"],
                    "status": status,
                    "superseded_by": "ufpi-789-2022",
                    "legal_basis": {
                        "source": "Resolução 789/2022",
                        "article": "2",
                        "text": "Fica revogada a Resolução 321/2020.",
                    },
                },
                {
                    "norm_id": "ufpi-789-2022",
                    "sector": "pos_graduacao",
                    "sources": ["Resolução 789/2022"],
                },
            ]
        }
    )
    intent = classify_temporal_intent(question, registry=registry)

    assert intent.mode == "comparison"
    assert intent.norm_ids == ["ufpi-321-2020", "ufpi-789-2022"]


@pytest.mark.parametrize(
    "question",
    [
        "O que mudou entre a Resolução 177/2012 e a 1.056/2026?",
        "Da Resolução 177/2012 para a 1.056/2026, quais as regras?",
    ],
)
def test_change_between_two_norms_without_revocation(question, registry):
    intent = classify_temporal_intent(question, registry=registry)

    assert intent.mode == "comparison"
    assert intent.norm_ids == ["ufpi-177-2012", "ufpi-1056-2026"]


def test_comparison_keeps_requested_year_and_before_amendment(registry):
    intent = classify_temporal_intent(
        "Em 2024, antes da alteração, o que mudou da Resolução 658/2024 para a 956/2025?",
        registry=registry,
    )

    assert intent.mode == "comparison"
    assert intent.requested_year == 2024
    assert intent.before_amendment is True


def test_historical_wording_is_preserved(registry):
    intent = classify_temporal_intent(
        "Segundo a Resolução 658/2024, qual era a redação da versão de 2024?",
        registry=registry,
    )

    assert intent.mode == "historical"
    assert intent.norm_ids == ["ufpi-658-2024"]
    assert intent.historical_wording is True
    assert intent.document_year == 2024
    assert intent.requested_year is None
