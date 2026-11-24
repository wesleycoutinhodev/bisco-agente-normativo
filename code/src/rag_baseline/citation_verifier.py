"""Deterministic checks establish literal attribution, not semantic entailment."""

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from math import ceil

from rag_baseline.citation_contracts import (
    SIDE_PATTERN,
    Calculation,
    CitedAnswer,
    Claim,
    ClaimVerdict,
)
from rag_baseline.config import BaselineSettings
from rag_baseline.content_locators import (
    _PARAGRAPH_LINE,
    ARTICLE,
    NORM,
    associated_norm,
    locator_mentions,
    norm_id,
)
from rag_baseline.evidence_spans import EvidenceSpan
from rag_baseline.evidence_support import _TENS, _UNITS, _digits
from rag_baseline.normative_output import FALLBACK_BODY, norm_name

PARTIAL_NOTICE = "Parte da explicação foi omitida por não ter correspondência literal nos trechos normativos recuperados."
INSUFFICIENT_BODY = "Os trechos normativos recuperados não permitem responder com segurança."
LOAD_BEARING_ROLES = frozenset({"conclusion", "condition", "exception", "deadline"})
SNAP_THRESHOLD = 0.90
DELIVERY_THRESHOLD = 0.5
LEVELS = frozenset({"graduacao", "pos_graduacao"})
NEGATION_MARKERS = frozenset(
    {
        "nao",
        "nunca",
        "nenhum",
        "nenhuma",
        "nem",
        "vedado",
        "vedada",
        "vedados",
        "vedadas",
        "vedacao",
        "proibido",
        "proibida",
        "proibidos",
        "proibidas",
        "impedido",
        "impedida",
    }
)
_NEGATION = re.compile(r"\b(?:" + "|".join(sorted(NEGATION_MARKERS)) + r")\b")
_LEVEL = re.compile(r"\b(?:pos[- ]graduacao|stricto sensu|mestrado|doutorado|graduacao)\b")


def normalize(text: str) -> str:
    lines = []
    for line in text.splitlines():
        marker = _PARAGRAPH_LINE.match(line)
        lines.append(f"§ {marker[1]}{line[marker.end() :]}" if marker else line)
    text = "\n".join(lines)
    text = "".join(
        c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c)
    )
    text = text.translate(
        str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "—": "-", "–": "-"})
    )
    text = re.sub(r"§\s*(\d+)[º°o]?", r"§ \1", text)
    return " ".join(text.split())


def has_negation(text: str) -> bool:
    return bool(_NEGATION.search(normalize(text)))


def mentioned_levels(text: str, *, quotes: list[str] | None = None) -> set[str]:
    text = normalize(text)
    quoted_expressions = {
        match[0] for quote in quotes or [] for match in _LEVEL.finditer(normalize(quote))
    }
    # Like copied locators, level expressions in the claim's own quotes are not scope.
    return {
        "graduacao" if match[0] == "graduacao" else "pos_graduacao"
        for match in _LEVEL.finditer(text)
        if match[0] not in quoted_expressions
    }


def valid_side(side: str | None) -> bool:
    return side is None or bool(re.fullmatch(SIDE_PATTERN, side))


def snap_quote(
    quote: str, span_text: str, threshold: float = SNAP_THRESHOLD
) -> tuple[str | None, float]:
    """Search nearby word-window sizes; ties keep the earliest, shortest window."""
    target = normalize(quote)
    if target in normalize(span_text):
        return quote, 1.0
    words = list(re.finditer(r"\S+", span_text))
    length = len(target.split())
    margin = max(2, ceil(length * 0.2))
    best, similarity = None, 0.0
    for start in range(len(words)):
        for size in range(max(1, length - margin), length + margin + 1):
            if start + size > len(words):
                break
            candidate = span_text[words[start].start() : words[start + size - 1].end()]
            matcher = SequenceMatcher(None, target, normalize(candidate), autojunk=False)
            if matcher.quick_ratio() <= similarity:
                continue
            ratio = matcher.ratio()
            if ratio > similarity:
                best, similarity = candidate, ratio
    return (best if similarity >= threshold else None), similarity


def side_name(side: str) -> str:
    if not valid_side(side):
        return ""
    return {"graduacao": "Graduação", "pos_graduacao": "Pós-graduação"}.get(
        side, norm_name(side) if re.fullmatch(r"ufpi-\d+-\d{4}", side) else side
    )


def compose_claims(claims: list[Claim], indices) -> tuple[str, dict[int, tuple[int, int]]]:
    """Section order follows first appearance, including when earlier claims are omitted."""
    indices = list(indices)
    sides = list(dict.fromkeys(c.side for c in claims))
    ordered = (
        [i for side in sides for i in indices if claims[i].side == side]
        if any(side is not None for side in sides)
        else indices
    )
    body, offsets = "", {}
    previous = None
    for i in ordered:
        if body:
            body += "\n\n"
        side = claims[i].side if valid_side(claims[i].side) else None
        if side is not None and side != previous:
            body += side_name(side) + ":\n\n"
        start = len(body)
        body += claims[i].text
        offsets[i] = (start, len(body))
        previous = side
    return body, offsets


_NUMERALS = {
    **_UNITS,
    **_TENS,
    "zero": 0,
    "cento": 100,
    "duzentos": 200,
    "duzentas": 200,
    "trezentos": 300,
    "trezentas": 300,
    "quatrocentos": 400,
    "quatrocentas": 400,
    "quinhentos": 500,
    "quinhentas": 500,
    "seiscentos": 600,
    "seiscentas": 600,
    "setecentos": 700,
    "setecentas": 700,
    "oitocentos": 800,
    "oitocentas": 800,
    "novecentos": 900,
    "novecentas": 900,
    "mil": 1000,
    "milhao": 1000000,
    "milhoes": 1000000,
    "bilhao": 1000000000,
    "bilhoes": 1000000000,
}
_NUMERAL_WORD = "|".join(sorted(_NUMERALS, key=len, reverse=True))
_NUMBER = rf"(?:\d+(?:\.\d{{3}})*(?:,\d+)?|(?:{_NUMERAL_WORD})(?:\s+(?:e\s+)?(?:{_NUMERAL_WORD}))*)"
_NUMBER_PATTERN = re.compile(rf"\b{_NUMBER}\b")


def _number_value(text: str) -> str:
    if text[0].isdigit():
        return _digits(text.replace(".", ""))
    total, group = 0, 0
    for token in text.split():
        if token == "e":
            continue
        value = _NUMERALS[token]
        if value >= 1000000:
            total += (group or 1) * value
            group = 0
        elif value == 1000:
            group = (group or 1) * value
        else:
            group += value
    return str(total + group)


def _values(text: str) -> set[str]:
    return {_number_value(m[0]) for m in _NUMBER_PATTERN.finditer(text)}


def _following_word(text, match):
    word = re.match(r"\s+(\w+)\b", text[match.end() :])
    return word[1] if word else None


def _number_units(text):
    return {
        (_number_value(match[0]), unit)
        for match in _NUMBER_PATTERN.finditer(text)
        if (unit := _following_word(text, match)) is not None
    }


def _ancestors(cited, spans):
    result = {}
    for span in cited:
        while span is not None:
            result[span.span_id] = span
            span = spans.get(span.parent_id)
    return list(result.values())


def _matches(mention, span):
    if span.kind == "fact":
        return (
            mention.subdivision_type == "paragraph"
            and mention.subdivision_value == span.paragraph
            and (mention.article is None or mention.article == span.article)
            and (mention.norm_id is None or mention.norm_id == span.norm_id)
        )
    # An ambiguous label cannot certify which subdivision the claim names.
    return (
        not span.ambiguous
        and mention.subdivision_type == span.kind
        and mention.subdivision_value == span.label
        and (mention.article is None or mention.article == span.article)
        and (mention.norm_id is None or mention.norm_id == span.norm_id)
    )


_DEADLINE = re.compile(
    rf"\b({_NUMBER})\s+(?:\(\s*{_NUMBER}\s*\)\s*)?dias?\b"
    r"(?:\s+(util|uteis|corridos?|letivos?))?\b"
)
_QUALIFIER = re.compile(r"\bdias?\s+(util|uteis|corridos?|letivos?)\b")


def _qualifier(value):
    return {"util": "uteis", "corrido": "corridos", "letivo": "letivos"}.get(value, value or "")


def _qualifiers(text):
    return {_qualifier(m[1]) for m in _QUALIFIER.finditer(text)}


def _deadlines(text):
    result = {}
    for match in _DEADLINE.finditer(text):
        value = _number_value(match[1])
        result.setdefault(value, set()).add(_qualifier(match[2]))
    return result


def _decimal_value(value):
    value = normalize(value)
    if not _NUMBER_PATTERN.fullmatch(value):
        raise InvalidOperation
    return Decimal(_number_value(value).replace(",", "."))


def _decimal_values(text):
    return {Decimal(value.replace(",", ".")) for value in _values(normalize(text))}


# Calculation payloads use JSON decimals; their prose may spell the same value
# with either separator. Question/evidence parsing retains its existing rules.
_CALCULATION_NUMBER_PATTERN = re.compile(rf"\b(?:\d+(?:\.\d{{3}})*,\d+|\d+\.\d+|{_NUMBER})\b")


def _calculation_text_value(value):
    if re.fullmatch(r"\d+\.\d+", value):
        return Decimal(value)
    return _decimal_value(value)


_MINIMUM = re.compile(
    r"\b(?:minim[oa]|pelo menos|no minimo|igual ou superior|nao inferior)\b"
)
# A validity period is a maximum age: "validade de tres anos" accepts up to three.
_MAXIMUM = re.compile(
    r"\b(?:maxim[oa]|no maximo|ate|nao superior|igual ou inferior|limite|validade)\b"
)
_NEGATIVE_CONCLUSION = re.compile(
    r"\b(?:reprov\w*|insuficiente|inferior ao minimo|menor que o minimo|abaixo d[oa]s?|"
    r"exced\w*|ultrapass\w*|perd\w*|venc\w*|expir\w*|esgot\w*|descumpr\w*|fora d[oa]s?|"
    r"sem direito)\b"
)
# Explicit outcome words. Modal wording of a rule ("pode", "permite") is not an outcome.
_POSITIVE_CONCLUSION = re.compile(
    r"\b(?:atend\w*|ating\w*|cumpr\w*|satisf\w*|alcan\w*|preench\w*|aprovad[oa]s?|"
    r"valid[oa]s?|aceit[oa]s?|suficiente|dentro d[oa]s?|tem direito)\b"
)
AMBIGUOUS = "ambiguous"


# Governing provisions and structure names only classify a limit with explicit words;
# "ate"/"limite" are common there in non-limiting senses ("ate o fim do semestre").
_STRONG_MAXIMUM = re.compile(r"\b(?:maxim[oa]|no maximo|nao superior|igual ou inferior)\b")


def _limit_type(text, *, strong=False):
    text = normalize(text)
    maximum_pattern = _STRONG_MAXIMUM if strong else _MAXIMUM
    minimum, maximum = bool(_MINIMUM.search(text)), bool(maximum_pattern.search(text))
    if minimum == maximum:
        return None
    return "minimum" if minimum else "maximum"


def _calculation_satisfies_limit(
    calculation, quotes, question, provision_context="", *, strict=False, claim_text=""
):
    # The quote decides first; the governing provisions come before the user's wording.
    limit_type = (
        _limit_type(" ".join(quotes))
        or _limit_type(provision_context, strong=True)
        or _limit_type(question, strong=strict)
        or (_limit_type(claim_text, strong=True) if claim_text else None)
    )
    if limit_type is None:
        return None
    compared = Decimal(str(
        calculation.result if calculation.result is not None else calculation.user_values[0]
    ))
    threshold = Decimal(str(calculation.norm_value))
    return compared >= threshold if limit_type == "minimum" else compared <= threshold


def _verify_calculation(calculation, quotes, question, recompute):
    if calculation is None:
        return ["calculation_missing"], set()
    codes = []
    operands = [Decimal(str(value)) for value in calculation.user_values]
    question_values = _decimal_values(question)
    for value in operands:
        if not any(abs(value - supplied) <= Decimal("0.001") for supplied in question_values):
            codes.append("calculation_operand_unsupported")
    if not operands:
        codes.append("calculation_without_user_value")
    threshold = Decimal(str(calculation.norm_value))
    if threshold not in _decimal_values(" ".join(quotes)):
        codes.append("calculation_threshold_unsupported")
    result = Decimal(str(calculation.result)) if calculation.result is not None else None
    valid_operands = bool(operands)
    valid_operands &= calculation.operation != "compare" or len(operands) == 1
    valid_operands &= calculation.operation != "difference" or len(operands) >= 2
    if not valid_operands or (calculation.operation != "compare" and result is None):
        codes.append("calculation_mismatch")
    elif result is not None and recompute:
        total = sum(operands, Decimal(0))
        expected = {
            "compare": operands[0], "sum": total, "mean": total / len(operands),
            "difference": operands[0] - sum(operands[1:], Decimal(0)),
        }[calculation.operation]
        if abs(expected - result) > Decimal("0.01"):
            codes.append("calculation_mismatch")
    exemptions = set(operands) | {threshold}
    if result is not None:
        exemptions.add(result)
    return list(dict.fromkeys(codes)), exemptions if not codes else set()


def verify_claim(
    claim: Claim, spans: dict[str, EvidenceSpan], index: int = 0, question: str = "",
    *, norm_ids: list[str] | None = None, calculation_recompute: bool | None = None,
    span_context: bool | None = None, infer_calculation: bool | None = None,
    require_direction: bool = False,
) -> ClaimVerdict:
    if claim.basis == "absence":
        return ClaimVerdict(index=index, status="rejected", codes=[], span_ids=[])
    codes = []
    if not valid_side(claim.side):
        codes.append("invalid_side")
    if not claim.text.strip():
        codes.append("empty_claim")
    if not claim.support:
        codes.append("no_support")
    cited = []
    quotes = []
    for support in claim.support:
        span = spans.get(support.span_id)
        quote = normalize(support.quote)
        quotes.append(quote)
        if span is None:
            codes.append("unknown_span")
        else:
            cited.append(span)
        if len(re.findall(r"\b\w+\b", quote)) < 4:
            codes.append("quote_too_short")
        if span is not None and quote not in normalize(span.text):
            codes.append("quote_not_found")
    text = normalize(claim.text)
    leveled = [s for s in cited if s.kind != "fact" and s.sector in LEVELS]
    if claim.side in LEVELS and any(s.sector != claim.side for s in leveled):
        codes.append("side_mismatch")
    if (
        claim.side
        and re.fullmatch(r"ufpi-\d+-\d{4}", claim.side)
        and any(s.kind != "fact" and s.norm_id != claim.side for s in cited)
    ):
        codes.append("side_mismatch")
    levels = mentioned_levels(text, quotes=quotes)
    if leveled and levels - {s.sector for s in leveled}:
        codes.append("level_mismatch")
    calculation_values = set()
    calculation_negation_exempt = False
    if claim.basis == "calculation":
        if calculation_recompute is None or span_context is None:
            settings = BaselineSettings()
            if calculation_recompute is None:
                calculation_recompute = settings.CALCULATION_RECOMPUTE
            if span_context is None:
                span_context = settings.SPAN_CONTEXT_IN_VERIFIER
        calculation_codes, calculation_values = _verify_calculation(
            claim.calculation, quotes, question, calculation_recompute
        )
        codes.extend(calculation_codes)
        if not calculation_codes:
            # Governing provisions (never the complemented caput of a paragraph) only
            # classify the limit. They supply no number or level; a calculation's
            # negation is exempt only because the verified numbers decide its outcome.
            provision_context = " ".join(
                part
                for s in cited
                for part in (*s.context, s.structure or "")
            ) if span_context else ""
            satisfies_limit = _calculation_satisfies_limit(
                claim.calculation, quotes, question, provision_context,
                # An inferred comparison reads the limit only from explicit words, and
                # may fall back on the claim's own "minimo"/"maximo".
                strict=require_direction, claim_text=claim.text if require_direction else "",
            )
            negative = _conclusion_polarity(claim.text)
            outcome = negative in (True, False)
            if satisfies_limit is not None and negative == AMBIGUOUS:
                # A stray negation or two conclusions leave the direction unread.
                codes.append("calculation_conclusion_ambiguous")
            elif satisfies_limit is not None and outcome and satisfies_limit == negative:
                codes.append("calculation_conclusion_mismatch")
            elif satisfies_limit is None and require_direction:
                codes.append("calculation_direction_unknown")
            calculation_negation_exempt = satisfies_limit is not None and outcome
    if claim.basis == "comparison":
        cited_norms = {s.norm_id for s in cited if s.kind != "fact"}
        if len(cited_norms.intersection(norm_ids or [])) < 2:
            codes.append("comparison_side_missing")
    if claim.basis != "calculation" and has_negation(text) and not any(has_negation(q) for q in quotes):
        codes.append("negation_added")
    ancestors = _ancestors(cited, spans)
    erase = []

    def quoted(start, end):
        # A cross-reference copied inside the claim's own quotation restates the cited
        # text; it is not an attribution. The output guard still decides if it may appear.
        segment = text[start:end].strip()
        return bool(segment) and any(segment in quote for quote in quotes)

    norms = list(NORM.finditer(text))
    for match in norms:
        if quoted(match.start(), match.end()) or any(
            s.norm_id == norm_id(match)
            or (s.kind == "fact" and norm_id(match) in s.related_norm_ids)
            for s in cited
        ):
            erase.append((match.start(), match.end()))
        else:
            codes.append("locator_mismatch")
    for match in ARTICLE.finditer(text):
        bound = associated_norm(text, match, norms)
        if quoted(match.start(), match.end()) or all(
            any(
                s.article == number and (bound is None or s.norm_id == norm_id(bound))
                for s in cited
            )
            for number in re.findall(r"\d+", match[1])
        ):
            erase.append((match.start(), match.end()))
        else:
            codes.append("locator_mismatch")
    for mention in locator_mentions(text):
        if quoted(mention.start, mention.end) or any(_matches(mention, s) for s in ancestors):
            erase.append((mention.start, mention.end))
        else:
            codes.append("locator_mismatch")
    numeric_text = text
    for start, end in sorted(erase, reverse=True):
        numeric_text = numeric_text[:start] + " " * (end - start) + numeric_text[end:]
    numeric_levels = mentioned_levels(text) | ({claim.side} if claim.side in LEVELS else set())
    explicit_norms = {norm_id(match) for match in norms}
    numeric_quotes = []
    for support in claim.support:
        span = spans.get(support.span_id)
        if span is None:
            continue
        if span.kind != "fact":
            if numeric_levels and span.sector is not None and span.sector not in numeric_levels:
                continue
            if explicit_norms and span.norm_id not in explicit_norms:
                continue
        numeric_quotes.append(normalize(support.quote))
    user_text = normalize(question)
    user_deadlines = _deadlines(user_text)
    user_units = _number_units(user_text)
    numeric_deadlines = list(_DEADLINE.finditer(numeric_text))
    calculation_text = claim.basis == "calculation"
    quoted_values = (
        _decimal_values(" ".join(numeric_quotes)) if calculation_text
        else _values(" ".join(numeric_quotes))
    )
    supplied_deadlines = (
        {Decimal(v.replace(",", ".")) for v in user_deadlines}
        if calculation_text else user_deadlines
    )
    supplied_units = (
        {(Decimal(v.replace(",", ".")), unit) for v, unit in user_units}
        if calculation_text else user_units
    )

    def text_number(match):
        return _calculation_text_value(match[0]) if calculation_text else _number_value(match[0])

    def supplied_by_user(match):
        value = text_number(match)
        if any(d.start() <= match.start() < d.end() for d in numeric_deadlines):
            return value in supplied_deadlines
        unit = _following_word(numeric_text, match)
        return unit is not None and (value, unit) in supplied_units

    quote_sentences = []
    for support in claim.support:
        span = spans.get(support.span_id)
        if span is None or span.kind == "fact":
            continue
        body, quote = normalize(span.text), normalize(support.quote)
        at = body.find(quote)
        if at >= 0:
            start = max(body.rfind(mark, 0, at) for mark in (". ", "; ", ": ")) + 1
            ends = [i for i in (body.find(m, at + len(quote)) for m in (". ", "; ")) if i >= 0]
            quote_sentences.append(body[start : min(ends) if ends else len(body)])

    def article_in_cited_span(match):
        # "um"/"uma" before a plain word is usually an article: it counts as stated when
        # the same wording ("uma unica vez") is in the quote's own sentence. Before a
        # counted noun ("um semestre") or a function word it stays a number.
        if match[0] not in ("um", "uma"):
            return False
        following = _following_word(numeric_text, match)
        if following is None or following in _FUNCTION_WORDS or _stem(following) in _MEASURE_STEMS:
            return False
        return any(
            re.search(rf"\b{match[0]} {re.escape(following)}\b", sentence)
            for sentence in quote_sentences
        )

    number_pattern = _CALCULATION_NUMBER_PATTERN if calculation_text else _NUMBER_PATTERN
    if any(
        text_number(match) not in quoted_values and not supplied_by_user(match)
        and text_number(match) not in calculation_values
        and not article_in_cited_span(match)
        for match in number_pattern.finditer(numeric_text)
    ):
        codes.append("number_not_in_quotes")
    deadlines = _deadlines(text)
    # Only a numbered deadline supplied by the user bypasses qualifier matching.
    qualified_text = _DEADLINE.sub(
        lambda m: " " * len(m[0]) if _number_value(m[1]) in user_deadlines else m[0], text
    )
    if _qualifiers(qualified_text) - set().union(*(_qualifiers(q) for q in numeric_quotes)):
        codes.append("deadline_qualifier_mismatch")
    quoted_deadlines = {}
    for quote in numeric_quotes:
        for value, qualifiers in _deadlines(quote).items():
            quoted_deadlines.setdefault(value, set()).update(qualifiers)
    for value, qualifiers in deadlines.items():
        if value in user_deadlines:
            continue
        quoted = quoted_deadlines.get(value, set())
        if qualifiers - quoted or ("" in qualifiers and quoted - {""}):
            codes.append("deadline_qualifier_mismatch")
    if (
        claim.basis == "calculation" and (not calculation_negation_exempt or codes)
        and has_negation(text) and not any(has_negation(q) for q in quotes)
    ):
        codes.append("negation_added")
    codes = list(dict.fromkeys(codes))
    if (
        claim.basis == "norm"
        and set(codes) <= _INFERABLE_CODES
        and (infer_calculation if infer_calculation is not None
             else BaselineSettings().INFER_CALCULATION)
    ):
        inferred = _infer_comparison(numeric_text, quotes, question)
        if inferred is not None:
            # A rule claim that applies a cited limit to a user value is checked as that
            # comparison, including the limit type and the direction of the conclusion.
            trial = verify_claim(
                claim.model_copy(update={"basis": "calculation", "calculation": inferred}),
                spans, index, question, norm_ids=norm_ids,
                calculation_recompute=calculation_recompute, span_context=span_context,
                infer_calculation=False, require_direction=True,
            )
            if trial.status == "supported" and codes:
                return trial.model_copy(update={"inferred_calculation": inferred})
            if "calculation_conclusion_mismatch" in trial.codes:
                # Even an otherwise clean rule claim may not conclude against the
                # comparison it states ("tres titulares atende ao minimo de quatro").
                codes.append("calculation_conclusion_mismatch")
    return ClaimVerdict(
        index=index,
        status="rejected" if codes else "supported",
        codes=codes,
        span_ids=list(dict.fromkeys(s.span_id for s in cited)),
    )


_INFERABLE_CODES = frozenset({"negation_added", "number_not_in_quotes"})
_LOCATOR_NUMBERS = re.compile(r"\b(?:art|arts|artigo)\.?\s*\d+\w*|§\s*\d+\w*", re.IGNORECASE)


# Counted nouns: "um/uma" before them is a quantity, not an article.
_MEASURE_NOUNS = frozenset({
    "semestre", "ano", "mes", "dia", "semana", "periodo", "vez", "credito", "hora", "ponto",
    "membro", "titular", "suplente", "aluno", "discente", "docente", "disciplina",
    "componente", "lingua", "prova", "avaliacao", "reprovacao", "falta", "nota", "turma",
    "bolsa", "trabalho", "artigo", "orientando", "relator",
})
_FUNCTION_WORDS = frozenset({
    "a", "o", "as", "os", "e", "ou", "de", "da", "do", "das", "dos", "em", "no", "na", "nos",
    "nas", "um", "uma", "por", "para", "com", "que", "se", "ao", "aos", "pelo", "pela",
    "ser", "foi", "tem", "ter", "sua", "seu", "meu", "minha", "mais", "menos", "apenas",
})


def _stem(word):
    """One stem for singular and plural ("semestre"/"semestres", "mes"/"meses")."""
    word = word.strip("().,;:")
    if len(word) > 4 and word.endswith(("oes", "aes")):
        return word[:-3] + "ao"
    if len(word) > 3 and word.endswith("s"):
        word = word[:-1]
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


_MEASURE_STEMS = frozenset(_stem(word) for word in _MEASURE_NOUNS)


def _is_count_word(match, text):
    """'um'/'uma' counts only before a measured noun; numerals always count."""
    if match[0] not in ("um", "uma"):
        return True
    following = re.match(r"\s+(\w+)", text[match.end():])
    return bool(following) and _stem(following[1]) in _MEASURE_STEMS


def _number_contexts(text, *, window=3):
    """Each number with the content words of its own clause around it."""
    text = _LOCATOR_NUMBERS.sub(" ", normalize(text))
    words = [(m.start(), m[0]) for m in re.finditer(r"\w+|%", text)]
    result = []
    for match in _CALCULATION_NUMBER_PATTERN.finditer(text):
        if not _is_count_word(match, text):
            continue
        # The window never crosses punctuation into another clause ("6,8" and "3.200"
        # are numbers, so only a mark followed by a space ends a clause).
        start = max(text.rfind(mark, 0, match.start()) for mark in (", ", "; ", ": ", ". ")) + 1
        ends = [
            i for i in (text.find(mark, match.end()) for mark in (", ", "; ", ": ", ". "))
            if i >= 0
        ]
        end = min(ends) if ends else len(text)
        before = [w for s, w in words if start <= s < match.start()]
        after = [w for s, w in words if match.end() <= s < end]
        nearby = [
            _stem(w) for w in [*before[-window:], *after[:window]]
            if w not in _FUNCTION_WORDS and not w[0].isdigit()
        ]
        result.append((_calculation_text_value(match[0]), set(nearby) - {"%"}, "%" in after[:1]))
    return result


def _infer_comparison(numeric_text, quotes, question):
    """One user value against one cited limit about the same measured thing.

    The pair must share a nearby noun ("nota", "titulares", "periodo"), so "2 anos" is
    never compared with "4 semestres"; percentages are never inferred. Anything
    ambiguous gives None.
    """
    text_values = {value for value, _, _ in _number_contexts(numeric_text)}
    question_numbers = _number_contexts(question)
    quote_numbers = _number_contexts(" ".join(quotes))
    question_values = {value for value, _, _ in question_numbers}
    quote_values = {value for value, _, _ in quote_numbers}
    users = [
        (value, nouns, percent) for value, nouns, percent in question_numbers
        if value in text_values
    ]
    if len({value for value, _, _ in users}) > 1:
        users = [u for u in users if u[0] not in quote_values]
    limits = [
        (value, nouns, percent) for value, nouns, percent in quote_numbers
        if value not in question_values
    ]
    # Percentages measure too many different things (absences, attendance, progress)
    # to be paired by nearby words; only a declared calculation may compare them.
    pairs = {
        (user, limit)
        for user, user_nouns, user_percent in users
        for limit, limit_nouns, limit_percent in limits
        if user_nouns & limit_nouns and not user_percent and not limit_percent
    }
    if len(pairs) != 1:
        return None
    ((user, limit),) = pairs
    return Calculation(
        operation="compare", user_values=[float(user)], norm_value=float(limit), result=None
    )


_CONCLUSION_WORD = re.compile(
    r"^(?:atend|ating|cumpr|satisf|alcan|preench|aprov|reprov|valid|vale|aceit|perm|"
    r"pode|poss|suficient|insuficient|excede|ultrapass|cab|"
    r"inferior|superior|abaixo|acima|menor|maior|igual)"
)
_ADVERSATIVE = re.compile(r"\b(?:mas|porem|contudo|todavia|entretanto|no entanto)\b")


def _conclusion_polarity(text):
    """True (does not meet), False (meets), None (states no outcome) or AMBIGUOUS.

    Each clause is read on its own. A negation must govern an outcome word within
    three words, so an incidental "nao havendo outra exigencia" is not a conclusion;
    an adversative ("mas") or clauses that disagree make the reading ambiguous.
    """
    text = normalize(text)
    if _ADVERSATIVE.search(text):
        return AMBIGUOUS
    readings = set()
    for clause in re.split(r"[,;:.](?:\s|$)", text):
        words = re.findall(r"\w+", clause)
        if words in (["nao"], ["sim"]):
            # A leading "Nao," / "Sim," answers the question itself.
            readings.add(words == ["nao"])
            continue
        negations = [i for i, w in enumerate(words) if _NEGATION.fullmatch(w)]
        for i in negations:
            if not any(_CONCLUSION_WORD.match(w) for w in words[i + 1 : i + 4]):
                return AMBIGUOUS
        if negations or _NEGATIVE_CONCLUSION.search(clause):
            readings.add(True)
        elif _POSITIVE_CONCLUSION.search(clause):
            readings.add(False)
    if len(readings) > 1:
        return AMBIGUOUS
    return readings.pop() if readings else None


@dataclass(frozen=True)
class Disposition:
    body: str
    action: str
    approved_indices: list[int]
    omitted_indices: list[int]
    codes: list[str]
    caveats: list[str]


def _claim_caveats(claim, spans, role=None):
    label = {"condition": "condição", "exception": "exceção", "deadline": "prazo"}.get(
        role or claim.role, "regra"
    )
    locations = []
    for support in claim.support:
        span = spans.get(support.span_id)
        if span is None:
            locations.append("nos trechos recuperados")
            continue
        location = f"em {norm_name(span.norm_id)}"
        if span.article:
            location += f", art. {span.article}"
        ancestors = list(reversed(_ancestors([span], spans)))
        for ancestor in ancestors:
            if ancestor.ambiguous:
                continue
            if ancestor.kind == "paragraph":
                location += (
                    ", parágrafo único" if ancestor.label == "unico" else f", § {ancestor.label}"
                )
            elif ancestor.kind in {"inciso", "alinea"}:
                kind = "alínea" if ancestor.kind == "alinea" else "inciso"
                location += f", {kind} {ancestor.label}"
        if span.kind == "fact" and span.paragraph:
            location += f", § {span.paragraph}"
        locations.append(location)
    return [
        f"Ressalva: há {label} {location} que não pôde ser verificada literalmente "
        "nos trechos recuperados; consulte o dispositivo."
        for location in dict.fromkeys(locations or ["nos trechos recuperados"])
    ]


def _missing_user_fact(text: str | None) -> str:
    missing = (text or "").strip()
    normalized = normalize(missing)
    if (
        re.search(r"[\r\n;:]", text or "")
        or not re.fullmatch(r"[^.!?]+[.!?]?", missing)
        or len(re.findall(r"\b\w+\b", normalized)) > 25
        or re.search(r"\d", normalized)
        or _values(normalized)
        or has_negation(missing)
        or re.search(
            r"\b(?:pois|porque|ja que|uma vez que)\b|"
            r"\b(?:permitid|proibid|vedad|obrigatori|sempre)",
            normalized,
        )
        or re.search(
            r"\b(?:normas?|artigos?|art|dispositivos?|resolucoes|resolucao|"
            r"paragrafos?|incisos?|alineas?|caput|leis?|decretos?|portarias?)\b|§",
            normalized,
        )
        or not (
            missing.endswith("?")
            or re.match(
                r"^(?:informe|indique|diga|especifique|esclareca|confirme|selecione|escolha)\b",
                normalized,
            )
        )
    ):
        return ""
    return missing


def disposition(
    answer: CitedAnswer,
    verdicts: list[ClaimVerdict],
    *,
    repaired: bool = False,
    spans: dict[str, EvidenceSpan] | None = None,
) -> Disposition:
    spans = spans or {}
    notes = []
    all_indices = list(range(len(answer.claims)))
    absence = {i for i, c in enumerate(answer.claims) if c.basis == "absence"}
    active_indices = [i for i in all_indices if i not in absence]
    if absence:
        notes.append("absence_claims_removed")
    supported = {v.index for v in verdicts if v.status == "supported"}
    supported -= {v.index for v in verdicts if v.status == "rejected"}
    supported -= {i for i, c in enumerate(answer.claims) if not valid_side(c.side)}
    supported -= absence
    rejected_calculations = {
        i for i in active_indices if answer.claims[i].basis == "calculation" and i not in supported
    }
    if rejected_calculations:
        notes.append("calculation_claim_dropped")
    # Discard failed applications before checking the surviving rules' groups and
    # delivery fraction. A calculation without a verified peer keeps the fallback.
    active_indices = [
        i for i in active_indices
        if i not in rejected_calculations or not any(
            (answer.claims[i].group, answer.claims[i].side)
            == (answer.claims[j].group, answer.claims[j].side)
            for j in supported
        )
    ]
    if absence and not supported:
        return Disposition(INSUFFICIENT_BODY, "insufficient", [], all_indices, notes, [])
    missing = _missing_user_fact(answer.missing_user_fact)
    if answer.answer_type == "insufficient":
        if not supported:
            return Disposition(INSUFFICIENT_BODY, "insufficient", [], all_indices, notes, [])
        answer = answer.model_copy(update={"answer_type": "answer"})
        notes.append("insufficient_label_overridden_by_verified_claims")
    if answer.answer_type == "needs_user_fact" and not missing:
        return Disposition(FALLBACK_BODY, "fallback", [], all_indices, notes + ["missing_user_fact"], [])
    if answer.answer_type == "needs_user_fact" and not answer.claims:
        return Disposition(f"Dado necessário: {missing}", "needs_user_fact", [], [], [], [])

    # A request for user facts can consist solely of verified conditional guidance.
    conditional = (
        answer.answer_type == "needs_user_fact"
        and not any(answer.claims[i].role == "conclusion" for i in active_indices)
        and all(answer.claims[i].side is None for i in active_indices)
    )
    if not conditional and not any(answer.claims[i].role == "conclusion" for i in active_indices):
        return Disposition(
            FALLBACK_BODY, "fallback", [], all_indices, notes + ["missing_conclusion"], []
        )

    approved, caveats = [], []
    sides = list(dict.fromkeys(answer.claims[i].side for i in active_indices))
    comparison = any(side is not None for side in sides)
    for side in sides:
        indices = [i for i in active_indices if answer.claims[i].side == side]
        essential = [i for i in indices if answer.claims[i].role in LOAD_BEARING_ROLES]
        conclusions = [i for i in indices if answer.claims[i].role == "conclusion"]
        has_conclusion = bool(supported.intersection(conclusions))
        fraction = (
            len(supported.intersection(essential)) / len(essential)
            if essential
            else float(conditional and bool(supported.intersection(indices)))
        )
        if (not has_conclusion and not conditional) or fraction < DELIVERY_THRESHOLD:
            notes.append("load_bearing_claim_rejected")
            if fraction < DELIVERY_THRESHOLD:
                notes.append("delivery_threshold_not_met")
            if comparison and side is not None and valid_side(side):
                caveats.append(
                    f"Não foi possível verificar a regra para {side_name(side)} "
                    "nos trechos recuperados."
                )
            continue
        groups = list(dict.fromkeys(answer.claims[i].group for i in indices))
        for group in groups:
            members = [i for i in indices if answer.claims[i].group == group]
            conclusions = [i for i in members if answer.claims[i].role == "conclusion"]
            if not conditional and (
                not conclusions or not all(i in supported for i in conclusions)
            ):
                representative = next((i for i in conclusions if i not in supported), members[0])
                caveats.extend(_claim_caveats(answer.claims[representative], spans, "conclusion"))
                notes.append("group_without_verified_conclusion")
                for i in members:
                    if i not in supported and answer.claims[i].role in LOAD_BEARING_ROLES:
                        caveats.extend(_claim_caveats(answer.claims[i], spans))
                continue
            for i in members:
                if i in supported:
                    approved.append(i)
                elif answer.claims[i].role in LOAD_BEARING_ROLES:
                    caveats.extend(_claim_caveats(answer.claims[i], spans))
                    notes.append("load_bearing_claim_rejected")
        if (
            comparison
            and side is not None
            and valid_side(side)
            and not set(indices).intersection(approved)
        ):
            caveats.append(
                f"Não foi possível verificar a regra para {side_name(side)} "
                "nos trechos recuperados."
            )
    if not approved or (
        not conditional and not any(answer.claims[i].role == "conclusion" for i in approved)
    ):
        return Disposition(
            FALLBACK_BODY,
            "fallback",
            [],
            all_indices,
            list(dict.fromkeys(notes)),
            list(dict.fromkeys(caveats)),
        )
    approved.sort()
    omitted = sorted(set(all_indices) - set(approved))
    body, _ = compose_claims(answer.claims, approved)
    action = "partial" if omitted else "repaired" if repaired else "accepted"
    if any(answer.claims[i].role not in LOAD_BEARING_ROLES for i in omitted if i not in absence):
        body += "\n\n" + PARTIAL_NOTICE
    if answer.answer_type == "needs_user_fact":
        body += ("\n\n" if body else "") + f"Dado necessário: {missing}"
        if not omitted:
            action = "needs_user_fact"
    return Disposition(
        body, action, approved, omitted, list(dict.fromkeys(notes)), list(dict.fromkeys(caveats))
    )
