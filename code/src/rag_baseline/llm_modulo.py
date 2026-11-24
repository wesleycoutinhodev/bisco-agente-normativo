"""Grounded numeric comparisons and temporal routing supplement citation checks."""

import asyncio
import json
import re
from decimal import Decimal

from rag_baseline.citation_verifier import _decimal_values, _limit_type, normalize, snap_quote

READ_V3 = (
    "Você lê UMA frase, sem julgar se ela é verdadeira e sem usar conhecimento externo. "
    "outcome_words: copie EXATAMENTE as palavras da frase que afirmam o resultado (ex.: 'foi "
    "aprovado', 'não atende ao mínimo', 'não é válido', 'ultrapassou o prazo'); string vazia se "
    "não houver. about_case: true se essas palavras falam do caso concreto da pessoa (ela, você, "
    "o aluno com tal valor); false se a frase enuncia uma regra geral ou condicional ('quem "
    "comprovar X fica dispensado', 'o aluno que obtiver Y é aprovado'). conclusion, lido SÓ das "
    "outcome_words: meets (cumpre, atende, foi aprovado, é válido, tem direito, pode) ou fails "
    "(não cumpre, não atende, reprovado, inválido, ultrapassou, perdeu, não pode); none se "
    "about_case for false ou não houver resultado."
)

READ_SCHEMA = {"type": "object", "additionalProperties": False,
               "required": ["outcome_words", "about_case", "conclusion"],
               "properties": {"outcome_words": {"type": "string"}, "about_case": {"type": "boolean"},
                              "conclusion": {"type": "string", "enum": ["meets", "fails", "none"]}}}

EXTRACT_V4 = (
    "Você extrai as condições numéricas que uma afirmação usa para concluir algo sobre o caso "
    "concreto do usuário. Não julgue se a afirmação é verdadeira.\n"
    "conditions: uma entrada para CADA comparação entre um valor do caso (vindo da PERGUNTA) e "
    "um limite da CITAÇÃO usado na afirmação. Lista vazia se a afirmação só descreve a regra, "
    "compara versões de normas ou se o número da pergunta não é um atributo do caso (estrutura "
    "do curso, regra que o usuário ouviu falar).\n"
    "Para cada condição: user_value e user_measure (o que o valor mede: 'nota final', "
    "'frequência %', 'semestres de experiência docente'); o limite da CITAÇÃO que vale para o "
    "nível ou condição do caso (doutorado, e não mestrado), com norm_measure; limit_type "
    "minimum (pelo menos, igual ou superior), maximum (no máximo, até, validade, prazo máximo), "
    "exact ou range (entre norm_low e norm_high); same_quantity: true se é a mesma grandeza na "
    "mesma unidade, mesmo sem unidade explícita; false se diferentes (anos x semestres; % de "
    "faltas x % de frequência)."
)

NUM = {"type": ["number", "null"]}

COND = {"type": "object", "additionalProperties": False,
        "required": ["user_value", "user_measure", "norm_value", "norm_low", "norm_high", "norm_measure", "limit_type", "same_quantity"],
        "properties": {"user_value": {"type": "number"}, "user_measure": {"type": "string"},
                       "norm_value": NUM, "norm_low": NUM, "norm_high": NUM, "norm_measure": {"type": "string"},
                       "limit_type": {"type": "string", "enum": ["minimum", "maximum", "exact", "range"]},
                       "same_quantity": {"type": "boolean"}}}

EXTRACT_V6 = EXTRACT_V4 + (
    "\nPara cada condição, copie também, sem acrescentar nem reescrever nada: user_words = um "
    "trecho contínuo da PERGUNTA que contém o valor do caso; limit_words = um trecho contínuo "
    "da CITAÇÃO que contém o limite usado."
)

COND5 = json.loads(json.dumps(COND))
COND5["required"] += ["user_words", "limit_words"]
COND5["properties"]["user_words"] = {"type": "string"}
COND5["properties"]["limit_words"] = {"type": "string"}

SCHEMA_V5 = {"type": "object", "additionalProperties": False, "required": ["conditions"],
             "properties": {"conditions": {"type": "array", "items": COND5}}}

ROUTER = (
    "Você lê UMA frase, sem julgar se é verdadeira e sem conhecimento externo. "
    "version_claim: true se a frase afirma que uma regra MUDOU, foi MANTIDA, foi introduzida, "
    "excluída ou substituída entre duas normas ou versões. historical_applied: true se a frase "
    "aplica ao caso atual da pessoa uma regra de norma revogada ou de redação histórica (ex.: "
    "'Sim, é preciso X, conforme a redação histórica'). evidence_words: copie as palavras exatas "
    "da frase que justificam qualquer true; string vazia se ambos forem false."
)

ROUTER = ROUTER + (
    "\nCitar a norma de onde vem a regra NÃO é version_claim. Exemplos (frases inventadas):\n"
    "- 'O pedido não atende ao prazo exigido pela Resolução 100/2020.' → version_claim=false\n"
    "- 'Na Resolução 200/2021, o aluno pode trancar por dois semestres.' → version_claim=false\n"
    "- 'Conforme a Resolução 200/2021, a nota mínima é sete.' → version_claim=false\n"
    "- 'A Resolução 200/2021 mantém a exigência de estágio prevista na 100/2020.' → version_claim=true\n"
    "- 'A exigência foi alterada pela Resolução 200/2021, que passou a pedir um exame.' → version_claim=true\n"
    "- 'A nova norma deixou de prever a dispensa que existia antes.' → version_claim=true\n"
    "- 'Sim, você precisa de dois exames, conforme a redação revogada.' → historical_applied=true"
)

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["version_claim", "historical_applied", "evidence_words"],
          "properties": {"version_claim": {"type": "boolean"}, "historical_applied": {"type": "boolean"},
                         "evidence_words": {"type": "string"}}}

_LEVEL = re.compile(r"\b(mestrado|doutorado)\b")

def locate(words, text):
    """The real segment of `text` the copied words stand for, or None."""
    words = words.strip()
    if not words:
        return None
    if normalize(words) in normalize(text):
        return words
    snapped, _ = snap_quote(words, text, threshold=0.90)
    return snapped

def grounded(c, row):
    user_seg = locate(c["user_words"], row["question"])
    limit_seg = None
    for q in row["quotes"]:
        limit_seg = locate(c["limit_words"], q)
        if limit_seg:
            break
    if not user_seg or not limit_seg:
        return False, "trecho não encontrado"
    if Decimal(str(c["user_value"])) not in _decimal_values(user_seg):
        return False, "valor fora do trecho"
    limits = [c[k] for k in ("norm_value", "norm_low", "norm_high") if c[k] is not None]
    if not limits or not all(Decimal(str(v)) in _decimal_values(limit_seg) for v in limits):
        return False, "limite fora do trecho"
    question = normalize(row["question"])
    asked = {"doutorado" if a.startswith("doutor") else "mestrado"
             for a in re.findall(r"\b(mestrado|doutorado|doutorando|mestrando)\b", question)}
    tags = set(_LEVEL.findall(normalize(limit_seg)))
    if tags and asked and not tags & asked:
        return False, "nível do limite"
    rule_type = _limit_type(limit_seg)
    if rule_type and c["limit_type"] in ("minimum", "maximum") and rule_type != c["limit_type"]:
        return False, "tipo de limite"
    return True, "ok"

def holds(c):
    if not c["same_quantity"]:
        return None
    u, t = c["user_value"], c["limit_type"]
    if t == "range":
        if c["norm_low"] is None or c["norm_high"] is None:
            return None
        return c["norm_low"] <= u <= c["norm_high"]
    if c["norm_value"] is None:
        return None
    n = c["norm_value"]
    return u >= n if t == "minimum" else u <= n if t == "maximum" else u == n

def _atomic_outcome(x):
    conds = (x or {}).get("conditions") or []
    if not conds:
        return None
    results = [holds(c) for c in conds]
    if any(r is False for r in results):
        return "fails"
    if all(r is True for r in results):
        return "meets"
    return None

def outcome(x, row):
    conds = (x or {}).get("conditions") or []
    if not conds:
        return None, "sem condição"
    checks = [grounded(c, row) for c in conds]
    bad = [why for ok, why in checks if not ok]
    if bad:
        return None, bad[0]
    return _atomic_outcome({"conditions": conds}), "ok"

RESCUABLE = {"negation_added", "number_not_in_quotes", "quote_too_short"}


def decide(status, codes, reading, outcome, route, cited_norms):
    """Combine independent checks, preserving non-rescuable deterministic failures."""
    mod = None if outcome is None or reading not in ("meets", "fails") else outcome == reading
    original_supported = status == "supported"
    accepted = original_supported
    if mod is False:
        accepted, code = False, "modulo_contradiction"
    else:
        if mod is True:
            code_set = set(codes)
            accepted = accepted or code_set <= RESCUABLE | {
                c for c in code_set if c.startswith("calculation_")
            }
        code = None
        if (accepted and mod is None and original_supported
                and reading in ("meets", "fails") and outcome is None):
            accepted, code = False, "modulo_unbacked_conclusion"
        if accepted and route:
            version_claim, historical_applied = route
            if version_claim and len(set(cited_norms)) < 2:
                accepted, code = False, "modulo_version_side_missing"
            elif historical_applied:
                accepted, code = False, "modulo_historical_applied"
    final_codes = [] if accepted else list(codes)
    if code and code not in final_codes:
        final_codes.append(code)
    return dict(status="supported" if accepted else "rejected", codes=final_codes,
                rescued=accepted and not original_supported)


async def _gather(*calls):
    results = await asyncio.gather(*calls, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results


class LLMModuloVerifier:
    def __init__(self, service):
        self.service = service

    async def _call(self, system, text, schema, name, temperature, max_tokens):
        raw = await self.service.openrouter.structured_chat(
            system_prompt=system, user_prompt=text, schema=schema, schema_name=name,
            model=self.service.llm_model, temperature=temperature, max_tokens=max_tokens,
        )
        return json.loads(raw)

    async def read_conclusion(self, text):
        async def once():
            out = await self._call(READ_V3, text, READ_SCHEMA, "Reading", 0.7, 120)
            if not out:
                return None
            if out["conclusion"] != "none" and normalize(out["outcome_words"]) not in normalize(text):
                return "ungrounded"
            return out["conclusion"] if out["about_case"] else "none"

        votes = await _gather(*(once() for _ in range(3)))
        return votes[0] if len(set(votes)) == 1 else "ambiguous"

    async def extract_conditions(self, question, quotes, text):
        prompt = (f"PERGUNTA:\n{question}\n\nCITAÇÃO:\n" + "\n".join(quotes) +
                  f"\n\nAFIRMAÇÃO:\n{text}")
        return await self._call(EXTRACT_V6, prompt, SCHEMA_V5, "Conditions", 0, 800)

    async def route(self, text):
        async def once():
            out = await self._call(ROUTER, text, SCHEMA, "Route", 0.7, 150)
            if not out:
                return None
            if (out["version_claim"] or out["historical_applied"]) and normalize(out["evidence_words"]) not in normalize(text):
                return None
            return out["version_claim"], out["historical_applied"]

        votes = await _gather(*(once() for _ in range(3)))
        return votes[0] if len(set(votes)) == 1 else None

    async def verify(self, question, claim, spans):
        quotes = [s.quote for s in claim.support]
        cited = [spans[s.span_id] for s in claim.support if s.span_id in spans
                 and spans[s.span_id].kind != "fact"]
        entry = dict(reading=None, conditions=None, outcome=None, route=None,
                     cited_norms=sorted({s.norm_id for s in cited}))
        results = await asyncio.gather(
            self.read_conclusion(claim.text),
            self.extract_conditions(question, quotes, claim.text),
            self.route(claim.text), return_exceptions=True,
        )
        for key, result in zip(("reading", "conditions", "route"), results):
            if isinstance(result, Exception):
                entry.setdefault("error", type(result).__name__)
            elif isinstance(result, BaseException):
                raise result
            else:
                entry[key] = result
        if "error" not in entry:
            try:
                entry["outcome"], entry["why"] = outcome(
                    entry["conditions"], dict(question=question, quotes=[s.text for s in cited]),
                )
            except Exception as exc:
                entry["error"] = type(exc).__name__
        return entry

