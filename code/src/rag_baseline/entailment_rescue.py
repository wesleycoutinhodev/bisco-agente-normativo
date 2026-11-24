"""Rescue-only entailment check for claims the literal verifier rejects as inferences.

A claim such as "Não é necessário esperar X, pois Y" answers the user's premise with a negation
that no excerpt contains, so the deterministic verifier rejects it (``negation_added``). An LLM
judge, given the full cited provisions and the user's situation, decides whether the claim
follows from them. The check can only turn a rejection into an acceptance, never the reverse,
and only when three independent samples agree and each copies a decisive excerpt that is
grounded in the cited text (attribution by entailment with a grounded rationale).
"""

import asyncio
import json

from rag_baseline.citation_verifier import _decimal_values, has_negation, normalize, snap_quote

RESCUABLE = frozenset({"negation_added", "quote_too_short"})
ELIGIBLE_BASES = frozenset({"norm", "user_fact"})
SAMPLES = 3

JUDGE = (
    "Você verifica se uma AFIRMAÇÃO decorre do TEXTO NORMATIVO aplicado à SITUAÇÃO descrita na "
    "PERGUNTA. Use somente o texto normativo e a pergunta, sem conhecimento externo.\n"
    "- 'decorre': a afirmação inteira é consequência necessária do texto normativo aplicado à "
    "situação. Negações que respondem à pergunta ('não é necessário', 'não impede', 'não "
    "precisa', 'não julga sozinha') decorrem quando o texto estabelece a regra que torna a "
    "premissa da pergunta falsa ou dispensável.\n"
    "- 'nao_decorre': a afirmação acrescenta condição, exceção, prazo, número, órgão, nível de "
    "curso ou consequência que não está no texto, generaliza além dele, ou depende de outra "
    "regra não mostrada. Também não decorre a orientação de procedimento que o texto não "
    "traz: a quem dirigir, onde protocolar, que formulário usar ou o que o usuário deve "
    "fazer, quando o texto só diz quem decide.\n"
    "- 'contradiz': o texto diz o contrário da afirmação.\n"
    "Em 'trecho', copie literalmente a frase do TEXTO NORMATIVO que decide o veredito. Em "
    "'justificativa', explique em uma frase."
)

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["trecho", "justificativa", "veredito"],
    "properties": {
        "trecho": {"type": "string"},
        "justificativa": {"type": "string"},
        "veredito": {"type": "string", "enum": ["decorre", "nao_decorre", "contradiz"]},
    },
}


def eligible(verdict, claim, calculation: bool = False) -> bool:
    """Rejected only as a literal-inference mismatch. A calculation is eligible only when
    the code already checked it: any calculation_* code keeps it out of RESCUABLE."""
    codes = set(verdict.codes)
    basis_ok = claim.basis in ELIGIBLE_BASES or (
        calculation and claim.basis == "calculation" and claim.calculation is not None
    )
    return verdict.status == "rejected" and bool(codes) and codes <= RESCUABLE and basis_ok


def provision_text(span) -> list[str]:
    """The cited provision as a reader sees it: its parents' heads, then its own text."""
    lines = [*span.context]
    if span.complements:
        lines.append(span.complements)
    lines.append(span.text)
    return list(dict.fromkeys(line for line in lines if line))


def grounded(excerpt: str, texts: list[str]) -> bool:
    excerpt = (excerpt or "").strip()
    if len(normalize(excerpt).split()) < 3:
        return False
    # A reader quotes a provision as displayed: head, inciso and alínea run together.
    for text in [*texts, " ".join(texts)]:
        if normalize(excerpt) in normalize(text):
            return True
        snapped, _ = snap_quote(excerpt, text)
        # A near copy must not flip the meaning: polarity and numbers must match the source.
        if (snapped and has_negation(excerpt) == has_negation(snapped)
                and _decimal_values(excerpt) == _decimal_values(snapped)):
            return True
    return False


class EntailmentRescuer:
    def __init__(self, service, samples: int = SAMPLES):
        self.service = service
        self.samples = samples

    async def _judge(self, prompt):
        raw = await self.service.openrouter.structured_chat(
            system_prompt=JUDGE, user_prompt=prompt, schema=SCHEMA, schema_name="Entailment",
            model=self.service.llm_model, temperature=0.7, max_tokens=300,
        )
        return json.loads(raw)

    async def verify(self, question, claim, spans) -> dict:
        cited = [spans[s.span_id] for s in claim.support
                 if s.span_id in spans and spans[s.span_id].kind != "fact"]
        texts = list(dict.fromkeys(line for span in cited for line in provision_text(span)))
        if not texts:
            return dict(accepted=False, why="sem dispositivo citado", votes=[])
        prompt = (f"PERGUNTA:\n{question}\n\nTEXTO NORMATIVO:\n" + "\n".join(texts)
                  + f"\n\nAFIRMAÇÃO:\n{claim.text}")
        results = await asyncio.gather(*(self._judge(prompt) for _ in range(self.samples)),
                                       return_exceptions=True)
        votes = []
        for result in results:
            if isinstance(result, Exception):
                votes.append(dict(veredito="erro", erro=type(result).__name__))
            elif isinstance(result, BaseException):
                raise result
            else:
                votes.append(dict(result, ancorado=grounded(result.get("trecho", ""), texts)))
        accepted = all(v.get("veredito") == "decorre" and v.get("ancorado") for v in votes)
        return dict(accepted=accepted, votes=votes,
                    why="unânime e ancorado" if accepted else "sem unanimidade ancorada")


VET = (
    "Você avalia uma AFIRMAÇÃO que seria ACRESCENTADA a uma resposta já entregue à PERGUNTA. "
    "Use somente o TEXTO NORMATIVO e a pergunta, sem conhecimento externo.\n"
    "- relevante: true somente se a afirmação responde a algo que a pergunta pede ou traz "
    "condição, exceção, prazo ou responsável da regra que a resposta aplica. Regra de outro "
    "assunto, definição genérica ou procedimento que a pergunta não pede é false.\n"
    "- veredito: 'decorre' se a afirmação inteira está no texto normativo, sem acréscimo de "
    "condição, consequência, sigla expandida, número ou interpretação; 'nao_decorre' caso "
    "contrário; 'contradiz' se o texto diz o oposto.\n"
    "Em 'trecho', copie literalmente a frase do TEXTO NORMATIVO que sustenta a afirmação. "
    "Em 'pergunta_respondida', copie literalmente as palavras da PERGUNTA que a afirmação "
    "responde e que a RESPOSTA JÁ ENTREGUE ainda não responde; se não houver, deixe vazio."
)

VET_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["pergunta_respondida", "trecho", "relevante", "veredito"],
    "properties": {
        "pergunta_respondida": {"type": "string"},
        "trecho": {"type": "string"},
        "relevante": {"type": "boolean"},
        "veredito": {"type": "string", "enum": ["decorre", "nao_decorre", "contradiz"]},
    },
}


_FUNCTION = frozenset(
    "a o as os um uma de do da dos das e ou em no na nos nas que se por para com como meu "
    "minha eu ja ainda mas qual quais quanto quantos quantas quando onde".split()
)


def asks(words: str, question: str) -> bool:
    """The copied words are in the question and carry at least two content words."""
    words = normalize(words or "")
    content = [w for w in words.split() if w not in _FUNCTION and len(w) > 2]
    return len(content) >= 2 and words in normalize(question)


class AdditionVetter(EntailmentRescuer):
    """Answer relevance + faithfulness for claims a coverage pass wants to add (unanimous).

    With grounded relevance, each sample must copy the words of the question the claim
    answers, so relevance is backed by the question instead of the judge's leniency.
    """

    def __init__(self, service, samples: int = SAMPLES, grounded_relevance: bool = False):
        super().__init__(service, samples)
        self.grounded_relevance = grounded_relevance

    async def vet(self, question, delivered, claim, spans) -> dict:
        cited = [spans[s.span_id] for s in claim.support
                 if s.span_id in spans and spans[s.span_id].kind != "fact"]
        texts = list(dict.fromkeys(line for span in cited for line in provision_text(span)))
        if not texts:
            return dict(accepted=False, votes=[])
        prompt = (f"PERGUNTA:\n{question}\n\nRESPOSTA JÁ ENTREGUE:\n" + "\n".join(delivered)
                  + "\n\nTEXTO NORMATIVO:\n" + "\n".join(texts) + f"\n\nAFIRMAÇÃO:\n{claim.text}")

        async def once():
            raw = await self.service.openrouter.structured_chat(
                system_prompt=VET, user_prompt=prompt, schema=VET_SCHEMA, schema_name="Vet",
                model=self.service.llm_model, temperature=0.7, max_tokens=300,
            )
            return json.loads(raw)

        results = await asyncio.gather(*(once() for _ in range(self.samples)), return_exceptions=True)
        votes = []
        for result in results:
            if isinstance(result, Exception):
                votes.append(dict(veredito="erro", relevante=False, erro=type(result).__name__))
            elif isinstance(result, BaseException):
                raise result
            else:
                votes.append(dict(result, ancorado=grounded(result.get("trecho", ""), texts)))
        if self.grounded_relevance:
            for v in votes:
                v["pergunta_ancorada"] = asks(v.get("pergunta_respondida", ""), question)
        accepted = all(v.get("relevante") is True and v.get("veredito") == "decorre"
                       and v.get("ancorado")
                       and (not self.grounded_relevance or v.get("pergunta_ancorada"))
                       for v in votes)
        return dict(accepted=accepted, votes=votes)
