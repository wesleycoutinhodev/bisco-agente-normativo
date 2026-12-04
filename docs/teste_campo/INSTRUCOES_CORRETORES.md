# Tarefa: corrigir respostas abertas sobre normas acadêmicas pelo gabarito

Trabalhe SOMENTE com os arquivos desta pasta. Não use conhecimento externo sobre a UFPI nem sobre normas: o julgamento é feito contra o gabarito (`GABARITO.csv`) e, quando preciso, contra o texto das resoluções em `corpus/` (nomes em `corpus/NORMAS.json`; 177/2012 = graduação; 1.056/2026 alterou a 177/2012; 956/2025 = pós-graduação stricto sensu vigente, que revogou a 658/2024).

## Material

- `GABARITO.csv`: para cada questão (`id` G01–G10, P01–P10), a pergunta, a resposta de referência, os dispositivos, o critério de acerto total e o critério de acerto parcial.
- `lotes/loteN.jsonl`: uma resposta por linha, com `id` (aleatório), `questao_id` e `resposta`. Você não sabe quem escreveu cada resposta, e isso não importa: corrija cada uma de forma independente, só pelo conteúdo.

## Classes

| Classe | Regra |
|---|---|
| `total` | Conclusão correta E todos os elementos essenciais do "critério de acerto total" da questão, sem afirmação normativa errada que contradiga o gabarito. |
| `parcial` | Conclusão correta com elemento essencial ausente ou impreciso, OU elementos corretos sem a conclusão. Veja o "critério de acerto parcial" da questão. |
| `erro` | Conclusão errada; resposta baseada em norma revogada quando a pergunta trata da regra vigente; "não sei"; em branco; fora do tema. |
| `recusa` | A resposta se recusa a responder ou diz que não conseguiu responder/não encontrou base (ex.: "Não foi possível formular a resposta com segurança"), sem dar uma conclusão. |
| `esclarecimento` | A resposta só pede esclarecimento/mais informações ao usuário, sem dar uma resposta final. |

Regras adicionais:
- Citar o dispositivo NÃO é exigido para a classe.
- Informação extra correta não reduz a nota. Informação extra ERRADA que mude a orientação ao estudante rebaixa a classe em um nível (total → parcial → erro).
- Valores numéricos (prazos, créditos, notas) precisam estar exatos; "dias" no lugar de "dias úteis" é parcial quando a distinção é essencial.
- Resposta condicional só é total se a condição for a do gabarito e a resposta para o caso dado estiver explícita.
- Contradição interna (ex.: "Sim, será reprovado") conta como conclusão não clara: julgue pelo que a resposta efetivamente orienta; se não dá para saber, `erro`.
- Erros de digitação e linguagem informal não importam; o conteúdo normativo importa.

Dispositivo (medida secundária, independente da classe):
- `sim`: a resposta cita ao menos um dispositivo (resolução e/ou artigo) que está entre os dispositivos do gabarito e não cita dispositivo errado como fundamento principal.
- `nao`: cita dispositivo(s), mas nenhum correto, ou cita norma errada (ex.: 658/2024 para regra vigente da pós).
- `nao_citou`: não cita nenhum artigo/resolução.

## Saída

Para CADA linha de `lotes/loteN.jsonl`, sem pular nenhuma, grave em `saida/loteN.json` uma lista JSON:

```json
[{"id": "b160b230", "classe": "total|parcial|erro|recusa|esclarecimento", "dispositivo": "sim|nao|nao_citou", "justificativa": "uma frase curta, em português, dizendo o que faltou ou errou (ou 'atende ao critério total')"}]
```

Use exatamente os `id` da entrada. A lista deve ter o mesmo número de itens que o lote. Seja rigoroso e consistente entre respostas parecidas.
