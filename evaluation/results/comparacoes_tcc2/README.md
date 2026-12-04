# Comparações técnicas do TCC II (QP1 a QP3)

Resultado por pergunta ou diálogo das comparações entre os protótipos v1, v2 e v3.4, e o script que refaz as contagens, as diferenças e os intervalos de confiança do texto. Nenhum dado aqui vem de participantes.

```
python reproduzir.py
```

Requer só Python 3.10 ou mais novo.

| Arquivo | Conteúdo |
|---|---|
| `qp1_dialogos.csv` | Nos 60 diálogos, em quantas das três repetições a v1 e a v2 tomaram a decisão correta e levaram a pergunta pretendida à recuperação |
| `qp1_dialogos_textos.json` | Mensagens dos 60 diálogos, turno decisivo e decisões aceitas pelo pesquisador |
| `qp2_ablacao.csv` | Nos 40 pares da ablação, trechos da redação aplicável, presença de texto obsoleto e ação correta, com e sem o filtro de versões; célula vazia indica medida não aplicável; `texto` identifica perguntas de texto idêntico |
| `qp3_acoes.csv` | Ação correta e resposta de contingência da v2 e da v3.4, por pergunta e execução, nos conjuntos simples, sintético e composto |
| `qp3_frases.csv` | Frases com conteúdo, não sustentadas e contraditórias por resposta e, no composto, fatos esperados presentes |
| `qp3_sintetico_perguntas.json` | As 40 perguntas do conjunto sintético, com ação esperada, evidências e resposta de referência |

Os demais conjuntos estão em [`evaluation/datasets`](../../datasets): simples (`graduacao_reviewed_v2` e `pos_graduacao_reviewed_v2`) e composto (`gold_v3_complexo`). Os resultados dos roteadores da QP1, por pergunta, estão em [`router_v2_exploratory_001/test_001`](../router_v2_exploratory_001/test_001).

## Critérios

- **Ação correta:** no conjunto simples, a resposta de contingência conta como resposta; no sintético, no composto e na ablação, conta como abstenção.
- **Contingência:** inclui a resposta padrão emitida quando nenhuma afirmação é aprovada e a declaração de evidência insuficiente.
- **Intervalos:** 10.000 sorteios com reposição. A unidade é o diálogo na QP1, o texto da pergunta na QP2 e a pergunta na QP3. Na QP1, o gerador de números aleatórios difere do usado na análise original, e os limites podem variar em cerca de um diálogo (1,7 ponto percentual).

Estes dados permitem refazer as contas a partir dos resultados registrados. Uma nova execução dos protótipos pode dar respostas diferentes, porque os modelos são chamados por API.
