# Dados agregados do teste de campo

Resultados do teste de 24/11/2026, com 20 estudantes de graduação e 7 de mestrado da UFPI, por questão e por grupo. As tabelas bastam para refazer os principais resultados:

```
python reproduzir.py
```

O script requer só Python 3.10 ou mais novo. Ele recalcula pontuação, acerto estrito, tempo médio, Wilcoxon exato, correção de Holm, tamanho de efeito, análises de sensibilidade, SUS, classes da ferramenta, causas das respostas não totais e concordância na correção.

| Arquivo | Conteúdo |
|---|---|
| `classes_por_questao.csv` | Classe das respostas (total, parcial, erro, recusa, esclarecimento) e pontuação média (0 a 1) por questão, na consulta manual, na consulta assistida e nas respostas da própria ferramenta |
| `tempo_por_questao.csv` | Mediana e média do tempo por resposta, em segundos |
| `medidas_por_grupo.csv` | Pontuação, acerto estrito, tempo e SUS por grupo |
| `testes_h1_h2.csv` | Wilcoxon exato bilateral, correção de Holm e correlação bisserial por postos |
| `postos_wilcoxon.csv` | Estatística de cada teste: número de diferenças positivas, negativas e nulas, somas de postos e tamanho dos grupos de empate, em ordem crescente de diferença |
| `contagens_por_condicao.csv` | Dispositivo citado corretamente, respostas "não sei" e origem declarada das respostas |
| `ferramenta_x_participante.csv` | Classe da resposta da ferramenta e da resposta final do participante |
| `votos_corretores.csv` | Combinações de classes dadas pelos três corretores automáticos |
| `auditoria_consenso_x_pesquisador.csv` | Classe do consenso e do pesquisador nas 80 respostas auditadas |
| `sus_e_likert_por_item.csv` | Soma, média e mediana de cada item da SUS e do questionário; itens com menos de cinco respostas foram omitidos |
| `causas_respostas_nao_totais.csv` | Análise exploratória de 76 respostas não totais da ferramenta, por questão |

Na G01, um participante não teve resposta da ferramenta; na G07, uma resposta da ferramenta foi excluída, porque o texto enviado não era a pergunta.

## O que as tabelas não permitem recalcular

Desvios-padrão, medianas, quartis e a verificação por permutação dependem dos valores de cada participante. Os desvios-padrão e as medianas por grupo estão em `medidas_por_grupo.csv`, e os demais, no texto do TCC.

## O que não é publicado

Respostas individuais, perfis, tempos por participante, comentários e registros das conversas não são publicados. O termo de consentimento prevê a apresentação dos dados de forma agregada e a guarda em local de acesso restrito ao pesquisador e ao orientador.
