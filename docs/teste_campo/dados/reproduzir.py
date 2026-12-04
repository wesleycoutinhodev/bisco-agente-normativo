"""Refaz os resultados do teste de campo a partir das tabelas agregadas desta pasta.

Uso: python reproduzir.py   (Python 3.10 ou mais novo, sem dependências)
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).parent
PONTOS = {"total": 1.0, "parcial": 0.5, "erro": 0.0, "recusa": 0.0, "esclarecimento": 0.0}
GRUPOS = ("graduacao", "pos_graduacao")


def ler(nome):
    with open(AQUI / nome, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def wilcoxon(linha):
    """p exato bilateral e correlação bisserial, a partir das somas de postos e dos empates."""
    postos2, inicio = [], 0  # postos em dobro, para ficarem inteiros
    for tamanho in map(int, linha["empates"].split("-")):
        postos2 += [2 * inicio + tamanho + 1] * tamanho
        inicio += tamanho
    mais, menos = float(linha["soma_postos_positivos"]), float(linha["soma_postos_negativos"])
    assert sum(postos2) == 2 * (mais + menos)
    dist = Counter({0: 1})  # distribuição de W+ sobre todas as trocas de sinal
    for posto in postos2:
        nova = Counter()
        for soma, n in dist.items():
            nova[soma] += n
            nova[soma + posto] += n
        dist = nova
    centro = sum(postos2) / 2
    desvio = abs(2 * mais - centro)
    p = sum(n for soma, n in dist.items() if abs(soma - centro) >= desvio) / 2 ** len(postos2)
    return p, (mais - menos) / (mais + menos)


def holm(ps):
    saida, anterior = {}, 0.0
    for i, (chave, p) in enumerate(sorted(ps.items(), key=lambda x: x[1])):
        anterior = min(1.0, max(anterior, (len(ps) - i) * p))
        saida[chave] = anterior
    return saida


def kappa_fleiss(linhas):
    n = sum(v for _, v in linhas)
    total, acordo = Counter(), 0.0
    for votos, v in linhas:
        c = Counter(votos)
        for classe, k in c.items():
            total[classe] += k * v
        acordo += v * sum(k * (k - 1) for k in c.values()) / 6
    esperado = sum((k / (3 * n)) ** 2 for k in total.values())
    return (acordo / n - esperado) / (1 - esperado)


def kappa_cohen(pares):
    n = sum(pares.values())
    a, b = Counter(), Counter()
    for (x, y), v in pares.items():
        a[x] += v
        b[y] += v
    po = sum(v for (x, y), v in pares.items() if x == y) / n
    pe = sum(a[k] * b[k] for k in a) / n**2
    return (po - pe) / (1 - pe)


def main():
    print("== Acerto: pontuação (0 a 10) e acerto estrito médios")
    classes = ler("classes_por_questao.csv")
    for g in GRUPOS:
        for origem in ("consulta_manual", "consulta_assistida"):
            ls = [x for x in classes if x["grupo"] == g and x["origem"] == origem]
            n = int(ls[0]["n"])
            pontos = sum(PONTOS[c] * int(x[c]) for x in ls for c in PONTOS) / n
            print(f"{g:14} {origem:19} n={n:2}  pontuação {pontos:.3f}  acerto estrito {sum(int(x['total']) for x in ls) / n:.2f}")

    print("\n== Tempo médio por resposta (s)")
    tempos = ler("tempo_por_questao.csv")
    for g in GRUPOS:
        for c in ("consulta_manual", "consulta_assistida"):
            ls = [float(x["media_s"]) for x in tempos if x["grupo"] == g and x["condicao"] == c]
            print(f"{g:14} {c:19} {sum(ls) / len(ls):.1f}")

    print("\n== Wilcoxon dos postos sinalizados, exato e bilateral (assistida menos manual)")
    ps = {}
    for x in ler("postos_wilcoxon.csv"):
        p, r = wilcoxon(x)
        if x["analise"] in ("H1", "H2"):
            ps[(x["analise"], x["grupo"])] = p
        print(f"{x['analise']:34} {x['grupo']:14} +{x['positivas']} -{x['negativas']} ={x['diferencas_nulas']}  p={p:.6f}  r_rb={r:+.3f}")
    print("Holm sobre os quatro testes primários:")
    for (h, g), p in sorted(holm(ps).items()):
        print(f"{h} {g:14} p={p:.6f}")

    print("\n== SUS médio (0 a 100)")
    itens = ler("sus_e_likert_por_item.csv")
    for g in GRUPOS:
        escore = 0.0
        for x in itens:
            if x["grupo"] == g and x["item"].startswith("sus_"):
                media = int(x["soma"]) / int(x["n"])
                escore += media - 1 if int(x["item"][-2:]) % 2 else 5 - media
        print(f"{g:14} {2.5 * escore:.1f}")

    print("\n== Respostas da ferramenta")
    for g in GRUPOS:
        c = Counter()
        for x in classes:
            if x["grupo"] == g and x["origem"] == "ferramenta":
                c.update({k: int(x[k]) for k in PONTOS})
        n = sum(c.values())
        print(f"{g:14} n={n}  " + "  ".join(f"{k} {v} ({100 * v / n:.1f}%)" for k, v in c.items()) + f"  pontuação {sum(PONTOS[k] * v for k, v in c.items()) / n:.2f}")

    print("\n== Causas das respostas não totais examinadas")
    c = Counter()
    for x in ler("causas_respostas_nao_totais.csv"):
        c[x["o_que_ocorreu"]] += int(x["respostas"])
    for k, v in c.most_common():
        print(f"{v:3} {k}")

    print("\n== Concordância na correção")
    votos = [(x["classes_dos_tres_corretores"].split("|"), int(x["respostas"])) for x in ler("votos_corretores.csv")]
    n = sum(v for _, v in votos)
    unanimes = sum(v for c, v in votos if len(set(c)) == 1)
    print(f"três corretores: {unanimes} de {n} unânimes, kappa de Fleiss {kappa_fleiss(votos):.3f}")
    pares = defaultdict(int)
    for x in ler("auditoria_consenso_x_pesquisador.csv"):
        pares[(x["consenso"], x["pesquisador"])] += int(x["respostas"])
    print(f"consenso e pesquisador: {sum(v for (a, b), v in pares.items() if a == b)} de {sum(pares.values())}, kappa de Cohen {kappa_cohen(pares):.3f}")


if __name__ == "__main__":
    main()
