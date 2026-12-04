"""Refaz os resultados das comparações técnicas (QP1 a QP3) a partir das tabelas desta pasta.

Uso: python reproduzir.py   (Python 3.10 ou mais novo, sem dependências; leva menos de um minuto)
"""
import csv
import math
import random
from collections import defaultdict
from pathlib import Path

AQUI = Path(__file__).parent
SORTEIOS = 10_000


def ler(nome):
    with open(AQUI / nome, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def ic95(valores):
    valores = sorted(valores)

    def quantil(q):
        pos = (len(valores) - 1) * q
        a, b = math.floor(pos), math.ceil(pos)
        return valores[a] + (valores[b] - valores[a]) * (pos - a)

    return f"[{100 * quantil(0.025):+.1f}; {100 * quantil(0.975):+.1f}]"


def qp1():
    print("== QP1: continuidade da conversa, 60 diálogos, maioria de três repetições")
    linhas = ler("qp1_dialogos.csv")
    for medida in ("decisao_correta", "pergunta_chegou_a_recuperacao"):
        maioria = {v: sum(2 * int(x[f"{v}_{medida}"]) > int(x[f"{v}_repeticoes"]) for x in linhas) for v in ("v1", "v2")}
        rng, difs = random.Random(20261117), []

        def sorteia(x, v):  # sorteia de novo as repetições do diálogo e toma a maioria
            n, k = int(x[f"{v}_repeticoes"]), int(x[f"{v}_{medida}"])
            if k in (0, n):
                return k == n
            return 2 * sum(rng.random() < k / n for _ in range(n)) > n

        for _ in range(SORTEIOS):
            delta = [sorteia(x, "v2") - sorteia(x, "v1") for x in linhas]
            difs.append(sum(delta[rng.randrange(len(delta))] for _ in delta) / len(delta))
        n = len(linhas)
        print(f"{medida}: v1 {maioria['v1']}/{n}, v2 {maioria['v2']}/{n}, diferença {100 * (maioria['v2'] - maioria['v1']) / n:+.1f} p.p., IC 95% {ic95(difs)}")


def qp2():
    print("\n== QP2: ablação do filtro de versões, 40 pares; IC por sorteio do texto da pergunta")
    linhas = ler("qp2_ablacao.csv")
    medidas = {
        "VRP@5": ("_trechos_aplicaveis", "_trechos"),
        "trecho obsoleto no top-5": ("_obsoleto_top5", None),
        "trecho obsoleto no contexto": ("_obsoleto_no_contexto", None),
        "ação substantiva correta": ("_acao_correta", None),
    }
    for nome, (num, den) in medidas.items():
        grupos = defaultdict(lambda: [0, 0, 0, 0])
        for x in linhas:
            g = grupos[x["texto"]]
            for i, c in enumerate(("com_filtro", "sem_filtro")):
                if x[c + num] != "":
                    g[2 * i] += int(x[c + num])
                    g[2 * i + 1] += int(x[c + den]) if den else 1
        blocos = list(grupos.values())
        t = [sum(b[k] for b in blocos) for k in range(4)]
        rng, difs = random.Random(20261120), []
        for _ in range(SORTEIOS):
            s = [0, 0, 0, 0]
            for _ in blocos:
                b = blocos[rng.randrange(len(blocos))]
                for k in range(4):
                    s[k] += b[k]
            if s[1] and s[3]:
                difs.append(s[0] / s[1] - s[2] / s[3])
        print(f"{nome}: com filtro {t[0]}/{t[1]}, sem filtro {t[2]}/{t[3]}, diferença {100 * (t[0] / t[1] - t[2] / t[3]):+.1f} p.p., IC 95% {ic95(difs)}")


def qp3():
    print("\n== QP3: ação correta e respostas de contingência (estas, só nas perguntas que pedem resposta)")
    acoes = ler("qp3_acoes.csv")
    for conjunto in ("simples", "sintetico", "composto"):
        for p in ("v2", "v3.4"):
            xs = [x for x in acoes if x["conjunto"] == conjunto and x["prototipo"] == p]
            rs = [x for x in xs if x["acao_esperada"] == "answer"]
            print(f"{conjunto:9} {p:4} ação {sum(int(x['acao_correta']) for x in xs)}/{len(xs)}  contingência {sum(int(x['contingencia']) for x in rs)}/{len(rs)}")
    print("\n== QP3: frases não sustentadas ou contraditórias (N+C) e fatos esperados")
    frases = ler("qp3_frases.csv")
    for conjunto, semente in (("sintetico", 20261118), ("composto", 20261119)):
        d = {p: {x["item"]: (int(x["nao_sustentadas"]) + int(x["contraditorias"]), int(x["frases_com_conteudo"])) for x in frases
                 if x["conjunto"] == conjunto and x["prototipo"] == p} for p in ("v2", "v3.4")}

        def taxa(p, itens):
            n = sum(d[p][i][1] for i in itens)
            return sum(d[p][i][0] for i in itens) / n if n else 0.0

        itens = sorted(set(d["v2"]) & set(d["v3.4"]))
        rng, difs = random.Random(semente), []
        for _ in range(SORTEIOS):
            am = [rng.choice(itens) for _ in itens]
            difs.append(taxa("v3.4", am) - taxa("v2", am))
        for p in d:
            v = d[p].values()
            print(f"{conjunto:9} {p:4} N+C {sum(a for a, _ in v)}/{sum(b for _, b in v)}  respostas com N ou C {sum(a > 0 for a, _ in v)}/{len(v)}", end="")
            f = [x for x in frases if x["conjunto"] == conjunto and x["prototipo"] == p and x["fatos_esperados"]]
            print(f"  fatos {sum(int(x['fatos_presentes']) for x in f)}/{sum(int(x['fatos_esperados']) for x in f)}" if f else "")
        print(f"{conjunto:9} diferença v3.4 menos v2: {100 * (taxa('v3.4', itens) - taxa('v2', itens)):+.1f} p.p., IC 95% {ic95(difs)}")


if __name__ == "__main__":
    qp1()
    qp2()
    qp3()
