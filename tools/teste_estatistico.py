"""
Teste t corrigido para validação cruzada repetida (Nadeau & Bengio, 2003), par a par.

Compara duas redes fold a fold (as mesmas 25 partições) usando o RER de cada fold.
O teste t comum subestima a variância em validação cruzada, porque os conjuntos
de treino se sobrepõem entre folds; a correção de Nadeau-Bengio multiplica a
variância por (1/k + n_teste/n_treino).

Lê results/rer_por_fold.csv (gerado por tools/tabela_folds.py, com ou sem --excel-br).

    python tools/teste_estatistico.py
    python tools/teste_estatistico.py --pares ensemble_media__resnet50_rgb+efficientnet_b3_rgb:resnet50_rgb resnet50_rgb:efficientnet_b3_rgb
    python tools/teste_estatistico.py --razao 0.33      # n_teste / n_treino (padrão: 0.33, ~1387/4217 no LSID-Beans)

Saída: tabela no terminal e results/teste_estatistico.csv. Os valores-p são
bilaterais; a coluna p_holm corrige para o nº total de comparações (Holm-Bonferroni).
"""
from __future__ import annotations

import argparse
import itertools
import math
import os
import sys

import pandas as pd

MEDIDAS = ["rer_comprimento", "rer_largura", "rer_perimetro", "rer_area", "rer_medio"]


# ------------------------------------------------------------- distribuição t sem scipy
def _betacf(a, b, x, itmax=300, eps=3e-14):
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lbt) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lbt) * _betacf(b, a, 1 - x) / b


def p_bilateral(t: float, df: int) -> float:
    return _betainc(df / 2.0, 0.5, df / (df + t * t))


# ------------------------------------------------------------- teste
def nadeau_bengio(d: list[float], razao: float):
    k = len(d)
    media = sum(d) / k
    var = sum((x - media) ** 2 for x in d) / (k - 1)
    if var == 0:
        return media, float("inf") if media else 0.0, 0.0 if media else 1.0
    t = media / math.sqrt((1.0 / k + razao) * var)
    return media, t, p_bilateral(t, k - 1)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    ordem = sorted(range(m), key=lambda i: pvals[i])
    out, acum = [0.0] * m, 0.0
    for pos, i in enumerate(ordem):
        acum = max(acum, min(1.0, (m - pos) * pvals[i]))
        out[i] = acum
    return out


def ler_csv(path: str) -> pd.DataFrame:
    if not os.path.isfile(path):
        sys.exit(f"[ERRO] {path} não existe. Rode antes tools/tabela_folds.py.")
    with open(path, encoding="utf-8-sig") as f:
        cab = f.readline()
    df = pd.read_csv(path, sep=";" if cab.count(";") > cab.count(",") else ",",
                     decimal="," if cab.count(";") > cab.count(",") else ".", encoding="utf-8-sig")
    return df[df["nivel"] == "fold"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=os.path.join("results", "rer_por_fold.csv"))
    p.add_argument("--pares", nargs="*", default=None, help="Pares rede_a:rede_b (padrão: todos os pares)")
    p.add_argument("--razao", type=float, default=0.33, help="n_teste / n_treino (padrão 0.33)")
    p.add_argument("--out", default=os.path.join("results", "teste_estatistico.csv"))
    args = p.parse_args()

    df = ler_csv(args.csv)
    redes = list(dict.fromkeys(df["rede"]))
    pares = [tuple(x.split(":", 1)) for x in args.pares] if args.pares else list(itertools.combinations(redes, 2))

    linhas = []
    for a, b in pares:
        if a not in redes or b not in redes:
            sys.exit(f"[ERRO] rede '{a if a not in redes else b}' não está no CSV. Redes: {redes}")
        A = df[df.rede == a].set_index("fold")
        B = df[df.rede == b].set_index("fold")
        comuns = sorted(set(A.index) & set(B.index))
        if len(comuns) < 3:
            sys.exit(f"[ERRO] {a} e {b} têm só {len(comuns)} folds em comum.")
        for med in MEDIDAS:
            d = [float(A.at[f, med]) - float(B.at[f, med]) for f in comuns]
            media, t, pv = nadeau_bengio(d, args.razao)
            linhas.append({"rede_a": a, "rede_b": b, "medida": med, "folds": len(comuns),
                           "rer_a": sum(float(A.at[f, med]) for f in comuns) / len(comuns),
                           "rer_b": sum(float(B.at[f, med]) for f in comuns) / len(comuns),
                           "diferenca_a_menos_b": media, "a_melhor_em_folds": sum(x < 0 for x in d),
                           "t": t, "p": pv})
    res = pd.DataFrame(linhas)
    res["p_holm"] = holm(res["p"].tolist())
    res["significativo_5%"] = res["p_holm"] < 0.05

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    res.round(4).to_csv(args.out, index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 50, "display.max_rows", 200):
        mostra = res.copy()
        mostra["rede_a"] = mostra["rede_a"].str.replace("ensemble_media__", "ens:", regex=False)
        mostra["rede_b"] = mostra["rede_b"].str.replace("ensemble_media__", "ens:", regex=False)
        print(mostra.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nDiferença < 0 = rede_a tem MENOR erro. Teste t corrigido (Nadeau-Bengio), razão n_teste/n_treino = {args.razao}.")
    print("p_holm: corrigido para todas as comparações desta tabela. Média simples dos folds (sem ponderar), como no teste.")
    print(f"Salvo em: {args.out}")


if __name__ == "__main__":
    main()
