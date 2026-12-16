"""
Viés nos extremos: onde o modelo erra, por faixa de tamanho da folha.

Para cada experimento e medida, junta as predições de TESTE de todos os folds e calcula:
  - inclinação da reta pred x real (1,0 = sem viés; < 1 = puxa para a média);
  - por quintil do valor REAL (Q1 = 20% menores ... Q5 = 20% maiores):
      erro com sinal médio (%)  (> 0 superestima, < 0 subestima)
      RER médio (%)
Com --folha, primeiro tira a média das predições de cada folha (pasta) em cada fold.

Lê results/<exp>/<fold>/predicoes/<medida>_predictions.csv (gerados pelo evaluate.py/aggregate.py).

    python tools/vies_quintis.py resnet50_rgb ensemble_media__resnet50_rgb+efficientnet_b3_rgb
    python tools/vies_quintis.py resnet50_rgb ensemble_media__resnet50_rgb+efficientnet_b3_rgb --folha
    python tools/vies_quintis.py geometria_ingenua_calibrada resnet50_rgb   # mostra que o viés não é só da rede

Os limites dos quintis vêm do primeiro experimento listado, para todos usarem as mesmas faixas.
Saída: tabela no terminal e results/vies_quintis.csv (ou _folha.csv).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

MEDIDAS = {"length": "comprimento", "width": "largura", "perimeter": "perimetro", "area": "area"}


def carregar(results_dir: str, exp: str, medida: str, folha: bool) -> pd.DataFrame:
    arqs = sorted(glob.glob(os.path.join(results_dir, exp, "*", "predicoes", f"{medida}_predictions.csv")))
    if not arqs:
        sys.exit(f"[ERRO] {exp}: nenhuma predição em {results_dir}/{exp}/<fold>/predicoes/. Rode o evaluate.py antes.")
    partes = []
    for a in arqs:
        d = pd.read_csv(a, dtype={"name": str})
        d["fold"] = os.path.basename(os.path.dirname(os.path.dirname(a)))
        partes.append(d)
    d = pd.concat(partes, ignore_index=True)
    if folha:
        d["folha"] = d["name"].str.split("/").str[0]
        d = d.groupby(["fold", "folha"], as_index=False).agg(predicted=("predicted", "mean"), real=("real", "mean"))
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="+")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--folha", action="store_true", help="Média por folha antes de calcular")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    linhas = []
    for medida, nome in MEDIDAS.items():
        limites = None
        for exp in args.experiments:
            d = carregar(args.results_dir, exp, medida, args.folha)
            real, pred = d["real"].to_numpy(float), d["predicted"].to_numpy(float)
            if limites is None:
                limites = np.quantile(real, [0.2, 0.4, 0.6, 0.8])
            q = np.searchsorted(limites, real, side="right")  # 0..4
            sinal = (pred - real) / real * 100
            rer = np.abs(sinal)
            inclin = float(np.polyfit(real, pred, 1)[0])
            r = {"experimento": exp, "medida": nome, "n": len(d), "inclinacao": inclin, "rer_total": rer.mean()}
            for k in range(5):
                r[f"Q{k + 1}_sinal"] = sinal[q == k].mean()
            for k in range(5):
                r[f"Q{k + 1}_rer"] = rer[q == k].mean()
            r["faixas_real"] = " | ".join(f"{v:.2f}" for v in limites)
            linhas.append(r)

    res = pd.DataFrame(linhas)
    out = args.out or os.path.join(args.results_dir, "vies_quintis" + ("_folha" if args.folha else "") + ".csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    res.round(3).to_csv(out, index=False)

    curto = res.copy()
    curto["experimento"] = curto["experimento"].str.replace("ensemble_media__", "ens:", regex=False)
    cols = ["experimento", "medida", "n", "inclinacao", "rer_total"] + [f"Q{k}_sinal" for k in range(1, 6)]
    with pd.option_context("display.width", 250, "display.max_colwidth", 45):
        print("Erro COM SINAL por quintil do tamanho real (%): > 0 superestima, < 0 subestima")
        print(curto[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print("\nRER por quintil (%):")
        print(curto[["experimento", "medida"] + [f"Q{k}_rer" for k in range(1, 6)]].to_string(
            index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n{'Por folha' if args.folha else 'Por imagem'}; quintis do 1º experimento. Salvo em: {out}")


if __name__ == "__main__":
    main()
