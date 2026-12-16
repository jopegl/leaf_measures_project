from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

MEASURES = ("length", "width", "perimeter", "area")
NOMES = {"length": "rer_comprimento", "width": "rer_largura", "perimeter": "rer_perimetro", "area": "rer_area"}


def load(results_dir: str, exp: str) -> list[dict]:
    path = os.path.join(results_dir, exp, "summary.json")
    if not os.path.isfile(path):
        sys.exit(f"[ERRO] {path} não existe. Rode antes o evaluate.py (ou aggregate.py) desse experimento.")
    with open(path, encoding="utf-8") as f:
        s = json.load(f)
    rows = []
    for fd in s.get("folds", []):
        if not fd.get("metrics"):
            continue
        r = {"rede": exp, "nivel": "fold", "fold": fd["fold"], "n_imagens": int(fd["n_samples"])}
        for m in MEASURES:
            r[NOMES[m]] = float(fd["metrics"][m]["rer"])
        rows.append(r)
    if not rows:
        sys.exit(f"[ERRO] {exp}: summary.json sem folds avaliados.")
    return rows


def weighted(rows: list[dict], rede: str, nivel: str, fold: str) -> dict:
    n = sum(r["n_imagens"] for r in rows)
    out = {"rede": rede, "nivel": nivel, "fold": fold, "n_imagens": n}
    for col in NOMES.values():
        out[col] = sum(r[col] * r["n_imagens"] for r in rows) / n
    return out


def fold_key(fold: str):
    # cv1_split3 -> (1, 3); qualquer outro nome vai para o fim
    try:
        cv, sp = fold.split("_")
        return int(cv.replace("cv", "")), int(sp.replace("split", ""))
    except ValueError:
        return (99, 99)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="+", help="Experimentos (pastas em results/)")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--out", default=None, help="CSV de saída (padrão: results/rer_por_fold.csv)")
    p.add_argument("--excel-br", action="store_true", help="CSV com ';' e vírgula decimal (Excel em português)")
    args = p.parse_args()

    table, resumo = [], []
    for exp in args.experiments:
        rows = sorted(load(args.results_dir, exp), key=lambda r: fold_key(r["fold"]))
        cvs = sorted({r["fold"].split("_")[0] for r in rows}, key=lambda c: fold_key(c + "_split0"))
        table += rows
        for cv in cvs:
            table.append(weighted([r for r in rows if r["fold"].startswith(cv + "_")], exp, "cv (ponderada)", cv))
        total = weighted(rows, exp, "TOTAL (ponderada)", f"{len(rows)} folds")
        table.append(total)
        resumo.append(total)

    df = pd.DataFrame(table)
    df["rer_medio"] = df[list(NOMES.values())].mean(axis=1)
    out = args.out or os.path.join(args.results_dir, "rer_por_fold.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    if args.excel_br:
        df.round(3).to_csv(out, index=False, sep=";", decimal=",", encoding="utf-8-sig")
    else:
        df.round(3).to_csv(out, index=False, encoding="utf-8")

    res = pd.DataFrame(resumo)
    res["rer_medio"] = res[list(NOMES.values())].mean(axis=1)
    folds_por_rede = res.set_index("rede")["fold"].to_dict()
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print("Média ponderada final (pesos = nº de imagens de teste de cada fold):\n")
        print(res.drop(columns=["nivel"]).to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if len(set(folds_por_rede.values())) > 1:
        print("\n[ATENÇÃO] As redes não têm o mesmo nº de folds: as médias finais não são diretamente comparáveis.")
    print(f"\nCSV com todos os folds, médias por CV e total: {out}")


if __name__ == "__main__":
    main()

