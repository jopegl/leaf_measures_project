"""
Tabela única com o RER de TODOS os experimentos em results/ (lê cada summary.json).

Mostra, para cada experimento: quantos folds e imagens entraram, o RER das 4
medidas e a média. Cuidado ao comparar linhas com nº de folds diferente: use
--comuns para recalcular tudo só nos folds que todos os experimentos listados têm.

    python tools/tabela_rer.py                         # todos, cada um com os folds que tiver
    python tools/tabela_rer.py --comuns                # só nos folds em comum entre todos
    python tools/tabela_rer.py resnet50_rgb efficientnet_b3_rgb --comuns
    python tools/tabela_rer.py --folds cv1_split1      # só um fold
    python tools/tabela_rer.py --filtro folha          # só experimentos cujo nome contém "folha"

Salva em results/tabela_rer.csv (ou --out). Recalcula a média ponderada pelo nº
de amostras de cada fold, a mesma regra do evaluate.py.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import pandas as pd

MEASURES = ("length", "width", "perimeter", "area")
NOMES = {"length": "comprimento", "width": "largura", "perimeter": "perimetro", "area": "area"}


def load_summaries(results_dir: str, names: list[str] | None, filtro: str | None) -> dict:
    out = {}
    candidates = names or sorted(os.listdir(results_dir))
    for name in candidates:
        path = os.path.join(results_dir, name, "summary.json")
        if not os.path.isfile(path):
            if names:
                print(f"[AVISO] {name}: sem summary.json em {results_dir}/{name}/ (ignorado)")
            continue
        if filtro and filtro.lower() not in name.lower():
            continue
        try:
            with open(path, encoding="utf-8") as f:
                s = json.load(f)
        except (OSError, json.JSONDecodeError) as exc:
            print(f"[AVISO] {name}: summary.json ilegível ({exc})")
            continue
        folds = {f["fold"]: f for f in s.get("folds", []) if f.get("metrics")}
        if folds:
            out[name] = {"label": s.get("label", name), "folds": folds}
    return out


def row(name: str, info: dict, keep: set | None) -> dict | None:
    folds = [f for k, f in info["folds"].items() if keep is None or k in keep]
    if not folds:
        return None
    n = sum(int(f["n_samples"]) for f in folds)
    r = {"experimento": name, "folds": len(folds), "amostras": n}
    for m in MEASURES:
        r[f"rer_{NOMES[m]}"] = sum(f["metrics"][m]["rer"] * f["n_samples"] for f in folds) / n
    r["rer_medio"] = sum(r[f"rer_{NOMES[m]}"] for m in MEASURES) / len(MEASURES)
    r["r2_area"] = sum(f["metrics"]["area"]["r2"] * f["n_samples"] for f in folds) / n
    return r


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="*", help="Experimentos (pastas em results/). Vazio = todos.")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--comuns", action="store_true", help="Recalcula só nos folds em comum entre todos")
    p.add_argument("--folds", nargs="+", default=None, help="Restringe a estes folds, ex.: cv1_split1 cv1_split2")
    p.add_argument("--filtro", default=None, help="Só experimentos cujo nome contém este texto")
    p.add_argument("--ordenar", default="rer_medio", help="Coluna para ordenar (padrão rer_medio)")
    p.add_argument("--out", default=None, help="CSV de saída (padrão results/tabela_rer.csv)")
    args = p.parse_args()

    if not os.path.isdir(args.results_dir):
        sys.exit(f"Pasta '{args.results_dir}' não encontrada. Rode na raiz do projeto ou use --results-dir.")
    data = load_summaries(args.results_dir, args.experiments or None, args.filtro)
    if not data:
        sys.exit("Nenhum experimento com summary.json encontrado.")

    keep = set(args.folds) if args.folds else None
    if args.comuns:
        common = set.intersection(*(set(i["folds"]) for i in data.values()))
        keep = common if keep is None else keep & common
        if not keep:
            sys.exit("Os experimentos não têm nenhum fold em comum. Liste menos experimentos ou tire --comuns.")

    rows = [r for name, info in data.items() if (r := row(name, info, keep)) is not None]
    df = pd.DataFrame(rows)
    if args.ordenar in df.columns:
        df = df.sort_values(args.ordenar)

    out = args.out or os.path.join(args.results_dir, "tabela_rer.csv")
    df.round(3).to_csv(out, index=False)

    with pd.option_context("display.width", 220, "display.max_rows", 500, "display.max_colwidth", 70):
        print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    if keep is not None:
        print(f"\nFolds usados ({len(keep)}): {' '.join(sorted(keep))}")
    elif df["folds"].nunique() > 1:
        print("\n[ATENÇÃO] Os experimentos têm nº de folds diferentes: não compare linhas direto. "
              "Use --comuns para recalcular nos folds em comum.")
    print(f"Tabela salva em: {out}")


if __name__ == "__main__":
    main()
