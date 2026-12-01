"""
Etapas 1 e 2 da normalização pelo marcador (sem GPU, alguns minutos):

  1. detecta o marcador ArUco automaticamente em TODAS as fotos e compara com a
     máscara anotada (taxa de detecção, IoU, distância entre cantos);
  2. mede a folha geometricamente (máscara da folha + marcador), em 3 variantes:
       geometria_ingenua             escala única (pixels da folha / pixels do marcador)
       geometria_homografia_mascara  correção de perspectiva com os cantos da MÁSCARA do marcador
       geometria_homografia_aruco    correção de perspectiva com os cantos DETECTADOS pelo ArUco
                                     (se não detectar, usa os da máscara e marca no CSV)
     e, para cada uma, a versão "_calibrada": um ajuste linear (a + b·x) por medida,
     feito SÓ no treino de cada fold e aplicado no teste (corrige diferenças de
     definição entre o contorno e a medição manual: curvímetro, régua, etc.).

A máscara da folha usada é a ANOTADA: isto é um limite superior do método
geométrico. Num aplicativo ela viria de uma rede de segmentação.

    python -m pip install opencv-contrib-python
    python tools/geometric_baseline.py
    python tools/geometric_baseline.py --root "<LSID-Beans>" --cv-root "<cross-validation>" --falhas 30

Saídas em results/geometria/ (por imagem, resumo) e um experimento virtual por
variante em results/<variante>/, no mesmo formato do evaluate.py — então
    python compare.py --experiments resnet50_rgb geometria_homografia_aruco_calibrada
funciona normalmente.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from leaf_measures.analysis.aggregation import metrics_np, write_virtual_experiment  # noqa: E402
from leaf_measures.data.annotation import parse_annotation  # noqa: E402
from leaf_measures.data.datasets import LEAF_ID, MARKER_ID, SEG_DTYPE, index_samples  # noqa: E402
from leaf_measures.data.folds import discover_folds  # noqa: E402
from leaf_measures.data.splits import load_split_ids  # noqa: E402
from leaf_measures.geometry import (  # noqa: E402
    RAW_KEYS,
    MarkerDetector,
    corners_from_mask,
    measure_homography,
    measure_naive,
    quad_iou,
)
from leaf_measures.geometry.marker import polygon_area  # noqa: E402

MEASURES = ("length", "width", "perimeter", "area")
VARIANTS = {
    "ingenua": "Geometria ingênua (escala única)",
    "homografia_mascara": "Geometria + perspectiva (cantos da máscara)",
    "homografia_aruco": "Geometria + perspectiva (cantos ArUco)",
}
DEFAULT_ROOT = "Leaf on Stem Image Dataset Beans (LSID-Beans)/LSID-Beans"
DEFAULT_CV = "Leaf on Stem Image Dataset Beans (LSID-Beans)/cross-validation"


# ------------------------------------------------------------------ etapa 1 + 2 por imagem
def corner_error(a: np.ndarray, b: np.ndarray) -> float:
    """Distância média (px) entre dois quadriláteros, testando os 4 deslocamentos cíclicos de b."""
    return float(min(np.linalg.norm(a - np.roll(b, k, axis=0), axis=1).mean() for k in range(4)))


def process_image(s: dict, detector: MarkerDetector, height: int, width: int) -> dict:
    ann = parse_annotation(s["xml_path"])
    row = {"name": f"{s['leaf_folder']}/{ann['image_name']}", "sample_id": s["id"],
           "leaf_folder": s["leaf_folder"]}
    for m in MEASURES:
        row[f"true_{m}"] = ann[f"leaf_{m}"]

    rgb = np.asarray(Image.open(s["image_path"]).convert("RGB"))
    seg_path = os.path.join(os.path.dirname(os.path.dirname(s["xml_path"])), "segmentation",
                            s["id"] + "_segmentation.raw")
    seg = None
    if os.path.isfile(seg_path):
        arr = np.fromfile(seg_path, dtype=SEG_DTYPE)
        if arr.size == height * width:
            seg = arr.reshape(height, width)
    row["tem_mascara"] = seg is not None

    det = detector.detect(rgb)
    row["aruco_detectado"] = det is not None
    leaf = seg == LEAF_ID if seg is not None else None
    marker = seg == MARKER_ID if seg is not None else None
    mask_quad = corners_from_mask(marker) if marker is not None and marker.any() else None

    if det is not None:
        row["aruco_area_px"] = abs(polygon_area(det))
    if marker is not None and marker.any():
        row["marcador_px_mascara"] = int(marker.sum())
        if det is not None:
            row["iou_aruco_mascara"] = quad_iou(det, marker)
        if mask_quad is not None:
            row["iou_quad_mascara"] = quad_iou(mask_quad, marker)
            if det is not None:
                row["erro_cantos_px"] = corner_error(det, mask_quad)
    if leaf is None or not leaf.any():
        return row
    row["folha_px"] = int(leaf.sum())

    variants = {
        "ingenua": measure_naive(leaf, marker) if marker is not None and marker.any() else None,
        "homografia_mascara": measure_homography(leaf, mask_quad) if mask_quad is not None else None,
        "homografia_aruco": measure_homography(leaf, det if det is not None else mask_quad)
        if (det is not None or mask_quad is not None) else None,
    }
    row["aruco_usou_mascara"] = det is None and mask_quad is not None
    for v, meas in variants.items():
        if meas is not None:
            for k in RAW_KEYS:
                row[f"{v}__{k}"] = meas[k]
    return row


# ------------------------------------------------------------------ medidas finais
def choose_length_axis(df: pd.DataFrame, variant: str) -> bool:
    """True se o 'comprimento' anotado corresponde ao eixo MAIOR. Escolha de definição (por correlação)."""
    ok = df[[f"{variant}__major", f"{variant}__minor", "true_length"]].dropna()
    c_major = np.corrcoef(ok[f"{variant}__major"], ok["true_length"])[0, 1]
    c_minor = np.corrcoef(ok[f"{variant}__minor"], ok["true_length"])[0, 1]
    return bool(c_major >= c_minor)


def raw_predictions(df: pd.DataFrame, variant: str, length_is_major: bool) -> pd.DataFrame:
    major, minor = df[f"{variant}__major"], df[f"{variant}__minor"]
    return pd.DataFrame({
        "length": major if length_is_major else minor,
        "width": minor if length_is_major else major,
        "perimeter": df[f"{variant}__perimeter"],
        "area": df[f"{variant}__area"],
    }, index=df.index)


def fold_tables(df: pd.DataFrame, pred: pd.DataFrame, folds_ids: dict, calibrate: bool):
    """{fold: tabela true_/pred_} só com o TESTE do fold; com calibrate, ajuste a+b·x no TREINO do fold."""
    by_sid = df.reset_index().set_index("sample_id")
    pred_sid = pred.copy()
    pred_sid.index = df["sample_id"].values
    tabs, coefs = {}, {}
    for fold, ids in folds_ids.items():
        test = [i for i in ids["test"] if i in pred_sid.index]
        p = pred_sid.loc[test].copy()
        if calibrate:
            train = [i for i in ids["train"] if i in pred_sid.index]
            coefs[fold] = {}
            for m in MEASURES:
                x = pred_sid.loc[train, m].to_numpy(float)
                y = by_sid.loc[train, f"true_{m}"].to_numpy(float)
                ok = np.isfinite(x) & np.isfinite(y)
                b, a = np.polyfit(x[ok], y[ok], 1)
                p[m] = a + b * p[m]
                coefs[fold][m] = {"a": float(a), "b": float(b)}
        t = pd.DataFrame(index=by_sid.loc[test, "name"].values)
        t.index.name = "name"
        for m in MEASURES:
            t[f"true_{m}"] = by_sid.loc[test, f"true_{m}"].to_numpy(float)
            t[f"pred_{m}"] = p[m].to_numpy(float)
        tabs[fold] = t.dropna()
    return tabs, coefs


def bias_report(t: pd.DataFrame) -> dict:
    """Inclinação pred x real e RER por quintil do valor real (o viés para a média das redes)."""
    out = {}
    for m in MEASURES:
        x, y = t[f"true_{m}"].to_numpy(), t[f"pred_{m}"].to_numpy()
        q = pd.qcut(x, 5, labels=False, duplicates="drop")
        rer = np.abs(y - x) / np.abs(x) * 100
        signed = (y - x) / np.abs(x) * 100
        out[m] = {
            "inclinacao_pred_x_real": float(np.polyfit(x, y, 1)[0]),
            "rer_por_quintil": [float(rer[q == k].mean()) for k in sorted(set(q))],
            "erro_com_sinal_por_quintil": [float(signed[q == k].mean()) for k in sorted(set(q))],
        }
    return out


# ------------------------------------------------------------------ depuração visual
def save_failure_overlays(df: pd.DataFrame, samples: dict, out_dir: str, n: int, height: int, width: int):
    import cv2

    bad = df[~df["aruco_detectado"]].head(n)
    if "iou_aruco_mascara" in df:
        low = df[df["aruco_detectado"]].nsmallest(n, "iou_aruco_mascara")
        bad = pd.concat([bad, low]).head(2 * n)
    os.makedirs(out_dir, exist_ok=True)
    det = MarkerDetector()
    for name, r in bad.iterrows():
        s = samples[r["sample_id"]]
        img = np.asarray(Image.open(s["image_path"]).convert("RGB")).copy()
        q = det.detect(img)
        seg_path = os.path.join(os.path.dirname(os.path.dirname(s["xml_path"])), "segmentation",
                                s["id"] + "_segmentation.raw")
        if os.path.isfile(seg_path):
            seg = np.fromfile(seg_path, dtype=SEG_DTYPE).reshape(height, width)
            mq = corners_from_mask(seg == MARKER_ID)
            if mq is not None:
                cv2.polylines(img, [np.round(mq).astype(np.int32)], True, (0, 255, 255), 1)
        if q is not None:
            cv2.polylines(img, [np.round(q).astype(np.int32)], True, (255, 0, 255), 2)
        tag = "nao_detectado" if q is None else f"iou{r.get('iou_aruco_mascara', float('nan')):.2f}"
        Image.fromarray(img).save(os.path.join(out_dir, f"{name.replace('/', '__')}__{tag}.png"))


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=DEFAULT_ROOT)
    p.add_argument("--cv-root", default=DEFAULT_CV)
    p.add_argument("--results", default="results")
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--falhas", type=int, default=20, help="quantas fotos com o marcador pior detectado salvar com desenho (0 = nenhuma)")
    p.add_argument("--recompute", action="store_true", help="refaz a etapa por imagem mesmo com cache")
    p.add_argument("--no-virtual", action="store_true", help="não grava os experimentos virtuais")
    args = p.parse_args()

    out_dir = os.path.join(args.results, "geometria")
    os.makedirs(out_dir, exist_ok=True)
    per_image_csv = os.path.join(out_dir, "medidas_por_imagem.csv")
    samples = {s["id"]: s for s in index_samples(args.root)}
    if not samples:
        sys.exit(f"Nenhuma imagem encontrada em '{args.root}'. Use --root.")

    if os.path.isfile(per_image_csv) and not args.recompute:
        print(f"Usando cache {per_image_csv} (use --recompute para refazer)")
        df = pd.read_csv(per_image_csv, index_col="name", dtype={"name": str, "sample_id": str, "leaf_folder": str})
    else:
        detector = MarkerDetector()
        rows, t0 = [], time.time()
        for i, s in enumerate(samples.values()):
            if i % 500 == 0:
                print(f"  {i}/{len(samples)}  ({time.time() - t0:.0f}s)")
            rows.append(process_image(s, detector, args.height, args.width))
        df = pd.DataFrame(rows).set_index("name")
        df = df[~df.index.duplicated()]
        df.to_csv(per_image_csv)
        print(f"Por imagem: {per_image_csv}  ({time.time() - t0:.0f}s)")

    # ---------------- etapa 1: detecção
    n = len(df)
    det_rate = float(df["aruco_detectado"].mean() * 100)
    summary = {"n_imagens": n, "deteccao_aruco_pct": det_rate,
               "n_nao_detectadas": int((~df["aruco_detectado"]).sum())}
    for col in ("iou_aruco_mascara", "iou_quad_mascara", "erro_cantos_px"):
        if col in df:
            v = df[col].dropna()
            summary[col] = {"media": float(v.mean()), "mediana": float(v.median()),
                            "p5": float(v.quantile(0.05)), "p95": float(v.quantile(0.95))}
    if "iou_aruco_mascara" in df:
        summary["pct_iou_aruco_menor_0.8"] = float((df["iou_aruco_mascara"].dropna() < 0.8).mean() * 100)

    # ---------------- etapa 2: medidas
    folds = discover_folds(args.cv_root)
    folds_ids = {f.id: {"train": load_split_ids(f.csv("train")), "test": load_split_ids(f.csv("test"))}
                 for f in folds}
    if not folds_ids:
        print(f"[AVISO] nenhum fold em '{args.cv_root}': só o resumo sobre todas as imagens.")
    summary["variantes"] = {}
    rows_cmp = []
    for v, label in VARIANTS.items():
        if f"{v}__area" not in df:
            continue
        length_is_major = choose_length_axis(df, v)
        pred = raw_predictions(df, v, length_is_major)
        all_tab = pd.DataFrame(index=df.index)
        for m in MEASURES:
            all_tab[f"true_{m}"] = df[f"true_{m}"]
            all_tab[f"pred_{m}"] = pred[m]
        all_tab = all_tab.dropna()
        info = {"comprimento_e_eixo_maior": length_is_major, "n": len(all_tab),
                "todas_imagens_sem_calibrar": {m: metrics_np(all_tab[f"pred_{m}"], all_tab[f"true_{m}"])
                                               for m in MEASURES},
                "vies_sem_calibrar": bias_report(all_tab)}
        for calib in (False, True):
            name = f"geometria_{v}" + ("_calibrada" if calib else "")
            if not folds_ids:
                continue
            tabs, coefs = fold_tables(df, pred, folds_ids, calib)
            tabs = {f: t for f, t in tabs.items() if len(t)}
            if not tabs:
                continue
            all_test = pd.concat(tabs.values())
            key = "calibrada" if calib else "sem_calibrar"
            info[f"cv_{key}"] = {m: metrics_np(all_test[f"pred_{m}"], all_test[f"true_{m}"]) for m in MEASURES}
            info[f"vies_cv_{key}"] = bias_report(all_test)
            if calib:
                info["coeficientes_por_fold"] = coefs
            if not args.no_virtual:
                s = write_virtual_experiment(name, label + (" + calibração" if calib else ""), tabs, args.results,
                                             {"metodo": "geometrico", "variante": v, "calibrada": calib,
                                              "mascara_folha": "anotada (limite superior)",
                                              "backbone": "—", "input_mode": "geometria"})
                ov = s["overall"]["metrics"]
            else:
                ov = info[f"cv_{key}"]
            rows_cmp.append({"variante": name, **{f"rer_{m}": ov[m]["rer"] for m in MEASURES},
                             "rer_medio": float(np.mean([ov[m]["rer"] for m in MEASURES])),
                             **{f"r2_{m}": ov[m]["r2"] for m in MEASURES}})
        summary["variantes"][v] = info

    with open(os.path.join(out_dir, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    cmp = pd.DataFrame(rows_cmp)
    if len(cmp):
        cmp.to_csv(os.path.join(out_dir, "comparacao_rer.csv"), index=False)

    if args.falhas > 0:
        save_failure_overlays(df, samples, os.path.join(out_dir, "piores_marcadores"), args.falhas, args.height, args.width)

    # ---------------- relatório no terminal
    print("\n================ ETAPA 1: detecção do marcador ================")
    print(f"Imagens: {n}   detectado pelo ArUco: {det_rate:.1f}%   ({summary['n_nao_detectadas']} falhas)")
    for col, txt in (("iou_aruco_mascara", "IoU ArUco x máscara"), ("erro_cantos_px", "erro dos cantos (px)"),
                     ("iou_quad_mascara", "IoU quadrilátero-da-máscara x máscara")):
        if col in summary:
            d = summary[col]
            print(f"  {txt:40s} média {d['media']:.3f}  mediana {d['mediana']:.3f}  p5 {d['p5']:.3f}  p95 {d['p95']:.3f}")
    print("\n================ ETAPA 2: medidas geométricas (RER %, teste da CV) ================")
    if len(cmp):
        with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.2f}".format):
            print(cmp.to_string(index=False))
    for v, info in summary["variantes"].items():
        key = "vies_cv_calibrada" if "vies_cv_calibrada" in info else "vies_sem_calibrar"
        print(f"\n{v}: comprimento = eixo {'MAIOR' if info['comprimento_e_eixo_maior'] else 'MENOR'};  "
              f"viés ({key.replace('vies_', '')}) — inclinação pred×real e erro com sinal por quintil (%):")
        for m in MEASURES:
            b = info[key][m]
            q = " ".join(f"{x:+5.1f}" for x in b["erro_com_sinal_por_quintil"])
            print(f"   {m:10s} inclinação {b['inclinacao_pred_x_real']:.2f}   quintis [{q}]")
    print(f"\nArquivos em {out_dir}/ (resumo.json, comparacao_rer.csv, medidas_por_imagem.csv, piores_marcadores/)")


if __name__ == "__main__":
    main()
