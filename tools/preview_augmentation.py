"""
Mostra como o aumento de dados de um experimento deixa as fotos de treino, ANTES de treinar.

    python tools/preview_augmentation.py -c configs/experiments/resnet50_rgb_aug.yaml
    python tools/preview_augmentation.py -c configs/experiments/resnet50_rgb_aug.yaml --n 4 --reps 6

Gera results/preview_aug/<experimento>.png: cada linha é uma foto; a 1ª coluna é a
original e as outras são sorteios do aumento, com o contorno da folha (amarelo) e do
marcador (ciano). Confira se folha e marcador continuam inteiros e se as fotos parecem
plausíveis.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from leaf_measures.config import load_config  # noqa: E402
from leaf_measures.data import build_dataset, folds_from_config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--n", type=int, default=3, help="quantas fotos (linhas)")
    p.add_argument("--reps", type=int, default=5, help="quantos sorteios por foto (colunas)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    cfg = load_config(args.config)
    fold = folds_from_config(cfg)[0]
    ds = build_dataset(cfg, fold, "train", load_masks=True)
    print(f"{cfg.experiment.name}: aumento = {ds.augmenter.describe()}")
    np.random.seed(args.seed)
    idx = np.random.choice(len(ds), size=min(args.n, len(ds)), replace=False)

    fig, axes = plt.subplots(len(idx), args.reps + 1, figsize=(3 * (args.reps + 1), 3 * len(idx)), squeeze=False)
    for row, i in enumerate(idx):
        for col in range(args.reps + 1):
            ds.augment = col > 0                       # coluna 0 = original
            item = ds[int(i)]
            img, m = item["image"].permute(1, 2, 0).numpy(), item["masks"].numpy()
            ax = axes[row, col]
            ax.imshow(img)
            ax.contour(m[0], levels=[0.5], colors="yellow", linewidths=0.7)
            ax.contour(m[1], levels=[0.5], colors="cyan", linewidths=0.7)
            ax.set_title("original" if col == 0 else f"aumento {col}", fontsize=8)
            ax.axis("off")
    fig.suptitle(f"{cfg.experiment.name} — {ds.augmenter.describe()}", fontsize=10)
    fig.tight_layout()
    out = os.path.join(cfg.eval.results_dir, "preview_aug", f"{cfg.experiment.name}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"Salvo em: {out}")


if __name__ == "__main__":
    main()
