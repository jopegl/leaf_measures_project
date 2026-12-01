"""
Avalia no TESTE os checkpoints best.pth de um experimento.

    python evaluate.py --config configs/experiments/resnet50_rgb.yaml
    python evaluate.py -c configs/experiments/resnet50_rgb.yaml --light      # só CSVs/JSON, sem gráficos
    python evaluate.py -c configs/experiments/resnet50_rgb.yaml --folds cv1_split1
    python evaluate.py -c configs/experiments/resnet50_rgb.yaml --light --tta dihedral   # -> results/resnet50_rgb_tta8

TTA (test-time augmentation): cada foto de teste passa pela rede em 8 versões
(rotações de 90° + espelhamento; 'flips' usa 4) e a predição é a média. Não
precisa treinar de novo; usa os mesmos checkpoints e grava numa pasta separada.

Predições na VALIDAÇÃO (para o ensemble ponderado; não mexe nos resultados do teste):
    python evaluate.py -c configs/experiments/resnet50_rgb.yaml --split val

Folds sem checkpoint são ignorados (com aviso).
"""
import sys

from leaf_measures.cli import base_parser, resolve
from leaf_measures.evaluation.evaluator import evaluate_experiment, predict_validation


def main():
    p = base_parser("Avaliação no conjunto de teste")
    p.add_argument("--light", action="store_true", help="Não gera gráficos (só CSVs e summary.json)")
    p.add_argument("--tta", choices=["none", "flips", "dihedral"], default=None,
                   help="Média das predições em versões giradas/espelhadas (flips=4x, dihedral=8x)")
    p.add_argument("--split", choices=["test", "val"], default="test",
                   help="test (padrão) = avaliação normal; val = só salva as predições da validação")
    args = p.parse_args()
    cfg, folds, device = resolve(args)
    if args.tta:
        cfg.eval.tta = args.tta
    if args.split == "val":
        predict_validation(cfg, folds, device)
    else:
        evaluate_experiment(cfg, folds, device, full=not args.light)


if __name__ == "__main__":
    import multiprocessing

    multiprocessing.freeze_support()
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário.")
        sys.exit(0)
