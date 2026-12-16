"""
Custo de cada rede: nº de parâmetros, tamanho em disco e tempo de inferência por imagem.

Monta cada modelo pela config (sem baixar pesos: o custo não depende deles) e mede
o tempo médio de uma imagem 512x512 (batch 1), na GPU (se houver) e na CPU.

    python tools/custo_redes.py configs/experiments/resnet50_rgb.yaml configs/experiments/efficientnet_b3_rgb.yaml configs/experiments/mobilenet_v3_large_rgb.yaml

Opções: --size 512  --cpu-runs 20  --gpu-runs 100  --sem-cpu  --threads 4
Saída: tabela no terminal e results/custo_redes.csv.
Feche outros treinos na GPU antes de medir, ou os tempos saem inflados.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402
import torch  # noqa: E402

from leaf_measures.config import load_config  # noqa: E402
from leaf_measures.models import build_model_and_inputs  # noqa: E402


def medir(model, x, runs: int, device: torch.device) -> float:
    """ms por imagem (média), depois de aquecer."""
    with torch.no_grad():
        for _ in range(max(3, runs // 10)):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / runs * 1000


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("configs", nargs="+")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--gpu-runs", type=int, default=100)
    p.add_argument("--cpu-runs", type=int, default=20)
    p.add_argument("--sem-cpu", action="store_true", help="Não mede na CPU (mais rápido)")
    p.add_argument("--threads", type=int, default=None, help="Threads da CPU (padrão: o do PyTorch)")
    p.add_argument("--out", default=os.path.join("results", "custo_redes.csv"))
    args = p.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    linhas = []
    for path in args.configs:
        cfg = load_config(path)
        model, inputs = build_model_and_inputs(cfg, num_outputs=4, pretrained=False)
        model.eval()
        n_par = sum(p.numel() for p in model.parameters())
        r = {"experimento": cfg.experiment.name, "backbone": cfg.model.get("backbone", "?"),
             "parametros_milhoes": n_par / 1e6, "tamanho_mb_fp32": n_par * 4 / 2**20}
        x = torch.rand(1, inputs.in_channels, args.size, args.size)
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            m = model.to(dev)
            r["ms_por_imagem_gpu"] = medir(m, x.to(dev), args.gpu_runs, dev)
            r["gpu"] = torch.cuda.get_device_name(0)
            model = m.cpu()
            torch.cuda.empty_cache()
        if not args.sem_cpu:
            r["ms_por_imagem_cpu"] = medir(model, x, args.cpu_runs, torch.device("cpu"))
            r["threads_cpu"] = torch.get_num_threads()
        print(f"  {r['experimento']}: {r['parametros_milhoes']:.1f} M parâmetros"
              + (f", GPU {r['ms_por_imagem_gpu']:.1f} ms" if "ms_por_imagem_gpu" in r else "")
              + (f", CPU {r['ms_por_imagem_cpu']:.1f} ms" if "ms_por_imagem_cpu" in r else ""))
        linhas.append(r)
        del model

    df = pd.DataFrame(linhas)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    df.round(2).to_csv(args.out, index=False)
    print()
    print(df.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\nImagem {args.size}x{args.size}, batch 1, sem pesos pré-treinados (não mudam o custo). Salvo em: {args.out}")


if __name__ == "__main__":
    main()
