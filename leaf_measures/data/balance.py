"""
Rebalanceamento do treino por tamanho da folha (sorteio com peso / oversampling).

O modelo "puxa para a média": as folhas pequenas e grandes são poucas no treino,
então errar perto da média sai barato. Aqui cada imagem de TREINO ganha uma
probabilidade de sorteio inversamente proporcional a quantas folhas de tamanho
parecido existem, e o DataLoader sorteia com reposição. Assim as folhas
extremas aparecem mais vezes, cada vez com outro aumento de dados (rotação,
espelhamento...). A loss, a validação e o teste não mudam.

    peso_i = densidade(tamanho_i) ** (-alpha)

  alpha = 0    como hoje (sorteio uniforme)
  alpha = 1    totalmente balanceado (cada faixa de tamanho aparece igual)
  alpha = 0.5  meio-termo (recomendado para começar: repetir demais as
               poucas folhas extremas faz a rede decorá-las)

A densidade vem de um histograma do alvo (por padrão a ÁREA real) no treino
do fold, suavizado por um núcleo gaussiano entre faixas vizinhas (a ideia do
"label distribution smoothing" de Yang et al., ICML 2021), para faixas vazias
ou quase vazias não ganharem peso exagerado.

Configuração (data.balance):

    data:
      balance:
        alpha: 0.5          # 0 = desligado
        target: area        # area | length | width | perimeter
        bins: 20            # faixas do histograma
        smooth_sigma: 1.0   # suavização, em nº de faixas (0 = sem suavizar)
        max_ratio: 10.0     # peso máximo / peso mínimo (evita repetir 1 folha demais)
"""
from __future__ import annotations

import numpy as np

TARGETS = ("area", "length", "width", "perimeter")
DEFAULTS = {"alpha": 0.0, "target": "area", "bins": 20, "smooth_sigma": 1.0, "max_ratio": 10.0}


def parse_balance(cfg_block) -> dict:
    """Valida data.balance e completa com os padrões."""
    raw = cfg_block.to_dict() if hasattr(cfg_block, "to_dict") else dict(cfg_block or {})
    unknown = set(raw) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"data.balance: chaves desconhecidas {sorted(unknown)}; válidas: {list(DEFAULTS)}")
    out = {**DEFAULTS, **raw}
    out["alpha"] = float(out["alpha"])
    out["bins"] = int(out["bins"])
    out["smooth_sigma"] = float(out["smooth_sigma"])
    out["max_ratio"] = float(out["max_ratio"])
    if not 0.0 <= out["alpha"] <= 2.0:
        raise ValueError("data.balance.alpha deve estar entre 0 e 2 (0 = desligado, 1 = balanceado)")
    if out["target"] not in TARGETS:
        raise ValueError(f"data.balance.target deve ser um de {TARGETS}")
    if out["bins"] < 2:
        raise ValueError("data.balance.bins deve ser >= 2")
    if out["smooth_sigma"] < 0 or out["max_ratio"] < 1:
        raise ValueError("data.balance: smooth_sigma >= 0 e max_ratio >= 1")
    return out


def smoothed_density(values: np.ndarray, bins: int, sigma: float):
    """Densidade suavizada por faixa e a faixa de cada valor."""
    values = np.asarray(values, dtype=np.float64)
    lo, hi = float(values.min()), float(values.max())
    if hi <= lo:
        return np.ones(1), np.zeros(len(values), dtype=int)
    edges = np.linspace(lo, hi, bins + 1)
    idx = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, bins - 1)
    counts = np.bincount(idx, minlength=bins).astype(np.float64)
    if sigma > 0:
        r = int(np.ceil(3 * sigma))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        k /= k.sum()
        # 'reflect' nas bordas para a primeira e a última faixa não perderem massa
        padded = np.pad(counts, r, mode="reflect") if bins > r else np.pad(counts, r, mode="edge")
        counts = np.convolve(padded, k, mode="valid")
    return counts / counts.sum(), idx


def density_weights(values, alpha: float, bins: int = 20, smooth_sigma: float = 1.0,
                    max_ratio: float = 10.0) -> np.ndarray:
    """Peso de sorteio de cada amostra (média 1). alpha = 0 devolve tudo 1."""
    values = np.asarray(values, dtype=np.float64)
    if alpha == 0 or len(values) == 0:
        return np.ones(len(values))
    dens, idx = smoothed_density(values, bins, smooth_sigma)
    w = np.power(np.maximum(dens[idx], 1e-12), -alpha)
    w = np.minimum(w, w.min() * max_ratio)
    return w / w.mean()


def share_by_quintile(values, weights) -> list[float]:
    """% das amostras sorteadas que cai em cada quintil de tamanho (Q1 = menores)."""
    values = np.asarray(values, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    cuts = np.quantile(values, [0.2, 0.4, 0.6, 0.8])
    q = np.searchsorted(cuts, values, side="right")
    tot = weights.sum()
    return [float(weights[q == k].sum() / tot * 100) for k in range(5)]


def dataset_targets(dataset, target: str) -> np.ndarray:
    """Valor real do alvo de cada imagem do dataset, lido das anotações (sem abrir imagens)."""
    from leaf_measures.data.annotation import parse_annotation

    return np.array([float(parse_annotation(s["xml_path"])[f"leaf_{target}"]) for s in dataset.samples])


def build_balanced_sampler(dataset, balance: dict, seed: int):
    """WeightedRandomSampler com reposição, 1 'época' = len(dataset) sorteios. Devolve (sampler, resumo)."""
    import torch

    values = dataset_targets(dataset, balance["target"])
    w = density_weights(values, balance["alpha"], balance["bins"], balance["smooth_sigma"], balance["max_ratio"])
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    sampler = torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(w, dtype=torch.double), num_samples=len(w), replacement=True, generator=gen)
    before = share_by_quintile(values, np.ones_like(w))
    after = share_by_quintile(values, w)
    resumo = (f"Rebalanceamento por {balance['target']} (alpha={balance['alpha']:g}): % dos sorteios por quintil "
              f"Q1..Q5 = {' / '.join(f'{v:.0f}' for v in after)} (sem rebalancear: "
              f"{' / '.join(f'{v:.0f}' for v in before)}); peso máx/mín = {w.max() / w.min():.1f}")
    return sampler, resumo
