"""
Pesos do ensemble ponderado, aprendidos na VALIDAÇÃO de cada fold.

Predição combinada de uma medida:  p = sum_k w_k * p_k,  com w_k >= 0 e sum w_k = 1
(combinação convexa: o resultado fica sempre "entre" as redes, sem extrapolar).
Os pesos minimizam o RER médio (a métrica do artigo) nas imagens de validação.

Otimizadores:
  grid  busca exaustiva no simplex com passo `step` (determinística; boa até 3–4 redes)
  de    evolução diferencial (meta-heurística), com semente fixa (qualquer nº de redes)
"""
from __future__ import annotations

import itertools

import numpy as np

EPS = 1e-8
METHODS = ("grid", "de")


def rer(pred: np.ndarray, true: np.ndarray) -> np.ndarray:
    """RER médio (%) para cada linha de `pred` (shape [n_candidatos, n_imagens] ou [n_imagens])."""
    return (np.abs(pred - true) / (np.abs(true) + EPS) * 100.0).mean(axis=-1)


def simplex_grid(k: int, step: float) -> np.ndarray:
    n = int(round(1 / step))
    pts = [c for c in itertools.product(range(n + 1), repeat=k - 1) if sum(c) <= n]
    return np.array([list(c) + [n - sum(c)] for c in pts], dtype=np.float64) / n


def fit_grid(preds: np.ndarray, true: np.ndarray, step: float = 0.05) -> np.ndarray:
    """preds [k, n]; true [n]. Retorna w [k]."""
    k = preds.shape[0]
    if k > 5:
        raise ValueError("grid com mais de 5 redes fica caro demais; use --weights-method de")
    W = simplex_grid(k, step)
    best, best_val = None, np.inf
    for chunk in np.array_split(W, max(1, len(W) // 2000)):  # memória: [chunk, n]
        vals = rer(chunk @ preds, true)
        i = int(np.argmin(vals))
        if vals[i] < best_val - 1e-12:
            best, best_val = chunk[i], vals[i]
    return best


def _to_simplex(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, None)
    s = x.sum(axis=-1, keepdims=True)
    return np.where(s > 0, x / np.where(s > 0, s, 1), 1.0 / x.shape[-1])


def fit_de(preds: np.ndarray, true: np.ndarray, pop: int = 40, gens: int = 150, f: float = 0.6,
           cr: float = 0.9, seed: int = 0) -> np.ndarray:
    """Evolução diferencial (DE/rand/1/bin) nos pesos brutos >= 0, normalizados para somar 1."""
    rng = np.random.default_rng(seed)
    k = preds.shape[0]
    x = rng.random((pop, k))
    x[0] = 1.0  # a média simples sempre está na população inicial
    fit = rer(_to_simplex(x) @ preds, true)
    for _ in range(gens):
        idx = np.array([rng.choice(np.delete(np.arange(pop), i), 3, replace=False) for i in range(pop)])
        mutant = np.clip(x[idx[:, 0]] + f * (x[idx[:, 1]] - x[idx[:, 2]]), 0, 1)
        cross = rng.random((pop, k)) < cr
        cross[np.arange(pop), rng.integers(0, k, pop)] = True
        trial = np.where(cross, mutant, x)
        tfit = rer(_to_simplex(trial) @ preds, true)
        better = tfit <= fit
        x[better], fit[better] = trial[better], tfit[better]
    return _to_simplex(x[int(np.argmin(fit))])


def fit_weights(preds: np.ndarray, true: np.ndarray, method: str = "grid") -> np.ndarray:
    if method == "grid":
        return fit_grid(preds, true)
    if method == "de":
        return fit_de(preds, true)
    raise ValueError(f"método de pesos desconhecido: {method}. Opções: {METHODS}")
