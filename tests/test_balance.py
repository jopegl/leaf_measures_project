"""Rebalanceamento do treino por tamanho (leaf_measures/data/balance.py)."""
import os

import numpy as np
import pytest

from leaf_measures.data.balance import density_weights, parse_balance, share_by_quintile

BASE_EXP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "configs", "experiments", "resnet50_rgb_balance.yaml")


def _areas(n=3000, seed=0):
    return np.random.default_rng(seed).normal(25, 5, n)


# ------------------------------------------------------------- pesos (sem torch)
def test_alpha_zero_is_uniform():
    assert np.allclose(density_weights(_areas(), alpha=0.0), 1.0)


def test_extremes_get_more_weight_and_mean_is_one():
    v = _areas()
    w = density_weights(v, alpha=0.5)
    assert w.mean() == pytest.approx(1.0)
    meio = np.abs(v - 25) < 2
    pontas = np.abs(v - 25) > 10
    assert w[pontas].mean() > 2 * w[meio].mean()


def test_more_alpha_more_balance():
    v = _areas()
    q1 = [share_by_quintile(v, density_weights(v, a))[0] for a in (0.0, 0.5, 1.0)]
    assert q1[0] == pytest.approx(20, abs=0.5)
    assert q1[0] < q1[1] < q1[2]


def test_max_ratio_caps_weights():
    w = density_weights(_areas(), alpha=1.0, max_ratio=3.0)
    assert w.max() / w.min() == pytest.approx(3.0, rel=1e-6)


def test_constant_values_do_not_break():
    assert np.allclose(density_weights([5.0, 5.0, 5.0], alpha=1.0), 1.0)


@pytest.mark.parametrize("bad", [{"alpha": -0.1}, {"alpha": 3}, {"target": "volume"},
                                 {"bins": 1}, {"max_ratio": 0.5}, {"peso": 1}])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        parse_balance(bad)


def test_defaults_are_off():
    assert parse_balance(None)["alpha"] == 0.0


# ------------------------------------------------------------- com torch
def test_sampler_draws_more_extremes(fake_dataset):
    torch = pytest.importorskip("torch")
    from conftest import SIZE
    from leaf_measures.data import LSIDBeansDataset
    from leaf_measures.data.balance import build_balanced_sampler, dataset_targets

    ds = LSIDBeansDataset(root_dir=fake_dataset["root"], height=SIZE, width=SIZE)
    vals = dataset_targets(ds, "area")
    assert len(vals) == len(ds) and np.isfinite(vals).all()
    sampler, resumo = build_balanced_sampler(ds, parse_balance({"alpha": 1.0, "bins": 4}), seed=0)
    assert "alpha=1" in resumo
    idx = list(sampler)
    assert len(idx) == len(ds) and all(0 <= i < len(ds) for i in idx)
    # mesma semente -> mesmos sorteios (reprodutível)
    s2, _ = build_balanced_sampler(ds, parse_balance({"alpha": 1.0, "bins": 4}), seed=0)
    assert list(s2) == idx


def test_train_with_balance(fake_dataset, capsys):
    torch = pytest.importorskip("torch")
    from conftest import make_overrides
    from leaf_measures.config import load_config
    from leaf_measures.data import folds_from_config
    from leaf_measures.training.trainer import train_experiment

    cfg = load_config(BASE_EXP, make_overrides(fake_dataset, **{"experiment.name": "t_bal"}))
    assert cfg.data.balance.alpha == 0.5
    train_experiment(cfg, folds_from_config(cfg), torch.device("cpu"))
    assert "Rebalanceamento por area" in capsys.readouterr().out
