"""Ensemble ponderado: pesos aprendidos na validação de cada fold, aplicados no teste."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from leaf_measures.analysis.weights import fit_de, fit_grid, rer, simplex_grid

M = ["length", "width", "perimeter", "area"]
FOLDS = ["cv1_split1", "cv1_split2"]


# ------------------------------------------------------------------ otimizadores
def test_simplex_grid_sums_to_one():
    W = simplex_grid(3, 0.1)
    assert len(W) == 66 and np.allclose(W.sum(1), 1) and (W >= 0).all()


def _two_models(n=400, seed=0):
    rng = np.random.default_rng(seed)
    true = rng.uniform(5, 40, n)
    good = true * (1 + rng.normal(0, 0.03, n))
    bad = true * (1 + rng.normal(0, 0.15, n))
    return np.stack([good, bad]), true


@pytest.mark.parametrize("fit", [fit_grid, fit_de])
def test_weights_favor_better_model(fit):
    preds, true = _two_models()
    w = fit(preds, true)
    assert w.sum() == pytest.approx(1) and (w >= 0).all()
    assert w[0] > 0.8
    assert rer(w @ preds, true) <= rer(preds.mean(0), true) + 1e-9


def test_de_close_to_grid():
    preds, true = _two_models(seed=1)
    preds = np.vstack([preds, true * (1 + np.random.default_rng(2).normal(0, 0.05, true.size))])
    g, d = fit_grid(preds, true, step=0.02), fit_de(preds, true)
    assert rer(d @ preds, true) <= rer(g @ preds, true) + 0.02


# ------------------------------------------------------------------ fim a fim (aggregate)
@pytest.fixture
def results(tmp_path):
    """A é bom (3% de ruído), B é ruim (15%): os pesos devem preferir A, em val e em teste."""
    rng = np.random.default_rng(0)
    res = tmp_path / "results"
    for fold in FOLDS:
        for sub, n in (("predicoes", 60), ("predicoes_val", 80)):
            reals = {m: rng.uniform(5, 30, n) for m in M}
            names = [f"leaf_{i // 3:02d}/{sub}_{fold}_{i}.jpg" for i in range(n)]
            for exp, noise in (("A", 0.03), ("B", 0.15)):
                d = res / exp / fold / sub
                d.mkdir(parents=True, exist_ok=True)
                for m in M:
                    p = reals[m] * (1 + rng.normal(0, noise, n))
                    pd.DataFrame({"name": names, "predicted": p, "real": reals[m]}).to_csv(
                        d / f"{m}_predictions.csv", index=False)
    return str(res)


@pytest.mark.parametrize("scope", ["medida", "unico"])
def test_weighted_ensemble_end_to_end(results, scope):
    from leaf_measures.analysis.aggregation import aggregate

    s = aggregate(["A", "B"], results, ensemble_how="weighted", weights_scope=scope)
    w = s["weights"]
    assert set(w.fold) == set(FOLDS) and len(w) == len(FOLDS) * 4
    assert (w["peso_A"] > 0.7).all()
    assert np.allclose(w["peso_A"] + w["peso_B"], 1)
    if scope == "unico":
        assert w.groupby("fold")["peso_A"].nunique().eq(1).all()
    comp = s["comparison"].set_index("predicao")
    ens = comp.loc[s["label"], "rer_medio"]
    assert ens < comp.loc["Ensemble (média) de 2 redes", "rer_medio"]
    assert ens <= comp.loc["A", "rer_medio"] + 0.3
    out = os.path.join(results, s["experiment"])
    assert os.path.isfile(os.path.join(out, "pesos.csv"))
    with open(os.path.join(out, "summary.json"), encoding="utf-8") as f:
        assert json.load(f)["aggregation"]["pesos_ajustados_em"] == "validação de cada fold"


def test_weighted_uses_test_predictions_by_hand(results):
    """A predição gravada é exatamente w·preds do TESTE, com w de pesos.csv."""
    from leaf_measures.analysis.aggregation import aggregate

    s = aggregate(["A", "B"], results, ensemble_how="weighted")
    w = s["weights"].set_index(["fold", "medida"])
    fold, m = FOLDS[0], "area"
    a = pd.read_csv(os.path.join(results, "A", fold, "predicoes", f"{m}_predictions.csv")).set_index("name")
    b = pd.read_csv(os.path.join(results, "B", fold, "predicoes", f"{m}_predictions.csv")).set_index("name")
    got = pd.read_csv(os.path.join(results, s["experiment"], fold, "predicoes", f"{m}_predictions.csv")).set_index("name")
    exp = w.loc[(fold, m), "peso_A"] * a.predicted + w.loc[(fold, m), "peso_B"] * b.predicted.loc[a.index]
    assert np.allclose(got.predicted.loc[a.index], exp)


def test_weighted_with_leaf(results):
    from leaf_measures.analysis.aggregation import aggregate

    s = aggregate(["A", "B"], results, ensemble_how="weighted", leaf_how="mean")
    assert any("por folha" in str(x) for x in s["comparison"].predicao)


def test_missing_val_predictions_has_clear_error(tmp_path, results):
    import shutil

    from leaf_measures.analysis.aggregation import aggregate

    for fold in FOLDS:
        shutil.rmtree(os.path.join(results, "B", fold, "predicoes_val"))
    with pytest.raises(FileNotFoundError, match="--split val"):
        aggregate(["A", "B"], results, ensemble_how="weighted")
