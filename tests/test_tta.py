"""TTA na avaliação (leaf_measures/evaluation/inference.py). Precisa de torch."""
import pytest

torch = pytest.importorskip("torch")

from leaf_measures.evaluation.inference import TTA_MODES, run_inference, tta_views  # noqa: E402


def test_views_count_and_distinct():
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.float32).view(2, 3, 4, 4)
    for mode, n in (("none", 1), ("flips", 4), ("dihedral", 8)):
        views = list(tta_views(x, mode))
        assert len(views) == n == len(TTA_MODES[mode])
        assert all(v.shape == x.shape for v in views)
        assert len({tuple(v.flatten().tolist()) for v in views}) == n  # todas diferentes
    assert torch.equal(next(tta_views(x, "dihedral")), x)              # a 1ª é a original


def test_invalid_mode():
    with pytest.raises(ValueError):
        list(tta_views(torch.zeros(1, 1, 2, 2), "rot45"))


class _Counting(torch.nn.Module):
    """Saída depende só da média global: invariante a rotação/flip."""
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x.mean(dim=(1, 2, 3)).unsqueeze(1).repeat(1, 4)


def _loader(n=3):
    imgs = torch.rand(n, 3, 8, 8)
    batch = {"image": imgs, "leaf_number": [f"{i:03d}" for i in range(n)],
             "image_name": [f"img{i}.jpg" for i in range(n)]}
    for k in ("leaf_area", "leaf_width", "leaf_length", "leaf_perimeter"):
        batch[k] = torch.full((n,), 5.0)
    return [batch]


def test_invariant_model_same_prediction_and_8_calls():
    inputs = lambda b, d: b["image"].to(d)  # noqa: E731
    dev = torch.device("cpu")
    loader = _loader()
    m = _Counting()
    plain = run_inference(m, loader, inputs, dev)
    assert m.calls == 1
    m.calls = 0
    tta = run_inference(m, loader, inputs, dev, tta="dihedral")
    assert m.calls == 8
    for k in plain["preds"]:
        assert torch.allclose(plain["preds"][k], tta["preds"][k], atol=1e-6)
    assert plain["names"] == tta["names"]
