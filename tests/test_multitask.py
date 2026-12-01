"""Segmentação auxiliar (model.name=regressor_seg). Precisa de torch/torchvision."""
import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from conftest import make_overrides  # noqa: E402
from leaf_measures.config import load_config  # noqa: E402

BASE_EXP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "configs", "experiments", "resnet50_rgb_seg.yaml")


@pytest.mark.parametrize("backbone", ["resnet18", "efficientnet_b0", "convnext_tiny", "mobilenet_v3_small"])
def test_split_backbone_matches_full_forward(backbone):
    """O ramo de regressão do multi-tarefa é IDÊNTICO ao Regressor (mesmo backbone, mesmos pesos)."""
    from leaf_measures.models.backbones import build_backbone, split_backbone

    net, feat = build_backbone(backbone, pretrained=False)
    net.eval()
    body, tail = split_backbone(net)
    x = torch.rand(2, 3, 96, 96)
    with torch.no_grad():
        full = torch.flatten(net(x), 1)
        fmap = body(x)
        parts = tail(fmap)
    assert fmap.dim() == 4 and fmap.shape[-1] == 3          # stride 32
    assert parts.shape == (2, feat)
    assert torch.allclose(full, parts, atol=1e-5)


def test_unsupported_backbone_has_clear_error():
    from leaf_measures.models.regressor import SegAuxRegressor

    with pytest.raises(ValueError, match="split_backbone"):
        SegAuxRegressor(backbone="densenet121", pretrained=False)


def test_model_outputs_and_same_keys_as_regressor():
    from leaf_measures.models.regressor import Regressor, SegAuxRegressor

    m = SegAuxRegressor(backbone="resnet18", pretrained=False).eval()
    x = torch.rand(2, 3, 64, 64)
    with torch.no_grad():
        y = m(x)
        y2, seg = m(x, return_seg=True)
    assert y.shape == (2, 4) and torch.allclose(y, y2)
    assert seg.shape == (2, 3, 2, 2)
    reg_keys = set(Regressor(backbone="resnet18", pretrained=False).state_dict())
    seg_keys = set(m.state_dict())
    assert reg_keys < seg_keys and all(k.startswith("seg_head.") for k in seg_keys - reg_keys)
    head_ids = {id(p) for p in m.head_params()}
    assert all(id(p) in head_ids for p in m.seg_head.parameters())


def test_seg_loss_low_for_correct_logits():
    from leaf_measures.training.losses import seg_aux_loss

    masks = torch.zeros(1, 2, 64, 64)
    masks[0, 0, :32] = 1           # folha em cima
    masks[0, 1, 40:, 40:] = 1      # marcador embaixo à direita
    cls = torch.zeros(1, 64, 64, dtype=torch.long)
    cls[masks[:, 0] > 0] = 1
    cls[masks[:, 1] > 0] = 2
    good = torch.nn.functional.one_hot(cls, 3).permute(0, 3, 1, 2).float() * 20
    bad = torch.zeros_like(good)
    assert seg_aux_loss(good, masks, out_size=64) < 0.05
    assert seg_aux_loss(bad, masks, out_size=64) == pytest.approx(torch.log(torch.tensor(3.0)).item(), rel=1e-4)


def test_train_and_evaluate_seg(fake_dataset):
    from leaf_measures.data import folds_from_config
    from leaf_measures.evaluation.evaluator import evaluate_experiment
    from leaf_measures.training.trainer import fold_paths, train_experiment

    cfg = load_config(BASE_EXP, make_overrides(fake_dataset, **{"experiment.name": "t_seg"}))
    assert cfg.input.mode == "rgb" and cfg.model.name == "regressor_seg"
    folds = folds_from_config(cfg)
    train_experiment(cfg, folds, torch.device("cpu"))
    ckpt = torch.load(fold_paths(cfg, folds[0])["best"])
    assert any(k.startswith("seg_head.") for k in ckpt["model_state_dict"])
    summary = evaluate_experiment(cfg, folds, torch.device("cpu"), full=False)
    assert summary["overall"]["n_samples"] > 0


def test_seg_weight_zero_refused(fake_dataset):
    from leaf_measures.data import folds_from_config
    from leaf_measures.training.trainer import train_experiment

    cfg = load_config(BASE_EXP, make_overrides(fake_dataset, **{"experiment.name": "t_seg0", "loss.seg_weight": 0}))
    with pytest.raises(ValueError, match="seg_weight"):
        train_experiment(cfg, folds_from_config(cfg), torch.device("cpu"))
