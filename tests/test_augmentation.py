"""Aumento de dados (leaf_measures/data/augment.py). Precisa de torch."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from leaf_measures.data.augment import (  # noqa: E402
    Augmenter,
    _check_scale_range,
    color_jitter,
    random_blur,
    random_rescale,
    random_rotate,
)
from leaf_measures.data.datasets import LSIDBeansDataset  # noqa: E402

FULL = {
    "scale": {"prob": 1.0, "range": [0.85, 1.0]},
    "rotate": {"prob": 1.0, "max_deg": 15},
    "color": {"prob": 1.0},
    "blur": {"prob": 1.0},
    "noise": {"prob": 1.0},
}


def _image_and_masks(size=64):
    img = torch.full((3, size, size), 0.8)
    masks = torch.zeros(2, size, size)
    masks[0, 16:48, 16:48] = 1  # folha 32x32
    masks[1, 50:58, 50:58] = 1  # marcador 8x8
    img[:, 16:48, 16:48] = torch.tensor([0.1, 0.6, 0.1]).view(3, 1, 1)
    return img, masks


# ---------------------------------------------------------------- escala
def test_rescale_shape_and_range_preserved():
    img, masks = _image_and_masks()
    for lo, hi in ((0.5, 0.5), (0.75, 1.0), (1.2, 1.2)):
        out, out_m = random_rescale(img, masks, lo, hi)
        assert out.shape == img.shape and out_m.shape == masks.shape
        assert out.min() >= 0 and out.max() <= 1
        assert set(torch.unique(out_m).tolist()) <= {0.0, 1.0}


def test_rescale_keeps_leaf_marker_ratio():
    np.random.seed(0)
    img, masks = _image_and_masks()
    _, out_m = random_rescale(img, masks, 0.5, 0.5)
    leaf, marker = out_m[0].sum().item(), out_m[1].sum().item()
    assert leaf == pytest.approx(32 * 32 / 4, rel=0.15)
    assert leaf / marker == pytest.approx((32 * 32) / (8 * 8), rel=0.3)


def test_rescale_background_uses_border_color():
    np.random.seed(1)
    img, masks = _image_and_masks()
    out, out_m = random_rescale(img, masks, 0.5, 0.5)
    bg = out[:, out_m.sum(0) == 0]
    assert torch.allclose(bg.median(dim=1).values, torch.full((3,), 0.8), atol=0.02)


@pytest.mark.parametrize("bad", [[0, 1], [1.0, 0.5], [-0.5, 1.0]])
def test_invalid_scale_range(bad):
    with pytest.raises(ValueError):
        _check_scale_range(bad)


# ---------------------------------------------------------------- outras transformações
def test_rotate_keeps_areas():
    np.random.seed(2)
    img, masks = _image_and_masks()
    out, out_m = random_rotate(img, masks, 15)
    assert out.shape == img.shape
    assert out_m[0].sum().item() == pytest.approx(32 * 32, rel=0.1)
    assert out_m[1].sum().item() == pytest.approx(8 * 8, rel=0.3)


def test_photometric_ops_keep_shape_and_range():
    np.random.seed(3)
    img, _ = _image_and_masks()
    for out in (color_jitter(img, 0.2, 0.2, 0.2, 0.02), random_blur(img, 1.0)):
        assert out.shape == img.shape and out.min() >= 0 and out.max() <= 1
    assert not torch.equal(color_jitter(img, 0.5, 0, 0, 0), img)


# ---------------------------------------------------------------- Augmenter
def test_default_is_only_dihedral_like_the_baseline():
    a = Augmenter()
    assert a.describe() == "dihedral"


def test_legacy_scale_range_means_prob_one():
    a = Augmenter(scale_range=[0.75, 1.0])
    assert a.cfg["scale"] == {"prob": 1.0, "range": [0.75, 1.0]}


def test_prob_zero_and_no_dihedral_is_identity():
    img, masks = _image_and_masks()
    out, out_m = Augmenter({"dihedral": False})(img, masks)
    assert torch.equal(out, img) and torch.equal(out_m, masks)


def test_full_augmenter_keeps_masks_binary_and_photometric_off_masks():
    np.random.seed(4)
    torch.manual_seed(4)
    img, masks = _image_and_masks()
    out, out_m = Augmenter(FULL)(img, masks)
    assert out.shape == img.shape and out_m.shape == masks.shape
    assert set(torch.unique(out_m).tolist()) <= {0.0, 1.0}
    assert out_m[0].sum().item() > 0.5 * 32 * 32   # folha continua lá


@pytest.mark.parametrize("bad", [{"rotate": {"prob": 2}}, {"zoom": {"prob": 0.5}}, {"color": {"brilho": 0.2}}])
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        Augmenter(bad)


def test_targets_unchanged_in_dataset(fake_dataset):
    """As medidas-alvo não mudam com o aumento; só a imagem."""
    from conftest import SIZE

    kw = dict(root_dir=fake_dataset["root"], load_masks=True, height=SIZE, width=SIZE)
    plain = LSIDBeansDataset(augment=False, **kw)
    aug = LSIDBeansDataset(augment=True, augmenter=Augmenter(FULL), **kw)
    a, b = plain[0], aug[0]
    for k in ("leaf_area", "leaf_width", "leaf_length", "leaf_perimeter"):
        assert a[k] == b[k]
    assert b["image"].shape == a["image"].shape
