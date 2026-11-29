"""Aumento de dados por escala (data.scale_range). Precisa de torch."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from leaf_measures.data.datasets import LSIDBeansDataset, _check_scale_range, _random_rescale  # noqa: E402


def _image_and_masks(size=64):
    img = torch.full((3, size, size), 0.8)
    masks = torch.zeros(2, size, size)
    masks[0, 16:48, 16:48] = 1  # folha 32x32
    masks[1, 50:58, 50:58] = 1  # marcador 8x8
    img[:, 16:48, 16:48] = torch.tensor([0.1, 0.6, 0.1]).view(3, 1, 1)
    return img, masks


def test_shape_and_range_preserved():
    img, masks = _image_and_masks()
    for lo, hi in ((0.5, 0.5), (0.75, 1.0), (1.2, 1.2)):
        out, out_m = _random_rescale(img, masks, lo, hi)
        assert out.shape == img.shape and out_m.shape == masks.shape
        assert out.min() >= 0 and out.max() <= 1
        assert set(torch.unique(out_m).tolist()) <= {0.0, 1.0}   # máscara continua binária


def test_objects_shrink_together_keeping_ratio():
    """Reduzir pela metade: folha e marcador viram ~1/4 dos pixels, e a RAZÃO entre eles se mantém."""
    np.random.seed(0)
    img, masks = _image_and_masks()
    _, out_m = _random_rescale(img, masks, 0.5, 0.5)
    leaf, marker = out_m[0].sum().item(), out_m[1].sum().item()
    assert leaf == pytest.approx(32 * 32 / 4, rel=0.15)
    assert marker == pytest.approx(8 * 8 / 4, rel=0.3)
    assert leaf / marker == pytest.approx((32 * 32) / (8 * 8), rel=0.3)


def test_background_uses_border_color():
    np.random.seed(1)
    img, masks = _image_and_masks()
    out, out_m = _random_rescale(img, masks, 0.5, 0.5)
    bg = out[:, out_m.sum(0) == 0]
    assert torch.allclose(bg.median(dim=1).values, torch.full((3,), 0.8), atol=0.02)


def test_scale_one_is_identity():
    img, masks = _image_and_masks()
    out, out_m = _random_rescale(img, masks, 1.0, 1.0)
    assert torch.equal(out, img) and torch.equal(out_m, masks)


@pytest.mark.parametrize("bad", [[0, 1], [1.0, 0.5], [-0.5, 1.0]])
def test_invalid_range(bad):
    with pytest.raises(ValueError):
        _check_scale_range(bad)


def test_targets_unchanged_in_dataset(fake_dataset):
    """As medidas-alvo não mudam com o aumento por escala; só a imagem."""
    from conftest import SIZE

    kw = dict(root_dir=fake_dataset["root"], load_masks=True, height=SIZE, width=SIZE)
    plain = LSIDBeansDataset(augment=False, **kw)
    scaled = LSIDBeansDataset(augment=True, scale_range=[0.6, 0.6], **kw)
    a, b = plain[0], scaled[0]
    for k in ("leaf_area", "leaf_width", "leaf_length", "leaf_perimeter"):
        assert a[k] == b[k]
    assert b["image"].shape == a["image"].shape
    assert b["masks"][0].sum() < a["masks"][0].sum()   # a folha encolheu na imagem
