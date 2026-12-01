"""
DINOv2 como backbone. Precisa de torch e de internet na 1ª vez (torch.hub baixa o
código do repositório facebookresearch/dinov2); sem isso, os testes são pulados.
Usa pretrained=False e entrada pequena para ser rápido.
"""
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def dino_ok():
    try:
        torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", pretrained=False, trust_repo=True)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"torch.hub indisponível ({exc})")


def test_is_dino_and_dims():
    from leaf_measures.models.dino import _dim, is_dino

    assert is_dino("dinov2_vits14") and not is_dino("resnet50")
    assert _dim("dinov2_vits14") == 384 and _dim("dinov2_vitb14_reg") == 768


def test_input_size_must_be_multiple_of_14():
    from leaf_measures.models.dino import DinoBackbone

    with pytest.raises(ValueError, match="14"):
        DinoBackbone("dinov2_vits14", pretrained=False, input_size=512)


@pytest.mark.parametrize("in_ch", [3, 5])
def test_regressor_with_dino(dino_ok, in_ch):
    from leaf_measures.models.regressor import Regressor

    m = Regressor(backbone="dinov2_vits14", pretrained=False, in_channels=in_ch, dino_input_size=56).eval()
    with torch.no_grad():
        y = m(torch.rand(2, in_ch, 64, 64))   # 64 é redimensionado para 56
    assert y.shape == (2, 4)
    assert m.backbone.feat_dim == 768        # CLS + média dos patches


def test_frozen_backbone_has_no_grad(dino_ok):
    from leaf_measures.models.regressor import Regressor

    m = Regressor(backbone="dinov2_vits14", pretrained=False, dino_input_size=56)
    m.set_backbone_trainable(False)
    assert not any(p.requires_grad for p in m.backbone_params())
    assert all(p.requires_grad for p in m.head_params())


def test_seg_aux_not_supported_with_dino(dino_ok):
    from leaf_measures.models.regressor import SegAuxRegressor

    with pytest.raises(ValueError, match="DINOv2"):
        SegAuxRegressor(backbone="dinov2_vits14", pretrained=False, dino_input_size=56)
