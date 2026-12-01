"""
DINOv2 (Meta) como backbone: ViT pré-treinado SEM rótulos em ~142 milhões de
imagens (LVD-142M). Costuma ir bem quando há poucos dados rotulados.

Nomes aceitos em model.backbone:
  dinov2_vits14 (21M parâm., 384-d)   dinov2_vitb14 (86M, 768-d)
  dinov2_vitl14 (300M, 1024-d)        e as versões com registers: dinov2_vits14_reg ...

Baixado pelo torch.hub (precisa de internet na PRIMEIRA vez; depois fica em
~/.cache/torch/hub). As imagens já chegam normalizadas com média/desvio da
ImageNet, que é o mesmo pré-processamento do DINOv2.

Entrada: o ViT usa patches de 14 px, então o lado precisa ser múltiplo de 14.
A imagem é redimensionada para input_size x input_size (padrão 518 = 37 x 14,
o mais próximo de 512). Redimensionar a foto inteira não muda as medidas, pois a
folha e o marcador mudam juntos.

Features para o head: [token CLS ; média dos tokens dos patches] (2 x dim),
o mesmo usado pelos autores na avaliação "linear" do DINOv2.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

DINO_DIMS = {"vits14": 384, "vitb14": 768, "vitl14": 1024, "vitg14": 1536}
HUB_REPO = "facebookresearch/dinov2"


def is_dino(name: str) -> bool:
    return name.startswith("dinov2_")


def _dim(name: str) -> int:
    for k, d in DINO_DIMS.items():
        if k in name:
            return d
    raise ValueError(f"Backbone DINOv2 desconhecido: '{name}'. Ex.: dinov2_vits14, dinov2_vitb14")


class DinoBackbone(nn.Module):
    def __init__(self, name: str, pretrained: bool = True, in_channels: int = 3,
                 extra_channels_init: str = "zeros", input_size: int = 518):
        super().__init__()
        if input_size % 14:
            raise ValueError(f"model.dino.input_size deve ser múltiplo de 14 (ex.: 518), recebi {input_size}")
        try:
            self.net = torch.hub.load(HUB_REPO, name, pretrained=pretrained, trust_repo=True)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"Não consegui carregar '{name}' pelo torch.hub ({exc}). Na primeira vez é preciso internet "
                "para baixar o código e os pesos (ficam em ~/.cache/torch/hub)."
            ) from exc
        if in_channels != 3:
            from leaf_measures.models.backbones import _adapt_first_conv

            _adapt_first_conv(self.net.patch_embed, in_channels, extra_channels_init)
        self.input_size = int(input_size)
        self.feat_dim = 2 * _dim(name)

    def forward(self, x):
        if x.shape[-2:] != (self.input_size, self.input_size):
            x = F.interpolate(x, size=(self.input_size, self.input_size), mode="bilinear",
                              align_corners=False, antialias=True)
        out = self.net.forward_features(x)
        return torch.cat([out["x_norm_clstoken"], out["x_norm_patchtokens"].mean(dim=1)], dim=1)


def build_dino(name: str, pretrained: bool = True, in_channels: int = 3, extra_channels_init: str = "zeros",
               input_size: int = 518) -> tuple[nn.Module, int]:
    m = DinoBackbone(name, pretrained, in_channels, extra_channels_init, input_size)
    return m, m.feat_dim
