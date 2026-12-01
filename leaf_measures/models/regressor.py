"""
Backbone (torchvision) + head MLP de regressão das 4 medidas.

Os nomes dos submódulos (`backbone.*`, `head.*`) e o head padrão
(Linear -> ReLU -> Dropout -> Linear, hidden_dims=[256], dropout=0.3) são os
mesmos do antigo ResNetRegressor e do ResNetMaskRegressor, então checkpoints
antigos de train_resnet_measures.py / train_resnet_hadamard.py (input.mode=rgb
ou hadamard) e de train_resnet_mask.py (input.mode=mask_concat) carregam direto.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from leaf_measures.models.backbones import build_backbone
from leaf_measures.registry import MODELS


def build_mlp_head(in_features: int, hidden_dims, num_outputs: int, dropout: float) -> nn.Sequential:
    layers = []
    prev = in_features
    for h in hidden_dims or []:
        layers += [nn.Linear(prev, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        prev = h
    layers.append(nn.Linear(prev, num_outputs))
    return nn.Sequential(*layers)


@MODELS.register("regressor")
class Regressor(nn.Module):
    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        in_channels: int = 3,
        num_outputs: int = 4,
        head_hidden_dims=(256,),
        head_dropout: float = 0.3,
        extra_channels_init: str = "zeros",
        dino_input_size: int = 518,
    ):
        super().__init__()
        self.backbone, feat_dim = build_backbone(
            backbone, pretrained=pretrained, in_channels=in_channels, extra_channels_init=extra_channels_init,
            dino_input_size=dino_input_size,
        )
        self.head = build_mlp_head(feat_dim, head_hidden_dims, num_outputs, head_dropout)

    @classmethod
    def from_config(cls, model_cfg, in_channels: int, num_outputs: int) -> "Regressor":
        head = model_cfg.get("head", {}) or {}
        return cls(
            backbone=model_cfg.backbone,
            pretrained=bool(model_cfg.get("pretrained", True)),
            in_channels=in_channels,
            num_outputs=num_outputs,
            head_hidden_dims=head.get("hidden_dims", [256]),
            head_dropout=float(head.get("dropout", 0.3)),
            extra_channels_init=model_cfg.get("extra_channels_init", "zeros"),
            dino_input_size=int((model_cfg.get("dino", {}) or {}).get("input_size", 518)),
        )

    def forward(self, x):
        feats = torch.flatten(self.backbone(x), 1)
        return self.head(feats)

    # --- interface usada pelo trainer (todo modelo registrado deve expor) ---
    def backbone_params(self):
        return self.backbone.parameters()

    def head_params(self):
        return self.head.parameters()

    def set_backbone_trainable(self, trainable: bool):
        for p in self.backbone.parameters():
            p.requires_grad = trainable


SEG_CLASSES = 3  # 0 fundo, 1 folha, 2 marcador


@MODELS.register("regressor_seg")
class SegAuxRegressor(Regressor):
    """
    Regressor + segmentação AUXILIAR (multi-tarefa).

    Mesmo backbone e mesmo head de regressão do Regressor; um 2º ramo pequeno
    prevê, a partir do mapa de features do último estágio, a máscara
    fundo / folha / marcador. Esse ramo só é usado no TREINO (a loss de
    segmentação obriga o backbone a localizar a folha e o marcador, que é de
    onde vem a escala). Na avaliação / num aplicativo a entrada é só a foto RGB
    e a saída é só a das 4 medidas, como no Regressor.

    forward(x)                  -> medidas [B, 4]
    forward(x, return_seg=True) -> (medidas [B, 4], logits [B, 3, h, w] em stride 32)
    """

    has_seg_head = True

    def __init__(self, *args, seg_channels: int = 128, **kwargs):
        super().__init__(*args, **kwargs)
        in_ch = self._spatial_channels(kwargs.get("in_channels", 3))
        self.seg_head = nn.Sequential(
            nn.Conv2d(in_ch, seg_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(seg_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(seg_channels, seg_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(seg_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(seg_channels, SEG_CLASSES, kernel_size=1),
        )

    def _parts(self):
        # recalculado a cada chamada (barato): não guarda closures presas a um backbone antigo
        from leaf_measures.models.backbones import split_backbone

        return split_backbone(self.backbone)

    def _spatial_channels(self, in_channels: int) -> int:
        body, _ = self._parts()
        was_training = self.backbone.training
        self.backbone.eval()
        with torch.no_grad():
            c = body(torch.zeros(1, in_channels, 64, 64)).shape[1]
        self.backbone.train(was_training)
        return int(c)

    @classmethod
    def from_config(cls, model_cfg, in_channels: int, num_outputs: int) -> "SegAuxRegressor":
        head = model_cfg.get("head", {}) or {}
        seg = model_cfg.get("seg", {}) or {}
        return cls(
            backbone=model_cfg.backbone,
            pretrained=bool(model_cfg.get("pretrained", True)),
            in_channels=in_channels,
            num_outputs=num_outputs,
            head_hidden_dims=head.get("hidden_dims", [256]),
            head_dropout=float(head.get("dropout", 0.3)),
            extra_channels_init=model_cfg.get("extra_channels_init", "zeros"),
            seg_channels=int(seg.get("channels", 128)),
        )

    def forward(self, x, return_seg: bool = False):
        body, tail = self._parts()
        fmap = body(x)
        out = self.head(tail(fmap))
        if return_seg:
            return out, self.seg_head(fmap)
        return out

    def head_params(self):
        # o ramo de segmentação treina junto com o head (mesmo LR, também durante o freeze do backbone)
        return list(self.head.parameters()) + list(self.seg_head.parameters())
