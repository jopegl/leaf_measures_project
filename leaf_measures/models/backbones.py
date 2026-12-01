"""
Fábrica genérica de backbones do torchvision.

Qualquer nome aceito por `torchvision.models.get_model` funciona
(resnet18/34/50/101, resnext50_32x4d, wide_resnet50_2, efficientnet_b0..b7,
efficientnet_v2_s, convnext_tiny/small, regnet_y_*, mobilenet_v3_large,
densenet121, swin_t, vit_b_16 ...). Liste com
`python -c "import torchvision; print(torchvision.models.list_models())"`.

A camada de classificação é trocada por Identity e a dimensão das features é
lida do Linear removido. Se in_channels != 3, a primeira Conv2d é adaptada:
os pesos RGB pré-treinados são mantidos e os canais extras são inicializados
conforme `extra_channels_init`:
  - "zeros": pesos zerados (como no ResNetMaskRegressor original; no início a
             rede se comporta exatamente como a pré-treinada em RGB)
  - "mean":  média dos pesos RGB

Atenção: os ViT do torchvision exigem entrada 224x224 (image_size fixo).

Também aceita DINOv2 (dinov2_vits14, dinov2_vitb14, ...), via torch.hub:
ver leaf_measures/models/dino.py.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

_HEAD_ATTRS = ("fc", "classifier", "heads", "head")


def build_backbone(
    name: str, pretrained: bool = True, in_channels: int = 3, extra_channels_init: str = "zeros",
    dino_input_size: int = 518,
) -> tuple[nn.Module, int]:
    """Retorna (backbone_sem_head, feat_dim)."""
    from leaf_measures.models.dino import build_dino, is_dino

    if is_dino(name):
        return build_dino(name, pretrained, in_channels, extra_channels_init, dino_input_size)
    weights = tvm.get_model_weights(name).DEFAULT if pretrained else None
    net = tvm.get_model(name, weights=weights)

    feat_dim = _strip_classifier(net, name)
    if in_channels != 3:
        _adapt_first_conv(net, in_channels, extra_channels_init)
    return net, feat_dim


def _strip_classifier(net: nn.Module, name: str) -> int:
    for attr in _HEAD_ATTRS:
        head = getattr(net, attr, None)
        if head is None or not isinstance(head, nn.Module):
            continue
        if isinstance(head, nn.Linear):
            setattr(net, attr, nn.Identity())
            return head.in_features
        if isinstance(head, nn.Sequential):
            # Troca só o último Linear (mantém LayerNorm/Flatten do ConvNeXt, p.ex.)
            for idx in range(len(head) - 1, -1, -1):
                if isinstance(head[idx], nn.Linear):
                    in_features = head[idx].in_features
                    head[idx] = nn.Identity()
                    return in_features
    raise ValueError(
        f"Não sei remover a camada de classificação de '{name}'. "
        f"Adicione o caso em leaf_measures/models/backbones.py::_strip_classifier."
    )


def _adapt_first_conv(net: nn.Module, in_channels: int, extra_init: str = "zeros"):
    if extra_init not in ("zeros", "mean"):
        raise ValueError(f"extra_channels_init deve ser 'zeros' ou 'mean', não '{extra_init}'")
    for parent_name, parent in net.named_modules():
        for child_name, child in parent.named_children():
            if isinstance(child, nn.Conv2d) and child.in_channels == 3:
                new = nn.Conv2d(
                    in_channels,
                    child.out_channels,
                    kernel_size=child.kernel_size,
                    stride=child.stride,
                    padding=child.padding,
                    dilation=child.dilation,
                    groups=child.groups,
                    bias=child.bias is not None,
                    padding_mode=child.padding_mode,
                )
                with torch.no_grad():
                    w = child.weight
                    new.weight[:, :3] = w
                    if in_channels > 3:
                        if extra_init == "mean":
                            new.weight[:, 3:] = w.mean(dim=1, keepdim=True)
                        else:
                            new.weight[:, 3:] = 0
                    if child.bias is not None:
                        new.bias.copy_(child.bias)
                setattr(parent, child_name, new)
                return
    raise ValueError("Nenhuma Conv2d com 3 canais de entrada encontrada para adaptar.")


# ------------------------------------------------------------------ mapa espacial (multi-tarefa)
def split_backbone(net: nn.Module):
    """
    Separa um backbone (já sem classificador) em:
      body(x) -> mapa de features espacial [B, C, h, w]   (último estágio, stride 32)
      tail(f) -> vetor [B, feat_dim], IGUAL ao que net(x) devolveria
    Assim o ramo de regressão continua idêntico ao Regressor e um 2º ramo
    (segmentação) pode usar o mapa espacial. Cobre as famílias ResNet/ResNeXt/
    Wide-ResNet e as que têm `features` + `avgpool` (EfficientNet, ConvNeXt,
    MobileNet, DenseNet não: ela tem ReLU fora de features).
    """
    if all(hasattr(net, a) for a in ("conv1", "bn1", "relu", "maxpool", "layer4", "avgpool")):
        def body(x):
            x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
            return net.layer4(net.layer3(net.layer2(net.layer1(x))))

        def tail(f):
            return net.fc(torch.flatten(net.avgpool(f), 1))
        return body, tail

    if hasattr(net, "features") and hasattr(net, "avgpool") and hasattr(net, "classifier") \
            and type(net).__name__ != "DenseNet":
        first = net.classifier[0] if isinstance(net.classifier, nn.Sequential) and len(net.classifier) else None
        keeps_4d = first is not None and "LayerNorm" in type(first).__name__   # ConvNeXt

        def body(x):
            return net.features(x)

        def tail(f):
            p = net.avgpool(f)
            return net.classifier(p if keeps_4d else torch.flatten(p, 1))
        return body, tail

    if type(net).__name__ == "DinoBackbone":
        raise ValueError("O modelo multi-tarefa (regressor_seg) ainda não suporta DINOv2; use model.name=regressor "
                         "(o erro vem de split_backbone).")
    raise ValueError(
        f"O modelo multi-tarefa ainda não sabe extrair o mapa espacial de '{type(net).__name__}'. "
        "Funciona com ResNet/ResNeXt/Wide-ResNet, EfficientNet, ConvNeXt e MobileNet. "
        "Adicione o caso em leaf_measures/models/backbones.py::split_backbone."
    )
