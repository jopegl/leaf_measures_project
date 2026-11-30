"""
Aumento de dados (só no treino). Regra do projeto: NENHUMA transformação pode
mudar a medida real da folha em relação ao marcador. Por isso há só:

  geométricas (aplicadas à imagem E às máscaras, folha e marcador juntos):
    dihedral  rotações de 90° + flips (o que o baseline sempre usou)
    scale     redimensiona a foto inteira por um fator em [min, max]
    rotate    rotação por um ângulo qualquer em [-max_deg, +max_deg]
  fotométricas (só na imagem; não mexem em geometria):
    color     brilho, contraste, saturação e matiz
    blur      desfoque gaussiano leve (foco)
    noise     ruído gaussiano leve (sensor)

Ficam de fora de propósito: perspectiva, cisalhamento e esticar um eixo só
(mudam a forma da folha de um jeito que o marcador não acompanha), e
cutout/random erasing (pode apagar o marcador ou parte da folha).

Configuração em data.aug (cada bloco tem `prob`; prob 0 = desligado):

    data:
      augment: true
      aug:
        dihedral: true
        scale:  {prob: 0.5, range: [0.85, 1.0]}
        rotate: {prob: 0.5, max_deg: 15}
        color:  {prob: 0.8, brightness: 0.2, contrast: 0.2, saturation: 0.2, hue: 0.02}
        blur:   {prob: 0.2, max_sigma: 1.0}
        noise:  {prob: 0.2, std: 0.02}

Legado: data.scale_range: [a, b] = scale com prob 1.0 (comportamento do
experimento resnet50_rgb_escala, mantido para reprodutibilidade).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode

DEFAULTS = {
    "dihedral": True,
    "scale": {"prob": 0.0, "range": [0.85, 1.0]},
    "rotate": {"prob": 0.0, "max_deg": 15.0},
    "color": {"prob": 0.0, "brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.02},
    "blur": {"prob": 0.0, "max_sigma": 1.0},
    "noise": {"prob": 0.0, "std": 0.02},
}


# ------------------------------------------------------------------ configuração
def _merged(aug: dict | None) -> dict:
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in (aug or {}).items():
        if k not in out:
            raise ValueError(f"data.aug.{k} desconhecido. Opções: {list(DEFAULTS)}")
        if isinstance(out[k], dict):
            if not isinstance(v, dict):
                raise ValueError(f"data.aug.{k} deve ser um bloco, ex.: {k}: {{prob: 0.5}}")
            unknown = set(v) - set(out[k])
            if unknown:
                raise ValueError(f"data.aug.{k}: chaves desconhecidas {sorted(unknown)}; válidas: {list(out[k])}")
            out[k].update(v)
        else:
            out[k] = v
    for k, v in out.items():
        if isinstance(v, dict) and not 0.0 <= float(v["prob"]) <= 1.0:
            raise ValueError(f"data.aug.{k}.prob deve estar entre 0 e 1")
    _check_scale_range(out["scale"]["range"])
    return out


def _check_scale_range(scale_range):
    if scale_range is None:
        return None
    lo, hi = (float(v) for v in scale_range)
    if not 0 < lo <= hi:
        raise ValueError(f"faixa de escala deve ser [min, max] com 0 < min <= max, recebi {scale_range}")
    return lo, hi


class Augmenter:
    def __init__(self, aug: dict | None = None, scale_range=None):
        cfg = _merged(aug)
        if scale_range is not None:  # legado: data.scale_range
            if aug and float((aug.get("scale") or {}).get("prob", 0)) > 0:
                raise ValueError("Use data.scale_range (legado) OU data.aug.scale, não os dois.")
            cfg["scale"] = {"prob": 1.0, "range": list(_check_scale_range(scale_range))}
        self.cfg = cfg

    @classmethod
    def from_config(cls, data_cfg) -> "Augmenter":
        aug = data_cfg.get("aug")
        return cls(aug.to_dict() if hasattr(aug, "to_dict") else aug, data_cfg.get("scale_range"))

    def describe(self) -> str:
        parts = ["dihedral"] if self.cfg["dihedral"] else []
        parts += [f"{k}(p={self.cfg[k]['prob']:g})" for k in ("scale", "rotate", "color", "blur", "noise")
                  if self.cfg[k]["prob"] > 0]
        return ", ".join(parts) or "nenhum"

    @staticmethod
    def _hit(p: float) -> bool:
        return p > 0 and np.random.rand() < p

    def __call__(self, image: torch.Tensor, masks: torch.Tensor | None):
        c = self.cfg
        if self._hit(c["scale"]["prob"]):
            image, masks = random_rescale(image, masks, *c["scale"]["range"])
        if self._hit(c["rotate"]["prob"]):
            image, masks = random_rotate(image, masks, float(c["rotate"]["max_deg"]))
        if c["dihedral"]:
            image, masks = random_dihedral(image, masks)
        if self._hit(c["color"]["prob"]):
            image = color_jitter(image, **{k: float(v) for k, v in c["color"].items() if k != "prob"})
        if self._hit(c["blur"]["prob"]):
            image = random_blur(image, float(c["blur"]["max_sigma"]))
        if self._hit(c["noise"]["prob"]):
            image = (image + torch.randn_like(image) * float(c["noise"]["std"])).clamp(0, 1)
        return image, masks


# ------------------------------------------------------------------ transformações
def _border_color(image: torch.Tensor) -> torch.Tensor:
    """Mediana dos pixels da borda, por canal: um fundo plausível para preencher."""
    border = torch.cat([image[:, 0, :], image[:, -1, :], image[:, :, 0], image[:, :, -1]], dim=1)
    return border.median(dim=1).values


def random_dihedral(image: torch.Tensor, masks: torch.Tensor | None):
    """Rotação de 90°·k + flips horizontal/vertical, aplicados igualmente à imagem e às máscaras."""
    k = int(np.random.choice([0, 1, 2, 3]))
    flip_h = np.random.rand() < 0.5
    flip_v = np.random.rand() < 0.5

    def tf(t):
        if t is None:
            return None
        if k > 0:
            t = torch.rot90(t, k, dims=[1, 2])
        if flip_h:
            t = torch.flip(t, dims=[2])
        if flip_v:
            t = torch.flip(t, dims=[1])
        return t

    return tf(image), tf(masks)


def random_rescale(image: torch.Tensor, masks: torch.Tensor | None, lo: float, hi: float):
    """
    Redimensiona a FOTO INTEIRA por s em [lo, hi], sem mudar as medidas-alvo (o
    marcador encolhe/cresce junto). s < 1: cola numa posição aleatória sobre a cor
    da borda. s > 1: recorta numa posição aleatória (pode cortar objetos na borda).
    """
    s = float(np.random.uniform(lo, hi))
    if abs(s - 1.0) < 1e-3:
        return image, masks
    _, h, w = image.shape
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    img = TF.resize(image, [nh, nw], interpolation=InterpolationMode.BILINEAR, antialias=True).clamp(0, 1)
    msk = TF.resize(masks, [nh, nw], interpolation=InterpolationMode.NEAREST) if masks is not None else None

    if s < 1.0:
        top, left = np.random.randint(0, h - nh + 1), np.random.randint(0, w - nw + 1)
        out = _border_color(image).view(-1, 1, 1).expand(-1, h, w).clone()
        out[:, top:top + nh, left:left + nw] = img
        if msk is not None:
            out_m = torch.zeros_like(masks)
            out_m[:, top:top + nh, left:left + nw] = msk
            msk = out_m
        return out, msk

    top, left = np.random.randint(0, nh - h + 1), np.random.randint(0, nw - w + 1)
    img = img[:, top:top + h, left:left + w]
    if msk is not None:
        msk = msk[:, top:top + h, left:left + w]
    return img, msk


def random_rotate(image: torch.Tensor, masks: torch.Tensor | None, max_deg: float):
    """Rotação por ângulo qualquer; cantos preenchidos com a cor da borda (máscaras com 0)."""
    angle = float(np.random.uniform(-max_deg, max_deg))
    fill = [float(v) for v in _border_color(image)]
    img = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR, fill=fill).clamp(0, 1)
    msk = TF.rotate(masks, angle, interpolation=InterpolationMode.NEAREST, fill=[0.0] * masks.shape[0]) \
        if masks is not None else None
    return img, msk


def color_jitter(image: torch.Tensor, brightness=0.0, contrast=0.0, saturation=0.0, hue=0.0):
    """Fatores sorteados em [1-x, 1+x] (matiz em [-hue, +hue]), em ordem aleatória."""
    ops = []
    if brightness > 0:
        f = np.random.uniform(1 - brightness, 1 + brightness)
        ops.append(lambda t: TF.adjust_brightness(t, f))
    if contrast > 0:
        g = np.random.uniform(1 - contrast, 1 + contrast)
        ops.append(lambda t: TF.adjust_contrast(t, g))
    if saturation > 0:
        q = np.random.uniform(1 - saturation, 1 + saturation)
        ops.append(lambda t: TF.adjust_saturation(t, q))
    if hue > 0:
        hv = np.random.uniform(-hue, hue)
        ops.append(lambda t: TF.adjust_hue(t, hv))
    for i in np.random.permutation(len(ops)):
        image = ops[i](image)
    return image.clamp(0, 1)


def random_blur(image: torch.Tensor, max_sigma: float):
    sigma = float(np.random.uniform(0.1, max_sigma))
    k = 2 * math.ceil(3 * sigma) + 1
    return TF.gaussian_blur(image, [k, k], [sigma, sigma])
