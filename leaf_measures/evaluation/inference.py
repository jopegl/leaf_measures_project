"""Inferência compartilhada entre a validação (treino) e a avaliação no teste."""
from __future__ import annotations

import torch

from leaf_measures.data.normalization import MEASURE_ORDER, build_target_tensor, denormalize_columns

# TTA (test-time augmentation): a mesma entrada passa pela rede em várias versões
# geométricas e a predição é a MÉDIA. Só transformações que a rede já viu no treino
# (o aumento "dihedral": rotações de 90° e flips) e que não mudam a medida real.
# Cada item: (k rotações de 90°, flip horizontal)
TTA_MODES = {
    "none": [(0, False)],
    "flips": [(0, False), (0, True), (2, False), (2, True)],           # 4 versões
    "dihedral": [(k, f) for k in range(4) for f in (False, True)],    # 8 versões
}


def tta_views(x: torch.Tensor, mode: str):
    """x: (N, C, H, W). Gera as versões transformadas (imagem e máscaras juntas, pois são canais)."""
    if mode not in TTA_MODES:
        raise ValueError(f"TTA desconhecido: '{mode}'. Opções: {list(TTA_MODES)}")
    for k, flip in TTA_MODES[mode]:
        v = torch.rot90(x, k, dims=[2, 3]) if k else x
        yield torch.flip(v, dims=[3]) if flip else v


@torch.no_grad()
def run_inference(model, loader, input_builder, device, loss_fn=None, amp: bool = False, tta: str = "none") -> dict:
    """
    Retorna:
      preds / targets : {medida: tensor 1D desnormalizado (cpu)}
      names           : ['<pasta_folha>/<imagem>', ...]
      loss            : loss média por batch (se loss_fn for dado), senão None
      loss_parts      : {medida: loss média daquela componente} (idem)
    tta: 'none' | 'flips' (4x) | 'dihedral' (8x) — média das predições (normalizadas) das versões.
    """
    model.eval()
    preds = {n: [] for n in MEASURE_ORDER}
    targets = {n: [] for n in MEASURE_ORDER}
    names = []
    total_loss, n_batches = 0.0, 0
    total_parts = None

    for batch in loader:
        x = input_builder(batch, device)
        target = build_target_tensor(batch, device)
        outs = []
        for v in tta_views(x, tta):
            with torch.autocast(device_type=device.type, enabled=amp):
                outs.append(model(v).float())
        out = torch.stack(outs).mean(dim=0)
        if loss_fn is not None:
            loss, parts = loss_fn(out, target)
            total_loss += loss.item()
            total_parts = parts.cpu() if total_parts is None else total_parts + parts.cpu()
        n_batches += 1

        out_d = denormalize_columns(out.cpu())
        tgt_d = denormalize_columns(target.cpu())
        for n in MEASURE_ORDER:
            preds[n].append(out_d[n])
            targets[n].append(tgt_d[n])
        names.extend(f"{leaf}/{img}" for leaf, img in zip(batch["leaf_number"], batch["image_name"]))

    return {
        "preds": {n: torch.cat(v) for n, v in preds.items()},
        "targets": {n: torch.cat(v) for n, v in targets.items()},
        "names": names,
        "loss": (total_loss / max(n_batches, 1)) if loss_fn is not None else None,
        "loss_parts": ({m: float(v) / max(n_batches, 1) for m, v in zip(MEASURE_ORDER, total_parts.tolist())}
                       if total_parts is not None else None),
    }
