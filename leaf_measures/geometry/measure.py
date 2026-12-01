"""
Medidas geométricas da folha a partir da máscara e do marcador, SEM rede neural.

Duas versões:

  ingênua      escala única pela razão de pixels (folha / marcador), como se a
               foto fosse tirada exatamente de cima. Ignora a perspectiva.
  homografia   usa os 4 cantos do marcador para calcular a transformação de
               perspectiva imagem -> plano do marcador (em cm) e mede a folha
               NESSE plano. Supõe a folha aproximadamente no plano do marcador,
               como o protocolo de captura do dataset pede (seção 4.2).

Definições (aproximando o que foi medido à mão no papel):
  área       área do contorno externo (furos internos ignorados, como no dataset)
  perímetro  comprimento do contorno externo, suavizado
  comprimento / largura  extensão da folha ao longo do eixo principal (PCA) e
             perpendicular a ele
"""
from __future__ import annotations

import numpy as np

from leaf_measures.geometry.marker import MARKER_SIDE_CM, _cv2, polygon_area

MEASURES = ("length", "width", "perimeter", "area")
RAW_KEYS = ("major", "minor", "perimeter", "area")


def leaf_contour(leaf_mask: np.ndarray, smooth_px: float = 1.0) -> np.ndarray | None:
    """Contorno externo da maior região da folha, (N, 2) em pixels, suavizado (Douglas-Peucker)."""
    cv2 = _cv2()
    m = (leaf_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    if smooth_px > 0:
        cnt = cv2.approxPolyDP(cnt, smooth_px, True)
    pts = cnt.reshape(-1, 2).astype(np.float64)
    return pts if len(pts) >= 3 else None


def homography_to_plane(corners_px: np.ndarray, side_cm: float = MARKER_SIDE_CM) -> np.ndarray:
    """H (3x3) que leva pixels da imagem para cm no plano do marcador."""
    cv2 = _cv2()
    dst = np.array([[0, 0], [side_cm, 0], [side_cm, side_cm], [0, side_cm]], dtype=np.float32)
    return cv2.getPerspectiveTransform(corners_px.astype(np.float32), dst).astype(np.float64)


def apply_homography(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.c_[pts, np.ones(len(pts))] @ H.T
    return p[:, :2] / p[:, 2:3]


def shape_measures(poly: np.ndarray) -> dict:
    """Medidas de um polígono fechado (N, 2) já em cm."""
    closed = np.vstack([poly, poly[:1]])
    perimeter = float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())
    area = abs(polygon_area(poly))
    centered = poly - poly.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt.T
    ext = proj.max(axis=0) - proj.min(axis=0)
    # eixo maior / menor; qual deles é o "comprimento" anotado no dataset é decidido em
    # assign_length_width (no LSID-Beans a largura anotada costuma ser MAIOR que o comprimento)
    return {"major": float(ext[0]), "minor": float(ext[1]), "perimeter": perimeter, "area": float(area)}


def assign_length_width(m: dict | None, length_is_major: bool) -> dict | None:
    if m is None:
        return None
    out = dict(m)
    out["length"], out["width"] = (m["major"], m["minor"]) if length_is_major else (m["minor"], m["major"])
    return out


def measure_homography(leaf_mask: np.ndarray, corners_px: np.ndarray) -> dict | None:
    poly = leaf_contour(leaf_mask)
    if poly is None or corners_px is None:
        return None
    return shape_measures(apply_homography(homography_to_plane(corners_px), poly))


def measure_naive(leaf_mask: np.ndarray, marker_mask: np.ndarray, marker_area_cm2: float = MARKER_SIDE_CM ** 2):
    """Escala única: cm por pixel = sqrt(área real do marcador / pixels do marcador)."""
    poly = leaf_contour(leaf_mask)
    marker_px = float((marker_mask > 0).sum())
    if poly is None or marker_px == 0:
        return None
    cm_per_px = np.sqrt(marker_area_cm2 / marker_px)
    m = shape_measures(poly * cm_per_px)
    # área pela contagem de pixels (o método ingênuo clássico), não pelo polígono suavizado
    m["area"] = float((leaf_mask > 0).sum()) / marker_px * marker_area_cm2
    return m
