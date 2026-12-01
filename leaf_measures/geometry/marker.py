"""
Marcador fiducial do LSID-Beans: detecção automática (ArUco) e cantos pela máscara.

O dataset usa um dicionário ArUco PERSONALIZADO com um único marcador 3x3,
bits [[1,0,1],[1,0,0],[1,1,1]] e borda padrão de 1 bit, impresso com 5 x 5 cm
(artigo do dataset, seção 4.2). Os cantos devolvidos são os 4 cantos externos
da borda preta, ou seja, um quadrado de 5 cm no mundo real.

Precisa do OpenCV com o módulo aruco:  python -m pip install opencv-contrib-python
Funciona com a API nova (OpenCV >= 4.7, ArucoDetector) e com a antiga.
"""
from __future__ import annotations

import numpy as np

MARKER_BITS = np.array([[1, 0, 1], [1, 0, 0], [1, 1, 1]], dtype=np.uint8)
MARKER_SIDE_CM = 5.0
LEAF_ID, MARKER_ID = 1, 2


def _cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover
        raise ImportError("Precisa do OpenCV: python -m pip install opencv-contrib-python") from exc
    if not hasattr(cv2, "aruco"):
        raise ImportError("Seu OpenCV não tem o módulo aruco. Instale: python -m pip install opencv-contrib-python")
    return cv2


def lsid_dictionary():
    cv2 = _cv2()
    a = cv2.aruco
    if hasattr(a, "Dictionary") and hasattr(a.Dictionary, "getByteListFromBits"):  # OpenCV >= 4.7
        return a.Dictionary(a.Dictionary.getByteListFromBits(MARKER_BITS), 3, 0)
    d = a.custom_dictionary(0, 3)  # API antiga
    d.bytesList = a.Dictionary_getByteListFromBits(MARKER_BITS)
    return d


class MarkerDetector:
    """Detecta o marcador do LSID-Beans numa imagem RGB uint8 (H, W, 3)."""

    def __init__(self):
        cv2 = _cv2()
        a = cv2.aruco
        self._cv2 = cv2
        self.dictionary = lsid_dictionary()
        params = a.DetectorParameters() if hasattr(a, "DetectorParameters") else a.DetectorParameters_create()
        params.cornerRefinementMethod = getattr(a, "CORNER_REFINE_SUBPIX", 1)
        self.params = params
        self._detector = a.ArucoDetector(self.dictionary, params) if hasattr(a, "ArucoDetector") else None

    def detect(self, image_rgb: np.ndarray) -> np.ndarray | None:
        """Retorna os 4 cantos (4, 2) em pixels, ou None se o marcador não for encontrado."""
        gray = self._cv2.cvtColor(np.ascontiguousarray(image_rgb), self._cv2.COLOR_RGB2GRAY)
        if self._detector is not None:
            corners, ids, _ = self._detector.detectMarkers(gray)
        else:  # pragma: no cover - API antiga
            corners, ids, _ = self._cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.params)
        if ids is None or len(corners) == 0:
            return None
        # o dicionário só tem um marcador; se vier mais de um candidato, fica o maior
        quads = [c.reshape(4, 2).astype(np.float64) for c in corners]
        return max(quads, key=lambda q: abs(polygon_area(q)))


def polygon_area(points: np.ndarray) -> float:
    """Área com sinal (fórmula do laço / shoelace)."""
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def order_clockwise(quad: np.ndarray) -> np.ndarray:
    """Ordena 4 pontos em sentido horário (em coordenadas de imagem), começando pelo mais acima-à-esquerda."""
    c = quad.mean(axis=0)
    ang = np.arctan2(quad[:, 1] - c[1], quad[:, 0] - c[0])
    q = quad[np.argsort(ang)]
    start = np.argmin(q[:, 0] + q[:, 1])
    return np.roll(q, -start, axis=0)


def corners_from_mask(marker_mask: np.ndarray) -> np.ndarray | None:
    """
    Quadrilátero que melhor descreve a máscara do marcador (cantos 'anotados').
    Usado para separar o erro da detecção automática do erro da geometria.
    """
    cv2 = _cv2()
    m = (marker_mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    for eps in (0.01, 0.02, 0.03, 0.04, 0.06, 0.08):
        approx = cv2.approxPolyDP(cnt, eps * peri, True)
        if len(approx) == 4:
            return order_clockwise(approx.reshape(4, 2).astype(np.float64))
    box = cv2.boxPoints(cv2.minAreaRect(cnt))  # último recurso: retângulo mínimo
    return order_clockwise(box.astype(np.float64))


def quad_iou(quad: np.ndarray, mask: np.ndarray) -> float:
    """IoU entre o quadrilátero (preenchido) e uma máscara binária."""
    cv2 = _cv2()
    poly = np.zeros(mask.shape, np.uint8)
    cv2.fillPoly(poly, [np.round(quad).astype(np.int32)], 1)
    m = mask > 0
    inter = np.logical_and(poly > 0, m).sum()
    union = np.logical_or(poly > 0, m).sum()
    return float(inter / union) if union else 0.0
