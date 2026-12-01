"""
Medidas geométricas com correção de perspectiva (leaf_measures/geometry).
Cenas sintéticas: folha elíptica de tamanho CONHECIDO + marcador ArUco de 5 cm,
no mesmo plano, fotografados com uma perspectiva conhecida.
"""
import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
if not hasattr(cv2, "aruco"):
    pytest.skip("OpenCV sem aruco", allow_module_level=True)

from leaf_measures.geometry import (  # noqa: E402
    MarkerDetector,
    corners_from_mask,
    measure_homography,
    measure_naive,
    quad_iou,
)
from leaf_measures.geometry.marker import lsid_dictionary  # noqa: E402

PX_PER_CM = 40          # resolução do "plano" antes da perspectiva
A_CM, B_CM = 4.0, 2.6   # semieixos da folha (cm): comprimento 8, largura 5.2


def ellipse_truth():
    a, b = A_CM, B_CM
    h = ((a - b) / (a + b)) ** 2
    perim = math.pi * (a + b) * (1 + 3 * h / (10 + math.sqrt(4 - 3 * h)))  # Ramanujan
    return {"major": 2 * a, "minor": 2 * b, "area": math.pi * a * b, "perimeter": perim}


def plane_scene():
    """Plano 20 x 14 cm visto de cima: imagem, máscara da folha, máscara do marcador."""
    W, H = 20 * PX_PER_CM, 14 * PX_PER_CM
    img = np.full((H, W, 3), 225, np.uint8)
    leaf = np.zeros((H, W), np.uint8)
    cv2.ellipse(leaf, (7 * PX_PER_CM, 7 * PX_PER_CM), (int(A_CM * PX_PER_CM), int(B_CM * PX_PER_CM)), 25, 0, 360, 1, -1)
    img[leaf > 0] = (40, 140, 40)
    side = 5 * PX_PER_CM
    marker_img = cv2.aruco.generateImageMarker(lsid_dictionary(), 0, side, borderBits=1)
    x0, y0 = 13 * PX_PER_CM, 4 * PX_PER_CM
    img[y0:y0 + side, x0:x0 + side] = marker_img[..., None]
    marker = np.zeros((H, W), np.uint8)
    marker[y0:y0 + side, x0:x0 + side] = 1
    return img, leaf, marker


def photograph(img, leaf, marker, tilt: float, out=512):
    """Perspectiva: o lado direito do plano fica mais longe (encolhe) por `tilt`."""
    H, W = leaf.shape
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    k = tilt * H / 2
    dst = np.float32([[0, 0], [W, k], [W, H - k], [0, H]])
    s = out / W
    dst = dst * s
    M = cv2.getPerspectiveTransform(src, dst)
    size = (out, int(math.ceil(H * s)))
    warp = lambda a, interp: cv2.warpPerspective(a, M, size, flags=interp, borderValue=225 if a.ndim == 3 else 0)
    return warp(img, cv2.INTER_AREA), warp(leaf, cv2.INTER_NEAREST), warp(marker, cv2.INTER_NEAREST)


def rel_err(m, truth):
    return {k: abs(m[k] - truth[k]) / truth[k] for k in truth}


def test_detects_marker_and_matches_mask():
    img, leaf, marker = photograph(*plane_scene(), tilt=0.3)
    q = MarkerDetector().detect(img)
    assert q is not None
    assert quad_iou(q, marker) > 0.93
    mq = corners_from_mask(marker)
    assert quad_iou(mq, marker) > 0.95


def test_no_marker_returns_none():
    assert MarkerDetector().detect(np.full((128, 128, 3), 200, np.uint8)) is None


@pytest.mark.parametrize("tilt", [0.0, 0.3, 0.5])
def test_homography_recovers_true_size(tilt):
    img, leaf, marker = photograph(*plane_scene(), tilt=tilt)
    truth = ellipse_truth()
    for corners in (MarkerDetector().detect(img), corners_from_mask(marker)):
        err = rel_err(measure_homography(leaf, corners), truth)
        assert max(err.values()) < 0.03, err


def test_naive_is_hurt_by_perspective_homography_is_not():
    truth = ellipse_truth()
    img, leaf, marker = photograph(*plane_scene(), tilt=0.5)
    naive = rel_err(measure_naive(leaf, marker), truth)
    homog = rel_err(measure_homography(leaf, MarkerDetector().detect(img)), truth)
    assert naive["area"] > 0.08          # marcador longe da câmera, folha perto: escala errada
    assert homog["area"] < naive["area"] / 3


def test_naive_ok_without_perspective():
    truth = ellipse_truth()
    _, leaf, marker = photograph(*plane_scene(), tilt=0.0)
    assert max(rel_err(measure_naive(leaf, marker), truth).values()) < 0.03
