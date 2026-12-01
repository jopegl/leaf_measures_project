"""
Medidas geométricas clássicas (máscara + marcador), sem rede neural: servem de
referência para o artigo e de base para a normalização de perspectiva.
Precisa do OpenCV com aruco: python -m pip install opencv-contrib-python
"""
from leaf_measures.geometry.marker import (  # noqa: F401
    MARKER_SIDE_CM,
    MarkerDetector,
    corners_from_mask,
    quad_iou,
)
from leaf_measures.geometry.measure import (  # noqa: F401
    MEASURES,
    RAW_KEYS,
    apply_homography,
    assign_length_width,
    homography_to_plane,
    measure_homography,
    measure_naive,
    shape_measures,
)
