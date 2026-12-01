"""Segmentação de hemácias numa foto de lâmina (esfregaço fino corado por Giemsa).

Passos: canal verde -> CLAHE -> desfoque -> Otsu -> morfologia -> watershed
(para separar células encostadas) -> recortes quadrados de cada célula.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Cell:
    bbox: tuple  # (x, y, w, h) na imagem original
    crop: np.ndarray  # recorte BGR quadrado


def _foreground_mask(gray):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(gray)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    # Em microscopia de campo claro as células são mais escuras que o fundo.
    _, mask = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    # Preenche buracos (palidez central da hemácia)
    filled = mask.copy()
    h, w = mask.shape
    flood = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(filled, flood, (0, 0), 255)
    return mask | cv2.bitwise_not(filled)


def segment_cells(img_bgr, max_side=1600, min_area_ratio=0.35, max_area_ratio=2.8, margin=0.15):
    """Retorna a lista de células encontradas na imagem."""
    h0, w0 = img_bgr.shape[:2]
    scale = min(1.0, max_side / max(h0, w0))
    img = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img_bgr

    gray = img[:, :, 1]  # canal verde tem o melhor contraste para Giemsa
    mask = _foreground_mask(gray)

    # Watershed para separar hemácias encostadas
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.5 * dist.max() if dist.max() > 0 else 1, 255, 0)
    sure_fg = sure_fg.astype(np.uint8)
    sure_bg = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=3)
    unknown = cv2.subtract(sure_bg, sure_fg)
    n, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(img.copy(), markers)

    regions = []
    for label in range(2, n + 1):
        ys, xs = np.where(markers == label)
        if len(xs) == 0:
            continue
        regions.append((xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs)))
    if not regions:
        return []

    median_area = float(np.median([r[4] for r in regions]))
    cells = []
    for x, y, w, h, area in regions:
        if not (min_area_ratio * median_area <= area <= max_area_ratio * median_area):
            continue  # descarta sujeira, plaquetas e aglomerados grandes demais
        side = int(max(w, h) * (1 + 2 * margin))
        cx, cy = x + w // 2, y + h // 2
        x0, y0 = max(0, cx - side // 2), max(0, cy - side // 2)
        x1, y1 = min(img.shape[1], x0 + side), min(img.shape[0], y0 + side)
        crop = img[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        bbox = tuple(int(round(v / scale)) for v in (x0, y0, x1 - x0, y1 - y0))
        cells.append(Cell(bbox=bbox, crop=crop))
    return cells
