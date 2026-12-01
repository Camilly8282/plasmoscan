"""Dados sintéticos para testar o pipeline SEM o dataset real.

Os modelos treinados com isto NÃO servem para nada além de testes de software.
"""
import numpy as np
import cv2

from .config import IMG_SIZE


def _cell(rng, size, parasitized):
    img = np.full((size, size, 3), (235, 225, 230), np.uint8)  # fundo claro (BGR)
    c = size // 2
    r = int(size * rng.uniform(0.32, 0.42))
    color = tuple(int(v) for v in rng.integers([150, 120, 200], [190, 160, 235]))  # hemácia rosada
    cv2.circle(img, (c, c), r, color, -1)
    cv2.circle(img, (c, c), int(r * 0.45), tuple(min(255, v + 25) for v in color), -1)  # palidez central
    if parasitized:
        for _ in range(rng.integers(1, 3)):
            ang = rng.uniform(0, 2 * np.pi)
            d = rng.uniform(0, r * 0.6)
            p = (int(c + d * np.cos(ang)), int(c + d * np.sin(ang)))
            cv2.circle(img, p, max(2, size // 16), (120, 40, 90), 2)  # "anel" roxo
            cv2.circle(img, p, max(1, size // 40), (90, 20, 70), -1)
    noise = rng.normal(0, 6, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def make_cells(n, seed=0, size=IMG_SIZE):
    """Retorna (imagens RGB uint8 [n,size,size,3], rótulos [n])."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    imgs = np.stack([cv2.cvtColor(_cell(rng, size, bool(y)), cv2.COLOR_BGR2RGB) for y in labels])
    return imgs, labels.astype(np.int32)


def make_smear(n_cells=60, n_parasitized=6, seed=0, shape=(900, 1200)):
    """Gera uma 'lâmina' sintética (BGR) e a lista de centros/rótulos verdadeiros."""
    rng = np.random.default_rng(seed)
    h, w = shape
    img = np.full((h, w, 3), (238, 232, 236), np.uint8)
    placed = []
    r = 34
    tries = 0
    while len(placed) < n_cells and tries < 20000:
        tries += 1
        x, y = int(rng.uniform(r + 5, w - r - 5)), int(rng.uniform(r + 5, h - r - 5))
        if all((x - px) ** 2 + (y - py) ** 2 > (2 * r + 6) ** 2 for px, py, _ in placed):
            placed.append((x, y, len(placed) < n_parasitized))
    for x, y, par in placed:
        cell = _cell(rng, 2 * r + 10, par)
        mask = np.zeros(cell.shape[:2], np.uint8)
        cv2.circle(mask, (r + 5, r + 5), r, 255, -1)
        roi = img[y - r - 5:y + r + 5, x - r - 5:x + r + 5]
        roi[mask > 0] = cell[mask > 0]
    noise = rng.normal(0, 4, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8), placed
