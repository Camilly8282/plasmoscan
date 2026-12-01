"""Testes de fumaça: garantem que o pipeline roda de ponta a ponta com dados sintéticos."""
import json
import pathlib
import subprocess
import sys

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plasmoscan.segment import segment_cells  # noqa: E402
from plasmoscan.synthetic import make_cells, make_smear  # noqa: E402


def test_synthetic_cells_shape():
    x, y = make_cells(10, seed=1)
    assert x.shape == (10, 96, 96, 3) and x.dtype == np.uint8
    assert set(np.unique(y)) <= {0, 1}


def test_patient_split_has_no_leak(tmp_path):
    from plasmoscan.data import _load_folder_by_patient, patient_id

    assert patient_id("C100P61ThinF_IMG_20150918_144104_cell_162.png") == "C100P61"
    x, y = make_cells(60, seed=2)
    for cls in ("Parasitized", "Uninfected"):
        (tmp_path / cls).mkdir()
    for i, (img, lab) in enumerate(zip(x, y)):
        pid = f"C{i % 12}P{i % 12}"
        cls = "Parasitized" if lab else "Uninfected"
        cv2.imwrite(str(tmp_path / cls / f"{pid}ThinF_IMG_x_cell_{i}.png"), img)
    tr, va, te = _load_folder_by_patient(str(tmp_path), 0.15, 0.15)
    n = sum(1 for _ in tr) + sum(1 for _ in va) + sum(1 for _ in te)
    assert n == 60


def test_segmentation_finds_most_cells():
    img, truth = make_smear(n_cells=50, n_parasitized=5, seed=3)
    cells = segment_cells(img)
    assert abs(len(cells) - len(truth)) <= 5, (len(cells), len(truth))


def test_train_export_predict(tmp_path):
    out = tmp_path / "art"
    run = lambda *args: subprocess.run([sys.executable, *args], cwd=ROOT, check=True, capture_output=True, text=True)
    run("train.py", "--source", "synthetic", "--arch", "small", "--epochs", "8", "--finetune-epochs", "0", "--batch", "32", "--out", str(out))
    assert (out / "plasmoscan.keras").exists()
    meta = json.loads((out / "model_meta.json").read_text())
    assert 0 < meta["limiar"] < 1
    m = json.loads((out / "metrics.json").read_text())["teste"]
    assert m["auc"] is not None and m["auc"] > 0.8, m  # o modelo precisa aprender algo nos dados sintéticos

    run("export_tflite.py", "--model", str(out / "plasmoscan.keras"), "--quant", "float16", "--out", str(out / "assets"))
    tfl = out / "assets" / "plasmoscan.tflite"
    assert tfl.exists() and tfl.stat().st_size > 10_000

    img, _ = make_smear(n_cells=30, n_parasitized=3, seed=5)
    p = tmp_path / "lamina.jpg"
    cv2.imwrite(str(p), img)
    r = run("predict_smear.py", str(p), "--model", str(tfl))
    assert "hemacias_analisadas" in r.stdout
    assert (tmp_path / "lamina_resultado.jpg").exists()
