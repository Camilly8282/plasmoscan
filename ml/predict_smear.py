"""Analisa a FOTO DE UMA LÂMINA inteira: segmenta as hemácias, classifica cada uma
e estima a parasitemia (% de hemácias parasitadas).

  python predict_smear.py foto.jpg --model artifacts/android_assets/plasmoscan.tflite
  python predict_smear.py foto.jpg --model artifacts/plasmoscan.keras

Gera foto_resultado.jpg (caixas vermelhas = suspeitas) e imprime um resumo em JSON.

AVISO: ferramenta de APOIO à triagem para pesquisa/educação. Não substitui o exame
microscópico feito por profissional habilitado nem é um dispositivo médico registrado.
"""
import argparse
import json
import pathlib

import cv2
import numpy as np

from plasmoscan.config import IMG_SIZE
from plasmoscan.segment import segment_cells


class Classifier:
    def __init__(self, path):
        self.path = str(path)
        if self.path.endswith(".tflite"):
            import tensorflow as tf

            self.it = tf.lite.Interpreter(model_path=self.path)
            self.it.allocate_tensors()
            self.inp = self.it.get_input_details()[0]
            self.out = self.it.get_output_details()[0]
            self.keras = None
        else:
            import tensorflow as tf

            self.keras = tf.keras.models.load_model(self.path)

    @staticmethod
    def prep(crop_bgr):
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        s = IMG_SIZE / max(h, w)
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((IMG_SIZE, IMG_SIZE, 3), np.float32)  # padding preto, igual ao treino (resize_with_pad)
        y0, x0 = (IMG_SIZE - rgb.shape[0]) // 2, (IMG_SIZE - rgb.shape[1]) // 2
        canvas[y0:y0 + rgb.shape[0], x0:x0 + rgb.shape[1]] = rgb
        return canvas

    def __call__(self, crops):
        if not crops:
            return np.array([])
        x = np.stack([self.prep(c) for c in crops]).astype(np.float32)
        if self.keras is not None:
            return self.keras.predict(x, verbose=0).ravel()
        out = []
        for xi in x:
            self.it.set_tensor(self.inp["index"], xi[None])
            self.it.invoke()
            out.append(float(self.it.get_tensor(self.out["index"]).ravel()[0]))
        return np.array(out)


def analyze(img_bgr, clf, threshold=0.5):
    cells = segment_cells(img_bgr)
    probs = clf([c.crop for c in cells])
    flagged = probs >= threshold
    total, n_par = len(cells), int(flagged.sum())
    annotated = img_bgr.copy()
    for c, p, f in zip(cells, probs, flagged):
        x, y, w, h = c.bbox
        color = (40, 40, 230) if f else (80, 180, 80)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3 if f else 1)
        if f:
            cv2.putText(annotated, f"{p:.2f}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    summary = {
        "hemacias_analisadas": total,
        "suspeitas": n_par,
        "parasitemia_estimada_pct": round(100 * n_par / total, 2) if total else None,
        "limiar": threshold,
        "aviso": "Resultado de apoio à triagem. Confirmação obrigatória por microscopista.",
    }
    return summary, annotated


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--model", required=True)
    ap.add_argument("--threshold", type=float, default=None, help="padrão: valor de model_meta.json ou 0.5")
    a = ap.parse_args()

    t = a.threshold
    if t is None:
        meta = pathlib.Path(a.model).with_name("model_meta.json")
        t = json.loads(meta.read_text()).get("limiar", 0.5) if meta.exists() else 0.5

    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"Não consegui abrir {a.image}")
    summary, annotated = analyze(img, Classifier(a.model), t)
    out = pathlib.Path(a.image).with_name(pathlib.Path(a.image).stem + "_resultado.jpg")
    cv2.imwrite(str(out), annotated)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Imagem anotada: {out}")


if __name__ == "__main__":
    main()
