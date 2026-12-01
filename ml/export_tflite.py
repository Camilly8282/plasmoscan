"""Converte o modelo treinado para TensorFlow Lite (para o app Android offline).

  python export_tflite.py --model artifacts/plasmoscan.keras --quant float16
  python export_tflite.py --model artifacts/plasmoscan.keras --quant int8 --source tfds

Gera: plasmoscan.tflite, labels.txt e model_meta.json prontos para copiar em
android/app/src/main/assets/
"""
import argparse
import json
import pathlib
import shutil

import tensorflow as tf

from plasmoscan.config import CLASSES
from plasmoscan.data import load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="artifacts/plasmoscan.keras")
    ap.add_argument("--quant", choices=["none", "float16", "int8"], default="float16")
    ap.add_argument("--source", default="tfds", help="dados para calibrar a quantização int8")
    ap.add_argument("--out", default="artifacts/android_assets")
    a = ap.parse_args()

    model = tf.keras.models.load_model(a.model)
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    if a.quant == "float16":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.target_spec.supported_types = [tf.float16]
    elif a.quant == "int8":
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        train, _, _ = load(a.source)

        def rep():
            for x, _ in train.take(300):
                yield [tf.expand_dims(x, 0)]

        conv.representative_dataset = rep  # entrada/saída continuam float32 (mais simples no app)

    tfl = conv.convert()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "plasmoscan.tflite").write_bytes(tfl)
    (out / "labels.txt").write_text("\n".join(CLASSES) + "\n")
    meta_src = pathlib.Path(a.model).with_name("model_meta.json")
    if meta_src.exists():
        shutil.copy(meta_src, out / "model_meta.json")
    else:
        (out / "model_meta.json").write_text(json.dumps({"limiar": 0.5}, indent=2))
    print(f"OK: {out/'plasmoscan.tflite'} ({len(tfl)/1024:.0f} KB)")
    print("Copie os 3 arquivos para android/app/src/main/assets/")


if __name__ == "__main__":
    main()
