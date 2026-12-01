"""Treina o classificador de células (parasitada x não infectada).

Exemplos:
  python train.py --source tfds                      # dataset público (recomendado; rode no Colab com GPU)
  python train.py --source ./cell_images             # pasta baixada do NIH
  python train.py --source synthetic --arch small --epochs 8   # só para testar o código

Saídas em ./artifacts: modelo .keras, métricas, matriz de confusão e o limiar escolhido.
"""
import argparse
import json
import pathlib

import numpy as np
import tensorflow as tf
from sklearn.metrics import confusion_matrix, roc_auc_score

from plasmoscan.config import CLASSES, IMG_SIZE, SEED, TARGET_SENSITIVITY
from plasmoscan.data import AUTOTUNE, load
from plasmoscan.model import augmenter, build_model, compile_model


def pick_threshold(y_true, p, target):
    """Maior limiar que ainda atinge a sensibilidade-alvo na validação."""
    best = 0.5
    for t in np.linspace(0.05, 0.95, 91):
        pred = p >= t
        tp = np.sum(pred & (y_true == 1))
        fn = np.sum(~pred & (y_true == 1))
        sens = tp / max(tp + fn, 1)
        if sens >= target:
            best = float(t)
    return best


def predict(model, ds):
    ys, ps = [], []
    for x, y in ds:
        ps.append(model.predict(x, verbose=0).ravel())
        ys.append(y.numpy())
    return np.concatenate(ys).astype(int), np.concatenate(ps)


def report(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "limiar": round(t, 3),
        "acuracia": round((tp + tn) / max(len(y), 1), 4),
        "sensibilidade": round(tp / max(tp + fn, 1), 4),
        "especificidade": round(tn / max(tn + fp, 1), 4),
        "precisao": round(tp / max(tp + fp, 1), 4),
        "auc": round(float(roc_auc_score(y, p)), 4) if len(set(y)) > 1 else None,
        "matriz_confusao": {"VN": int(tn), "FP": int(fp), "FN": int(fn), "VP": int(tp)},
        "n": int(len(y)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="tfds", help='"tfds", "synthetic" ou caminho de uma pasta')
    ap.add_argument("--epochs", type=int, default=8, help="épocas com a base congelada")
    ap.add_argument("--finetune-epochs", type=int, default=6, help="épocas de ajuste fino")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--weights", default="imagenet", help='"imagenet" ou "none"')
    ap.add_argument("--arch", default="mobilenetv2", choices=["mobilenetv2", "small"], help='"small" = CNN leve (testes / celulares fracos)')
    ap.add_argument("--out", default="artifacts")
    a = ap.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    train, val, test = load(a.source)
    aug = augmenter()
    train = (
        train.shuffle(4096, seed=SEED)
        .batch(a.batch)
        .map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=AUTOTUNE)
        .prefetch(AUTOTUNE)
    )
    val = val.batch(a.batch).prefetch(AUTOTUNE)
    test = test.batch(a.batch).prefetch(AUTOTUNE)

    model, base = build_model(weights=None if a.weights == "none" else a.weights, arch=a.arch)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(str(out / "plasmoscan.keras"), monitor="val_auc", mode="max", save_best_only=True),
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=5, restore_best_weights=True),
    ]

    print("\n== Fase 1: treinando só a 'cabeça' (base congelada) ==")
    compile_model(model, 1e-3)
    h1 = model.fit(train, validation_data=val, epochs=a.epochs, callbacks=callbacks)

    if a.finetune_epochs > 0 and base is not None and a.weights != "none":
        print("\n== Fase 2: ajuste fino das últimas camadas ==")
        base.trainable = True
        for layer in base.layers[:-40]:
            layer.trainable = False
        compile_model(model, 1e-5)
        model.fit(train, validation_data=val, epochs=a.finetune_epochs, callbacks=callbacks)

    model = tf.keras.models.load_model(out / "plasmoscan.keras")

    yv, pv = predict(model, val)
    t = pick_threshold(yv, pv, TARGET_SENSITIVITY)
    yt, pt = predict(model, test)
    metrics = {"validacao": report(yv, pv, t), "teste": report(yt, pt, t)}

    meta = {"img_size": IMG_SIZE, "classes": CLASSES, "limiar": t, "entrada": "RGB float32 0-255", "fonte": a.source, "arquitetura": a.arch}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    (out / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("\n== Resultado no conjunto de TESTE ==")
    print(json.dumps(metrics["teste"], indent=2, ensure_ascii=False))
    if a.source == "synthetic":
        print("\n(Dados sintéticos: estas métricas só confirmam que o código roda.)")


if __name__ == "__main__":
    main()
