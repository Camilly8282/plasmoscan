"""Modelo: MobileNetV2 (transfer learning) — leve o bastante para rodar offline no celular.

A entrada é RGB float32 com valores 0–255, tamanho IMG_SIZE x IMG_SIZE.
A normalização fica DENTRO do modelo, então o app só precisa redimensionar e enviar os pixels.
"""
import tensorflow as tf

from .config import IMG_SIZE


def augmenter():
    """Aumento de dados: rotação/espelho (células não têm 'lado') e variação de cor (coloração varia entre lâminas)."""
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal_and_vertical"),
            tf.keras.layers.RandomRotation(0.5, fill_mode="reflect"),
            tf.keras.layers.RandomZoom(0.1, fill_mode="reflect"),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255)),
            tf.keras.layers.RandomContrast(0.2),
        ],
        name="augment",
    )


def build_small(dropout=0.3):
    """CNN pequena (~100 mil parâmetros): para testes e celulares mais fracos."""
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3), name="cell_rgb_0_255")
    x = tf.keras.layers.Rescaling(1 / 255.0, name="normalize")(inputs)
    for f in (16, 32, 64, 96):
        for _ in range(2):
            x = tf.keras.layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = tf.keras.layers.BatchNormalization(momentum=0.9)(x)
            x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="p_parasitada")(x)
    return tf.keras.Model(inputs, outputs, name="plasmoscan_small"), None


def build_model(weights="imagenet", dropout=0.3, arch="mobilenetv2"):
    if arch == "small":
        return build_small(dropout)
    inputs = tf.keras.Input((IMG_SIZE, IMG_SIZE, 3), name="cell_rgb_0_255")
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1, name="normalize")(inputs)
    base = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3), include_top=False, weights=weights, alpha=1.0
    )
    base.trainable = False  # fase 1: só a 'cabeça' aprende; a fase 2 descongela as últimas camadas
    # BatchNorm da base fica em modo inferência, inclusive no ajuste fino (receita padrão do Keras)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(dropout)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="p_parasitada")(x)
    return tf.keras.Model(inputs, outputs, name="plasmoscan"), base


def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="acuracia"),
            tf.keras.metrics.Recall(name="sensibilidade"),
            tf.keras.metrics.Precision(name="precisao"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
