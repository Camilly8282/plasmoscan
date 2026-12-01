"""Carregamento dos dados de treino.

Fontes suportadas:
  - "tfds": dataset "malaria" do TensorFlow Datasets (mesmas ~27 mil células do NIH). Prático, mas
    o TFDS não informa o paciente de cada célula, então a divisão é por célula e as métricas
    tendem a sair otimistas. Use para experimentar; para métricas sérias, use a pasta.
  - pasta (RECOMENDADO): diretório com subpastas por classe (ex.: cell_images/Parasitized e
    cell_images/Uninfected do download do NIH). Divide treino/val/teste POR PACIENTE.
  - "synthetic": dados falsos só para testar o código.
"""
import numpy as np
import tensorflow as tf

from .config import IMG_SIZE, SEED
from .synthetic import make_cells

AUTOTUNE = tf.data.AUTOTUNE


def _resize(img, label):
    img = tf.image.resize_with_pad(tf.cast(img, tf.float32), IMG_SIZE, IMG_SIZE)
    return img, tf.cast(label, tf.float32)


def _split(ds, n, val_frac, test_frac):
    ds = ds.shuffle(min(n, 30000), seed=SEED, reshuffle_each_iteration=False)
    n_test, n_val = int(n * test_frac), int(n * val_frac)
    return ds.skip(n_test + n_val), ds.skip(n_test).take(n_val), ds.take(n_test)


def patient_id(filename):
    """ID do paciente/lâmina no padrão de nomes do NIH.

    Ex.: "C100P61ThinF_IMG_20150918_144104_cell_162.png" -> "C100P61".
    Sem esse padrão, usa tudo antes do primeiro "_".
    """
    stem = filename.rsplit("/", 1)[-1]
    if "ThinF" in stem:
        return stem.split("ThinF")[0]
    return stem.split("_")[0]


def _load_folder_by_patient(source, val_frac, test_frac):
    """Pasta com subpastas por classe; a divisão treino/val/teste é feita POR PACIENTE,
    para que células da mesma pessoa não apareçam em dois conjuntos (evita métricas infladas)."""
    import pathlib

    root = pathlib.Path(source)
    items = []
    for sub in sorted(p for p in root.rglob("*") if p.is_dir()):
        y = 1 if "parasit" in sub.name.lower() else 0
        items += [(str(f), y) for f in sub.glob("*.png")]
    if not items:
        raise SystemExit(f"Nenhuma imagem .png encontrada em {root}")

    patients = sorted({patient_id(f) for f, _ in items})
    rng = np.random.default_rng(SEED)
    rng.shuffle(patients)
    n_test = max(1, int(len(patients) * test_frac))
    n_val = max(1, int(len(patients) * val_frac))
    test_p, val_p = set(patients[:n_test]), set(patients[n_test:n_test + n_val])

    def subset(which):
        sel = [(f, y) for f, y in items if (patient_id(f) in test_p if which == "test" else patient_id(f) in val_p if which == "val" else patient_id(f) not in test_p | val_p)]
        files, labels = zip(*sel) if sel else ([], [])
        ds = tf.data.Dataset.from_tensor_slices((list(files), np.array(labels, dtype=np.int32)))
        ds = ds.map(lambda path, lab: (tf.io.decode_png(tf.io.read_file(path), channels=3), lab), num_parallel_calls=AUTOTUNE)
        return ds.map(_resize, num_parallel_calls=AUTOTUNE), len(sel)

    (train, nt), (val, nv), (test, ns) = subset("train"), subset("val"), subset("test")
    print(f"Pacientes: {len(patients)} | células -> treino {nt}, validação {nv}, teste {ns} (divisão por paciente)")
    return train, val, test


def load(source, val_frac=0.15, test_frac=0.15, synthetic_n=1000):
    """Retorna (train, val, test) como tf.data.Dataset de pares (imagem 0-255, rótulo)."""
    if source == "synthetic":
        x, y = make_cells(synthetic_n, seed=SEED)
        ds = tf.data.Dataset.from_tensor_slices((x, y))
        n = synthetic_n
    elif source == "tfds":
        import tensorflow_datasets as tfds

        ds, info = tfds.load("malaria", split="train", as_supervised=True, with_info=True)
        n = info.splits["train"].num_examples
        # No TFDS: 0 = parasitized, 1 = uninfected -> invertemos para 1 = parasitada
        ds = ds.map(lambda img, lab: (img, 1 - lab), num_parallel_calls=AUTOTUNE)
    else:
        return _load_folder_by_patient(source, val_frac, test_frac)

    ds = ds.map(_resize, num_parallel_calls=AUTOTUNE)
    return _split(ds, n, val_frac, test_frac)
