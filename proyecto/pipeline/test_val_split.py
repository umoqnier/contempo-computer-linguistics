#!/usr/bin/env python3
"""Casos de prueba de la DIVISIÓN train/dev de 03_train_lora.py (--val-frac).

Sin pytest: asserts + resumen, salida 0 = todo verde (estilo test_leak.py).

Qué se fija aquí y por qué importa: la división se hace por TEXTO FUENTE porque
dividir por ejemplo deja los hermanos del mismo texto en los dos lados y la curva
de validación miente (medido sobre el set pinneado: el 95 % de los ejemplos de dev
tenían su texto en train). Ese es el bug que estos casos convierten en fallo
ruidoso en vez de en una curva optimista y silenciosa:

  1. Sin fuga: ningún texto fuente aparece en train y en dev a la vez. Es LA
     propiedad. En el set juguete (texto y target inyectivos por texto) se exige
     además la forma observable: ni la entrada ni el target de un ejemplo de dev
     aparecen en train.
  2. Partición: train ∪ dev = el set completo, sin duplicados.
  3. Determinismo: misma semilla -> mismo corte (sin RNG global); y semillas
     distintas -> dev distinto (si no, las 3 semillas validarían sobre el mismo
     dev y su varianza entre seeds sería falsa).
  4. Tamaño: respeta --val-frac y el mínimo de ejemplos de dev.
  5. Se niega si el set no trae text_index (un corte por fila es el bug).
  6. Regresión real: sobre out/train_set.tsv del set pinneado (si existe), el
     corte de las 3 semillas no comparte textos, y text_index es de verdad la
     identidad de texto de 01 (el bloque de 6 de pairs.tsv).

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python test_val_split.py
"""

import importlib.util
import pathlib
import sys

import pandas as pd
from datasets import Dataset

HERE = pathlib.Path(__file__).resolve().parent
TRAIN_SET = HERE / "out" / "train_set.tsv"


def _ok(cond, msg):
    return None if cond else msg


def _load(name):
    """Los pasos se llaman 02_…, 03_…: no son identificadores importables."""
    spec = importlib.util.spec_from_file_location("m_" + name, str(HERE / f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


COLUMNS = ("direction", "prompt", "completion", "is_identity", "text_index")


def as_dataset(df):
    """Como as_dataset en 03, pero conservando text_index para poder auditar."""
    return Dataset.from_dict({c: df[c].tolist() for c in COLUMNS if c in df})


def toy_df(n_texts=60, per_text=6):
    """Set sintético con la forma real: `per_text` ejemplos por texto fuente.

    El prompt y el completion codifican el nº de texto de forma inyectiva, así
    que cualquier coincidencia entre lados es un ejemplo visto dos veces."""
    rows = []
    for t in range(n_texts):
        for j in range(per_text):
            rows.append(
                {
                    "direction": f"d{j}",
                    "prompt": f"instrucción T{t} entrada {j} [Your prediction here]",
                    "completion": f" respuesta T{t}",
                    "is_identity": 0,
                    "text_index": t,
                }
            )
    return pd.DataFrame(rows)


def split(df, frac, seed, min_dev=256):
    mod = _load("03_train_lora")
    return mod.val_split(df, as_dataset(df), frac, seed, min_dev=min_dev)


def case_no_text_leak():
    """Ningún texto fuente en los dos lados, para varios tamaños de corte."""
    df = toy_df()
    for frac in (0.02, 0.1, 0.25):
        tr, dev, _, _, _ = split(df, frac, 0, min_dev=6)
        overlap = set(tr["text_index"]) & set(dev["text_index"])
        if overlap:
            return f"frac={frac}: {len(overlap)} textos en train Y en dev"
    return None


def case_no_io_leak():
    """Forma observable de la fuga en el set juguete: ni la ENTRADA ni el TARGET
    de un ejemplo de dev pueden aparecer en train."""
    tr, dev, _, _, _ = split(toy_df(), 0.15, 0, min_dev=6)
    leak_in = set(tr["prompt"]) & set(dev["prompt"])
    if leak_in:
        return f"entradas de dev presentes en train: {len(leak_in)}"
    leak_out = set(tr["completion"]) & set(dev["completion"])
    return _ok(not leak_out, f"targets de dev en train: {sorted(leak_out)[:3]}")


def case_partition_complete():
    """train ∪ dev = todo el set, sin duplicados."""
    df = toy_df()
    tr, dev, _, _, _ = split(df, 0.1, 0, min_dev=6)
    texts = sorted(list(tr["text_index"]) + list(dev["text_index"]))
    return _ok(
        len(tr) + len(dev) == len(df) and texts == sorted(df.text_index.tolist()),
        f"partición incompleta: {len(tr)}+{len(dev)} de {len(df)}",
    )


def case_deterministic():
    """Misma semilla -> mismo corte (sin RNG global)."""
    df = toy_df()
    a = list(split(df, 0.1, 3, min_dev=6)[1]["text_index"])
    b = list(split(df, 0.1, 3, min_dev=6)[1]["text_index"])
    return _ok(a == b, "el corte no es determinista para la misma semilla")


def case_seed_changes_split():
    """Semillas distintas -> dev distinto (si no, la varianza entre seeds miente)."""
    df = toy_df()
    dev0 = set(split(df, 0.1, 0, min_dev=6)[1]["text_index"])
    dev1 = set(split(df, 0.1, 1, min_dev=6)[1]["text_index"])
    return _ok(dev0 != dev1, "el dev es idéntico para las semillas 0 y 1")


def case_size_target():
    """--val-frac se respeta (la unidad es el grupo: ~1 grupo de tolerancia)."""
    df = toy_df(n_texts=200)
    for frac in (0.05, 0.1, 0.2):
        _, _, n_groups, n_dev, _ = split(df, frac, 0, min_dev=1)
        got = n_dev / n_groups
        if abs(got - frac) > 1.5 / n_groups:
            return f"frac={frac}: logrado {got:.4f} ({n_dev}/{n_groups} grupos)"
    return None


def case_min_dev():
    """Con --val-frac mínimo se aplica el suelo de ejemplos de dev."""
    _, dev, _, _, _ = split(toy_df(n_texts=200), 0.001, 0, min_dev=40)
    return _ok(len(dev) >= 40, f"min_dev no aplicado: dev={len(dev)}")


def case_requires_text_index():
    """Sin text_index hay que NEGARSE (sys.exit), no partir a ciegas: un corte por
    fila es justo el bug que esta división existe para evitar."""
    df = toy_df(n_texts=20).drop(columns=["text_index"])
    try:
        split(df, 0.1, 0)
    except SystemExit as exc:
        return _ok("text_index" in str(exc), f"se niega sin explicar por qué: {exc}")
    return "val_split aceptó un set sin text_index (debería negarse)"


def case_real_split_clean():
    """Regresión sobre el artefacto real del set pinneado (si existe)."""
    if not TRAIN_SET.exists():
        return None
    df = pd.read_csv(TRAIN_SET, sep="\t")
    if "text_index" not in df.columns:
        return "train_set.tsv sin text_index: regenera con 02_build_training_set.py"
    ds = as_dataset(df)
    mod = _load("03_train_lora")
    for seed in (0, 1, 2):
        tr, dev, _, _, _ = mod.val_split(df, ds, 0.02, seed)
        overlap = set(tr["text_index"]) & set(dev["text_index"])
        if overlap:
            return f"seed{seed}: {len(overlap)} textos fuente en train y dev"
    return None


def case_real_text_index_is_the_true_identity():
    """text_index tiene que ser la identidad de texto de 01, no algo aproximado:
    02 emite bloques de 6 filas por texto, así que la posición en pairs.tsv
    dividida entre 6 ES el texto fuente. Si 01 cambia su estructura de emisión,
    este caso lo dice en vez de dejar una división con fuga silenciosa."""
    if not TRAIN_SET.exists():
        return None
    b02 = _load("02_build_training_set")
    pairs = pd.read_csv(HERE / "out" / "pairs" / "pairs.tsv", sep="\t")
    df = pd.read_csv(TRAIN_SET, sep="\t")
    kept = [
        i
        for i, (d, s, t) in enumerate(
            zip(pairs.direction, pairs.source_form, pairs.target_form)
        )
        if not (s == t and not b02.keep_identity(d, s))
    ]
    if len(kept) != len(df):
        return f"replay de 02: {len(kept)} filas vs {len(df)} en train_set.tsv"
    return _ok(
        [i // 6 for i in kept] == df.text_index.tolist(),
        "text_index no coincide con el bloque de 6 de pairs.tsv (¿cambió 01?)",
    )


def case_dev_file_is_the_dev():
    """El dev que 03 escribe a disco es EXACTAMENTE el dev que entrena.

    Es el contrato del artefacto: si el TSV se desvia de lo que val_split devolvio,
    el conjunto que uno audita a mano no es el que se usó para medir la curva, y el
    overfitting que se lee en la figura no es el de ese dev. Se corrobora sobre el
    set real (el corte de la semilla 0) y ademas que el train entrenado sea
    exactamente train_set.tsv menos esas filas.
    """
    if not TRAIN_SET.exists():
        return None
    import tempfile

    df = pd.read_csv(TRAIN_SET, sep="\t")
    mod = _load("03_train_lora")
    tr, dev, _, _, dev_idx = mod.val_split(df, as_dataset(df), 0.02, 0)
    # el Dataset que entrena solo trae prompt/completion (as_dataset recorta), así
    # que la comparación contra el corte se hace con las filas de df en dev_idx
    expected = df.iloc[list(dev_idx)]
    with tempfile.TemporaryDirectory() as td:
        path = pathlib.Path(td) / "dev_seed0.tsv"
        n_written = mod.write_dev_set(df, dev_idx, path)
        back = pd.read_csv(path, sep="\t")
        if n_written != len(dev) or len(back) != len(dev):
            return (
                f"escritas {n_written}/{len(back)}/{len(dev)} filas (deben coincidir)"
            )
        if back.text_index.tolist() != expected.text_index.tolist():
            return "el TSV no trae los mismos text_index que el dev entrenado"
        if back.completion.tolist() != expected.completion.tolist():
            return "el TSV y el dev entrenado difieren en el completion"
        # el train que se entreno = train_set.tsv menos el dev escrito
        rest = df[~df.index.isin(dev_idx)]
        if set(rest.text_index) & set(back.text_index):
            return "el dev escrito comparte textos con el train que se entreno"
        if len(rest) != len(tr):
            return f"train reconstruible: {len(rest)} filas vs {len(tr)} entrenadas"
    return None


CASES = [
    ("división: ningún texto fuente en ambos lados", case_no_text_leak),
    ("división: sin fuga de entrada ni de target", case_no_io_leak),
    ("división: partición completa y sin duplicados", case_partition_complete),
    ("división: determinista por semilla", case_deterministic),
    ("división: cada semilla tiene su dev", case_seed_changes_split),
    ("división: respeta --val-frac", case_size_target),
    ("división: aplica el mínimo de ejemplos de dev", case_min_dev),
    ("división: se niega sin la columna text_index", case_requires_text_index),
    ("dev a disco: es el mismo dev que se entrena", case_dev_file_is_the_dev),
    ("regresión: corte real de las 3 semillas sin fuga", case_real_split_clean),
    (
        "regresión: text_index es la identidad real de 01",
        case_real_text_index_is_the_true_identity,
    ),
]


def main():
    fails = []
    for name, fn in CASES:
        try:
            err = fn()
        except Exception as exc:  # un caso que revienta es un FAIL, no un crash
            err = f"excepción: {type(exc).__name__}: {exc}"
        if err:
            fails.append(f"{name}: {err}")
    if fails:
        print("FAIL")
        for f in fails:
            print(" -", f)
        sys.exit(1)
    print(f"PASS: {len(CASES)} casos de la división train/dev OK")


if __name__ == "__main__":
    main()
