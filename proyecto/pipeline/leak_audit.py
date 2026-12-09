#!/usr/bin/env python3
"""AUDITORÍA DE LEAK — el set de entrenamiento no contiene cadenas del eval.

Qué prueba, por los DOS canales por los que un par sintético puede contaminar:

  canal 1 (sources):  la ENTRADA de un ejemplo de entrenamiento es una cadena
                      que aparece en la evaluación (input o gold de las 5
                      direcciones del test set, incluida la columna mixta
                      recuperada de clean_results, o cualquier celda del
                      support set).
  canal 2 (targets):  la SALIDA (forma FST) de un ejemplo de entrenamiento es
                      una cadena del eval — el canal que el estudio midió en
                      leak_audit.txt (1 fila, tsunkua.csv:959: su texto crudo
                      difiere del test en un carácter, pero FST_inali/FST_otq
                      del texto son inputs del eval). 01_build_pairs.py lo
                      cierra en su raíz (exclusión de 2º nivel por formas FST);
                      este script lo VERIFICA sobre el train_set.tsv ya escrito,
                      que es lo que realmente se entrena.

Llave de comparación (igual que el pipeline): NFC + casefold + espacios
colapsados.

Criterio: 0 ejemplos tocados por cualquier canal → PASS.

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python leak_audit.py
Escribe out/leak_audit.tsv.
"""

import pathlib
import re
import sys
import unicodedata

import otomi_protocol as P
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
TRAIN_SET = HERE / "out" / "train_set.tsv"
OUT = HERE / "out" / "leak_audit.tsv"

SRC_RE = re.compile(
    r"\n\n(Sentence|OTS|OTQ|INALI): (.*?)\n\n[A-Z+]+: \[Your prediction here\]\Z",
    re.S,
)


def key(text) -> str:
    return (
        re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip().casefold()
    )


def eval_keys():
    test, support = P.load_sets()
    keys = set()
    for d in P.DIRECTIONS:
        for col in (P.source_column(test, d[0]), P.gold_column(test, d)):
            keys.update(key(x) for x in col)
    for _, row in support.iterrows():
        keys.update(key(v) for v in row.astype(str))
    return keys


def main():
    if not TRAIN_SET.exists():
        sys.exit(f"no existe {TRAIN_SET}: corre primero 02_build_training_set.py")
    df = pd.read_csv(TRAIN_SET, sep="\t")
    # extraer el texto fuente del prompt (última línea "SRC: ...") y el target
    srcs = df.prompt.map(lambda p: (m := SRC_RE.search(p)) and m.group(2))
    if srcs.isna().any():
        sys.exit(f"{int(srcs.isna().sum())} prompts no coinciden con la forma esperada")
    tgts = df.completion.astype(str).str.strip()

    ek = eval_keys()
    hits_src = df.index[srcs.map(lambda s: key(s) in ek)]
    hits_tgt = df.index[tgts.map(lambda t: key(t) in ek)]

    rows = [
        {
            "canal": "sources",
            "n_ejemplos": len(df),
            "n_hits": len(hits_src),
            "idx": ",".join(map(str, hits_src[:20])),
        },
        {
            "canal": "targets",
            "n_ejemplos": len(df),
            "n_hits": len(hits_tgt),
            "idx": ",".join(map(str, hits_tgt[:20])),
        },
    ]
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, sep="\t", index=False)
    print(out.to_string(index=False))
    ok = len(hits_src) == 0 and len(hits_tgt) == 0
    print(f"AUDITORÍA DE LEAK: {'MET' if ok else 'NOT MET'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
