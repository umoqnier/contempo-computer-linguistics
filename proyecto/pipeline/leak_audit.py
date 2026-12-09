#!/usr/bin/env python3
"""AUDITORÍA DE LEAK — el set de entrenamiento no CONTIENE cadenas del eval.

Corre sobre out/train_set.tsv, que es lo que realmente se entrena (01 aplica la
misma regla en su raíz; este script lo VERIFICA sobre el artefacto final).

Qué prueba, por los canales por los que un par sintético puede contaminar:

  canal 1 (prompt):    alguna sentencia del eval aparece en el PROMPT del
                       ejemplo, en cualquiera de sus dos componentes:
                         - `prompt_source`: el texto fuente (la línea
                           "SRC: <texto>" de la plantilla);
                         - `prompt_full`:   el prompt COMPLETO tal como lo
                           tokeniza TRL — incluye el texto fuente y también los
                           pocos shots de la plantilla few-shot, que son el
                           support set literalmente. Se audita aparte porque es
                           la cadena que el modelo ve: una sentencia del test
                           metida en el prompt se entrena aunque no sea ni la
                           fuente ni el target.
  canal 2 (targets):   la SALIDA (forma FST) del ejemplo contiene una cadena del
                       eval. Es el canal que el estudio midió en leak_audit.txt
                       (1 fila, tsunkua.csv:959) y el que encontró la regla de
                       contención (fila 136 del test set incluida dentro de un
                       texto largo de tsunkua: 5 ejemplos de entrenamiento).
  canal 3 (fon):       las columnas `fon` del test/support se REPORTAN como
                       cobertura, no como patrón de exclusión (transcripción
                       fonológica: no es una ortografía que el modelo aprenda a
                       producir ni input/gold de las 5 direcciones). Ver
                       leak_lib para la decisión.

REGLA: CONTENCIÓN, no igualdad. Una sentencia del eval que aparece como
SUBCADENA de un ejemplo cuenta como fuga; la coincidencia exacta es ciega a ese
caso porque los textos de tsunkua son segmentos largos. Ver leak_lib.

Llave de comparación (igual que el pipeline): NFC + casefold + espacios
colapsados. 01_build_pairs.py y este script comparten leak_lib.key, así que la
auditoría juzga con la misma llave con la que se construyó el set.

Criterio: 0 ejemplos tocados por los canales 1 y 2 → PASS.

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python leak_audit.py
Escribe out/leak_audit.tsv.
"""

import pathlib
import re
import sys

import leak_lib
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
TRAIN_SET = HERE / "out" / "train_set.tsv"
OUT = HERE / "out" / "leak_audit.tsv"

SRC_RE = re.compile(
    r"\n\n(Sentence|OTS|OTQ|INALI): (.*?)\n\n[A-Z+]+: \[Your prediction here\]\Z",
    re.S,
)


def main():
    if not TRAIN_SET.exists():
        sys.exit(f"no existe {TRAIN_SET}: corre primero 02_build_training_set.py")
    df = pd.read_csv(TRAIN_SET, sep="\t")
    # extraer el texto fuente del prompt (última línea "SRC: ...") y el target
    srcs = df.prompt.map(lambda p: (m := SRC_RE.search(p)) and m.group(2))
    if srcs.isna().any():
        sys.exit(f"{int(srcs.isna().sum())} prompts no coinciden con la forma esperada")
    tgts = df.completion.astype(str).str.strip()

    key = leak_lib.key
    patterns = leak_lib.eval_sentences()
    ch_prompt_full = leak_lib.containment_hits(df.prompt.map(key), patterns)
    ch_prompt_src = leak_lib.containment_hits(srcs.map(key), patterns)
    ch_targets = leak_lib.containment_hits(tgts.map(key), patterns)

    # canal 3: cobertura del fon (informativo, no criterio)
    fon = leak_lib.report_only_keys()
    fon_hits = {
        name: len(leak_lib.containment_hits(tgts.map(key), vals))
        for name, vals in fon.items()
    }

    rows = [
        {
            "canal": "prompt_full",
            "n_ejemplos": len(df),
            "n_hits": len(ch_prompt_full),
            "idx": ",".join(map(str, ch_prompt_full[:20])),
        },
        {
            "canal": "prompt_source",
            "n_ejemplos": len(df),
            "n_hits": len(ch_prompt_src),
            "idx": ",".join(map(str, ch_prompt_src[:20])),
        },
        {
            "canal": "targets",
            "n_ejemplos": len(df),
            "n_hits": len(ch_targets),
            "idx": ",".join(map(str, ch_targets[:20])),
        },
    ]
    for name, n in fon_hits.items():
        rows.append(
            {
                "canal": f"report_only:{name}",
                "n_ejemplos": len(df),
                "n_hits": n,
                "idx": "(informativo: fon no es criterio de exclusión)",
            }
        )
    out = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, sep="\t", index=False)
    print(out.to_string(index=False))
    n_patrones = len(patterns)
    print(f"patrones de sentencia del eval: {n_patrones}")
    ok = not (ch_prompt_full or ch_prompt_src or ch_targets)
    print(f"AUDITORÍA DE LEAK: {'MET' if ok else 'NOT MET'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
