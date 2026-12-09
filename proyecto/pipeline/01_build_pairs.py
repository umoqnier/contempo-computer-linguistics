#!/usr/bin/env python3
"""Paso 01 — Síntesis de pares de normalización (FST→fuente, FST→target).

Fuente: el corpus paralelo español-otomí `tsunkua`, extraído con la API
oficial de elotl: `elotl.corpus.load("tsunkua")` (verificado: devuelve las
mismas filas que el CSV empaquetado; columnas [español, otomí, variante,
documento, ...]). Decisión B del estudio: AMBOS lados del par son salida del
FST py-elotl (Normalizer); las etiquetas nativas del corpus se usan solo como
pista en la auditoría de acuerdo, nunca como targets.

Exclusión (parte de la definición del dataset, regla de CONTENCIÓN — ver
leak_lib.py): se descarta todo texto del corpus en el que alguna sentencia de
los 191+10 conjuntos test/support publicados aparezca como SUBCADENA (bajo la
clave NFC + casefold + espacios colapsados), ya sea en su forma cruda o en
cualquiera de sus formas FST.

Por qué contención y no igualdad: los textos de tsunkua son segmentos largos y
una oración del test set puede estar INCLUIDA literalmente dentro de uno. La
coincidencia exacta es ciega a ese caso (fue el leak de la fila 136 del test
set, 5 ejemplos de entrenamiento). Sobre el set pinneado la regla de contención
cuesta 1 fila de corpus por nivel, así que el costo en datos es nulo.

Salidas en out/pairs/: pairs.tsv (direction, source_form, target_form),
audit.tsv (conteos + gate de señal ≥1000 pares no-identity por dirección +
acuerdo FST-vs-nativo) y sample_diffs.tsv (20 diffs de ejemplo por dirección).

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python 01_build_pairs.py
"""

import collections
import csv
import pathlib
import sys

import leak_lib
import otomi_protocol as P
from elotl.corpus import load as load_corpus
from elotl.otomi.orthography import Normalizer

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out" / "pairs"

# Las columnas que definen una sentencia de evaluación viven en leak_lib
# (PHRASE_COLS), compartidas con el auditor.
NORMS = ("ots", "inali", "otq")
DIRECTIONS = {
    "OTS->INALI": ("ots", "inali"),
    "OTS+OTQ->INALI": (("ots", "otq"), "inali"),  # mixta: ambas formas fuente
    "OTS->OTQ": ("ots", "otq"),
    "INALI->OTS": ("inali", "ots"),
    "OTQ->OTS": ("otq", "ots"),
}


def key(text: str) -> str:
    """Clave de comparación: NFC, casefold, espacios colapsados.

    Delegada en leak_lib.key para que la exclusión y la auditoría usen
    literalmente la misma llave."""
    return leak_lib.key(text)


def load_exclusion() -> set:
    """Nivel 1: las sentencias de evaluación como patrones de contención.

    Devolvemos patrones (no claves a igualar): un texto crudo se descarta si
    algún patrón está INCLUIDO en su clave. Ver leak_lib."""
    return leak_lib.eval_sentences()


def load_eval_strings() -> set:
    """Patrones del SEGUNDO nivel de exclusión (ver main).

    El primer nivel llavea el TEXTO CRUDO del corpus, pero el FST colapsa
    near-duplicates, así que una fila que sobrevive la exclusión cruda puede
    tener una forma FST que colisiona con una cadena del test set (el leak de 1
    fila que el estudio midió en leak_audit.txt: tsunkua.csv:959, cuyo
    FST_inali/FST_otq son inputs del eval). Este nivel cierra ese canal: se
    excluye la fila si CUALQUIERA de sus formas FST (ots/inali/otq) CONTIENE una
    cadena de evaluación (contención, no igualdad — ver leak_lib).

    IMPORTANTE (cambio al pasar de igualdad a contención): los patrones son SOLO
    sentencias. Antes se metían TAMBIÉN todas las celdas del support set, lo que
    bajo igualdad era inocuo y bajo contención es veneno: las columnas de
    metadato (index, rank) aportan cadenas de 1-3 caracteres ('2', '15', '189')
    que están subcadenas de prácticamente todo el corpus. Por eso aquí se
    enumeran las columnas de sentencia explícitamente y no `row.astype(str)`.
    El conjunto resultante es el de leak_lib más los inputs/gold de las 5
    direcciones, que para el set pinneado ya están cubiertos."""
    test, _ = P.load_sets()
    keys = set(leak_lib.eval_sentences())
    for d in P.DIRECTIONS:
        for col in (P.source_column(test, d[0]), P.gold_column(test, d)):
            keys.update(k for k in (key(x) for x in col) if k)
    # el orden de busqueda (patrón más largo primero) lo aplica leak_lib.hits_in
    return keys


def load_otomi_rows():
    """Filas otomí de tsunkua vía la API de elotl: (texto, etiqueta, fuente).

    Mismo filtro y orden de archivo que el estudio: len(row) > 3 y la columna
    de variante (row[2]) empieza con 'Otom'; el texto otomí es row[1]."""
    return [
        (row[1].strip(), row[2], row[3])
        for row in load_corpus("tsunkua")
        if len(row) > 3 and row[2].startswith("Otom")
    ]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    excl = load_exclusion()
    corpus = load_otomi_rows()
    assert len(corpus) == 4923, f"esperadas 4,923 filas otomí, llegadas {len(corpus)}"

    norms = {n: Normalizer(n) for n in NORMS}

    # 1) exclusión nivel 1 (CONTENCIÓN: una sentencia del eval incluida en el
    #    texto crudo) + deduplicación intra-corpus
    keys_crudos = [key(text) for text, _, _ in corpus]
    en_eval = set(leak_lib.hits_in(keys_crudos, excl))
    texts, seen, n_excl = [], set(), 0
    for i, (text, label, src) in enumerate(corpus):
        k = keys_crudos[i]
        if not k or i in en_eval or k in seen:
            n_excl += 1
            continue
        seen.add(k)
        texts.append((text, label, src))

    # 2) formas canónicas FST de cada texto sobreviviente
    forms = [
        (text, label, src, {n: norms[n].normalize(text) for n in NORMS})
        for text, label, src in texts
    ]

    # 2b) exclusión de SEGUNDO NIVEL: una fila se descarta también si alguna de
    # sus formas FST CONTIENE una cadena del conjunto de evaluación (contención:
    # cierra en su raíz tanto la colisión de salida-FST del estudio como la
    # oración del test incluida dentro de un texto largo; ver load_eval_strings)
    eval_keys = load_eval_strings()
    n_coll = 0
    kept = []
    for item in forms:
        if leak_lib.hits_in([key(v) for v in item[3].values()], eval_keys):
            n_coll += 1
            continue
        kept.append(item)
    forms = kept

    # 3) pares por dirección + auditoría
    pair_rows = []
    audit = collections.defaultdict(collections.Counter)
    diffs = collections.defaultdict(list)
    for text, label, src, f in forms:
        for d, (srcs, tgt) in DIRECTIONS.items():
            for s in srcs if isinstance(srcs, tuple) else (srcs,):
                a, b = f[s], f[tgt]
                pair_rows.append((d, a, b))
                c = audit[("pairs", d)]
                c["n_rows"] += 1
                if a != b:
                    c["n_nonidentity"] += 1
                    if len(diffs[d]) < 20:
                        diffs[d].append((a, b))

    distinct = collections.defaultdict(set)
    for d, a, b in pair_rows:
        distinct[d].add((a, b))
    for d in DIRECTIONS:
        audit[("pairs", d)]["n_distinct"] = len(distinct[d])

    # 4) acuerdo FST-vs-nativo por grupo de procedencia (techo de la decisión B;
    #    las etiquetas nativas son SOLO pista de auditoría, nunca targets)
    agree = {
        "Mezquital(ote) vs FST_inali": ("Mezquital", "inali"),
        "Edomex(ots) vs FST_ots": ("Estado de México", "ots"),
    }
    for gname, (frag, n) in agree.items():
        c = audit[("agreement", gname)]
        for text, label, src, f in forms:
            if frag in label:
                c["n_rows"] += 1
                if key(text) == key(f[n]):
                    c["n_agree"] += 1
        c["agreement_rate"] = (
            c["n_agree"] / c["n_rows"] if c["n_rows"] else float("nan")
        )

    # 5) escrituras
    with (OUT / "pairs.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["direction", "source_form", "target_form"])
        w.writerows(pair_rows)

    with (OUT / "audit.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["scope", "key", "metric", "value"])
        w.writerow(
            ["corpus", "tsunkua (elotl.corpus.load)", "n_otomi_rows", len(corpus)]
        )
        w.writerow(
            [
                "corpus",
                "tsunkua (elotl.corpus.load)",
                "n_dropped_excluded_or_dup",
                n_excl,
            ]
        )
        w.writerow(
            [
                "corpus",
                "tsunkua (elotl.corpus.load)",
                "n_dropped_fst_contains_eval",
                n_coll,
            ]
        )
        w.writerow(
            ["corpus", "tsunkua (elotl.corpus.load)", "n_surviving_texts", len(forms)]
        )
        w.writerow(
            [
                "exclusion",
                "leak rule (leak_lib)",
                "match_rule",
                (
                    "containment(NFC+casefold+espacios): sentencia del eval"
                    " subcadena del crudo o de alguna forma FST"
                ),
            ]
        )
        w.writerow(
            [
                "exclusion",
                "leak rule (leak_lib)",
                "n_eval_sentence_patterns",
                len(eval_keys),
            ]
        )
        for (scope, k), c in audit.items():
            for metric, v in c.items():
                w.writerow([scope, k, metric, v])
                if metric == "n_rows" and scope == "pairs":
                    d = audit[(scope, k)]
                    w.writerow(
                        [scope, k, "pct_nonidentity", 100.0 * d["n_nonidentity"] / v]
                    )
                if metric == "n_distinct" and scope == "pairs":
                    d = audit[(scope, k)]
                    gate = 1000
                    w.writerow(
                        [
                            scope,
                            k,
                            "gate_1000_nonidentity",
                            "PASS" if d["n_nonidentity"] >= gate else "FAIL",
                        ]
                    )

    with (OUT / "sample_diffs.tsv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["direction", "source_form", "target_form"])
        for d in DIRECTIONS:
            for a, b in diffs[d]:
                w.writerow([d, a, b])

    print(
        f"textos sobrevivientes: {len(forms)} "
        f"(descartados {n_excl} por contención-cruda/duplicado, {n_coll} por "
        f"contención FST-out; {len(eval_keys)} patrones del eval)"
    )
    n_pass = 0
    for d in DIRECTIONS:
        c = audit[("pairs", d)]
        ok = c["n_nonidentity"] >= 1000
        n_pass += ok
        print(
            f"{d:16s} rows={c['n_rows']:5d} distinct={c['n_distinct']:5d} "
            f"nonidentity={c['n_nonidentity']:5d} "
            f"({100.0 * c['n_nonidentity'] / c['n_rows']:.1f}%) "
            f"gate={'PASS' if ok else 'FAIL'}"
        )
    for gname in agree:
        c = audit[("agreement", gname)]
        print(
            f"acuerdo {gname}: {c['agreement_rate']:.3f} ({c['n_agree']}/{c['n_rows']})"
        )
    print(f"GATE DE SEÑAL: {n_pass}/5 direcciones con >=1000 pares no-identity")


if __name__ == "__main__":
    sys.exit(main())
