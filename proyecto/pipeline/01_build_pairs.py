#!/usr/bin/env python3
"""Paso 01 — Síntesis de pares de normalización (FST→fuente, FST→target).

Fuente: el corpus paralelo español-otomí `tsunkua`, extraído con la API
oficial de elotl: `elotl.corpus.load("tsunkua")` (verificado: devuelve las
mismas filas que el CSV empaquetado; columnas [español, otomí, variante,
documento, ...]). Decisión B del estudio: AMBOS lados del par son salida del
FST py-elotl (Normalizer); las etiquetas nativas del corpus se usan solo como
pista en la auditoría de acuerdo, nunca como targets.

Exclusión (parte de la definición del dataset): se descarta todo texto que
coincida (NFC + casefold + espacios colapsados) con cualquier celda de los
191+10 conjuntos test/support publicados.

Salidas en out/pairs/: pairs.tsv (direction, source_form, target_form),
audit.tsv (conteos + gate de señal ≥1000 pares no-identity por dirección +
acuerdo FST-vs-nativo) y sample_diffs.tsv (20 diffs de ejemplo por dirección).

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python 01_build_pairs.py
"""

import collections
import csv
import pathlib
import re
import sys
import unicodedata

import otomi_protocol as P
from elotl.corpus import load as load_corpus
from elotl.otomi.orthography import Normalizer

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out" / "pairs"

EXCLUDE_COLS = (
    "ORIGIN",
    "OTS",
    "INALI",
    "OTQ",
    "fon",
)  # sin columnas de índice/rank/SOURCE
NORMS = ("ots", "inali", "otq")
DIRECTIONS = {
    "OTS->INALI": ("ots", "inali"),
    "OTS+OTQ->INALI": (("ots", "otq"), "inali"),  # mixta: ambas formas fuente
    "OTS->OTQ": ("ots", "otq"),
    "INALI->OTS": ("inali", "ots"),
    "OTQ->OTS": ("otq", "ots"),
}


def key(text: str) -> str:
    """Clave de comparación: NFC, casefold, espacios colapsados."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip().casefold()


def load_exclusion() -> set:
    out = set()
    for name in ("oto_test_set.tsv", "oto_support_set.tsv"):
        with (P.SENT / name).open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        for row in rows:
            for col in EXCLUDE_COLS:
                v = (row.get(col) or "").strip()
                if v:
                    out.add(key(v))
    return out


def load_eval_strings() -> set:
    """TODAS las cadenas que aparecen en la evaluación: inputs y gold de las 5
    direcciones del test set (incluida la columna mixta recuperada de
    clean_results) y todas las celdas del support set.

    Se usan como SEGUNDO nivel de exclusión (ver main): el primer nivel llavea
    el TEXTO CRUDO del corpus, pero el FST colapsa near-duplicates, así que una
    fila que sobrevive la exclusión cruda puede tener una forma FST que COLISIONA
    con una cadena del test set (el leak de 1 fila que el estudio midió en
    leak_audit.txt: tsunkua.csv:959, cuyo FST_inali/FST_otq son inputs del eval).
    Este nivel cierra ese canal: excluye la fila si CUALQUIERA de sus formas FST
    (ots/inali/otq) coincide con una cadena de evaluación."""
    test, support = P.load_sets()
    keys = set()
    for d in P.DIRECTIONS:
        for col in (P.source_column(test, d[0]), P.gold_column(test, d)):
            keys.update(key(x) for x in col)
    for _, row in support.iterrows():
        keys.update(key(v) for v in row.astype(str))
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

    # 1) exclusión + deduplicación intra-corpus
    texts, seen, n_excl = [], set(), 0
    for text, label, src in corpus:
        k = key(text)
        if not k or k in excl or k in seen:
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
    # sus formas FST colisiona con una cadena del conjunto de evaluación
    # (cierra el leak de salida-FST del estudio en su raíz; ver load_eval_strings)
    eval_keys = load_eval_strings()
    n_coll = 0
    kept = []
    for item in forms:
        if any(key(v) in eval_keys for v in item[3].values()):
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
                "n_dropped_fst_collision",
                n_coll,
            ]
        )
        w.writerow(
            ["corpus", "tsunkua (elotl.corpus.load)", "n_surviving_texts", len(forms)]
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
        f"(descartados {n_excl} por crudo/duplicado, {n_coll} por colisión FST-out)"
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
