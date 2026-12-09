#!/usr/bin/env python3
"""Librería compartida de AUDITORÍA DE LEAK (la usan 01_build_pairs.py y
leak_audit.py; fuente única de la definición de "cadena de evaluación").

EL PROBLEMA QUE CIERRA
----------------------
El pipeline filtraba con COINCIDENCIA EXACTA de la clave normalizada (NFC +
casefold + espacios colapsados). Eso no alcanza: los textos de `tsunkua` son
segmentos largos y una oración del test set puede aparecer VERBATIM dentro de
uno de ellos. Medido en izta (2026-12-09): la fila 136 del test set (OTS
`ja bi jäni ra ñ'udi, ma kjä'iju̱ bi ent'i gatjo majye̱gi nuya nzu̱te`) está
incluida en el texto crudo de tsunkua de la que se derivan 5 ejemplos de
entrenamiento — su forma OTS como SOURCE del prompt y sus formas INALI/OTQ/
ORIGIN como TARGET del completion. La exclusión exacta (niveles 1 y 2) no lo
ve, porque la clave del texto crudo y la de cada forma FST son más largas que
la oración del test.

LA REGLA (contención, no igualdad)
----------------------------------
Un texto del corpus queda excluido si alguna sentencia de evaluación es
SUBCADENA (bajo la misma clave normalizada) de su texto crudo o de cualquiera
de sus tres formas FST. Verificada sobre el set pinneado, esta regla cuesta
exactamente UNA fila de corpus en cada nivel (la misma: la del leak medido),
así que el costo en datos es despreciable y el criterio pasa de "ninguna
cadena del eval IGUAL a un ejemplo" a "ninguna cadena del eval PRESENTE en un
ejemplo" — que es lo que se le pide a un set de entrenamiento sin fuga.

Qué entra en el set de sentencias de evaluación (`eval_sentences`):
  - las columnas de FRASE del test set y del support set:
    ORIGIN, OTS, INALI, OTQ;
  - la columna fuente mixta OTS-o-OTQ del paper, recuperada de clean_results
    (`P.mixed_test_inputs`);
  - las columnas del support set en crudo (todas sus celdas de frase).
Qué queda FUERA a propósito:
  - `SOURCE` (5-13 caracteres: "Mezquital", "Cantares"…): es metadato, no una
    oración; usarla como patrón de contención descartaría el corpus entero;
  - `fon` (transcripción fonológica): no es una ortografía que el modelo
    aprende a producir y no aparece como input ni gold de las 5 direcciones.
    El auditor reporta su cobertura aparte (`fon_columns`) para que la
    decisión sea visible y no un punto ciego silencioso.

Costo de la verificación: 428 patrones (longitud mínima 13) sobre ~4.6k textos
y 20k ejemplos. Se busca por patrón sobre el joined de cada canal (una pasada
por patrón, no un producto cartesiano), que es subsegundo.
"""

import csv
import re
import unicodedata

import otomi_protocol as P

# Columnas que definen una "sentencia de evaluación" (ver docstring).
PHRASE_COLS = ("ORIGIN", "OTS", "INALI", "OTQ")
# Columnas que el auditor reporta pero NO usa como patrones de contención.
REPORT_ONLY_COLS = ("fon",)
SOURCE_COL = "SOURCE"


def key(text) -> str:
    """Clave de comparación: NFC, casefold, espacios colapsados.

    Identica a la del pipeline (01_build_pairs.key / leak_audit.key): la
    auditoría tiene que juzgar con la misma llave con la que se construyó el
    set, si no, su PASS no vale nada."""
    return (
        re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text))).strip().casefold()
    )


def _phrase_keys(path) -> set:
    with path.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    out = set()
    for row in rows:
        for col in PHRASE_COLS:
            v = (row.get(col) or "").strip()
            if v:
                out.add(key(v))
    return out


def eval_sentences() -> set:
    """Toda sentencia que participa en la evaluación, en clave normalizada.

    Test set (ORIGIN/OTS/INALI/OTQ) + support set (las mismas columnas) + la
    columna fuente mixta OTS-o-OTQ recuperada de clean_results. El orden de
    búsqueda (patrón más largo primero, para que el hit reportado sea el más
    específico) lo aplica hits_in, no este set."""
    keys = set()
    for name in ("oto_test_set.tsv", "oto_support_set.tsv"):
        keys |= _phrase_keys(P.SENT / name)
    for v in P.mixed_test_inputs():
        k = key(v)
        if k:
            keys.add(k)
    return keys


def report_only_keys() -> dict:
    """Columnas que el auditor reporta sin usarlas como patrones (fon)."""
    out = {}
    for name in ("oto_test_set.tsv", "oto_support_set.tsv"):
        with (P.SENT / name).open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter="\t"))
        for col in REPORT_ONLY_COLS:
            vals = {
                key(v) for r in rows if (v := (r.get(col) or "").strip()) and key(v)
            }
            out[f"{name}:{col}"] = vals
    return out


def hits_in(texts, patterns) -> list:
    """Índices de `texts` (ya en clave) que CONTIENEN alguna de `patterns`.

    Búsqueda por patrón sobre el joined de todos los textos: una pasada por
    patrón (428 pasadas sobre ~20 MB), no un producto cartesiano. Los patrones
    se recorren de más largo a más corto, de modo que el hit que se ASOCIA a un
    texto es el más específico (el índice devuelto es un set: no depende del
    orden). Devuelve los índices en orden creciente."""
    texts = list(texts)
    joined = "\x00".join(texts)
    offsets, acc = [], 0
    for t in texts:
        offsets.append(acc)
        acc += len(t) + 1
    found = set()
    for p in sorted(patterns, key=len, reverse=True):
        start = 0
        while (pos := joined.find(p, start)) >= 0:
            # el separador \x00 garantiza que el hit cae dentro de UN texto
            # texto que contiene la posición `pos` (offsets es creciente)
            a, b = 0, len(offsets) - 1
            while a < b:
                mid = (a + b + 1) // 2
                if offsets[mid] <= pos:
                    a = mid
                else:
                    b = mid - 1
            found.add(a)
            start = pos + 1
    return sorted(found)


def containment_hits(keys, patterns) -> list:
    """Índices de `keys` (claves normalizadas) que contienen un patrón."""
    return hits_in(list(keys), patterns)
