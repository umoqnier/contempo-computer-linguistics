#!/usr/bin/env python3
"""Casos de prueba de la REGLA DE LEAK (leak_lib) y de su aplicación.

Sin pytest: asserts + resumen, salida 0 = todo verde (estilo test_parse.py).

Cubre lo que la regla de CONTENCIÓN tiene de arriesgado:

  1. Búsqueda: cada hit apunta al texto correcto (mapeo offset→índice), los hits
     no cruzan la frontera entre textos, y un patrón que aparece repetido se
     reporta una sola vez por texto.
  2. Normalización: la llave de leak_lib coincide con la del pipeline y es
     insensible a caja, acentos NFC/NFD y a espacios.
  3. Higiene de patrones: NINGÚN patrón puede ser una cadena de metadato corta
     (los `index`/`rank`/`SOURCE` del support set aportan cadenas de 1-3
     caracteres que, bajo contención, se comerían el corpus entero).
  4. Regresión real: sobre los artefactos del set pinneado, el train_set final
     no contiene ninguna sentencia del eval (solo se comprueba si existe; el
     pipeline la verifica siempre en leak_audit.py).

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python test_leak.py
"""

import pathlib
import sys

import leak_lib

HERE = pathlib.Path(__file__).resolve().parent
TRAIN_SET = HERE / "out" / "train_set.tsv"

key = leak_lib.key
hits = leak_lib.containment_hits

CASES = []  # (nombre, funcion -> str o None para OK)


def _ok(cond, msg):
    return None if cond else msg


def case_search_basic():
    texts = [key(t) for t in ("alpha beta gamma", "delta epsilon", "zeta")]
    pats = {key("beta gamma"), key("delta")}
    return _ok(hits(texts, pats) == [0, 1], f"hits básicos: {hits(texts, pats)}")


def case_search_middle_of_long_text():
    """El caso que la coincidencia exacta no veía: el patrón en el MEDIO."""
    largo = key(
        "un texto muy largo de tsunkua que empieza aqui y CONTIENE una oración "
        "del test en el medio y sigue despues"
    )
    return _ok(
        hits([largo], {key("CONTIENE una oración del test en el medio")}) == [0],
        "contención en medio del texto no detectada",
    )


def case_search_no_cross_boundary():
    """Un patrón formado por el final de un texto + el principio del siguiente
    NO debe contar como hit (el separador del joined)."""
    texts = [key("aaabbb"), key("cccddd")]
    return _ok(hits(texts, {key("bbbccc")}) == [], "hit falso cruzando textos")


def case_search_repeated_and_nested():
    texts = [key("xx yy zz"), key("yy"), key("yy yy yy")]
    pats = {key("yy"), key("yy zz")}
    return _ok(
        hits(texts, pats) == [0, 1, 2],
        f"patrones repetidos/anidados: {hits(texts, pats)}",
    )


def case_search_no_hit():
    texts = [key("nada que ver"), key("otro texto")]
    return _ok(hits(texts, {key("zozop")}) == [], "hits espurios")


def case_first_and_last_text():
    """Los bordes del mapeo offset→índice (búsqueda binaria)."""
    texts = [key("primero AAA"), key("segundo"), key("tercero ZZZ")]
    return _ok(
        hits(texts, {key("primero AAA"), key("tercero ZZZ")}) == [0, 2],
        "bordes del mapeo de índices",
    )


def case_key_normalization():
    a = key("  Zo̱,   DA  ZOT'I ")
    b = key("zo̱, da zot'i")
    import unicodedata

    c = key(unicodedata.normalize("NFD", "zo̱, da zot'i"))
    return _ok(a == b == c, "la llave no normaliza caja/espacios/NFD igual")


def case_key_matches_pipeline():
    """La exclusión (01) y la auditoría juzgan con la MISMA llave."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_pairs", HERE / "01_build_pairs.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    probes = (
        "Zo̱, da zot'i ri ndäte",
        "  maye̱gi  NUGI ",
        "Panteón ga dó",
    )
    return _ok(
        all(mod.key(p) == key(p) for p in probes), "01.key y leak_lib.key divergen"
    )


def case_patterns_are_sentences():
    """Ningún patrón puede ser metadato corto (ver docstring de leak_lib)."""
    pats = leak_lib.eval_sentences()
    cortos = sorted((p for p in pats if len(p) < 12), key=len)
    return _ok(
        not cortos,
        f"{len(cortos)} patrones sospechosamente cortos (metadato?): {cortos[:8]}",
    )


def case_patterns_cover_test_columns():
    """Cada frase del test set (ORIGIN/OTS/INALI/OTQ) está en los patrones."""
    import otomi_protocol as P

    test, _ = P.load_sets()
    pats = leak_lib.eval_sentences()
    faltan = [
        f"{c}[{i}]"
        for c in leak_lib.PHRASE_COLS
        for i, v in test[c].astype(str).items()
        if key(v) and key(v) not in pats
    ]
    return _ok(not faltan, f"frases del test set sin patrón: {faltan[:5]}")


def case_patterns_include_mixed_inputs():
    """La columna fuente mixta (clean_results) también es patrón."""
    import otomi_protocol as P

    pats = leak_lib.eval_sentences()
    faltan = [v for v in P.mixed_test_inputs() if key(v) not in pats]
    return _ok(not faltan, f"inputs mixtos sin patrón: {len(faltan)}")


def case_train_set_clean():
    """Regresión sobre el artefacto real (si existe)."""
    if not TRAIN_SET.exists():
        return None
    import pandas as pd

    df = pd.read_csv(TRAIN_SET, sep="\t")
    pats = leak_lib.eval_sentences()
    h_prompt = hits(df.prompt.map(key), pats)
    h_tgt = hits(df.completion.astype(str).str.strip().map(key), pats)
    return _ok(
        not (h_prompt or h_tgt),
        f"leak en train_set.tsv: prompt={h_prompt[:5]} targets={h_tgt[:5]}",
    )


CASES = [
    ("búsqueda: hits básicos", case_search_basic),
    ("búsqueda: patrón en medio de texto largo", case_search_middle_of_long_text),
    ("búsqueda: sin hits cruzando textos", case_search_no_cross_boundary),
    ("búsqueda: patrones repetidos y anidados", case_search_repeated_and_nested),
    ("búsqueda: sin falsos positivos", case_search_no_hit),
    ("búsqueda: primer y último texto", case_first_and_last_text),
    ("llave: caja/espacios/NFD", case_key_normalization),
    ("llave: 01 y auditoría coinciden", case_key_matches_pipeline),
    ("patrones: sin metadato corto", case_patterns_are_sentences),
    ("patrones: cubren las columnas del test set", case_patterns_cover_test_columns),
    ("patrones: incluyen la columna mixta", case_patterns_include_mixed_inputs),
    ("regresión: train_set.tsv sin leak", case_train_set_clean),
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
    print(f"PASS: {len(CASES)} casos de la regla de leak (contención) OK")


if __name__ == "__main__":
    main()
