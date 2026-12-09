#!/usr/bin/env python3
"""Casos de prueba del PARSEO de la salida del modelo (P.parse_model_response
y P.classify_parse_mode). Los crudos provienen de los modos de fallo reales
observados en el estudio (README del probe 03: Result y Caveats) más casos
límite sintéticos. Sin pytest: asserts + resumen, salida 0 = todo verde.

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python test_parse.py
"""

import sys

import otomi_protocol as P

# (crudo, target, parseado esperado, modo esperado, descripción)
CASES = [
    # --- el caso feliz (adaptador entrenado, modo completion) --------------
    (
        " ha di miao ra b'ingi",
        "ots",
        "ha di miao ra b'ingi",
        "clean",
        "completión limpia (espacio inicial recortado)",
    ),
    # --- label-self: repite la etiqueta del TARGET del stub (recorte OK) ----
    (
        "OTS: ma ra b'ingi\nuser\n",
        "ots",
        "ma ra b'ingi",
        "label-self",
        "prefijo de la etiqueta del target + continuación de turno chat",
    ),
    (
        " INALI: ra di miaoñö",
        "inali",
        "ra di miaoñö",
        "label-self",
        "prefijo INALI en dirección con target INALI",
    ),
    # --- label-prefix off-spec (el outlier seed-1 chat del registro) --------
    (
        "INALI: ra di miao",
        "ots",
        "INALI: ra di miao",
        "label-prefix",
        "prefijo de OTRA norma (target OTS): NO se recorta, se puntúa con él",
    ),
    (
        "OTQ: ha di miao",
        "inali",
        "OTQ: ha di miao",
        "label-prefix",
        "prefijo OTQ en dirección con target INALI",
    ),
    # --- cot-leak: el chain-of-thought del modelo base en completion --------
    (
        " Thinking Process:\n\nThe user wants me to normalize this Otomi "
        "sentence from OTS to OTQ.\n\nStep 1: ...",
        "otq",
        "Thinking Process:",
        "cot-leak",
        "cadena de razonamiento (base sin entrenar): la primera línea es basura",
    ),
    # --- stub-echo: re-eco del stub del prompt ------------------------------
    (
        " [Your prediction here]",
        "otq",
        "",
        "stub-echo",
        "eco del stub: sin predicción",
    ),
    (
        " [Your prediction here] ha di miao",
        "otq",
        "",
        "stub-echo",
        "stub pegado a texto: se descarta la línea completa",
    ),
    # --- quote-wrapped -------------------------------------------------------
    (
        "“ha di miao”",
        "inali",
        "ha di miao",
        "quote-wrapped",
        "comillas curvas envolventes",
    ),
    (
        "'ha di miao'",
        "inali",
        "ha di miao",
        "quote-wrapped",
        "comillas rectas envolventes",
    ),
    # --- multi-line: oración + divagación ------------------------------------
    (
        "ha di miao ra b'ingi\n\nuser\n¿Puedes explicar la traducción?",
        "ots",
        "ha di miao ra b'ingi",
        "multi-line",
        "continuación de turno user: gana la primera línea",
    ),
    (
        "\n\n  ha di miao\nuser\n",
        "ots",
        "ha di miao",
        "multi-line",
        "líneas vacías iniciales + turno user",
    ),
    # --- vacío ---------------------------------------------------------------
    ("", "ots", "", "empty", "cadena vacía"),
    ("   \n\n  ", "ots", "", "empty", "solo espacios y saltos"),
]

# Casos solo-parse (el modo no aplica o es 'clean' por construcción)
PARSE_EXTRA = [
    (" ha di miao", "ots", "ha di miao", "espacio inicial"),
    ("OTS:", "ots", "", "etiqueta suelta: se recorta y queda vacío"),
    ("ha di miao", "ots", "ha di miao", "clean puro"),
]


def main():
    fails = []
    for raw, tgt, want_parsed, want_mode, desc in CASES:
        got_parsed = P.parse_model_response(raw, tgt)
        got_mode = P.classify_parse_mode(raw, tgt)
        if got_parsed != want_parsed:
            fails.append(
                f"parse {desc!r}: esperado {want_parsed!r}, obtenido {got_parsed!r}"
            )
        if got_mode != want_mode:
            fails.append(
                f"modo {desc!r}: esperado {want_mode!r}, obtenido {got_mode!r}"
            )
    for raw, tgt, want, desc in PARSE_EXTRA:
        got = P.parse_model_response(raw, tgt)
        if got != want:
            fails.append(f"parse {desc!r}: esperado {want!r}, obtenido {got!r}")

    # invariantes sobre los casos anteriores
    for raw, tgt, want, *_ in CASES:
        p = P.parse_model_response(raw, tgt)
        # idempotencia: parsear el resultado no lo cambia
        if P.parse_model_response(p, tgt) != p:
            fails.append(f"idempotencia rota para {raw!r}")
        # el parseado nunca arranca con la etiqueta del target
        if p.lower().startswith(tgt + ":"):
            fails.append(f"parseado conserva prefijo del target: {p!r}")

    if fails:
        print("FAIL")
        for f in fails:
            print(" -", f)
        sys.exit(1)
    print(
        f"PASS: {len(CASES)} casos de modo+parse, {len(PARSE_EXTRA)} extra, invariantes OK"
    )


if __name__ == "__main__":
    main()
