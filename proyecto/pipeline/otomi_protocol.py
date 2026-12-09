#!/usr/bin/env python3
"""Protocolo de normalización ortográfica del otomí — fuente única del proyecto.

Porteo comentado y autocontenido de `protocol.py` del estudio
(.science/oto-norm-slm-baseline/.../01-untrained-baseline/protocol.py), que a su
vez replica el protocolo publicado del paper "FSTs vs ICL" (Findings of EMNLP
2025, DOI 10.18653/v1/2025.findings-emnlp.867, repo MCL-Lab-mx/fstvsicl en el
commit pinned 19913d7fcb256eba3512d3c4240a59f1ee40ff81).

Contenido:
  1. Rutas de datos (fstvsicl en la raíz del repo; ver data/index.md).
  2. Templates de prompt VERBATIM (zero-shot y few-shot de 10 ejemplos) para
     las cinco direcciones publicadas. La fidelidad byte-a-byte la audita
     verify_prompts.py.
  3. parse_model_response(): EL PARSEO DE LA RESPUESTA DEL MODELO, descrito
     paso a paso y con los modos de fallo reales observados (ver docstring).
     classify_parse_mode() etiqueta cada salida cruda para la auditoría.
  4. score(): WER/CER agregados con jiwer, como el harness publicado
     (evaluate.wer/cer son wrappers de jiwer).
  5. TABLE3 (números publicados) y FLOOR (piso sin entrenar medido en el
     estudio) para comparar.

Convenciones: los textos de prompt se copian literalmente del notebook
publicado `ICL_orthography_normalizer.ipynb` (3 direcciones) y del Apéndice C
del paper (2 direcciones, incluida la variante mixta OTS+OTQ→INALI). El gold
de evaluación es la columna de la norma OBJETIVO del test set, en minúsculas.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

# --------------------------------------------------------------------- rutas
# .../proyecto/pipeline/otomi_protocol.py -> parents[2] = raíz del repo
REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "fstvsicl" / "normalization"
SENT = DATA / "sentence_sets"
CLEAN = DATA / "clean_results"

# ------------------------------------------------------------------ protocolo
# Las cinco direcciones publicadas. El orden importa: es el orden de columnas
# de las tablas (coincide con la Tabla 3 del paper).
DIRECTIONS = [
    ("ots", "inali"),
    ("ots+otq", "inali"),
    ("ots", "otq"),
    ("inali", "ots"),
    ("otq", "ots"),
]
SETTINGS = ["zero-shot", "few-shot"]

# Nota final compartida por las plantillas (verbatim del notebook publicado).
NOTE = (
    "Note that some loanwords retain their original orthography, and "
    "certain linguistic phenomena may affect the transformations."
)

# ------------------------------------------------------------- templates
# Zero-shot. Cadenas verbatim del notebook publicado para las 3 direcciones
# que corrió; las 2 restantes del Apéndice C del paper (verbatim, incluida la
# minúscula inicial tal como está impresa).
ZERO_SHOT = {
    ("ots", "otq"): (
        "Predict the OTQ orthographic standardization (Queretaro Otomi) for "
        "the following Otomi sentence written in the OTS standard (State of "
        "Mexico Otomi) (please return only the normalized sentences, no "
        f"explanations). {NOTE}\n\n"
    ),
    ("inali", "ots"): (
        "Predict the OTS orthographic standardization (State of Mexico Otomi) "
        "for the following Otomi sentence written in the INALI standard "
        "(please return only the normalized sentences, no explanations). "
        f"{NOTE}\n\n"
    ),
    ("otq", "ots"): (
        "Predict the OTS orthographic standardization (State of Mexico Otomi) "
        "for the following Otomi sentence written in the OTQ standard "
        "(Queretaro Otomi) (please return only the normalized sentences, no "
        f"explanations). {NOTE}\n\n"
    ),
    # Apéndice C (verbatim; nótese la minúscula inicial, copiada tal cual)
    ("ots", "inali"): (
        "Predict the INALI orthographic standardization for the following "
        "Otomi sentence written in the OTS standard (State of Mexico Otomi) "
        "( please return only the normalized sentences, no explanations). "
        f"{NOTE}\n\n"
    ),
    ("ots+otq", "inali"): (
        "predict the INALI orthographic standardization for the following "
        "sentence. The sentence originates from either the OTS (State of "
        "Mexico Otomi) or OTQ (Queretaro Otomi) standards, but its source is "
        "unspecified. Return only the standardized sentence without any "
        "explanation.\n\n"
    ),
}

FEW_TASK = (
    "Task:\n\nUsing these examples as a guide, predict the {tgt_label} "
    "orthographic standardization for the following sentence. Return "
    "only the standardized sentence without any explanation.\n\n"
)

# Cabecera few-shot (la parte previa a "Examples:\n\n{examples}"), verbatim.
FEW_HEADER = {
    ("ots", "otq"): (
        "Below are examples of orthographic conversions of strings from the "
        "OTS standard (State of Mexico Otomi) to the OTQ standard (Queretaro "
        f"Otomi) for the Otomi language. {NOTE}\n\nExamples:\n\n"
    ),
    ("inali", "ots"): (
        "Below are examples of orthographic conversions of strings from the "
        "INALI standard to the OTS standard (State of Mexico Otomi) for the "
        f"Otomi language. {NOTE}\n\nExamples:\n\n"
    ),
    ("otq", "ots"): (
        "Below are examples of orthographic conversions of strings from the "
        "OTQ standard (Queretaro Otomi) to the OTS standard (State of Mexico "
        f"Otomi) for the Otomi language. {NOTE}\n\nExamples:\n\n"
    ),
    ("ots", "inali"): (
        "Below are examples of orthographic conversions of strings from the "
        "OTS standard (State of Mexico Otomi) to the INALI standard for the "
        f"Otomi language. {NOTE}\n\nExamples:\n\n"
    ),
    ("ots+otq", "inali"): (
        "Below are examples of orthographic conversions of strings from the "
        "OTS standard (State of Mexico Otomi) and the OTQ standard (Otomi of "
        "Queretaro) to the INALI standard for the Otomi language. "
        f"{NOTE}\n\nExamples:\n\n"
    ),
}

FEW_TASK_TEXT = {
    ("ots", "otq"): "OTQ",
    ("inali", "ots"): "OTS",
    ("otq", "ots"): "OTS",
    ("ots", "inali"): "INALI",
    ("ots+otq", "inali"): "INALI",
}

# El bloque Task de la dirección mixta es distinto (Apéndice C verbatim).
MIXED_FEW_TASK = (
    "Task:\n\nUsing these examples as a guide, predict the INALI orthographic "
    "standardization for the following sentence. The sentence originates from "
    "either the OTS or OTQ standards, but its source is unspecified. Return "
    "only the standardized sentence without any explanation.\n\n"
)


# ------------------------------------------------------------------- prompts
def load_sets():
    """(test, support): los 191 pares de evaluación y los 10 de apoyo."""
    test = pd.read_csv(SENT / "oto_test_set.tsv", sep="\t")
    support = pd.read_csv(SENT / "oto_support_set.tsv", sep="\t")
    return test, support


def mixed_test_inputs():
    """La columna fuente OTS-o-OTQ que el paper usó para OTS+OTQ→INALI,
    recuperada fila a fila de la columna 'input' del archivo de salida
    publicado (el test set no guarda esa columna)."""
    f = CLEAN / "oto_gpt-4o_few-shot_OTS+OTQ_INALI.tsv"
    return pd.read_csv(f, sep="\t").iloc[:, 0].astype(str).tolist()


def source_column(test, src):
    """Textos de entrada de evaluación para una fuente ('ots', 'otq',
    'inali' o la mixta 'ots+otq')."""
    if src == "ots+otq":
        return mixed_test_inputs()
    return test[src.upper()].astype(str).tolist()


def few_examples(support, src, tgt, n=10):
    """Los n ejemplos few-shot (réplica de format_few_shot_examples). En la
    fuente mixta cada shot muestra la línea OTS: y la OTQ: antes del target
    INALI: (Apéndice C)."""
    out = []
    for i in range(n):
        if src == "ots+otq":
            out.append(
                f"{i + 1}. OTS: {support.iloc[i]['OTS']}\n"
                f"OTQ: {support.iloc[i]['OTQ']}\n"
                f"INALI: {support.iloc[i]['INALI']}\n\n"
            )
        else:
            out.append(
                f"{i + 1}. {src.upper()}: {support.iloc[i][src.upper()]}\n"
                f"{tgt.upper()}: {support.iloc[i][tgt.upper()]}\n\n"
            )
    return "".join(out)


def instruction(setting, src_tgt, support):
    """Instrucción completa (cabecera + ejemplos + tarea) para un setting."""
    src, tgt = src_tgt
    if setting == "zero-shot":
        return ZERO_SHOT[src_tgt]
    header = FEW_HEADER[src_tgt] + few_examples(support, src, tgt)
    if src_tgt == ("ots+otq", "inali"):
        return header + MIXED_FEW_TASK
    return header + FEW_TASK.format(tgt_label=FEW_TASK_TEXT[src_tgt])


def build_prompt(setting, src_tgt, support, sentence):
    """Réplica de build_full_prompt: instrucción + línea de prueba + stub.
    El prompt TERMINA en 'TGT: [Your prediction here]' — el modelo debe
    continuar escribiendo la oración normalizada. Ese corte es lo que define
    el modo 'completion' (el modelo sigue el texto crudo) y es exactamente el
    prompt con el que se entrenó el adapter. En la dirección mixta la línea de
    prueba se etiqueta 'Sentence:' (Apéndice C)."""
    src, tgt = src_tgt
    instr = instruction(setting, src_tgt, support)
    label = "Sentence" if src == "ots+otq" else src.upper()
    return f"{instr}{label}: {sentence}\n\n{tgt.upper()}: [Your prediction here]"


# ------------------------------------------------- PARSEO DE LA RESPUESTA
# El modelo genera texto LIBRE después del stub. La salida cruda no siempre es
# la oración: hay que extraerla de forma DETERMINISTA (sin LLM-judge). Este es
# el contrato, portado del estudio con los modos de fallo que se observaron
# (README del probe 03, secciones Result y Caveats):
#
#   1. Tomar la PRIMERA línea no vacía (recortada). El adapter entrenado
#      escribe la oración primero y luego divaga — p. ej. continua con un
#      turno "user" del formato de chat; la primera línea la descarta.
#   2. Si la línea empieza con la etiqueta del target ("OTS:", "OTQ:",
#      "INALI:", case-insensitive), recortar la etiqueta. El modelo a veces
#      repite el "INALI: " del stub antes de la oración.
#   3. Si LO QUE QUEDA empieza con "[Your prediction" (case-insensitive), la
#      salida es un eco del stub, no una predicción → cadena vacía.
#   4. Si la línea está envuelta en comillas iguales (curvas o rectas),
#      quitarlas.
#   5. Si no hay ninguna línea no vacía → cadena vacía.
#
# Modo de fallo (crudo típico, causa, y qué hace este parser):
#   - cot-leak:     el modelo SIN entrenar en modo completion emite su cadena
#                   de razonamiento (" Thinking Process:" ...) — la limpieza
#                   devuelve la primera línea, que es basura del reasoning,
#                   nunca una oración. El adapter entrenado eliminó este modo.
#   - stub-echo:    re-eco del "[Your prediction here]" → cadena vacía; al
#                   puntuar se sustituye por un espacio para que jiwer alinee
#                   la frase completa como inserciones+supresiones (penaliza
#                   al completo, como el harness publicado).
#   - label-prefix: prefijo de etiqueta de OTRA norma (seed 1 en chat produjo
#                   4/191 salidas con "INALI:" en direcciones con target OTS;
#                   el prefijo NO es el del target, no se recorta → se
#                   puntúa con él; el paper publicó limpieza manual, nosotros
#                   reportamos el conteo como caveat).
#   - quote-wrapped: la oración entrecomillada → se limpian las comillas.
#   - multi-line:   varias líneas (p. ej. oración + continuación "user" del
#                   chat) → gana la primera.
NORM_LABELS = ("ots", "otq", "inali")  # etiquetas de norma reconocibles
_QUOTE_CHARS = "\"'“”"


def parse_model_response(raw: str, tgt: str) -> str:
    r"""Extrae la oración normalizada de la salida cruda del modelo.

    Pasos: ver el contrato comentado arriba. `tgt` es la etiqueta en minúscula
    de la norma TARGET de la dirección ("ots", "otq" o "inali").

    >>> parse_model_response("OTS: ma ra b'ingi\nuser\n", "ots")
    "ma ra b'ingi"
    >>> parse_model_response("[Your prediction here]", "otq")
    ''
    >>> parse_model_response('“ha di miao”', "inali")
    'ha di miao'
    """
    for line in str(raw).splitlines():
        line = line.strip()
        if not line:
            continue
        low = line.lower()
        # (2) prefijo de etiqueta del target: "INALI: ..." en dirección
        # hacia INALI → recortar "INALI:".
        if low.startswith(tgt + ":"):
            line = line[len(tgt) + 1 :].strip()
        # (3) lo que queda es un eco del stub del prompt → sin predicción.
        if line.lower().startswith("[your prediction"):
            line = ""
        # (4) comillas envolventes simétricas (rectas o curvas) → quitar.
        if len(line) >= 2 and line[0] in _QUOTE_CHARS and line[-1] in _QUOTE_CHARS:
            line = line[1:-1].strip()
        # (1) primera línea no vacía: esto gana, el resto se descarta.
        return line
    # (5) salida sin contenido.
    return ""


def classify_parse_mode(raw: str, tgt: str) -> str:
    """Etiqueta la forma de una salida cruda para la auditoría de parseo.

    Devuelve el primer modo que matchea (los modos se listan del más grave al
    cosmético):
      'empty'         — sin ninguna línea no vacía
      'cot-leak'      — primera línea = "Thinking Process:" (razonamiento)
      'stub-echo'     — primera línea = eco del "[Your prediction ...]"
      'label-prefix'  — prefijo "X:" de una norma X DISTINTA del target
      'label-self'    — prefijo de la etiqueta del target (se recorta bien)
      'quote-wrapped' — primera línea entrecomillada
      'multi-line'    — >1 línea no vacía (p. ej. continuación de turno chat)
      'clean'         — una línea, sin decoración
    """
    lines = [ln.strip() for ln in str(raw).splitlines() if ln.strip()]
    if not lines:
        return "empty"
    first = lines[0]
    low = first.lower()
    if low.startswith("thinking process"):
        return "cot-leak"
    if low.startswith("[your prediction"):
        return "stub-echo"
    m = re.match(r"^([a-z+]+)\s*:", low)
    if m and m.group(1) in NORM_LABELS:
        return "label-self" if m.group(1) == tgt else "label-prefix"
    if len(first) >= 2 and first[0] in _QUOTE_CHARS and first[-1] in _QUOTE_CHARS:
        return "quote-wrapped"
    if len(lines) > 1:
        return "multi-line"
    return "clean"


# ------------------------------------------------------------------ scoring
def score(preds, gold):
    """WER/CER agregados en % (list-to-list), como el harness publicado
    (evaluate wer/cer, que wrappers de jiwer con sus transformaciones por
    defecto: minúsculas, espacios colapsados, puntuación separada).

    Las predicciones vacías se sustituyen por un espacio para que jiwer alinee
    cada hypothesis contra su reference (una predicción vacía se paga completa
    como supresiones)."""
    import jiwer

    hyp = [(p if p and p.strip() else " ") for p in preds]
    wer = jiwer.wer(gold, hyp) * 100
    cer = jiwer.cer(gold, hyp) * 100
    return wer, cer


def gold_column(test, d):
    """Oraciones gold de una dirección: la columna de la norma TARGET, en
    minúsculas (lectura verificada contra la Tabla 3; ver check_evaluator.py y
    la sección Method del probe 01 del estudio)."""
    return test[d[1].upper()].astype(str).str.lower().tolist()


# Números publicados de la Tabla 3 (WER / CER %), DOI
# 10.18653/v1/2025.findings-emnlp.867. Clave: (system, setting, (src, tgt));
# el FST no tiene setting ICL. Copia literal del protocolo del estudio, que la
# validó contra el paper (library/fstvsicl-oto-baselines.md).
TABLE3 = {
    ("fst", None, ("ots", "inali")): (20.27, 5.31),
    ("fst", None, ("ots+otq", "inali")): (10.78, 3.37),
    ("fst", None, ("ots", "otq")): (20.97, 5.69),
    ("fst", None, ("inali", "ots")): (6.08, 2.56),
    ("fst", None, ("otq", "ots")): (6.08, 2.56),
}
for _m, _z, _f in [
    (
        "llama3.3-70b",
        [(30.62, 9.09), (25.65, 7.44), (30.11, 8.70), (32.67, 9.76), (29.85, 8.33)],
        [(15.53, 3.74), (8.49, 2.10), (15.24, 3.79), (15.50, 3.75), (15.14, 3.63)],
    ),
    (
        "llama3.1-70b",
        [(29.82, 8.85), (20.40, 5.29), (24.49, 6.03), (28.91, 7.79), (25.65, 6.35)],
        [(14.56, 3.51), (8.65, 2.16), (14.39, 3.35), (14.49, 3.37), (14.39, 3.35)],
    ),
    (
        "gpt-4o",
        [(31.58, 10.17), (23.36, 7.11), (31.68, 10.71), (28.42, 7.87), (27.82, 7.69)],
        [(11.35, 2.68), (6.15, 1.36), (11.79, 2.68), (14.30, 3.42), (15.50, 3.73)],
    ),
    (
        "gpt-3.5-turbo",
        [(24.86, 6.48), (13.93, 3.28), (25.22, 6.44), (24.71, 6.07), (25.31, 6.29)],
        [(14.34, 3.45), (7.06, 1.61), (14.85, 3.65), (16.25, 3.77), (16.30, 3.78)],
    ),
]:
    for _d, (_w, _c) in zip(DIRECTIONS, _z):
        TABLE3[(_m, "zero-shot", _d)] = (_w, _c)
    for _d, (_w, _c) in zip(DIRECTIONS, _f):
        TABLE3[(_m, "few-shot", _d)] = (_w, _c)

# Piso sin entrenar: Qwen3.5-0.8B en few-shot CHAT (WER/CER %), medido por el
# estudio en su probe 01 (oto-norm-slm-baseline, scores.tsv filas few-shot).
# Es la línea de referencia mínima: el adapter debe quedar por debajo en TODAS
# las direcciones.
FLOOR = {
    ("ots", "inali"): (25.99, 8.87),
    ("ots+otq", "inali"): (12.25, 3.7),
    ("ots", "otq"): (24.55, 7.39),
    ("inali", "ots"): (28.76, 10.16),
    ("otq", "ots"): (27.4, 10.05),
}


_CLEAN_LOWER = {p.name.lower(): p for p in CLEAN.glob("*.tsv")}


def clean_file_for(system, setting, src_tgt):
    """Mapea una celda de la Tabla 3 a su archivo de salidas publicadas
    clean_results. El nombrado del repo fuente es inconsistente (los archivos
    del FST mezclan mayúsculas; los de llama usan ambas grafías), así que se
    buscan candidatos case-insensitive. NO hay archivo publicado para el FST
    en la dirección mixta."""
    src, tgt = src_tgt
    names = []
    if system == "fst":
        names = [f"oto_fst_{src}_{tgt}.tsv", f"oto_fst_{src.upper()}_{tgt.upper()}.tsv"]
    else:
        for name in (system, system.replace("llama", "llama-")):
            names.append(f"oto_{name}_{setting}_{src.upper()}_{tgt.upper()}.tsv")
            names.append(f"oto_{name}_{setting}_{src}_{tgt}.tsv")
    for n in names:
        p = _CLEAN_LOWER.get(n.lower())
        if p is not None:
            return p
    return None
