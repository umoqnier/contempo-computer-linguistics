#!/usr/bin/env python3
"""FIDELIDAD DEL EVALUADOR — nuestro scorer reproduce la Tabla 3 publicada.

Qué prueba (port de validate_harness.py del estudio): puntuar los archivos de
salidas PUBLICADOS (fstvsicl/normalization/clean_results/) con NUESTRO
P.score() (jiwer) y compararlos contra la Tabla 3 del paper (DOI
10.18653/v1/2025.findings-emnlp.867). Cada archivo presente debe reproducir
su celda de la Tabla 3 dentro de ±0.3 pp (WER y CER). El hueco conocido (no
hay archivo publicado del FST para la dirección mixta) se reporta 'no-file',
no cuenta como fallo.

Lectura del gold: la columna de la norma TARGET en minúsculas. La evidencia de
que esa es la lectura publicada (sección Method del probe 01 del estudio): con
gold-INALI-fijo (lo que hardcodea el Evaluation.ipynb publicado) todas las
celdas con target=OTS discrepan de la Tabla 3, y con gold del target todas se
reproducen exactas.

Criterio: GATE MET si 0 fallos y ≥40 PASS.

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python check_evaluator.py
Escribe out/evaluator_check.tsv.
"""

import pathlib
import sys

import otomi_protocol as P
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
TOL = 0.3

SYSTEMS = [
    ("fst", None),
    ("gpt-4o", "zero-shot"),
    ("gpt-4o", "few-shot"),
    ("gpt-3.5-turbo", "zero-shot"),
    ("gpt-3.5-turbo", "few-shot"),
    ("llama3.1-70b", "zero-shot"),
    ("llama3.1-70b", "few-shot"),
    ("llama3.3-70b", "zero-shot"),
    ("llama3.3-70b", "few-shot"),
]


def main():
    test, _ = P.load_sets()
    rows = []
    for system, setting in SYSTEMS:
        for d in P.DIRECTIONS:
            if (system, setting, d) not in P.TABLE3:
                continue
            pub_wer, pub_cer = P.TABLE3[(system, setting, d)]
            f = P.clean_file_for(system, setting, d)
            if f is None:
                rows.append(
                    [
                        system,
                        setting or "-",
                        "→".join(d),
                        pub_wer,
                        None,
                        pub_cer,
                        None,
                        None,
                        "no-file",
                    ]
                )
                continue
            df = pd.read_csv(f, sep="\t")
            preds = df.iloc[:, 1].astype(str).str.lower().fillna("").tolist()
            if len(preds) != len(test):
                rows.append(
                    [
                        system,
                        setting or "-",
                        "→".join(d),
                        pub_wer,
                        None,
                        pub_cer,
                        None,
                        None,
                        f"row-count {len(preds)}",
                    ]
                )
                continue
            wer, cer = P.score(preds, P.gold_column(test, d))
            delta = max(abs(wer - pub_wer), abs(cer - pub_cer))
            rows.append(
                [
                    system,
                    setting or "-",
                    "→".join(d),
                    pub_wer,
                    round(wer, 2),
                    pub_cer,
                    round(cer, 2),
                    round(delta, 3),
                    "PASS" if delta <= TOL else "FAIL",
                ]
            )
    out = pd.DataFrame(
        rows,
        columns=[
            "system",
            "setting",
            "direction",
            "wer_table3",
            "wer_local",
            "cer_table3",
            "cer_local",
            "max_abs_delta",
            "gate",
        ],
    )
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "evaluator_check.tsv", sep="\t", index=False)
    print(out.to_string(index=False))
    n_pass = (out.gate == "PASS").sum()
    n_fail = (out.gate == "FAIL").sum()
    n_nofile = (out.gate == "no-file").sum()
    print(f"\nPASS {n_pass}  FAIL {n_fail}  no-file {n_nofile}")
    gate = "MET" if n_fail == 0 and n_pass >= 40 else "NOT MET"
    print(f"FIDELIDAD DEL EVALUADOR: {gate}")
    sys.exit(0 if gate == "MET" else 1)


if __name__ == "__main__":
    main()
