#!/usr/bin/env python3
"""Paso 05 — Puntuación y tabla final.

Puntúa out/predictions/<mode>__<sys>__<dir>.tsv con la columna output_parsed
(la salida cruda YA fue parseada por 04_generate.py con
P.parse_model_response; aquí NO se vuelve a limpiar — el artefacto auditado es
el que se puntúa) contra el gold de la norma target (columna en minúsculas),
agregando WER/CER con jiwer (P.score) y promediando sobre los seeds (base = su
único sorteo seed-0). Filas de comparación adjuntas desde otomi_protocol: FST
publicado (TABLE3), mejor ICL few-shot publicado y piso sin entrenar (FLOOR).

Además escribe parse_modes.tsv: conteo de parse_mode por archivo — la
auditoría visible del parseo (modos esperados: 'clean' dominando en el
adaptador; 'cot-leak'/'stub-echo' en el control base de completion).

FIDELIDAD DEL MAESTRO FST (--check-teacher, sin modelo, CPU): pasa el FST
local (py-elotl) sobre los inputs de eval de las 5 direcciones y exige
reproducir la fila FST de la Tabla 3 (20.27/10.78/20.97/6.08/6.08) dentro de
±0.3 pp. Prueba que NUESTRO scorer y el maestro portado están bien.

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python 05_score.py
    uv run --frozen --no-sync python 05_score.py --check-teacher
Escribe out/scores.tsv, out/scores_long.tsv, out/parse_modes.tsv,
out/fst_teacher_check.tsv.
"""

import argparse
import pathlib
import statistics
import sys
from collections import Counter, defaultdict

import otomi_protocol as P
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
PRED = HERE / "out" / "predictions"
OUT = HERE / "out"
TOL = 0.3


def check_teacher():
    """Fidelidad del maestro: FST local sobre inputs de eval -> Tabla 3."""
    from elotl.otomi.orthography import Normalizer

    test, _ = P.load_sets()
    norms = {n: Normalizer(n) for n in ("ots", "inali", "otq")}
    rows = []
    for d in P.DIRECTIONS:
        srcs = P.source_column(test, d[0])
        # El FST mapea texto arbitrario -> norma target: se aplica FST_<target>
        # a los inputs de eval (que ya están en la norma source). Receta que el
        # estudio validó reproduciendo la Tabla 3 exacta, incluida la dirección
        # mixta (para la que NO hay archivo FST publicado).
        preds = [norms[d[1]].normalize(s).lower() for s in srcs]
        wer, cer = P.score(preds, P.gold_column(test, d))
        pub_wer, pub_cer = P.TABLE3[("fst", None, d)]
        delta = max(abs(wer - pub_wer), abs(cer - pub_cer))
        rows.append(
            {
                "direction": "→".join(d),
                "wer_table3": pub_wer,
                "wer_local": round(wer, 2),
                "cer_table3": pub_cer,
                "cer_local": round(cer, 2),
                "max_abs_delta": round(delta, 3),
                "gate": "PASS" if delta <= TOL else "FAIL",
            }
        )
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "fst_teacher_check.tsv", sep="\t", index=False)
    print(out.to_string(index=False))
    n_fail = (out.gate == "FAIL").sum()
    print(f"FIDELIDAD DEL MAESTRO FST: {'MET' if n_fail == 0 else 'NOT MET'}")
    return n_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--check-teacher",
        action="store_true",
        help="solo la fidelidad del maestro FST (sin modelo, CPU)",
    )
    args = ap.parse_args()

    if args.check_teacher:
        sys.exit(1 if check_teacher() else 0)

    files = sorted(PRED.glob("*__*__*2*.tsv"))
    if not files:
        sys.exit(f"no hay predicciones en {PRED}: corre primero 04_generate.py")

    test, _ = P.load_sets()
    per = defaultdict(list)  # (mode, sys, dir) -> [(wer, cer)]
    parse_counts = []
    for f in files:
        mode, sysn, dpart = f.stem.split("__")
        src, tgt = dpart.split("2")
        d = (src, tgt)
        gold = P.gold_column(test, d)
        df = pd.read_csv(f, sep="\t")
        # fillna antes de astype(str): en pandas 3 una celda vacia sigue llegando
        # como float NaN (el dtype str nuevo no usa centinela), y P.score la paga
        # como supresion tras el guard `p and p.strip()` de su docstring. Las celdas
        # vacias son reales: salidas del base sin alinear que 04 no pudo parsear.
        preds = df.output_parsed.fillna("").astype(str).tolist()
        if len(preds) != len(gold):
            raise SystemExit(f"{f}: {len(preds)} filas != {len(gold)} gold")
        per[(mode, sysn, d)].append(P.score(preds, gold))
        for pm, n in Counter(df.parse_mode.astype(str)).items():
            parse_counts.append(
                {
                    "file": f.name,
                    "mode": mode,
                    "system": sysn,
                    "direction": "→".join(d),
                    "parse_mode": pm,
                    "n": n,
                }
            )

    rows = []
    for mode in ("completion", "chat"):
        for sysn in ["base"] + [f"seed{s}" for s in (0, 1, 2)]:
            for d in P.DIRECTIONS:
                vals = per.get((mode, sysn, d))
                if not vals:
                    continue
                wers = [v[0] for v in vals]
                cers = [v[1] for v in vals]
                pub_fst = P.TABLE3[("fst", None, d)]
                best_icl = min(
                    (P.TABLE3[(m, "few-shot", d)], m)
                    for m in ["gpt-4o", "gpt-3.5-turbo", "llama3.3-70b", "llama3.1-70b"]
                )
                rows.append(
                    {
                        "mode": mode,
                        "system": sysn,
                        "direction": "→".join(d),
                        "n_seeds": len(vals),
                        "wer_mean": round(statistics.mean(wers), 2),
                        "wer_sd": round(statistics.pstdev(wers), 2),
                        "cer_mean": round(statistics.mean(cers), 2),
                        "cer_sd": round(statistics.pstdev(cers), 2),
                        "fst_wer": pub_fst[0],
                        "fst_cer": pub_fst[1],
                        "best_icl_model": best_icl[1],
                        "best_icl_wer": best_icl[0][0],
                        "best_icl_cer": best_icl[0][1],
                        "floor_wer": P.FLOOR[d][0],
                        "floor_cer": P.FLOOR[d][1],
                        "beats_floor": (
                            ""
                            if sysn == "base"
                            else str(statistics.mean(wers) < P.FLOOR[d][0]).lower()
                        ),
                    }
                )
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "scores.tsv", sep="\t", index=False)
    long = out.melt(
        id_vars=["mode", "system", "direction"],
        value_vars=["wer_mean", "cer_mean"],
        var_name="metric",
        value_name="value",
    )
    long.to_csv(OUT / "scores_long.tsv", sep="\t", index=False)
    pd.DataFrame(parse_counts).sort_values(
        ["file", "n"], ascending=[True, False]
    ).to_csv(OUT / "parse_modes.tsv", sep="\t", index=False)
    print(out.to_string(index=False))
    print(f"\nescritos {OUT / 'scores.tsv'}, scores_long.tsv, parse_modes.tsv")


if __name__ == "__main__":
    main()
