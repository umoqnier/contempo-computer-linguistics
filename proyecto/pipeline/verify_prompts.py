#!/usr/bin/env python3
"""FIDELIDAD DE LOS PROMPTS — los 10 templates del protocolo son los publicados.

Qué prueba (port de verify_templates.py del estudio):
 1) Las 6 templates tomadas del notebook publicado (zero-shot + few-shot
    header para OTS→OTQ, INALI→OTS, OTQ→OTS) deben coincidir EXACTAMENTE con
    las cadenas del notebook (comparación normalizada en espacios: el source
    del notebook lleva \n literales; nuestro puerto, saltos reales).
 2) Las 4 cadenas del Apéndice C del paper (zero-shot + few-shot de
    OTS→INALI y OTS+OTQ→INALI) deben aparecer en la extracción en orden de
    lectura del PDF (espacios normalizados).

Criterio: 0 fallos → PASS (exit 0). Cualquier discrepancia imprime la lista y
sale con código 1.

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python verify_prompts.py
"""

import json
import re
import sys
from pathlib import Path

import otomi_protocol as P

REPO = P.REPO
SEARCH = (
    REPO / ".science" / "library" / "searches" / "2026-11-24-fstvsicl-oto-baselines"
)


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def main():
    fails = []
    nb = json.loads(
        (P.DATA / "ICL_orthography_normalizer.ipynb").read_text(encoding="utf-8")
    )
    nb_src = "\n".join("".join(c["source"]) for c in nb["cells"])

    # 1) templates del notebook. El source de la celda lleva \n literales;
    # aplanar ambos a una línea y comparar.
    zs = {
        norm(t.replace("\\n", " "))
        for t in re.findall(r'instruction_template="""(.*?)"""', nb_src, re.S)
    }
    fs = {
        norm(t.replace("\\n", " "))
        for t in re.findall(r'"""(Below are examples.*?)"""', nb_src, re.S)
    }
    for d in [("ots", "otq"), ("inali", "ots"), ("otq", "ots")]:
        if norm(P.ZERO_SHOT[d].replace("\n", " ")) not in zs:
            fails.append(f"zero-shot del notebook no coincide: {d}")
        hdr = norm(P.FEW_HEADER[d].replace("\n", " ").replace(" Examples:", ""))
        if not any(hdr in t for t in fs):
            fails.append(f"few-shot del notebook no coincide: {d}")

    # 2) templates del Apéndice C: presentes en la extracción del PDF
    raw_path = SEARCH / "aclanthology-2025.findings-emnlp.867-raw.txt"
    if not raw_path.exists():
        fails.append(f"falta {raw_path}")
    else:
        raw = norm(raw_path.read_text(encoding="utf-8"))
        for d in [("ots", "inali"), ("ots+otq", "inali")]:
            for name, text in [
                ("zero-shot", P.ZERO_SHOT[d]),
                ("few-shot", P.FEW_HEADER[d]),
            ]:
                t = norm(text.replace("\n\n", " ").replace("\n", " "))
                t = t.replace(" Examples:", "")  # el andamio final del header
                if t not in raw:
                    fails.append(f"cadena del Apéndice C no encontrada: {d} {name}")

    if fails:
        print("FAIL")
        for f in fails:
            print(" -", f)
        sys.exit(1)
    print("PASS: 6 templates del notebook exactas, 4 cadenas del Apéndice C presentes")


if __name__ == "__main__":
    main()
