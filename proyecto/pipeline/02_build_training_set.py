#!/usr/bin/env python3
"""Paso 02 — Set de entrenamiento LoRA a partir de los pares del paso 01.

Forma (diseño acordado en el estudio, rev 0):
 - Un solo pool mixto (las cinco direcciones) desde out/pairs/pairs.tsv
   (pares de la decisión B: ambos lados salida del FST py-elotl).
 - Los pares identidad (fuente == target) se sub-muestrean x0.1 de forma
   DETERMINISTA (sin RNG, reruns idénticos): se conserva el ejemplo sii
   sha1("<direccion>|<source_form>")[:8] como entero % 10 == 0.
 - El TEXTO del ejemplo es exactamente lo que el modelo verá en eval (modo
   completion, su "slot nativo"): prompt = template zero-shot publicado +
   "SRC: <source_form>\n\nTGT: [Your prediction here]" (P.build_prompt, los
   mismos bytes que el prompt de eval); completion = " " + la forma target.
   El espacio inicial pone la frontera prompt/completion en frontera de
   token: sin él, el tokenizador de TRL fusiona ']' con el primer carácter y
   se lo come en ~3% de las secuencias; la limpieza de eval quita el espacio
   de todos modos.
 - La pérdida cubre SOLO el completion (completion_only_loss en 03).

Salida: out/train_set.tsv (gitignored): direction, prompt, completion,
is_identity, text_index. Esperado con los datos pinneados y la regla de
contención del §2a de proyecto/README.md: 20,251 ejemplos (19,415 no-identity +
836 identity).

text_index es el número de TEXTO FUENTE del corpus del que viene cada ejemplo
(01 emite 6 filas por texto: 4 direcciones simples + 2 de la mixta OTS/OTQ, que
comparten texto pero no forma de entrada). 02 lo deriva de su posición de
entrada — el bloque de 6 es un invariante de `01`, se comprueba aquí — y NO lo
escribe 01: pares.tsv queda byte a byte igual. Sirve para una sola cosa: que 03
pueda partir train/dev POR TEXTO y no por ejemplo. Dividir por ejemplo deja los
hermanos del mismo texto en los dos lados y la curva de validación miente; en
este set son ~4.9 ejemplos por texto, así que la fuga por ejemplo es del 95 %.
No participa en el entrenamiento: 03 lo ignora salvo con --val-frac > 0.

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python 02_build_training_set.py
"""

import csv
import hashlib
import pathlib
import sys

import otomi_protocol as P

HERE = pathlib.Path(__file__).resolve().parent
PAIRS = HERE / "out" / "pairs" / "pairs.tsv"
OUT = HERE / "out" / "train_set.tsv"


def keep_identity(direction: str, source: str) -> bool:
    """Sub-muestra determinista 1-in-10 de los pares identidad (x0.1)."""
    h = hashlib.sha1(f"{direction}|{source}".encode()).hexdigest()
    return int(h[:8], 16) % 10 == 0


def main():
    test, support = (
        P.load_sets()
    )  # el support solo alimenta la plantilla few-shot (no se usa aquí)
    if not PAIRS.exists():
        sys.exit(f"no existe {PAIRS}: corre primero 01_build_pairs.py")
    rows = list(csv.DictReader(PAIRS.open(encoding="utf-8"), delimiter="\t"))
    # 01 emite los pares en bloques de 6 por texto fuente (ver el docstring del
    # paso 3 en 01_build_pairs.py: 4 direcciones simples + 2 de la mixta). El
    # invariante se comprueba: si alguien cambia DIRECTIONS, esto para aqui en vez
    # de repartir textos a medias y silenciar una fuga de validacion.
    assert len(rows) % 6 == 0, f"{len(rows)} filas: no son bloques de 6 por texto"
    cycle = tuple(r["direction"] for r in rows[:6])
    assert all(
        tuple(r["direction"] for r in rows[i : i + 6]) == cycle
        for i in range(0, len(rows), 6)
    ), "el ciclo de direcciones por bloque de 6 no es constante"
    out, n_id, n_id_kept = [], 0, 0
    per_dir = {}
    for pair_i, r in enumerate(rows):
        src, tgt = r["direction"].split("->")
        key = (src.lower(), tgt.lower())
        is_id = r["source_form"] == r["target_form"]
        if is_id:
            n_id += 1
            if not keep_identity(r["direction"], r["source_form"]):
                continue
            n_id_kept += 1
        prompt = P.build_prompt("zero-shot", key, support, r["source_form"])
        out.append(
            {
                "direction": r["direction"],
                "prompt": prompt,
                # el espacio inicial: ver docstring (frontera de token)
                "completion": " " + r["target_form"],
                "is_identity": int(is_id),
                # nº de texto fuente (bloque de 6 filas de pairs.tsv) — ver docstring
                "text_index": pair_i // 6,
            }
        )
        per_dir[r["direction"]] = per_dir.get(r["direction"], 0) + 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "direction",
                "prompt",
                "completion",
                "is_identity",
                "text_index",
            ],
            delimiter="\t",
        )
        w.writeheader()
        w.writerows(out)
    print(
        f"{OUT}: {len(out)} ejemplos "
        f"(no-identity {len(out) - n_id_kept}, identity conservados {n_id_kept}/{n_id})"
    )
    for d, n in sorted(per_dir.items()):
        print(f"  {d}: {n}")


if __name__ == "__main__":
    main()
