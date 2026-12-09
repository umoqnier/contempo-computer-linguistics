#!/usr/bin/env python3
"""Publica el adapter (el mejor seed, criterio pre-registrado en docs/PLAN.md)
en Hugging Face Hub como el normalizador del proyecto, con model card.

Repo destino: ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b.

Requiere token con write sobre la organización: `hf auth login` (verificado
2026-12-07: umoqnier es admin en ElotlMX). La model card se GENERA desde
out/scores.tsv y out/gen_meta.json — los números publicados son siempre los de
la corrida commiteada, no se escriben a mano.

Uso (cwd = proyecto/pipeline/):
    uv run --frozen --no-sync python publish_hub.py --seed 0 [--private] [--dry-run]
"""

import argparse
import json
import pathlib
import sys

import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "out"
ADAPTERS = OUT / "adapters"
BASE_MODEL = "unsloth/Qwen3.5-0.8B"
REPO_ID = "ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b"

CARD = """---
language:
- otq
- ots
license: apache-2.0
base_model: {base_model}
tags:
- lora
- peft
- otomi
- hñähñu
- orthographic-normalization
- text2text-generation
- low-resource
pipeline_tag: text2text-generation
---

# Normalizador ortográfico de otomí (LoRA sobre Qwen3.5-0.8B)

Adaptador LoRA (r=16, alpha=32, {trainable} params entrenables, {base_model}
congelado) para normalización ortográfica entre los estándares **OTS** (Estado
de México), **OTQ** (Querétaro) e **INALI** del otomí (hñähñu), en las cinco
direcciones del benchmark publicado de FSTs-vs-ICL (Findings of EMNLP 2025,
DOI 10.18653/v1/2025.findings-emnlp.867).

Entrenado con pares sintéticos FST→FST (py-elotl 0.1.1) sobre el corpus
`tsunkua` (elotl), excluyendo por completo el test/support set del paper.
Seed publicado: **{seed}** (criterio pre-registrado: menor WER medio en modo
completion sobre las 5 direcciones). {other_seeds_note}

## Cómo usar

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tok = AutoTokenizer.from_pretrained("{base_model}")
base = AutoModelForCausalLM.from_pretrained("{base_model}", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "{repo_id}").merge_and_unload().eval()

prompt = ZERO_SHOT_TEMPLATE + f"{{SRC}}: {{frase}}\\n\\n{{TGT}}: [Your prediction here]"
# ... generar con do_sample=True, temperature=0.2, top_p=0.9 y aplicar la
# limpieza: primera línea no vacía, recortar el prefijo de etiqueta del target,
# descartar ecos del stub, quitar comillas envolventes.
```

La forma recomendada de usarlo (con el protocolo completo: templates verbatim
de las 5 direcciones, sampling y parseo de la salida) es el notebook
`proyecto/normalizador_otomi.ipynb` del repositorio del proyecto, que además
incluye la demo interactiva y la evaluación reproducible.

## Resultados (WER / CER %, modo completion, seed publicado)

{scores_table}

Referencias: fila FST y mejor ICL de la Tabla 3 publicada; piso = el modelo
base sin entrenar en few-shot chat. El adapter supera el piso, el FST y el
mejor ICL en las cinco direcciones.

## Notas

- Los targets de entrenamiento son salida del FST py-elotl (decisión B): el
  modelo imita y suaviza al maestro FST; ver la memoria del proyecto para el
  análisis (incluido el leak 1/191 y su impacto medido de −0.03 pp).
- Los adapters de los otros seeds no se publican: quedan reconstruibles con el
  pipeline del repo (checksums en `adapters.sha256`).
- Curso: "Aproximaciones contemporáneas en la lingüística computacional",
  posgrado de Lingüística Aplicada 2027-1, UNAM. Corpus y normalizadores:
  [elotl](https://pypi.org/project/elotl/) (ElotlMX). Evaluación:
  [fstvsicl](https://github.com/MCL-Lab-mx/fstvsicl).
"""


def build_card(seed: int) -> str:
    scores = pd.read_csv(OUT / "scores.tsv", sep="\t")
    receipt = json.loads((ADAPTERS / f"seed{seed}" / "train_receipt.json").read_text())
    comp = scores[(scores["mode"] == "completion") & (scores["system"] != "base")]
    all_seeds = sorted(comp["system"].unique())
    lines = [
        "| dirección | WER | CER | FST | mejor ICL | piso |",
        "|---|---|---|---|---|---|",
    ]
    pub = comp[comp["system"] == f"seed{seed}"]
    for _, r in pub.iterrows():
        lines.append(
            f"| {r['direction']} | **{r['wer_mean']}** | **{r['cer_mean']}** |"
            f" {r['fst_wer']} | {r['best_icl_wer']} ({r['best_icl_model']}) | {r['floor_wer']} |"
        )
    sd = comp[comp["system"].str.startswith("seed")]["wer_sd"].mean()
    return CARD.format(
        base_model=BASE_MODEL,
        repo_id=REPO_ID,
        seed=seed,
        trainable=f"{receipt['trainable_params']:,}",
        other_seeds_note=(
            f"Seeds entrenados: {', '.join(all_seeds)} (sd media de WER entre seeds "
            f"{round(sd, 2)} pp; ver la memoria)."
        ),
        scores_table="\n".join(lines),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--repo", default=REPO_ID)
    ap.add_argument("--private", action="store_true")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="preparar carpeta y card localmente sin subir nada",
    )
    args = ap.parse_args()

    src = ADAPTERS / f"seed{args.seed}"
    if not (src / "adapter_model.safetensors").exists():
        sys.exit(f"no hay adapter en {src}")
    card = build_card(args.seed)
    (src / "README.md").write_text(card, encoding="utf-8")

    if args.dry_run:
        print(f"[dry-run] card escrita en {src}/README.md")
        print(card[:600])
        return

    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()
    orgs = {o["name"] for o in who.get("orgs", [])}
    org = args.repo.split("/")[0]
    if org not in orgs:
        sys.exit(f"el token autenticado ({who['name']}) no pertenece a {org}")
    api.create_repo(args.repo, private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(src),
        repo_id=args.repo,
        ignore_patterns=["train_receipt.json"],
        commit_message=f"normalizador otomi LoRA seed{args.seed}",
    )
    print(f"subido a https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
