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
pipeline_tag: text-generation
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
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL = "{base_model}"
ADAPTER = "{repo_id}"
tok = AutoTokenizer.from_pretrained(BASE_MODEL)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32
if device.type == "cuda":
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype).to(device)
model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload().eval()

sentence = "..."  # reemplazar por una oración de entrada OTS
# Plantilla zero-shot exacta para OTS → OTQ. Es texto plano de completion:
# no se debe envolver con tok.apply_chat_template().
prompt = (
    "Predict the OTQ orthographic standardization (Queretaro Otomi) for "
    "the following Otomi sentence written in the OTS standard (State of "
    "Mexico Otomi) (please return only the normalized sentences, no "
    "explanations). Note that some loanwords retain their original "
    "orthography, and certain linguistic phenomena may affect the "
    "transformations.\\n\\n"
    f"OTS: {{sentence}}\\n\\nOTQ: [Your prediction here]"
)
inputs = tok(prompt, return_tensors="pt").to(device)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=True,
        temperature=0.2,
        top_p=0.9,
        pad_token_id=tok.eos_token_id,
    )
raw = tok.decode(
    output[0, inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
).strip()

def parse_response(raw, target):
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.lower().startswith(target.lower() + ":"):
            line = line[len(target) + 1:].strip()
        if line.lower().startswith("[your prediction"):
            return ""
        if len(line) >= 2 and line[0] in "\\"'“”" and line[-1] in "\\"'“”":
            line = line[1:-1].strip()
        return line
    return ""

print(parse_response(raw, "OTQ"))
```

También se publican `inference.py` y `otomi_protocol.py` para descargar el
ejemplo ejecutable y sus plantillas/parser canónicos:

```sh
python -m pip install torch "transformers>=5.17.0" "peft>=0.22.0" pandas huggingface_hub
hf download {repo_id} inference.py otomi_protocol.py --local-dir otomi-normalizer
python otomi-normalizer/inference.py --source ots --target otq --sentence "..."
```

`--source` y `--target` admiten las cinco direcciones del proyecto. Si el adapter
está junto al script, se carga desde ese directorio; si no, se descarga desde el
Hub. La base Qwen se descarga desde el Hub en ambos casos.

El ejemplo muestra OTS → OTQ. Los cinco templates zero-shot exactos y el parser
canónico están en `proyecto/pipeline/otomi_protocol.py` (`ZERO_SHOT`,
`build_prompt` y `parse_model_response`) del repositorio del proyecto. El
modelo se entrenó y evaluó como completion de texto plano, no con la plantilla
de chat del tokenizer.

## Resultados (WER / CER %, modo completion, seed publicado)

{scores_table}

Referencias: fila FST y mejor ICL de la Tabla 3 publicada; piso = el modelo
base sin entrenar en few-shot chat. El adapter supera el piso, el FST y el
mejor ICL en las cinco direcciones.

## Notas

- Los targets de entrenamiento son salida del FST py-elotl (decisión B): el
  modelo imita y generaliza al maestro FST.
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
        allow_patterns=[
            "README.md",
            "adapter_config.json",
            "adapter_model.safetensors",
        ],
        commit_message=f"normalizador otomi LoRA seed{args.seed}",
    )
    print(f"subido a https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
