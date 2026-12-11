# ---
# jupyter:
#   jupytext:
#     formats: py:percent,ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Normalizador ortográfico de otomí
#
# Este notebook presenta el adaptador LoRA de Qwen3.5-0.8B para normalizar
# entre OTS, OTQ e INALI. Incluye tres ejemplos del conjunto de prueba, una
# entrada manual y los resultados completos de referencia.
#
# La inferencia sigue el protocolo de completion de texto plano publicado en
# `otomi_protocol.py`; no se aplica la plantilla de chat del tokenizer. El
# modelo y el adaptador están disponibles en
# [Hugging Face](https://huggingface.co/ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b).
# Repositorio de codigo en: https://github.com/umoqnier/contempo-computer-linguistics/
#
# **Google Colab:** selecciona un runtime con GPU y ejecuta las celdas desde
# el inicio. La primera sección clona el repositorio y el benchmark requerido.
# La evaluación completa se muestra como referencia y no vuelve a generar las
# 191 frases.

# %% [markdown]
# ## Preparar Colab: scripts y datos
#
# El notebook se entrega por Classroom, separado del repositorio. Ejecuta esta
# celda una vez en un runtime nuevo de Colab: clona el proyecto y `fstvsicl`,
# cambia al commit fijado por el estudio e instala las dependencias de
# inferencia y los kernels CUDA optimizados, sin reemplazar el PyTorch del
# runtime.

# %%
# %cd /content
# !git clone --branch feature/final-project https://github.com/umoqnier/contempo-computer-linguistics
# %cd /content/contempo-computer-linguistics
# !git clone https://github.com/MCL-Lab-mx/fstvsicl

# %%
# %pip install "transformers>=5.17.0" "peft>=0.22.0" "jiwer>=4.0.0"

# %%
import sys
from pathlib import Path

ROOT = Path.cwd()
PIPELINE = ROOT / "proyecto" / "pipeline"
OUT = PIPELINE / "out"
sys.path.insert(0, str(PIPELINE))

# %% [markdown]
# ## Preparación y datos
#
# El conjunto de prueba contiene 191 oraciones y el de apoyo 10. Los datos
# `fstvsicl/` no se incluyen en el repositorio del proyecto; la celda anterior
# los clona en el commit fijado. Los resultados completos guardados en
# `pipeline/out/scores.tsv` se muestran como referencia y no se recalculan
# aquí.

# %%
import os
import subprocess
import sys
from pathlib import Path

import otomi_protocol as P
import pandas as pd
import torch
from IPython.display import Image, Markdown, display

test, support = P.load_sets()
scores = pd.read_csv(OUT / "scores.tsv", sep="\t")

assert len(test) == 191, f"Se esperaban 191 ejemplos de prueba; hay {len(test)}."
assert len(support) == 10, f"Se esperaban 10 ejemplos de apoyo; hay {len(support)}."
print(f"Prueba: {len(test)} ejemplos | Apoyo: {len(support)} ejemplos")

# %% [markdown]
# ## A. Inferencia y parseo
#
# El adapter se carga desde HF Hub. Para una ejecución sin conexión, establece
# `OTOMI_ADAPTER_PATH` antes de abrir Jupyter con la ruta local del adapter.
# Se generan solo tres ejemplos para que la demostración sea breve. El parser
# conserva la primera línea no vacía y quita las etiquetas de salida.

# %%
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = "unsloth/Qwen3.5-0.8B"
ADAPTER_ID = "ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b"
ADAPTER_SOURCE = os.environ.get("OTOMI_ADAPTER_PATH", ADAPTER_ID)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if DEVICE.type == "cuda":
    DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
else:
    DTYPE = torch.bfloat16

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.padding_side = "left"
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=DTYPE).to(DEVICE).eval()
model = PeftModel.from_pretrained(base, ADAPTER_SOURCE).eval()
BATCH_SIZE = 8 if DEVICE.type == "cuda" else 1

print(f"Dispositivo: {DEVICE} | dtype: {DTYPE} | adapter: {ADAPTER_SOURCE}")


# %%
def generate_batch(sentences, direction, seed=42):
    """Genera y parsea un grupo de frases con el protocolo del proyecto."""
    if direction not in P.DIRECTIONS:
        raise ValueError(f"Dirección no soportada: {direction}")
    if not sentences:
        return []

    prompts = [
        P.build_prompt("zero-shot", direction, support, sentence)
        for sentence in sentences
    ]
    torch.manual_seed(seed)
    if DEVICE.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    rows = []
    for start in range(0, len(prompts), BATCH_SIZE):
        batch = prompts[start : start + BATCH_SIZE]
        encoded = tokenizer(batch, return_tensors="pt", padding=True).to(DEVICE)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=256,
                do_sample=True,
                temperature=0.2,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = generated[:, encoded.input_ids.shape[1] :]
        raw_outputs = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        for raw in raw_outputs:
            rows.append(
                {
                    "raw": raw,
                    "parsed": P.parse_model_response(raw, direction[1]),
                    "parse_mode": P.classify_parse_mode(raw, direction[1]),
                }
            )
    return rows


# %% [markdown]
# ### Ejemplos del conjunto de prueba
#
# Se generan tres ejemplos de distintas direcciones. La referencia (`gold`)
# proviene del mismo renglón del conjunto de prueba. **Esto puede tomar un rato, paciencia :)**

# %%
DEMO_CASES = [
    (("ots", "otq"), 0),
    (("inali", "ots"), 30),
    (("ots+otq", "inali"), 80),
]

for example_number, (direction, test_index) in enumerate(DEMO_CASES, start=1):
    source = P.source_column(test, direction[0])
    gold = P.gold_column(test, direction)
    result = generate_batch(
        [source[test_index]],
        direction,
        seed=42 + example_number,
    )[0]
    print(f"\nEjemplo {example_number} · {'→'.join(direction)}")
    print(f"Entrada: {source[test_index]}")
    print(f"Salida cruda: {result['raw'].strip()}")
    print(f"Normalización: {result['parsed']}")
    print(f"Referencia: {gold[test_index]}")

# %% [markdown]
# ## B. Probar una frase propia
#
# La celda usa `input()` para probar una frase OTS→OTQ. Para otra dirección,
# cambia `DIRECTION` y escribe una frase en su norma de origen.

# %%
DIRECTION = ("ots", "otq")
# Ejemplos OTS del conjunto de prueba; copia uno en la entrada:
# "panteón ga dó"
# "ebu̱ bi dädi ra Cihuacóatl:"
# "da tjuts'i ya nkjot'ijñä ( )"
sentence = input("Escribe una frase OTS para normalizar a OTQ: ").strip()
if sentence:
    result = generate_batch([sentence], DIRECTION, seed=2026)[0]
    print(f"Entrada: {sentence}")
    print(f"Salida cruda: {result['raw'].strip()}")
    print(f"Normalización: {result['parsed']}")
else:
    print("No se ingresó texto; no se generó una predicción.")

# %% [markdown]
# ## C. Resultados completos de referencia
#
# Esta tabla procede de la corrida de los tres seeds sobre las 191 frases por
# dirección. Se muestra como texto y no vuelve a ejecutar el modelo.

# %%
full_completion = scores[
    (scores["mode"] == "completion") & scores["system"].str.startswith("seed")
][
    [
        "system",
        "direction",
        "wer_mean",
        "cer_mean",
        "fst_wer",
        "best_icl_wer",
        "best_icl_model",
        "floor_wer",
    ]
].rename(
    columns={
        "system": "seed",
        "direction": "dirección",
        "wer_mean": "WER LoRA %",
        "cer_mean": "CER LoRA %",
        "fst_wer": "WER FST %",
        "best_icl_wer": "WER mejor ICL %",
        "best_icl_model": "mejor modelo ICL",
        "floor_wer": "WER piso %",
    }
)
print(full_completion.to_string(index=False))

# %% [markdown]
# ### Figuras del proyecto
#
# Las figuras se generan con `pipeline/make_figures.py` y se reutilizan aquí
# para mantener una sola implementación de las visualizaciones.

# %%
for figure_name in ("learning-curves.png", "wer-by-direction.png"):
    figure_path = OUT / "figures" / figure_name
    if not figure_path.is_file():
        raise FileNotFoundError(
            f"No existe {figure_path}; genera las figuras con make_figures.py."
        )
    display(Markdown(f"**{figure_name}**"))
    display(Image(filename=str(figure_path)))

# %% [markdown]
# ### Verificación del parser
#
# Esta celda ejecuta los casos límite documentados: continuación de turnos,
# etiquetas, eco del stub, comillas y respuestas vacías. Ningún modelo se carga
# para esta prueba.

# %%
parse_test = subprocess.run(
    [sys.executable, "test_parse.py"],
    cwd=PIPELINE,
    capture_output=True,
    text=True,
    check=True,
)
print(parse_test.stdout.strip())

# %% [markdown]
# ## Referencias y alcance
#
# - Modelo: [Qwen3.5-0.8B](https://huggingface.co/unsloth/Qwen3.5-0.8B) con el
#   [adapter LoRA publicado](https://huggingface.co/ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b).
# - Evaluación y plantillas: benchmark `FSTs vs ICL`, Findings of EMNLP 2025,
#   [DOI 10.18653/v1/2025.findings-emnlp.867](https://doi.org/10.18653/v1/2025.findings-emnlp.867).
# - Los ejemplos generados son demostrativos; los resultados principales son
#   los de la evaluación completa y sus tres seeds que aparecen arriba.
