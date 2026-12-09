# Normalización ortográfica del otomí con LoRA — guía de ejecución end-to-end

Pipeline completo: síntesis de pares FST → set de entrenamiento → fine-tuning
LoRA de `unsloth/Qwen3.5-0.8B` → generación (5 direcciones × completion/chat ×
{base sin entrenar, seeds entrenados}) → puntuación WER/CER contra los
baselines publicados. Plan completo y decisiones: [`../docs/PLAN.md`](../docs/PLAN.md).

| Paso | Script | Dónde corre | Tiempo |
|---|---|---|---|
| Validaciones de fidelidad | `verify_prompts.py`, `check_evaluator.py`, `test_parse.py` | laptop o izta (CPU) | segundos |
| 01 Pares FST + exclusión | `01_build_pairs.py` | laptop o izta (CPU) | ~2 min |
| 02 Set de entrenamiento | `02_build_training_set.py` | laptop o izta (CPU) | ~10 s |
| Auditoría de leak | `leak_audit.py` | donde exista `out/train_set.tsv` (CPU) | ~10 s |
| 03 Entrenamiento LoRA | `03_train_lora.py` | **izta (GPU)** (smoke: también GPU) | ~76 min/seed |
| 04 Generación | `04_generate.py` | **izta (GPU)** | ~1 h (40 archivos) |
| 05 Puntuación | `05_score.py` | izta (CPU) | ~1 min |
| Figuras | `make_figures.py` | donde haya `out/scores.tsv` | ~10 s |
| Publicación HF | `publish_hub.py` | laptop (red + token) | ~5 min |

**Regla de máquina (decisión 2026-12-07):** en la laptop (`arrakis`, CPU) NO
se entrena ni se genera — ediciones, validaciones, datos, figuras y redacción.
Todo lo que toca el modelo (incluso el smoke) corre en la RTX 3090 de `izta`.

## 0. Regla uv que no se puede romper

`uv run` re-sincroniza el entorno y, **sin el `--extra`, revierte torch a la
variante CUDA de PyPI** (rompe el entorno CPU y esconde cambios). Por eso:

```sh
# UNA vez por máquina, tras clonar/pull:
uv sync --frozen --extra cpu      # laptop arrakis
uv sync --frozen --extra cu130    # desktop izta (CUDA 13)

# SIEMPRE que se corre algo:
uv run --frozen --no-sync python <script>.py
```

Si alguna vez se omitió `--no-sync`, reparar con el `uv sync --frozen --extra …`
de la máquina y seguir.

## 1. Clonar y preparar izta

```sh
# en izta
git clone git@github.com:umoqnier/contempo-computer-linguistics.git ~/devel/contempo-computer-linguistics
cd ~/devel/contempo-computer-linguistics
git checkout feature/final-project
uv sync --frozen --extra cu130

# datos de evaluación (mismo commit pinned que la laptop; ver data/index.md)
git clone https://github.com/MCL-Lab-mx/fstvsicl
git -C fstvsicl checkout 19913d7fcb256eba3512d3c4240a59f1ee40ff81
sha256sum fstvsicl/normalization/sentence_sets/oto_test_set.tsv \
          fstvsicl/normalization/sentence_sets/oto_support_set.tsv \
          fstvsicl/normalization/ICL_orthography_normalizer.ipynb \
          fstvsicl/normalization/Evaluation.ipynb
# los 4 hashes deben cuadrar con data/index.md
```

El corpus de entrenamiento (`tsunkua`) no se descarga: viene dentro del paquete
`elotl` 0.1.1 del lock y se lee con la API oficial (`elotl.corpus.load`).

**Pesos base:** en izta viven en el hub store compartido (solo lectura; offline
para no tocar `.lock` de root):

```sh
cd proyecto/pipeline
export HF_HUB_OFFLINE=1
export HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface  # = $TETRA_SSD/models/.cache/huggingface
```

Si `from_pretrained("unsloth/Qwen3.5-0.8B")` falla con offline (blobs
desalojados): `unset HF_HUB_OFFLINE` una vez para re-descargar (~1.7 GB) y
volver a exportarlo.

## 2. Validaciones (baratas; correr primero, siempre)

Desde `proyecto/pipeline/`:

```sh
uv run --frozen --no-sync python verify_prompts.py    # FIDELIDAD DE LOS PROMPTS
uv run --frozen --no-sync python check_evaluator.py   # FIDELIDAD DEL EVALUADOR
uv run --frozen --no-sync python test_parse.py        # casos del parseo de salida
uv run --frozen --no-sync python 05_score.py --check-teacher  # FIDELIDAD DEL MAESTRO FST
uv run --frozen --no-sync python leak_audit.py        # AUDITORÍA DE LEAK (tras 01+02)
```

Salidas esperadas (verificadas en la laptop el 2026-12-07):

- `PASS: 6 templates del notebook exactas, 4 cadenas del Apéndice C presentes`
- `PASS 44  FAIL 0  no-file 1` + `FIDELIDAD DEL EVALUADOR: MET`
- `PASS: 14 casos de modo+parse, 3 extra, invariantes OK`
- tabla de 5 filas `PASS` + `FIDELIDAD DEL MAESTRO FST: MET`
- `AUDITORÍA DE LEAK: MET` (0 hits en canales sources y targets)

Escriben `out/evaluator_check.tsv`, `out/fst_teacher_check.tsv` y
`out/leak_audit.tsv` (commiteables).

## 2b. Set de entrenamiento: SFT con el template publicado (+ ejemplos)

**Qué estamos haciendo, explícito**: SFT (*Supervised Fine-Tuning*) en formato
prompt→completion. Se ajustan adapters LoRA (r=16, α=32) sobre
`unsloth/Qwen3.5-0.8B` con `SFTTrainer` de TRL y `completion_only_loss=True`
(`03_train_lora.py`): cada ejemplo es un par (prompt, completion) y la pérdida
cubre SOLO el completion. No es RL, no es pretraining, no es traducción par-crudo.

**De dónde sale el template (procedencia)**: NO diseñamos un prompt nuevo. El
template es el prompt publicado del paper "FSTs vs ICL" (Findings of EMNLP 2025,
DOI 10.18653/v1/2025.findings-emnlp.867), copiado verbatim de dos fuentes del
repo `fstvsicl` (commit pinned `19913d7fcb256eba3512d3c4240a59f1ee40ff81`):

- el notebook `fstvsicl/normalization/ICL_orthography_normalizer.ipynb` (3 direcciones: OTS→OTQ, INALI→OTS, OTQ→OTS), y
- el Apéndice C del paper (2 direcciones: OTS→INALI y la mixta OTS+OTQ→INALI, incluida su minúscula inicial tal cual impresa).

El código que los fija es `ZERO_SHOT`/`FEW_HEADER`/`FEW_TASK`/`build_prompt` en
`pipeline/otomi_protocol.py`, y la identidad byte-a-byte contra el notebook
publicado la audita `verify_prompts.py` (PASS en el repo). Reusar el template
—no inventar uno— es lo que hace que nuestros números sean comparables con la
Tabla 3 del paper y que entrenamiento y evaluación usen EXACTAMENTE los mismos
bytes. Nota: el entrenamiento NO usa plantilla de chat (no hay markers ChatML
de roles); es texto crudo modo completion. El modo `chat` de `04_generate.py`
existe solo para la comparación mismo-protocolo con el piso sin entrenar.

**Anatomía del template (zero-shot, el que se entrena)**:

```text
<instrucción: qué norma predecir + nota del paper>

<FUENTE>: <oración en la norma origen>

<TARGET>: [Your prediction here]        ← el prompt TERMINA aquí;
```

el modelo debe CONTINUAR escribiendo la oración normalizada. La etiqueta
`<TARGET>:` antes del slot es el mecanismo de condicionamiento de la dirección
(un solo adapter sirve a las 5 direcciones).

**Ejemplo real 1 — par de entrenamiento completo (OTS→INALI, fila de
`out/train_set.tsv`)**. El prompt (sin pérdida):

```text
Predict the INALI orthographic standardization for the following Otomi sentence written in the OTS standard (State of Mexico Otomi) ( please return only the normalized sentences, no explanations). Note that some loanwords retain their original orthography, and certain linguistic phenomena may affect the transformations.

OTS: zo̱, da zot'i ri ndäte ne ri ngo̱k'ei yabu̱ xa ñ'u̱. majye̱gi nugi zo̱ ne da zät'i ma ndäte.

INALI: [Your prediction here]
```

y el completion (la ÚNICA parte con pérdida; obsérvese el espacio inicial, que
fija la frontera prompt/completion en frontera de token, y el cambio
`majye̱gi→mahye̱gi` que el FST enseña):

```text
 zo̱, da zot'i ri ndäte ne ri ngo̱k'ei yabu̱ xa ñ'u̱. mahye̱gi nugi zo̱ ne da zät'i ma ndäte.
```

**Ejemplo real 2 — dirección mixta OTS+OTQ→INALI** (instrucción en minúscula
verbatim del Apéndice C; la línea de prueba se etiqueta `Sentence:`, no `OTS:`):

```text
predict the INALI orthographic standardization for the following sentence. The sentence originates from either the OTS (State of Mexico Otomi) or OTQ (Queretaro Otomi) standards, but its source is unspecified. Return only the standardized sentence without any explanation.

Sentence: -pasadores: "ya nts'äza xi mra nts'u̱t'i mi t'e̱ni ko n'a ra t'e̱nga ts'u̱t'a bo̱kja mi tjutuabi ra ballesta".

INALI: [Your prediction here]
```

**Ejemplo real 3 — setting few-shot (10 shots del support set; solo evaluación)**:

```text
Below are examples of orthographic conversions of strings from the OTS standard (State of Mexico Otomi) to the OTQ standard (Queretaro Otomi) for the Otomi language. Note that some loanwords retain their original orthography, and certain linguistic phenomena may affect the transformations.

Examples:

1. OTS: r'atsa noya ra sahagún: ndäxkjua k'oi florentino. je̱m'i xiii, xe̱ni xiii (versión del náhuatl por ángel ma. garibay k.).
OTQ: r'atsa noya ra sahagún: ndäxjua k'oi florentino. he̱m'i xiii, xe̱ni xiii (versión del náhuatl por ángel ma. garibay k.).

2. OTS: nubia ri nt'ode neje mar'a ya ñ'o̱jo̱ ne ya b'e̱jña ndeznä: ja ra yancuic tlahtolli, r'ayo noya.
OTQ: nubia ri nt'ode nehe mar'a ya ñ'o̱ho̱ ne ya b'e̱hña ndeznä: ha ra yancuic tlahtolli, r'ayo noya.

[... shots 3-10 ...]

Task:

Using these examples as a guide, predict the OTQ orthographic standardization for the following sentence. Return only the standardized sentence without any explanation.

OTS: <oración a evaluar>

OTQ: [Your prediction here]
```

Flujo de construcción, con números verificados en la laptop (2026-12-07):

1. **Corpus**: `tsunkua` vía la API de elotl → 4,923 filas otomí (texto, variante, documento; NO se usan como targets: decisión B).
2. **Exclusión nivel 1**: se descarta quien coincida (NFC+casefold+espacios) con cualquier celda del test/support → −276 (incluye duplicados intra-corpus).
3. **Exclusión nivel 2** (nueva en este experimento): se descarta quien tenga una forma FST que colisione con una cadena del eval (inputs+gold de las 5 direcciones + support) → −1 (la fila que el estudio registró como leak medido: tsunkua.csv:959). Sobreviven **4,646** textos.
4. **Pares por FST**: cada texto pasa por los tres normalizadores py-elotl (ots/inali/otq) y se generan los pares (FST_fuente → FST_target) de las 5 direcciones → 27,081 pares (no-identity 3,801/4,126/3,846/3,846/3,846).
5. **Sub-peso de identidades**: los pares donde la norma fuente no cambia nada se conservan 1-in-10 (hash determinista, sin RNG) — enseñan dónde NO reescribir sin inundar el set.
6. **Forma de SFT**: cada ejemplo se escribe como (prompt, completion) con el template verbatim de arriba (misma llamada `P.build_prompt("zero-shot", ...)` en entrenamiento y evaluación) y `completion_only_loss`: el modelo aprende a generar la oración normalizada, no a recitar el prompt. **Sí, es SFT** (instrucción → respuesta), no un par de traducción crudo.

¿Por qué el prompt está en el texto de entrenamiento? Tres razones, en orden de peso:

- **Sin el prompt, los pares crudos son ambiguo**: un mismo texto fuente tiene targets DISTINTOS según la dirección (p. ej. `X→OTS` y `X→OTQ` salen diferentes). Medido sobre el set actual: **921 de 8,288 sources (11%) tienen 2 targets distintos**; un modelo entrenado con pares crudos recibe objetivos contradictorios para la misma entrada. La dirección SOLO se especifica por el prompt.
- **Consistencia train/test**: el prompt de entrenamiento es el template zero-shot publicado, byte a byte igual al que verá en evaluación (`P.build_prompt` es la misma llamada en ambos lados). Si entrenáramos pares crudos y evaluáramos con prompt (o viceversa), habría desajuste de formato — una de las causas de fallo del piso sin entrenar.
- **Costo nulo**: la pérdida es solo sobre el completion; el prompt funciona como condición (input), exactamente como en cualquier modelo instruction-tuned.

La alternativa "pares crudos sin prompt" existe solo como modelo de traducción automática norma-a-norma con tarea única por dirección (un adapter por dirección); sería más caro y respondería otra pregunta. La memoria documenta esta decisión.

## 3. Datos y set de entrenamiento (CPU, deterministas)

```sh
uv run --frozen --no-sync python 01_build_pairs.py       # out/pairs/pairs.tsv (+audit)
uv run --frozen --no-sync python 02_build_training_set.py  # out/train_set.tsv
```

Esperado con los datos pinneados (verificado en la laptop 2026-12-07):

- `01`: 4,646 textos sobrevivientes (−276 crudos, −1 colisión FST-out); pares
  no-identity 3,801 / 4,126 / 3,846 / 3,846 / 3,846; gate de señal 5/5;
  acuerdos 0.704 (Mezquital↔FST_inali) y 0.258 (Edomex↔FST_ots).
- `02`: **20,256 ejemplos** (19,420 no-identity + 836 identity).

Diferencias contra el registro del estudio (4,647 textos / 20,262 ejemplos):
exactamente la fila del leak (tsunkua.csv:959) removida por la exclusión de
nivel 2 — 6 ejemplos menos. `out/pairs/audit.tsv` ya NO es idéntico celda a
celda al del registro (cambia la fila `n_dropped_fst_collision` y los conteos
de la fila removida); la auditoría vigente es `out/leak_audit.tsv`.

## 4. Smoke en GPU (minutos; antes de la corrida completa)

```sh
uv run --frozen --no-sync python 03_train_lora.py --seed 0 --smoke
uv run --frozen --no-sync python 04_generate.py --systems base seed0 \
    --directions ots2otq --limit 3 --modes completion
```

Qué valida: el mecanismo de entrenamiento (5 pasos sobre 512 ejemplos; el
receipt debe reportar **10,822,656 params entrenables**), y la generación con
parseo — inspeccionar `out/predictions/completion__seed0__ots2otq.tsv`: las
columnas `output_raw` / `output_parsed` / `parse_mode` deben estar pobladas.
Con el adapter del smoke (5 pasos) las predicciones serán basura: el smoke
prueba tubería, no calidad. Borrar después el smoke:
`rm -rf out/adapters/seed0 out/predictions` (el `seed0` real se entrena en 03
completo; `04` es resumible solo si NO se borró).

## 5. Corrida completa en izta (GPU, ~6-7 h de máquina)

Entrenamiento de 3 seeds + generación de los 40 archivos (2 modos × 4 sistemas
[base, seed0-2] × 5 direcciones). El sistema `base` es el **baseline sin
entrenar regenerado de este experimento** (mismos pesos, protocolo y versiones
que las filas entrenadas):

```sh
cd ~/devel/contempo-computer-linguistics/proyecto/pipeline
export HF_HUB_OFFLINE=1 HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface
nohup sh -c 'uv run --frozen --no-sync python 01_build_pairs.py \
  && uv run --frozen --no-sync python 02_build_training_set.py \
  && uv run --frozen --no-sync python leak_audit.py \
  && for s in 0 1 2; do uv run --frozen --no-sync python 03_train_lora.py --seed $s || exit 1; done \
  && uv run --frozen --no-sync python 04_generate.py --seeds 0 1 2 \
  && uv run --frozen --no-sync python 05_score.py \
  && uv run --frozen --no-sync python make_figures.py' > run.log 2>&1 &
```

Monitor (ssh izta; el trabajo sobrevive a cerrar el ssh):

```sh
cd ~/devel/contempo-computer-linguistics/proyecto/pipeline
tr '\r' '\n' < run.log | grep -aE "guardado en|GENERACIÓN COMPLETA|Traceback|FIDELIDAD|gate" | tail
tr '\r' '\n' < run.log | grep -a "%|" | tail -1        # barra viva
ls out/adapters/seed*/adapter_model.safetensors 2>/dev/null   # 1 por seed terminado
ls out/predictions/*.tsv 2>/dev/null | wc -l          # de 40
pgrep -af "train_lora|04_generate" | grep -v grep     # vacío + sin COMPLETA = murió
```

Resumen de tiempos del registro: 3,801 pasos/seed a ~1.2 s/it ≈ 76 min/seed;
generación 0.16-0.21 s/frase (batch 32, padding a la izquierda).

**Resumir:** `04` salta los `out/predictions/*.tsv` existentes (solo re-corre
`04`… `make_figures` si murió en generación). `03` NO es resumible a mitad de
seed: re-corre solo el seed caído; los adapters buenos no se tocan. Un solo
trabajo a la vez en la 3090.

**Criterios de aceptación** (en `run.log` / `out/scores.tsv`):

- cada seed termina con `adapter guardado en …/seed<S>` y receipt con loss
  final ≈ 0;
- `GENERACIÓN COMPLETA` y 40/40 TSV;
- la tabla: los 5 WER completion de cada seed **por debajo de las filas `base`
  del mismo experimento** (comparación principal); expected value cerca del
  registro de nov (4.46/3.51/5.10/4.67/4.72, sd ≤0.6; versiones nuevas pueden
  mover ±~1 pp sin invalidar);
- `leak_audit.py` en `run.log`: `AUDITORÍA DE LEAK: MET` (0 hits, ambos canales);
- `05` también escribe `out/parse_modes.tsv` (auditoría del parseo; en el
  adapter domina `clean`, en `base` completion se esperan `cot-leak`/`stub-echo`).

## 6. Selección del mejor seed y colección

Criterio pre-registrado (docs/PLAN.md §5b): **menor WER medio en modo
completion sobre las 5 direcciones**:

```sh
uv run --frozen --no-sync python - <<'PY'
import pandas as pd
s = pd.read_csv("out/scores.tsv", sep="\t")
c = s[(s["mode"] == "completion") & s["system"].str.startswith("seed")]
print(c.groupby("system")["wer_mean"].mean().sort_values())
PY
sha256sum out/adapters/seed*/adapter_model.safetensors > out/adapters.sha256
```

Artefactos **pequeños** commiteables (push desde izta → `git pull` en la
laptop): `out/pairs/audit.tsv`, `out/pairs/sample_diffs.tsv`,
`out/evaluator_check.tsv`, `out/fst_teacher_check.tsv`, `out/leak_audit.tsv`,
`out/scores.tsv`, `out/scores_long.tsv`, `out/parse_modes.tsv`,
`out/predictions/gen_meta.json`, `out/adapters.sha256`, `out/figures/*.png`,
`run.log` (si < 5 MB).

Pesados gitignored (se quedan en izta): `pairs.tsv`, `train_set.tsv`,
`out/adapters/`, `out/predictions/*.tsv`. El adapter **publicado** (el mejor
seed) viaja a la laptop para publicar y para el notebook sin depender del Hub:

```sh
# en la laptop (nómbrese S el mejor seed; ajusta la ruta remota a tu checkout real en izta)
mkdir -p proyecto/pipeline/out/adapters
rsync -av izta:devel/contempo-computer-linguistics/proyecto/pipeline/out/adapters/seedS/ \
      proyecto/pipeline/out/adapters/published/
```

## 7. Publicar el normalizador en HF (laptop)

Repo destino: **`ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b`** (admin
verificado 2026-12-07). La model card se genera desde `out/scores.tsv` — los
números publicados son los de la corrida commiteada:

```sh
uv run --frozen --no-sync hf auth login     # token con write sobre ElotlMX (una vez)
cd proyecto/pipeline
uv run --frozen --no-sync python publish_hub.py --seed S --dry-run  # previsualiza card
uv run --frozen --no-sync python publish_hub.py --seed S
```

Verificación post-subida (prueba de que la investigadora carga con una línea,
sin nada local; el base se resuelve desde el Hub):

```python
# uv run --frozen --no-sync python -
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
tok = AutoTokenizer.from_pretrained("unsloth/Qwen3.5-0.8B")
base = AutoModelForCausalLM.from_pretrained("unsloth/Qwen3.5-0.8B", dtype="bfloat16")
model = PeftModel.from_pretrained(base, "ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b").merge_and_unload().eval()
```

(En la laptop del agente, `~/.cache/huggingface` es de solo lectura por el
sandbox: exportar `HF_HOME=$PWD/proyecto/pipeline/out/hf-cache`. En la shell
normal del usuario no hace falta.)

## 8. Notebook entregable (pendiente — Fase 6)

`proyecto/normalizador_otomi.ipynb` (aún no creado) se ejecuta con el kernel de
este entorno: desde la raíz del repo,
`uv run --frozen --no-sync jupyter lab`. Su corrida de referencia con outputs
se ejecuta en izta (nbconvert) y el `.ipynb` se rsync-a de vuelta para
commitearse, por la regla de máquina de arriba.

## 9. Mapa de artefactos

```
proyecto/pipeline/
├── otomi_protocol.py        # prompts, parseo, métricas, Tabla 3 — fuente única
├── verify_prompts.py        # fidelidad de los prompts (PASS/FAIL, sin archivo)
├── check_evaluator.py       # fidelidad del evaluador   → out/evaluator_check.tsv
├── test_parse.py            # casos del parseo de salidas
├── 01_build_pairs.py        # → out/pairs/{pairs,audit,sample_diffs}.tsv (exclusión 2 niveles)
├── 02_build_training_set.py # → out/train_set.tsv
├── leak_audit.py            # → out/leak_audit.tsv (0 hits en sources y targets)
├── 03_train_lora.py         # → out/adapters/seed{S}/ (+train_receipt.json)
├── 04_generate.py           # → out/predictions/<mode>__<sys>__<dir>.tsv (raw/parsed/mode) + gen_meta.json
├── 05_score.py              # → out/{scores,scores_long,parse_modes}.tsv; --check-teacher → fst_teacher_check.tsv
├── make_figures.py          # → out/figures/{wer-by-direction,mode-gap}.png
└── publish_hub.py           # adapter + model card → HF Hub
```

Ignorados (regenerables/pesados): `pairs.tsv`, `train_set.tsv`, `adapters/`,
`predictions/*.tsv`, `hf-cache/`, `run.log`. Commiteables: el resto de
`out/` (ver `.gitignore` raíz, que lista las excepciones).

## 10. Números de referencia (registro del estudio, nov 2026)

WER % modo completion, media de 3 seeds (fuente: `scores.tsv` del estudio en
`.science/…/promoted/03-lora-training/`):

| dirección | LoRA | FST publicado | mejor ICL | piso few-shot |
|---|---|---|---|---|
| OTS→INALI | 4.46 | 20.27 | 11.35 | 25.99 |
| OTS+OTQ→INALI | 3.51 | 10.78 | 6.15 | 12.25 |
| OTS→OTQ | 5.10 | 20.97 | 11.79 | 24.55 |
| INALI→OTS | 4.67 | 6.08 | 14.30 | 28.76 |
| OTQ→OTS | 4.72 | 6.08 | 14.39 | 27.40 |

La corrida nueva de este experimento (transformers 5.27 vs 5.20.2, pesos
re-descargados, baseline `base` regenerado) es la que se reporta en la
memoria; esta tabla es solo para el control de cordura de la re-corrida.
