# Normalización ortográfica del otomí con LoRA — guía de ejecución end-to-end

Pipeline completo: síntesis de pares FST → set de entrenamiento → fine-tuning
LoRA de `unsloth/Qwen3.5-0.8B` → generación (5 direcciones × completion/chat ×
{base sin entrenar, seeds entrenados}) → puntuación WER/CER contra los
baselines publicados. Plan completo y decisiones: [`../docs/PLAN.md`](../docs/PLAN.md).

| Paso | Script | Dónde corre | Tiempo |
|---|---|---|---|
| Validaciones de fidelidad | `verify_prompts.py`, `check_evaluator.py`, `test_parse.py`, `test_leak.py` | laptop o izta (CPU) | segundos |
| 01 Pares FST + exclusión | `01_build_pairs.py` | laptop o izta (CPU) | ~2 s (medido en izta) |
| 02 Set de entrenamiento | `02_build_training_set.py` | laptop o izta (CPU) | ~0.4 s |
| Auditoría de leak | `leak_audit.py` (+ `leak_lib.py`) | donde exista `out/train_set.tsv` (CPU) | ~2 s |
| 03 Entrenamiento LoRA | `03_train_lora.py` | **izta (GPU)** (smoke: también GPU) | ~49 min/seed (kernels; ~77 con el fallback) |
| 04 Generación | `04_generate.py` | **izta (GPU)** | ~40 min (40 archivos) |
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

**Pesos base:** en izta viven en el hub store compartido (es de nuestro usuario,
es escribible):

```sh
cd proyecto/pipeline
export HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface  # = $TETRA_SSD/models/.cache/huggingface
```

Con red disponible **no** se pone `HF_HUB_OFFLINE=1`: se deja que huggingface_hub
verifique y traiga lo que falte (una comprobación de metadatos, barata). La
ventaja de apuntar `HF_HOME` al store compartido sigue siendo no re-descargar
los ~1.7 GB del base si ya están. `HF_HUB_OFFLINE=1` es opcional para correr sin
red una vez que todo está cacheado (ver el chequeo de abajo).

**Kernels de hub (verificado en izta 2026-12-09):** las 18 capas de atención
lineal de Qwen3.5 hacen que transformers 5.27 pida el kernel `kernels-community/fla`
(v3), que no venía en el store. La primera corrida con red lo baja (con
`activation`, `einops` y `mamba-ssm`: ~12 MB en total, una sola vez) a
`$HF_HOME/hub/kernels--kernels-community--*` y a partir de ahí funciona también
con `HF_HUB_OFFLINE=1`. Usar los kernels fusionados vale la pena; medido en la
3090 a batch 16 / batch 32:

| régimen | entrenamiento | generación |
|---|---|---|
| kernels de hub (default) | **0.77 s/it** → ~49 min/seed | 0.30 s/frase |
| `USE_HUB_KERNELS=NO` (fallback PyTorch) | 1.22 s/it → ~77 min/seed | 0.24 s/frase |

El registro del estudio es ~76 min/seed, o sea 1.6× más lento que con kernels:
es el fallback de PyTorch, que es lo que tenía la corrida promovida. La calidad
no cambia (misma matemática; en el smoke el `train_loss` final es 1.447 con
kernels vs 1.448 con el fallback), así que para la corrida canónica vale la pena
ir con kernels y reportar la diferencia de velocidad como nota de
reproducibilidad.

Chequeo rápido de que el cache está completo (sin red, con kernels activos):

```sh
HF_HUB_OFFLINE=1 uv run --frozen --no-sync python - <<'PY'
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained("unsloth/Qwen3.5-0.8B", dtype="bfloat16")
print("OK", sum(p.numel() for p in m.parameters()) / 1e6, "M params")
PY
```

Si algún día se desalojan blobs: quitar `HF_HUB_OFFLINE` una vez y re-descargar.

## 2. Validaciones (baratas; correr primero, siempre)

Desde `proyecto/pipeline/`:

```sh
uv run --frozen --no-sync python verify_prompts.py    # FIDELIDAD DE LOS PROMPTS
uv run --frozen --no-sync python check_evaluator.py   # FIDELIDAD DEL EVALUADOR
uv run --frozen --no-sync python test_parse.py        # casos del parseo de salida
uv run --frozen --no-sync python test_leak.py         # casos de la REGLA DE LEAK
uv run --frozen --no-sync python 05_score.py --check-teacher  # FIDELIDAD DEL MAESTRO FST
uv run --frozen --no-sync python leak_audit.py        # AUDITORÍA DE LEAK (tras 01+02)
```

Salidas esperadas (verificadas en izta el 2026-12-09):

- `PASS: 6 templates del notebook exactas, 4 cadenas del Apéndice C presentes`
- `PASS 44  FAIL 0  no-file 1` + `FIDELIDAD DEL EVALUADOR: MET`
- `PASS: 14 casos de modo+parse, 3 extra, invariantes OK`
- `PASS: 12 casos de la regla de leak (contención) OK`
- tabla de 5 filas `PASS` + `FIDELIDAD DEL MAESTRO FST: MET`
- `AUDITORÍA DE LEAK: MET` (0 hits en los 3 canales: `prompt_full`,
  `prompt_source`, `targets`; `patrones de sentencia del eval: 428`)

Escriben `out/evaluator_check.tsv`, `out/fst_teacher_check.tsv` y
`out/leak_audit.tsv` (commiteables).

## 2a. Regla de leak: CONTENCIÓN, no igualdad (decisión 2026-12-09)

**El agujero**. El pipeline filtraba con COINCIDENCIA EXACTA de la clave
normalizada (NFC + casefold + espacios). Eso no alcanza: los textos de
`tsunkua` son segmentos largos y una oración del test set puede aparecer
VERBATIM dentro de uno. Medido sobre el set pinneado: la **fila 136 del test
set** (OTS `ja bi jäni ra ñ'udi, ma kjä'iju̱ bi ent'i gatjo majye̱gi nuya
nzu̱te`, 68 caracteres) está incluida en un texto crudo de tsunkua del que se
derivaban **5 ejemplos de entrenamiento** — su forma OTS como SOURCE del prompt
y sus formas INALI/OTQ/ORIGIN como TARGET del completion. La exclusión exacta
(niveles 1 y 2) era ciega: la clave del texto crudo es mucho más larga que la
oración del test. El `leak_audit.py` viejo no lo veía por la misma razón.

**La regla** (`leak_lib.py`, fuente única compartida por 01 y el auditor): un
texto del corpus se descarta si alguna **sentencia** de evaluación es
**subcadena** (bajo la misma clave) de su texto crudo o de cualquiera de sus
tres formas FST. El auditor aplica la misma regla al `train_set.tsv` final por
tres canales: `prompt_full` (el prompt tal como lo tokeniza TRL, incluidos los
shots few-shot), `prompt_source` (solo la línea `SRC:`) y `targets`.

**Qué cuenta como sentencia** (`leak_lib.PHRASE_COLS`): las columnas de frase
del test y del support set — `ORIGIN`, `OTS`, `INALI`, `OTQ` — más la columna
fuente mixta OTS-o-OTQ recuperada de `clean_results`. Son **428 patrones**,
longitud mínima 13. Quedan fuera a propósito:

- `SOURCE` (5-13 caracteres: "Mezquital", "Cantares"…): es metadato, no una
  oración; como patrón de contención se comería el corpus entero.
- `fon` (transcripción fonológica): no es una ortografía que el modelo aprenda
  a producir ni input/gold de las 5 direcciones. El auditor **la reporta** como
  cobertura aparte (`report_only:…:fon`, 0 hits) para que la decisión sea
  visible y no un punto ciego silencioso.

**Trampa al cambiar de igualdad a contención**: el `leak_audit.py` viejo metía
como patrón *todas* las celdas del support set (`row.astype(str)`). Bajo
igualdad era inocuo; bajo contención las columnas de metadato (`index`,
`rank`) aportan cadenas de 1-3 caracteres (`'2'`, `'15'`, `'189'`) que son
subcadenas de casi todo el corpus — medido: descartaba **68** textos de más.
Por eso los patrones son solo frases y `test_leak.py` lo fija como invariante
(«patrones: sin metadato corto»).

**Coste de la regla** (verificado sobre el set pinneado): exactamente **1**
texto de corpus por nivel (la misma fila, la del leak) → 20,251 ejemplos en vez
de 20,256. Verificación independiente (fuerza bruta sin `leak_lib`, patrón a
patrón sobre cada prompt, completion y par): **0 fugas**.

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

Flujo de construcción, con números verificados en izta (2026-12-09, regla de
contención del §2a):

1. **Corpus**: `tsunkua` vía la API de elotl → 4,923 filas otomí (texto, variante, documento; NO se usan como targets: decisión B).
2. **Exclusión nivel 1** (contención): se descarta quien CONTENGAN (NFC+casefold+espacios) una sentencia del test/support → −277 (incluye duplicados intra-corpus).
3. **Exclusión nivel 2** (contención en la salida): se descarta quien tenga una forma FST que contenga una sentencia del eval → −1 (la fila del leak: la oración de la fila 136 del test incluida en un texto largo; el estudio había registrado como leak medido tsunkua.csv:959). Sobreviven **4,645** textos.
4. **Pares por FST**: cada texto pasa por los tres normalizadores py-elotl (ots/inali/otq) y se generan los pares (FST_fuente → FST_target) de las 5 direcciones → 27,870 pares (no-identity 3,800/4,125/3,845/3,800/3,845).
5. **Sub-peso de identidades**: los pares donde la norma fuente no cambia nada se conservan 1-in-10 (hash determinista, sin RNG) — enseñan dónde NO reescribir sin inundar el set.
6. **Forma de SFT**: cada ejemplo se escribe como (prompt, completion) con el template verbatim de arriba (misma llamada `P.build_prompt("zero-shot", ...)` en entrenamiento y evaluación) y `completion_only_loss`: el modelo aprende a generar la oración normalizada, no a recitar el prompt. **Sí, es SFT** (instrucción → respuesta), no un par de traducción crudo.

¿Por qué el prompt está en el texto de entrenamiento? Tres razones, en orden de peso:

- **Sin el prompt, los pares crudos son ambiguo**: un mismo texto fuente tiene targets DISTINTOS según la dirección (p. ej. `X→OTS` y `X→OTQ` salen diferentes). Medido sobre el set actual: **919 de 8,283 sources (11%) tienen 2 targets distintos**; un modelo entrenado con pares crudos recibe objetivos contradictorios para la misma entrada. La dirección SOLO se especifica por el prompt. (Dentro de una misma dirección la tarea es funcional: 0 de 20,170 pares (dirección, fuente) tienen dos completions distintos.)
- **Consistencia train/test**: el prompt de entrenamiento es el template zero-shot publicado, byte a byte igual al que verá en evaluación (`P.build_prompt` es la misma llamada en ambos lados). Si entrenáramos pares crudos y evaluáramos con prompt (o viceversa), habría desajuste de formato — una de las causas de fallo del piso sin entrenar.
- **Costo nulo**: la pérdida es solo sobre el completion; el prompt funciona como condición (input), exactamente como en cualquier modelo instruction-tuned.

La alternativa "pares crudos sin prompt" existe solo como modelo de traducción automática norma-a-norma con tarea única por dirección (un adapter por dirección); sería más caro y respondería otra pregunta. La memoria documenta esta decisión.

## 3. Datos y set de entrenamiento (CPU, deterministas)

```sh
uv run --frozen --no-sync python 01_build_pairs.py       # out/pairs/pairs.tsv (+audit)
uv run --frozen --no-sync python 02_build_training_set.py  # out/train_set.tsv
uv run --frozen --no-sync python leak_audit.py          # out/leak_audit.tsv (MET)
```

Esperado con los datos pinneados (verificado en izta 2026-12-09, regla de
contención del §2a):

- `01`: 4,645 textos sobrevivientes (−277 por contención-cruda/duplicado, −1 por
  contención FST-out); 428 patrones del eval; pares
  no-identity 3,800 / 4,125 / 3,845 / 3,800 / 3,845 (en el orden
  OTS→INALI / OTS+OTQ→INALI / OTS→OTQ / INALI→OTS / OTQ→OTS); gate de señal 5/5;
  acuerdos 0.704 (Mezquital↔FST_inali) y 0.258 (Edomex↔FST_ots).
- `02`: **20,251 ejemplos** (19,415 no-identity + 836 identity).
- `leak_audit.py`: `AUDITORÍA DE LEAK: MET`, 0 hits en los 3 canales.

Diferencias contra el registro del estudio (4,647 textos / 20,262 ejemplos):
la fila del leak de salida (tsunkua.csv:959) removida por la exclusión de nivel
2, más la fila cruda que contenía la oración de la fila 136 del test (−1 texto,
−5 ejemplos al pasar de igualdad a contención; ver §2a). El registro del estudio
además listaba INALI→OTS como 3,846; el valor real en `audit.tsv` es 3,800
(igual a OTS→INALI, que es el emparejamiento coherente). `out/pairs/audit.tsv`
ya NO es idéntico celda a celda al del registro (cambia la fila
`n_dropped_fst_contains_eval` — renombrada —, la nueva fila `exclusion/leak
rule (leak_lib)` y los conteos de las filas removidas); la auditoría vigente es
`out/leak_audit.tsv`.

## 4. Smoke en GPU (minutos; antes de la corrida completa)

```sh
uv run --frozen --no-sync python 03_train_lora.py --seed 0 --smoke
uv run --frozen --no-sync python 04_generate.py --systems base seed0 \
    --directions ots2otq --limit 3 --modes completion
```

Qué valida: el mecanismo de entrenamiento (5 pasos sobre la submuestra
determinista `iloc[::40].head(512)` → **507 ejemplos** con los 20,251 actuales;
recuerda que el número baja si el set cambia), y la generación con
parseo — inspeccionar `out/predictions/completion__seed0__ots2otq.tsv`: las
columnas `output_raw` / `output_parsed` / `parse_mode` deben estar pobladas. El
receipt debe reportar **10,822,656 params entrenables**.
Con el adapter del smoke (5 pasos) las predicciones serán basura: el smoke
prueba tubería, no calidad. Borrar después el smoke desde la raiz del repo con
`make clean-probe`: detecta y borra los adapters de prueba leyendo su recibo
(`"smoke": true` o `"max_steps": <n>`) y los TSV con filas de menos. Es
importante: el recibo del smoke **es el stamp de `make train`**, así que si se
queda, la corrida real no re-entrena ese seed y genera desde un adapter de 5
pasos. `04` sí es resumible: si NO borras sus TSV, la corrida real salta los ya
hechos.

## 5. Corrida completa en izta (GPU, ~3 h de máquina con kernels de hub)

Entrenamiento de 3 seeds + generación de los 40 archivos (2 modos × 4 sistemas
[base, seed0-2] × 5 direcciones). El sistema `base` es el **baseline sin
entrenar regenerado de este experimento** (mismos pesos, protocolo y versiones
que las filas entrenadas):

```sh
cd ~/devel/contempo-computer-linguistics
export HF_HOME=/mnt/7ea6676a-0ff8-4bd5-9d9a-b8bbb20671cf/models/.cache/huggingface
# (opcional, si se quiere correr sin red: export HF_HUB_OFFLINE=1 — ver §1)
make run        # lanza la cadena completa en segundo plano y devuelve enseguida
```

`make run` es `setsid nohup make phase5 > proyecto/pipeline/run.log 2>&1 &`: el
trabajo sobrevive a cerrar el ssh **y** a que muera el shell que lo lanzó
(`nohup` solo ignora SIGHUP; `setsid` lo desacopla de la sesión de control).
Es relanzable: re-anuda donde quedó (los seeds ya entrenados no se re-entrenan,
`04` salta los TSV existentes); `03` no es resumible a mitad de un seed, ese seed
se corre entero. La cadena equivalante a mano, sin make:

```sh
cd ~/devel/contempo-computer-linguistics/proyecto/pipeline
nohup setsid sh -c 'uv run --frozen --no-sync python 01_build_pairs.py \
  && uv run --frozen --no-sync python 02_build_training_set.py \
  && uv run --frozen --no-sync python leak_audit.py \
  && for s in 0 1 2; do uv run --frozen --no-sync python 03_train_lora.py --seed $s || exit 1; done \
  && uv run --frozen --no-sync python 04_generate.py --seeds 0 1 2 \
  && uv run --frozen --no-sync python 05_score.py \
  && uv run --frozen --no-sync python make_figures.py' > run.log 2>&1 < /dev/null &
```

Monitor (ssh izta; el trabajo sobrevive a cerrar el ssh):

```sh
cd ~/devel/contempo-computer-linguistics
make status                       # contadores + barra viva + procesos
tr '\r' '\n' < proyecto/pipeline/run.log | grep -a "%|" | tail -1   # solo la barra
```

**Si la corrida muere a mitad** (se observaron dos `SIGKILL` — código 137 — a
los 7 y 25 minutos de una corrida lanzada desde un shell que luego cerró),
`make status` lo dice y hay que limpiar antes de relanzar:

```sh
make kill            # para la corrida activa (TERM, luego KILL a los rebeldes)
make clean-probe     # borra SOLO los restos parciales (ver §5b)
make run             # re-anuda desde donde quedó
```

`make run` se niega si ya hay una corrida activa: dos fases 5 en la misma 3090
se matan entre sí y la segunda pisa los artefactos de la primera.

## 5b. Limpieza: qué borrar después de una corrida parcial

`make status` dice en una línea los siguientes pasos (`kill` / `clean-probe`).
Tres objetivos, de menos a más:

| comando | qué borra | cuándo |
|---|---|---|
| `make kill` | nada: mata la corrida (TERM al árbol, KILL a los 3 s) | quieres parar y retomar después |
| `make clean-probe` | **solo** restos parciales | siempre antes de relanzar tras una muerte |
| `make clean` | todos los resultados de la fase 5 (pide confirmación; `CONFIRM=1` para no preguntar) | empezar de cero |

`clean-probe` es data-driven, no un `rm -rf`, porque una corrida matada deja
cuatro trampas que un borrado ingenuo no distingue de resultados buenos:

1. **Un recibo con `"smoke": true` o `"max_steps": <n>`** es un adapter de
   prueba, y como ese recibo **es el stamp de `make train`**, `make train` no
   vuelve a entrenar ese seed: la corrida real generaría desde un adapter de 5
   pasos y todo el resultado sería basura. Se detecta leyendo el recibo (el
   canónico tiene `"smoke": false` y `"max_steps": -1`).
2. **Un recibo sin `"validation"`** es un adapter entrenado sin dev (de la época
   en que `03` no partía el set). No tiene curva de overfitting y entrena con el
   100 % del set, así que no es comparable con los de esta cadena.
3. **Un seed kill a mitad** deja `out/adapters/seed<S>/` con solo `runs/` (event
   files), sin adapter ni recibo.
4. **Un TSV truncado**: `04_generate.py:176` salta los archivos que *existen*, así
   que un `predictions/*.tsv` cortado por el kill cuenta como generado y `05`
   lo rechaza después (exige 191 filas). Se borra todo TSV cuyo número de filas
   no sea el canónico.

Ninguno de los dos toca los datos: `out/pairs/` y `out/leak_audit.tsv` están
commiteados y `out/train_set.tsv` se regenera en ~3 s con `make data`.

Tiempos medidos en izta con los 20,251 ejemplos y los kernels de hub (ver §1):
**3,723 pasos/seed** (1,241 por época × 3, sobre los 19,855 ejemplos de train
tras reservar el dev) a ~0.77 s/it ≈ **49 min/seed**, y ~38 evaluaciones en dev
cada 100 pasos; generación ~0.30 s/frase a batch 32 (padding a la izquierda) ≈
38 min los 40 archivos. Con `USE_HUB_KERNELS=NO` (el régimen del registro, ~1.2
s/it) son ~77 min/seed y 0.24 s/frase.

**Resumir:** `04` salta los `out/predictions/*.tsv` existentes (solo re-corre
`04`… `make_figures` si murió en generación). `03` NO es resumible a mitad de
seed: re-corre solo el seed caído; los adapters buenos no se tocan. Un solo
trabajo a la vez en la 3090.

**Criterios de aceptación** (en `run.log` / `out/scores.tsv`):

- cada seed termina con `adapter guardado en …/seed<S>`, la línea `parada
  anticipada: … | mejor paso <S> (eval_loss …) de <n> corrida`, receipt con loss
  final ≈ 0, `"validation": {…}` poblada, `"best"` con `best_step`/
  `best_checkpoint` y filas `eval_*` en el `log_history` (§5c); debe existir
  `out/dev_seed<S>.tsv`;
- `GENERACIÓN COMPLETA` y 40/40 TSV;
- la tabla: los 5 WER completion de cada seed **por debajo de las filas `base`
  del mismo experimento** (comparación principal); expected value cerca del
  registro de nov (4.46/3.51/5.10/4.67/4.72, sd ≤0.6; versiones nuevas pueden
  mover ±~1 pp sin invalidar);
- `leak_audit.py` en `run.log`: `AUDITORÍA DE LEAK: MET` (0 hits en los 3 canales
  `prompt_full`/`prompt_source`/`targets`);
- `05` también escribe `out/parse_modes.tsv` (auditoría del parseo; en el
  adapter domina `clean`, en `base` completion se esperan `cot-leak`/`stub-echo`).

## 5a. Curvas de aprendizaje (dónde viven y cómo verlas)

Los escalares de entrenamiento los guarda `03` en **dos sitios**, con papeles
distintos:

| dónde | qué | git |
|---|---|---|
| `out/adapters/seed{S}/train_receipt.json` → `log_history` | 1 fila cada `logging_steps=10` (381/seed): `loss`, `mean_token_accuracy`, `entropy`, `learning_rate`, `grad_norm`, `epoch`, `step` | **commiteable** (~120 KB) |
| `out/adapters/seed{S}/runs/events.out.tfevents.*` | lo mismo, para el dashboard en vivo | gitignored (binario) |

El **registro canónico es el JSON**: es texto, entra en git, y de él sale
`out/figures/learning-curves.png` (una gráfica, tres semillas), que es la figura
que va a la memoria y al notebook. Muestra solo la pérdida: train en línea
continua y validación en discontinua, con un color por semilla (§5c). El gap
entre las dos **es** el overfitting. TensorBoard es opcional y solo sirve para
vigilar la corrida en curso:

```sh
# en izta (el paquete tensorboard está en pyproject; sin él, 03 hace report_to=[]
# y entrena igual: el tracking no consume RNG ni altera el orden de lotes)
uv run --frozen --no-sync tensorboard --logdir out/adapters --port 6006
```

Conviene regenerar la figura sin esperar al final (el recibo se escribe al
terminar cada seed, así que funciona con 1, 2 o 3 semillas):

```sh
cd proyecto/pipeline && uv run --frozen --no-sync python make_figures.py
```

`make_figures.py` lee primero los recibos y solo después `out/scores.tsv`: si
aún no hay scores, emite las curvas y sale con código 0 (aviso a stderr), de
modo que se puede correr a mitad de la fase 5.

## 5c. Sobreentrenamiento: la validación es parte de la corrida

**Todo seed se entrena con validación.** `03` parte el set, entrena con el 98 % y
evalúa el 2 % restante cada 100 pasos (y en el paso 0, que es el modelo base
antes de tocar nada). No hay manera de correr `03` sin dev: `--val-frac` vale
0.02 por defecto y un valor de 0 se rechaza. Un entrenamiento sin validación
solo registra pérdida de entrenamiento, y de ahí **no se puede afirmar nada**
sobre overfitting: la curva de dev es parte del experimento.

```sh
make run                         # la cadena canónica ya incluye la validación
make tb                          # curvas en vivo, o out/figures/learning-curves.png
make run EARLY_STOP=0            # sin parada: los 3 epochs con los pesos finales
```

El recibo guarda en `"validation": {…}` el corte exacto (`n_train`, `n_dev`,
nº de grupos, `dev_file`, `eval_steps`), y **el conjunto de validación se escribe
a disco**: `out/dev_seed{S}.tsv` con las 396 filas (83 textos fuente) que se
usaron para medir. Es auditable fila por fila y el train se reconstruye
restando esas filas a `out/train_set.tsv`; como el corte es una función pura de
(semilla, `text_index`), el archivo se reproduce sin re-entrenar.

### Política de parada

`03` se para tras `--early-stopping` evaluaciones **consecutivas** sin mejora de
`eval_loss` —**3 por defecto**, o sea 300 pasos, un 24 % de una época. El Makefile
pasa el valor siempre explícito (`EARLY_STOP=3`, y `EARLY_STOP=0` la apaga), así
que no depende del default del script.

Activada arrastra dos cosas que hacen el trabajo real: `save_total_limit=3`
(~41 MB por checkpoint) y `load_best_model_at_end`, que es la razón de ser de la
política — **el adapter que se guarda y se publica es el del mejor `eval_loss`,
no el del último paso**. La parada en sí es una red de seguridad: en la curva
medida el dev baja de forma monótona, así que casi nunca se dispara; lo que se
cobra siempre es el modelo del mejor punto.

El recibo deja la evidencia en `"best"`:

| campo | qué dice |
|---|---|
| `best_step` / `best_metric` | el paso con menor `eval_loss` y su valor |
| `best_checkpoint` | de dónde se recargaron los pesos (`None` con `EARLY_STOP=0`) |
| `stopped_early` | si la parada se disparó de verdad |
| `last_step` | pasos que se corrieron (contra los 3,723 del plan) |

`make status` imprime la línea `parada anticipada: SI/NO | mejor paso …` de cada
seed terminado. Con `EARLY_STOP=0` no hay checkpoints, `best_checkpoint` es
`null` y el adapter son los pesos del paso final: es la opción para ver la curva
entera sin red de seguridad, y entonces el recibo **no** es un modelo publicable
por este criterio.

**El dev sale del corpus de entrenamiento**, no del test publicado: es un
subconjunto de `train_set.tsv` (que `01` ya filtró contra el test; el dev pasa el
mismo `leak_audit`: 0 hits). Sirve para vigilar el overfitting durante el
entrenamiento; el número del proyecto sigue siendo el **WER sobre el test set
publicado** (`out/scores.tsv`), que es 100 % texto nunca visto.

**La división es por TEXTO FUENTE, no por ejemplo.** De un mismo texto del corpus
`02` produce hasta 6 ejemplos (uno por dirección; la mixta aporta dos, con formas
de entrada distintas que comparten texto y target). Dividir ejemplo a ejemplo deja
el 95 % de los ejemplos de dev con su texto en train —medido: 384 de 409 con un
corte del 2 %— y la curva de validación es tan optimista que no sirve: el modelo ya
vio ese texto. Agrupar por texto da un corte de 4,158 textos con **intersección
cero** entre train y dev (verificado para las 3 semillas). La columna
`text_index` de `out/train_set.tsv` es lo que lo hace posible: `02` la deriva de su
posición de entrada (el bloque de 6 por texto es invariante de `01` y se
comprueba), así que `out/pairs/pairs.tsv` queda byte a byte igual.

`make clean-probe` borra cualquier recibo **sin** `"validation"` en el disco: es
un adapter entrenado sin dev, sin curva de overfitting, y mezclado en la tabla de
3 semillas es un error silencioso.

## 6. Selección del mejor seed y colección

Criterio pre-registrado (docs/PLAN.md §5b): **menor WER medio en modo
completion sobre las 5 direcciones**. Con la política de parada activa (§5c) el
adapter de cada semilla ya es el de menor `eval_loss` en su propio dev, que es un
corte distinto por semilla: el criterio entre semillas sigue siendo el WER del
test, no el `eval_loss`.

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
`out/predictions/gen_meta.json`, `out/adapters/seed*/train_receipt.json`,
`out/adapters.sha256`, `out/figures/*.png`, `run.log` (si < 5 MB).

Pesados gitignored (se quedan en izta): `train_set.tsv`, `out/adapters/`
(salvo el recibo de train), `out/adapters/seed*/runs/` (event files de
TensorBoard), `out/predictions/*.tsv`. ATENCIÓN: `out/pairs/pairs.tsv` **SÍ se commitea**
(4.2 MB) — es la única salida pesada excluida de la exclusión, por
`.gitignore:16`. El adapter **publicado** (el mejor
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

El publicador envía solo la tarjeta, la configuración PEFT y los pesos del
adapter; excluye checkpoints y estados intermedios del entrenamiento.

Verificación post-subida: este bloque carga el adapter. Para inferir, se debe
construir el prompt de completion publicado; el modelo **no** usa la plantilla
de chat del tokenizer. La fuente canónica de los cinco templates y del parser
de salida es `pipeline/otomi_protocol.py` (`build_prompt` y
`parse_model_response`). Ejemplo mínimo OTS → OTQ:

```python
# uv run --frozen --no-sync python -
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_id = "unsloth/Qwen3.5-0.8B"
adapter_id = "ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b"
tok = AutoTokenizer.from_pretrained(base_id)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float32
if device.type == "cuda":
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
base = AutoModelForCausalLM.from_pretrained(base_id, dtype=dtype).to(device)
model = PeftModel.from_pretrained(base, adapter_id).merge_and_unload().eval()

sentence = "gít'íhi pa hín datsu̱ik'i"  # reemplazar por una oración de entrada OTS
prompt = (
    "Predict the OTQ orthographic standardization (Queretaro Otomi) for "
    "the following Otomi sentence written in the OTS standard (State of "
    "Mexico Otomi) (please return only the normalized sentences, no "
    "explanations). Note that some loanwords retain their original "
    "orthography, and certain linguistic phenomena may affect the "
    "transformations.\n\n"
    f"OTS: {sentence}\n\nOTQ: [Your prediction here]"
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
print(raw)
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
├── leak_lib.py              # REGLA DE LEAK (contención) — fuente única, la usan 01 y el auditor
├── test_leak.py             # casos de la regla de leak (búsqueda, llave, patrones)
├── test_val_split.py        # casos de la división train/dev: sin fuga por texto, y el dev escrito es el dev entrenado
├── 01_build_pairs.py        # → out/pairs/{pairs,audit,sample_diffs}.tsv (exclusión 2 niveles, contención)
├── 02_build_training_set.py # → out/train_set.tsv (text_index: nº de texto fuente, la unidad del corte train/dev)
├── leak_audit.py            # → out/leak_audit.tsv (0 hits: prompt_full, prompt_source, targets)
├── 03_train_lora.py         # → out/adapters/seed{S}/ (+train_receipt.json; +runs/ si hay tensorboard)
│                            #   y out/dev_seed{S}.tsv (validación obligatoria, §5c)
├── 04_generate.py           # → out/predictions/<mode>__<sys>__<dir>.tsv (raw/parsed/mode) + gen_meta.json
├── 05_score.py              # → out/{scores,scores_long,parse_modes}.tsv; --check-teacher → fst_teacher_check.tsv
├── out/untrained_baseline.tsv # WER Qwen sin fine-tuning, 0-shot/10-shot, 3 semillas
├── make_figures.py          # → out/figures/{learning-curves,wer-by-direction,mode-gap}.png
└── publish_hub.py           # adapter + model card → HF Hub
```

Ignorados (regenerables/pesados): `train_set.tsv`, `adapters/`,
`predictions/*.tsv`, `hf-cache/`, `out/run.log`. Commiteables: el resto de
`out/`, **incluido `pairs/pairs.tsv`** y los `dev_seed{S}.tsv` de la §5c (ver
`.gitignore` raíz, que lista las excepciones). El `run.log` de la §5 se escribe
en `proyecto/pipeline/`, que NO está ignorado: sí es commiteable si pesa < 5 MB.

`out/untrained_baseline.tsv` conserva los resultados WER del baseline no
entrenado de
`.science/oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/scores.tsv`.
Resume 3 semillas del Qwen3.5-0.8B en 0-shot y 10-shot (plantilla chat y
prompts publicados). `wer_variance` es varianza poblacional; las figuras muestran
media ±1 desviación estándar. No es una comparación de prompt idéntico con LoRA:
el baseline usa prompts publicados con ejemplos ICL.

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
re-descargados, baseline `base` regenerado, regla de contención del §2a —
20,251 ejemplos en vez de 20,262 — y kernels de hub) es la que se reporta en la
memoria; esta tabla es solo para el control de cordura de la re-corrida. Las
cinco filas entrenadas con la regla nueva difieren de esta tabla solo por los 5
ejemplos retirados (0.025 % del set), así que un desplazamiento de ≲1 pp es
esperable y no invalida nada.
