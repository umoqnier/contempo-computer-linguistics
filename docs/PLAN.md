# PLAN — Validar y adaptar el proyecto de PEFT (LoRA) en otomí a la rúbrica del proyecto final

**Fecha:** 2026-12-07 · **Fecha límite de envío:** 2026-12-10 · **Branch de trabajo:** `feature/final-project`

---

## 0. Contexto y estado actual (verificado en sesión)

### Qué existe

| Componente | Dónde | Estado |
|---|---|---|
| Estudio `.science` completo (`oto-norm-lora`, `oto-norm-slm-baseline`, `library`) | este repo, `​.science/` (untracked) | copia **byte-idéntica** del repo original (verificado con `diff -rq`) |
| Scripts del pipeline promovido (pares → set de entrenamiento → LoRA → generación → score) | `.science/oto-norm-lora/_promotion_adapter-pipeline_2026-12-01/promoted/{01-pair-synthesis,03-lora-training}/` | presentes; corren con cwd = su carpeta y rutas `parents[4]` que asumen el layout del repo viejo |
| Protocolo publicado (templates de prompt, limpieza de respuesta, WER/CER, Table 3) | `.science/oto-norm-slm-baseline/_promotion_untrained-baseline_2026-11-30/promoted/01-untrained-baseline/protocol.py` | presente; el parseo está en `clean_prediction()` (líneas 201-218) |
| Verificaciones de fidelidad (nombres viejos: `validate_harness.py`, `verify_templates.py`) | mismo folder | presentes, **sin re-ejecutar en esta laptop**; en el proyecto se renombran (ver Fase 4) |
| Entorno uv (`pyproject.toml` + `uv.lock`, extras `cpu`/`cu130`) | **`~/develop/ia-experimental-2027-1/`** (repo Codeberg), no en este repo | el venv viejo existe (torch 2.15.0+cu132, transformers 5.24.1, peft 0.22, trl 1.19) |
| Datos: `data/fstvsicl` en commit pinned `19913d7` | `~/develop/ia-experimental-2027-1/data/` | presente (gitignored, no vive en este repo) |
| Artefactos pesados (`pairs.tsv`, `train_set.tsv`, `adapters/`, `predictions/`, `run.log`) | gitignored; residían en `izta` | **no presentes en la laptop**; confirmar en `izta` por ssh |
| Resultados puntuados (`scores.tsv`, figuras, auditorías leak/overfit) | commiteados dentro de `​.science/` | presentes; FLOOR de `score.py` cuadrado contra las filas few-shot del baseline (verificado) |

### Qué falta para la rúbrica (`ProyectoFinal.pdf`)

| # | Exigencia de la rúbrica | Cobertura actual | Acción |
|---|---|---|---|
| 1 | Pregunta de investigación / objetivo | ✅ `STUDY.md` pregunta | traducir/adaptar a `MEMORIA.md` |
| 2 | Justificación y relevancia | 🟡 dispersa en STUDY/NOTEBOOK/library | redactar sección en `MEMORIA.md` |
| 3 | Metodología detallada | 🟡 en READMEs de probes (en inglés, formato lab) | redactar sección en `MEMORIA.md` |
| 4 | Descripción del corpus / dataset | 🟡 en SETUP + probe 01 | redactar sección (tsunkua.csv 4,923 filas; fstvsicl 191+10; exclusión) |
| 5 | Herramientas, recursos lingüísticos, métricas | 🟡 implícita en scripts | redactar sección (elotl/FST, Qwen3.5-0.8B, peft/trl, jiwer WER/CER, Table 3) |
| 6 | **Parte práctica: prototipo funcional / prueba de concepto / resultados** | 🟡 existe pero está enterrado en `_promotion_*/promoted/` con rutas acopladas al repo viejo | **nuevo: pipeline explícito y autocontenido `proyecto/`** que se pueda correr end-to-end y produzca los números de la memoria |

### Decisiones ya tomadas con el usuario

- Desarrollo en la **laptop (`arrakis`, CPU)**; corrida completa en el **desktop (`izta`, RTX 3090)**; sincronización **vía git**.
- Dependencias manejadas con **`uv`**.

---

## 1. Estructura objetivo del repo

```
contempo-computer-linguistics/
├── PLAN.md                      # este archivo
├── MEMORIA.md                   # documento del proyecto final (secciones 1-5 de la rúbrica + resultados)
├── pyproject.toml, uv.lock      # proyecto uv autocontenido (extra cpu = laptop, extra cu130 = GPU)
├── .gitignore                   # fstvsicl/, data/*, .venv/, proyecto/pipeline/out/ (pesados)
├── fstvsicl/                    # ✅ YA CLONADO (root, gitignored) en commit pinned 19913d7…
├── data/                        # gitignored
│   └── index.md                 # registro: fuente, fecha, licencia, SHA-256 de cada dataset
├── proyecto/
│   ├── README.md                # cómo correr todo: laptop (CPU, smoke) e izta (GPU, completo)
│   └── pipeline/
│       ├── otomi_protocol.py    # prompts publicados (verbatim), columnas gold, métricas jiwer,
│       │                        #   Y — muy explícito — parse_model_response() con ejemplos reales
│       ├── 01_build_pairs.py    # pares FST(elotl) + exclusión test/support + auditoría
│       ├── 02_build_training_set.py
│       ├── 03_train_lora.py     # fine-tuning LoRA (device-aware cuda/cpu, --smoke, receipt con versiones)
│       ├── 04_generate.py       # generación 5 direcciones × {completion,chat}; llama SIEMPRE
│       │                        #   parse_model_response() sobre cada salida cruda; guarda crudo + parseado
│       ├── 05_score.py          # WER/CER vs FST publicado / mejor ICL / piso sin entrenar
│       │                        #   (--check-teacher = fidelidad del maestro FST, sin modelo)
│       ├── verify_prompts.py    # FIDELIDAD DE LOS PROMPTS: 10 templates vs notebook/Apéndice C
│       ├── check_evaluator.py   # FIDELIDAD DEL EVALUADOR: scorer propio vs Tabla 3 (±0.3 pp)
│       ├── test_parse.py        # casos de parseo con los modos de fallo reales observados
│       └── make_figures.py      # figuras altair (WER por dirección, modo)
└── .science/                    # se conserva como registro del estudio (se commitea tal cual)
```

Puntos de diseño:

- **Autocontenido**: los scripts ya no importan `protocol.py` por `sys.path` + `parents[4]` hacia `​.science/`; copian el protocolo a `otomi_protocol.py` con rutas relativas a la raíz del repo y comentarios explicativos. `​.science/` queda como evidencia histórica, no como dependencia.
- **Parseo explícito**: hoy la limpieza vive en `protocol.clean_prediction()` sin ejemplos. En `otomi_protocol.py` se documenta como `parse_model_response(raw, target) -> str` con: contrato paso a paso (primera línea no vacía → quita prefijo `TARGET:` → descarta eco del stub `[Your prediction here]` → quita comillas), **los modos de fallo reales** documentados en probe 03 (emisión de ` Thinking Process:`, continuación de turno `user:`, prefijo `INALI:` off-spec, eco del stub) y un ejemplo crudo→parseado por caso. `test_parse.py` fija estos casos como ejecutables. `04_generate.py` escribe **dos columnas** (`output_raw`, `output_parsed`) para que la auditoría de parseo sea visible en los artefactos.
- **Mismo protocolo científico**: templates verbatim, temperature 0.2 / top_p 0.9 / max_new_tokens 256, seeds 0/1/2, gold = columna del target en minúsculas, jiwer. Cualquier desviación se registra en la memoria.

---

## 2. Fases

### Fase 0 — Base de versionado (laptop, ~15 min)

1. `.gitignore` raíz: `data/`, `.venv/`, `proyecto/pipeline/out/`, `*.safetensors`, `__pycache__/`.
2. Commit de lo existente como baseline: `.science/` tal cual + `ProyectoFinal.pdf`. *(Con autorización del usuario — SETUP pide commits escopeteados.)*
   - Criterio de salida: `git status` limpio salvo artefactos ignorados.

### Fase 1 — Proyecto uv con dos entornos: CPU (laptop) y GPU (izta) ✅ HECHO 2026-12-07

**Pitfall descubierto e importante:** `uv run` (incluso con `--frozen`) re-sincroniza el
entorno y — sin el `--extra` — revierte torch a la variante por defecto del lock (PyPI,
build CUDA en Linux), cambiando silenciosamente el entorno CPU por uno GPU (~4 GB de-
masiados y sin ser el patrón fijado). El patrón correcto en toda la Fase 4+ es:
**sincronizar una vez** con `uv sync --frozen --extra <cpu|cu130>` y luego correr con
`uv run --frozen --no-sync …`. Si se omite `--no-sync` tras sync con extra, el entorno
se corrompe y hay que volver a syncar. Los READMEs de `proyecto/` usarán este patrón.

**Revisión de `pyproject_ia_exp.toml`** (copia del pyproject del repo viejo, dejada como referencia): el mecanismo de dos entornos ya está bien resuelto y probado, y **se adopta tal cual**:

- extras mutuamente excluyentes `cpu` / `cu130` (`[tool.uv] conflicts`), con `torch`/`torchvision` servidos del índice PyTorch correspondiente (`[tool.uv.sources]` + índices `explicit`);
- **un solo `uv.lock`** (resolución universal) y dos entornos según el extra sincronizado:
  - laptop `arrakis` (CPU): `uv sync --frozen --extra cpu`
  - desktop `izta` (RTX 3090, CUDA 13): `uv sync --frozen --extra cu130`
- comentario del mapeo máquina↔extra se añade al pyproject nuevo (el viejo ya lo trae en español; se conserva).

Ajustes al crear `pyproject.toml` (nombre nuevo, p. ej. `otomi-lora-normalization`):

1. **Dependencias flacas = solo imports reales del pipeline** (verificado con grep sobre todos los scripts porteados): `altair, datasets, elotl>=0.1.1, jiwer, numpy, pandas, peft>=0.22, torch, torchvision, tqdm, transformers>=5.17, trl>=1.19`.
   - `datasets` y `tqdm` se vuelven **explícitos** (el pyproject viejo no los declaraba; los usaban `train_lora.py` y `generate_predictions.py` de forma fantasma vía trl).
   - `accelerate` se quita de la lista explícita (trl lo arrastra como dependencia propia).
2. **Se eliminan** (son de los ejercicios del curso, no del pipeline): `evaluate` (protocolo usa jiwer directo), `fasttext, jupyterlab, marimo, matplotlib, pypdf, rich, scikit-learn, scipy, tabulate, tensorflow`.
3. Dev: solo `vl-convert-python` (render de figuras altair). Se descartan `python-lsp-*`, `vegafusion`, `websockets`.
4. `uv lock` + `uv sync --frozen --extra cpu` en la laptop. *(`~/.cache/uv` tiene 31 GB: casi todo sale de cache; en `izta` se sincronizará `--extra cu130` en la Fase 5.)*
5. Nota de versiones: el lock nuevo puede fijar versiones distintas a las de la corrida de nov (gen_meta: transformers 5.20.2; el venv viejo terminó en 5.24.1). No se requiere bitwise-idéntico — se re-corre todo con los scripts nuevos y `04_generate.py` escribe `gen_meta.json` con las versiones exactas de la corrida reportada.

   Criterio de salida: ✅ cumplido 2026-12-07 — con `uv sync --frozen --extra cpu` + `uv run --frozen --no-sync`: python 3.12.16 (fijado en `.python-version`, igual que el venv del estudio), torch 2.15.0+cpu / `cuda False`, y el FST elotl normalizando. Versiones del lock nuevo vs corrida de nov: elotl 0.1.1, peft 0.22.0, trl 1.19.0, jiwer 4.0.0, datasets 5.2.0 (idénticos); transformers 5.27.0 (la vieja: 5.20.2), altair 6.4.0. Nota: se creó `.python-version` (3.12) porque uv sin él elegía 3.14.

### Fase 2 — Datos (`fstvsicl` ya clonado; resta verificar y registrar)

**Ya hecho por el usuario**: `fstvsicl/` clonado en la raíz del repo, en el commit pinned `19913d7fcb256eba3512d3c4240a59f1ee40ff81` (verificado ✅). Decisión: se queda en la raíz (no bajo `data/`), gitignored; los scripts resuelven `REPO/fstvsicl/normalization/…`.

1. ~~Clonar~~ ✅
2. Checksums verificados en esta sesión (3/4 directos):
   | archivo | SHA-256 esperado (SETUP) | clon nuevo | estado |
   |---|---|---|---|
   | `oto_test_set.tsv` | `dcba0a24…` | `dcba0a24…` | ✅ |
   | `oto_support_set.tsv` | `bf853295…` | `bf853295…` | ✅ |
   | `ICL_orthography_normalizer.ipynb` | `a15918d4…` | `a15918d4…` | ✅ |
   | `Evaluation.ipynb` | `18eab6f1…` | `f24f1242…` | ⚠️ explicado abajo |
   La discrepancia está **resuelta a favor del clon nuevo**: el `18eab6f1…` registrado en SETUP corresponde a la copia vieja, que tenía `Evaluation.ipynb` **modificado localmente sin commitear** (re-grabado por Colab: +331/−321 líneas de metadatos/formato). Verificado celda a celda: las 4 celdas de código de ambas copias son idénticas → cero impacto en la lógica de evaluación. El checksum del blob commiteado en el commit pinned es `f24f1242…`; ese es el correcto.
3. `data/index.md`: registrar fstvsicl (URL, commit pinned, fecha del clon 2026-12-07, licencia "none stated", los 4 SHA-256 del clon limpio con nota sobre `Evaluation.ipynb`) y el corpus elotl `tsunkua.csv` (viene dentro del paquete `elotl` pinned en el lock; documentar ruta `…/site-packages/elotl/corpora/tsunkua.csv`, 4,923 filas otomí; no se copia a `data/`).
4. `.gitignore` incluye `fstvsicl/` (es un clon git anidado; git lo excluiría igual, pero se declara).

   Criterio de salida: `data/index.md` completo con los checksums del clon limpio y la nota de la discrepancia.

### Fase 3 — Pipeline explícito (laptop, ~2-3 h de escritura)

Crear `proyecto/pipeline/` según la estructura de §1, porteadando los 5 scripts promovidos con estos cambios concretos:

- `otomi_protocol.py`: port de `protocol.py` (templates, `load_sets`, `source_column`, `build_prompt`, `score`, `gold_column`, `TABLE3`, `FLOOR`) + reescritura comentada de `clean_prediction` → `parse_model_response` + función de auditoría `classify_parse_mode(raw)` (etiqueta: clean / stub-echo / cot-leak / label-prefix / quote-wrapped / user-turn / multi-line). Datos leídos de `REPO/fstvsicl/normalization/…`.
- Rutas: cada script resuelve la raíz del repo desde `__file__` (`parents[2]`), sin magia de profundidad; salida en `proyecto/pipeline/out/` (`pairs/`, `train_set.tsv`, `adapters/seed*/`, `predictions/`, `scores.tsv`, `run.log`).
- `verify_prompts.py` y `check_evaluator.py`: puertos de `verify_templates.py`/`validate_harness.py` con los nombres descriptivos nuevos (ver tabla de fidelidades en Fase 4); leen el notebook publicado y los `clean_results` de `REPO/fstvsicl/`, y el PDF extraído de `.science/library/searches/`.
- `03_train_lora.py`: `--device auto` (cuda:0 si hay, sino cpu), `--bf16/--fp32` (CPU→fp32), `--smoke` (= `--max-steps 5` + submuestreo del dataset), receipt con versiones de paquetes.
- `04_generate.py`: igual al promovido pero (a) importa `parse_model_response`, (b) escribe `output_raw` + `output_parsed` + `parse_mode`, (c) `--device/--limit N` para smoke en CPU.
- `05_score.py`: igual al promovido (usa `TABLE3`/`FLOOR` de `otomi_protocol.py` con su fuente citada); `--check-teacher` ejecuta la **fidelidad del maestro** sin modelo.
- `test_parse.py`: casos tomados de las observaciones de probe 03 (README §Result/Caveats) + casos sintéticos límite (cadena vacía, multi-línea, comillas curvas). Corre con `uv run python test_parse.py` (sin pytest: asserts + resumen).

   Criterio de salida: `python -m py_compile` limpio; `test_parse.py` verde; cada `--help` corre.

### Fase 4 — Validación en CPU (laptop, ~1-2 h mayormente máquinas)

**Nomenclatura (cambio pedido):** se abandona el anglicismo *harness gate* por nombres descriptivos en español. Las verificaciones son tres "fidelidades" — un nombre para cada cosa que se valida:

| Verificación | Qué prueba | Script |
|---|---|---|
| **Fidelidad de los prompts** | los 10 templates del protocolo son los publicados, byte a byte | `verify_prompts.py` (port de `verify_templates.py`) |
| **Fidelidad del evaluador** | nuestro scorer WER/CER reproduce la Tabla 3 publicada al puntuar los `clean_results` oficiales (±0.3 pp) | `check_evaluator.py` (port de `validate_harness.py`) |
| **Fidelidad del maestro FST** | el FST elotl local, pasado por nuestro evaluador sobre los inputs de eval, reproduce la fila FST de la Tabla 3 | `05_score.py --check-teacher` |

En orden (todo `uv run --frozen --no-sync` tras `uv sync --frozen --extra cpu`, cwd = `proyecto/pipeline/`):

1. **Fidelidad de los prompts**: `verify_prompts.py` → las 6 templates del notebook publicado deben coincidir byte a byte; las 4 del Apéndice C contra el PDF extraído en `.science/library/searches/.../*.txt`.
2. **Fidelidad del evaluador**: `check_evaluator.py` → scorer propio sobre los `clean_results` publicados vs Tabla 3, tolerancia ±0.3 pp. *(CPU, jiwer — rápido.)*
3. **Pares reproducibles**: `01_build_pairs.py` → `audit.tsv` debe cuadrar con el commiteado en `​.science/` (4,647 sobrevivientes; no-identidad 3,802/4,128/3,847/3,802/3,847). *(CPU, elotl FST, ~minutos.)*
4. **Set de entrenamiento**: `02_build_training_set.py` → 20,262 ejemplos (19,426 no-identity + 836 identity) = el número publicado.
5. **Fidelidad del maestro FST**: `05_score.py --check-teacher` (sin modelo) → fila FST de la Tabla 3 reproducida (20.27/10.78/20.97/6.08/6.08 ±0.3).
6. **Smoke de entrenamiento CPU**: `03_train_lora.py --seed 0 --smoke` (fp32, few steps) → adapter + receipt. *(Lento por paso pero acotado.)*
7. **Smoke de generación CPU**: `04_generate.py --limit 3 --direction ots-otq` sobre el adapter smoke → inspección manual de crudo vs parseado en TSV.

   Criterio de salida: 1-5 PASS sin tocar GPU; 6-7 terminan sin error. Los diffs (p. ej. conteo de ejemplos) se anotan en `proyecto/README.md` si difieren del registro.

### Fase 5 — Corrida completa en `izta` vía git (GPU, ~5-6 h de máquina)

1. Push de `feature/final-project` *(con autorización)*; en `izta`: clonar este repo (checkout nuevo, distinto al del estudio), `git checkout feature/final-project && uv sync --frozen --extra cu130`, y dejar `fstvsicl/` en el commit pinned junto al checkout (clone de github o `rsync` del de la laptop; verificar los 4 SHA-256 tras la transferencia).
2. Verificar en `izta`: `nvidia-smi`, pesos `unsloth/Qwen3.5-0.8B` en el hub store `/mnt/…/.cache/huggingface` (`HF_HUB_OFFLINE=1 HF_HOME=…`); si fueron desalojados, re-descarga (con red).
3. Checar si sobreviven `adapters/` y `predictions/` de nov en la carpeta del probe viejo (solo informativo; **la corrida canónica es la nueva con los scripts de `proyecto/`**).
4. `01`, `02` (re-escriben salida propia) → `03` seeds 0,1,2 (~76 min/seed) → `04` (2 modos × 4 sistemas × 5 direcciones = 40 archivos, ~1 h) → `05` → `make_figures.py`; todo bajo `nohup` con `run.log` (comando exacto guardado en el repo).
   - Plan B si el tiempo aprieta: `--seeds 0` (1 seed) y reportar n_seeds=1 con nota.
5. Criterios de aceptación de la corrida:
   - loss final ≈ 0 en cada seed (como el registro);
   - 40/40 archivos de predicción + `GENERATION COMPLETE`;
   - tabla final: los 5 WER de completion por debajo del piso (25.99/12.25/24.55/28.76/27.40) y — expected value — cerca de los del registro (4.46/3.51/5.10/4.67/4.72, sd ≤0.6; una re-corrida con versiones distintas puede mover ±~1 pp sin invalidar);
   - `sha256sum` de los 3 adapters → `adapters.sha256`.
6. Colección: commitear `scores.tsv`, `scores_long.tsv`, `gen_meta.json`, `adapters.sha256`, `run.log`, figuras y el TSV de conteos de `parse_mode` (todos < 5 MB); adapters y `train_set.tsv` se quedan en `izta` (checksums commiteados). Vuelta a la laptop con `git pull`.

### Fase 6 — MEMORIA.md y README (laptop, ~2 h)

1. `MEMORIA.md` (español) con las 5 secciones de la rúbrica + resultados:
   1. Pregunta / objetivo;
   2. Justificación (lengua indígena ~1M hablantes, estándares ortográficos en competencia, costo de etiquetado, por qué PEFT sobre un SLM);
   3. Metodología: diagrama del pipeline, decisión B (etiquetas = salida FST), diseño mixto de 5 direcciones, hiperparámetros LoRA, protocolo de eval (prompts verbatim, temp 0.2, 3 seeds), **sección dedicada al parseo de la salida del modelo** con los modos de fallo y la tabla de conteos;
   4. Corpus: tsunkua.csv (elotl, 4,923 filas otomí), exclusión test+support, fstvsicl 191/10;
   5. Herramientas y métricas: elotl/FST, Qwen3.5-0.8B, peft/trl/transformers (versiones de `gen_meta.json`), jiwer WER/CER, baselines Table 3;
   - + Resultados: tabla LoRA vs FST vs mejor ICL vs piso, figuras, caveats honrados (leak 1/191 y su impacto −0.03 pp, memorización del maestro, outlier seed-1 chat, sampling temp 0.2).
2. `proyecto/README.md`: comandos exactos laptop-CPU (smoke) e izta-GPU (completo), tiempos medidos, cómo regenerar cada artefacto.
3. Exportar a PDF para Classroom (pandoc si está / markdown→PDF; verificar disponibilidad).

### Fase 7 — Cierre (laptop, ~30 min)

1. Revisión final cruzada: cada número de `MEMORIA.md` trazable a un artefacto commiteado.
2. Commit final + tag (`proyecto-final/v1`) *(con autorización)*.
3. Envío a Classroom (PDF + repo/zip) — lo hace el usuario.

---

## 3. Riesgos y mitigaciones

| Riesgo | Mitigación |
|---|---|
| Versiones nuevas del lock ≠ versiones de nov (resultados se mueven un poco) | se re-corre todo y se reporta la corrida nueva como la del proyecto; `gen_meta.json` deja las versiones exactas; la memoria cita que el protocolo (no el stack exacto) es lo fijado |
| Blobs de `unsloth/Qwen3.5-0.8B` desalojados del store de `izta` | re-descarga con red (el STUDY ya anticipaba esto); fallback: descarga parcial en la laptop y `rsync` |
| bf16 en CPU (smoke) no soportado/errático en algunas ops | smoke en fp32; la corrida GPU usa bf16 igual que el registro |
| `izta` caído / sin Tailscale | todo el pipeline menos `03/04` se valida en CPU; `04` con `--limit` en CPU sirve de PoC de parseo si la GPU no alcanzara (lento pero demostrativo) |
| Outlier de parseo estilo seed-1 (prefijo `INALI:` off-spec) en la corrida nueva | ya es medible y reportable: columna `parse_mode`; si aparece, se reporta como caveat (igual que el registro) |

## 4. Preguntas abiertas para el usuario

1. ¿Autorizo el commit baseline de `​.science/` + `ProyectoFinal.pdf` (Fase 0) y el push para `izta` (Fase 5)? R= ya los commitie
2. ¿3 seeds completos en `izta` (~5-6 h) o 1 seed basta para la entrega (~2 h + 1 h)? R= 3 seeds
3. ¿La memoria en Markdown→PDF está bien, o la quieren en LaTeX desde el inicio?. R= Markdown
