# Índice de datasets

Registro de los datos que consume el pipeline (`proyecto/pipeline/`). Nada de lo
aquí listado se commitea (gitignored); cada entrada documenta cómo regenerarla,
su fecha de obtención y su SHA-256, según exige `.science/SETUP.md`.

## fstvsicl (conjuntos de evaluación y outputs publicados)

- **Fuente**: https://github.com/MCL-Lab-mx/fstvsicl (repo del paper
  "FSTs vs ICL", Findings of EMNLP 2025, DOI 10.18653/v1/2025.findings-emnlp.867).
- **Obtención**: `git clone https://github.com/MCL-Lab-mx/fstvsicl fstvsicl`
  seguido de `git -C fstvsicl checkout 19913d7fcb256eba3512d3c4240a59f1ee40ff81`
  (commit pinned "naming homologation", 2025-12-08; no `main`, que es mutable).
- **Ubicación**: `fstvsicl/` en la raíz del repo (decisión 2026-12-07: va en la
  raíz, no bajo `data/`; gitignored). Clonado el 2026-12-07; commit verificado.
- **Licencia**: ninguna declarada en el repo fuente.
- **Uso en el proyecto**: `normalization/sentence_sets/oto_test_set.tsv` (191
  frases, gold y columnas de input por norma) y `oto_support_set.tsv` (10
  frases) definen la evaluación y la exclusión de entrenamiento;
  `normalization/clean_results/` alimenta `check_evaluator.py` (fidelidad del
  evaluador); los notebooks publicados son la fuente de los templates
  (`verify_prompts.py`).
- **SHA-256 verificados 2026-12-07** (clon limpio en el commit pinned):

  | archivo | SHA-256 |
  |---|---|
  | `normalization/sentence_sets/oto_test_set.tsv` | `dcba0a242128bfd03b71b5836b0223dd6dd2efc49b8dd5f5e9f5d97ca4399444` |
  | `normalization/sentence_sets/oto_support_set.tsv` | `bf853295c6efc0e27013e2005499794b17a12e13333d1691377b116a1789b4ff` |
  | `normalization/ICL_orthography_normalizer.ipynb` | `a15918d4be87cdbfd4494902c51236762cddc9ecd56c9657dc3e49e5deeb9867` |
  | `normalization/Evaluation.ipynb` | `f24f124233f2ce44c868262d1005d9d063d68c7c13fd95ad297ce7924f1720da` |

- **Nota sobre `Evaluation.ipynb`**: `.science/SETUP.md` registraba
  `18eab6f1…` para este archivo. Esa suma corresponde a la copia del checkout
  del curso (`~/develop/ia-experimental-2027-1`), que tenía el notebook
  modificado localmente sin commitear (re-grabado por Colab). Verificado celda
  a celda: las 4 celdas de código de ambas copias son idénticas (cero impacto
  en la lógica de evaluación). El checksum del blob commiteado en el commit
  pinned — el que rige — es `f24f1242…`.

## elotl / tsunkua.csv (corpus de entrenamiento)

- **Fuente**: paquete PyPI `elotl` 0.1.1 (pinned en `uv.lock`), organización
  ElotlMX. El corpus viaja dentro del paquete: no se descarga ni se copia a
  `data/`.
- **Interfaz de extracción (la usa el pipeline)**: la API oficial
  `from elotl.corpus import load; rows = load("tsunkua")` — verificada
  2026-12-07: devuelve exactamente las mismas filas que leer el CSV
  empaquetado (comparación lista-a-lista: idénticas). Columnas por fila:
  `[español, otomí, variante, documento, …]` (el texto de entrenamiento es
  `row[1]`; la variante en `row[2]` es la que filtra `startswith("Otom")`).
  Existe también `elotl.corpus.list_of_corpus()` (axolotl, tsunkua, kolo).
- **Ubicación física del dato** (informativa; la accede la API vía
  `importlib.resources`): `.venv/lib/python3.12/site-packages/elotl/corpora/tsunkua.csv`.
  El script promovido del estudio lo leía por ruta directa
  (`Path(elotl.__file__).parent/"corpora"/"tsunkua.csv"`); el pipeline nuevo usa
  `load("tsunkua")`.
- **SHA-256** (paquete 0.1.1, verificado 2026-12-07):
  `8791607d9e873077b37658b2a244d1dbd437254536f15addee136d69138d7143`
- **Contenido verificado 2026-12-07** (vía `elotl.corpus.load("tsunkua")`): 4,963
  filas totales; **4,923 con etiqueta de lengua `Otom*`** (el filtro del
  pipeline: `len(row) > 3 and row[2].startswith("Otom")`),
  coincidiendo con el registro del estudio (probe 01: 4,923 filas otomí; 4,647
  sobreviven tras exclusión test+support y deduplicación interna).
- **Rol**: materia prima de los pares sintéticos por FST (`01_build_pairs.py`).
  Las etiquetas de lengua/fuente se usan solo como pistas para auditorías
  (acuerdo FST-vs-nativo), nunca como targets de entrenamiento (decisión B).
- **Definición del dataset de entrenamiento** (inseparable): las filas cuyo
  texto (NFC+casefold+espacios colapsados) coincide con cualquier celda de los
  sets test/support de fstvsicl se descartan — la exclusión es parte del
  dataset. Ver `proyecto/pipeline/out/pairs/audit.tsv` al regenerar.

## Artefactos derivados (referencia, no son datos de entrada)

Generados por el pipeline bajo `proyecto/pipeline/out/` (gitignored,
regenerables con los comandos de `proyecto/README.md`): `pairs/pairs.tsv`
(~4.2 MB), `train_set.tsv`, `adapters/`, `predictions/`, `scores*.tsv`.
Los checksums de los adapters publicados van en `adapters.sha256` (commiteado).
