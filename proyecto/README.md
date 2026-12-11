# Normalizador ortográfico de otomí

Guía breve para reproducir los experimentos. El estado y las decisiones están
en [`docs/PLAN.md`](docs/PLAN.md).

## Requisitos

- Python 3.12, [`uv`](https://docs.astral.sh/uv/) y Git.
- GPU NVIDIA para entrenamiento y generación. Las validaciones y preparación
  de datos corren en CPU.
- Acceso a Hugging Face solo para descargar el modelo o publicar el adapter.

## Preparar el entorno

Clona la rama del proyecto y los datos de evaluación:

```sh
git clone --branch feature/final-project https://github.com/umoqnier/contempo-computer-linguistics
cd contempo-computer-linguistics
git clone https://github.com/MCL-Lab-mx/fstvsicl
git -C fstvsicl checkout 19913d7fcb256eba3512d3c4240a59f1ee40ff81
```

Sincroniza **un solo** entorno, según el equipo:

```sh
uv sync --frozen --extra cpu     # CPU: validaciones y datos
uv sync --frozen --extra cu130   # izta: RTX 3090, entrenamiento e inferencia
```

El corpus `tsunkua` viene incluido en `elotl`; no se descarga por separado.
Para conservar la variante de PyTorch elegida, ejecuta scripts manualmente con
`uv run --frozen --no-sync`. Los comandos `make` ya aplican esta regla.

## Validar y preparar datos

Desde la raíz del repositorio:

```sh
make check   # fidelidad de prompts/evaluador, parser, exclusión y FST
make data    # pares FST, set de entrenamiento y auditoría de filtraciones
```

`make data` se ejecuta también como parte de la corrida completa.

## Probar y correr el experimento

Opcionalmente, antes de entrenar, ejecuta el smoke en la GPU y limpia sus
artefactos al terminar:

```sh
make smoke
make clean-probe
```

La corrida completa —tres semillas, generación, puntuación y gráficas— se
ejecuta en `izta`:

```sh
make run       # segundo plano; se puede reanudar
make status    # consultar el avance
```

Espera a que `make status` indique que la fase terminó. No ejecutes dos
corridas simultáneas en la misma GPU.

## Resultados y publicación

Los resultados quedan en `proyecto/pipeline/out/`: puntuaciones en
`scores.tsv`, auditoría del parseo en `parse_modes.tsv` y figuras en
`figures/`. Los datos de entrenamiento, predicciones y adapters son artefactos
generados y no se incluyen en Git.

Para identificar el mejor seed (menor WER promedio en completion) y publicar
su adapter:

```sh
make best
uv run --frozen --no-sync hf auth login
cd proyecto/pipeline
uv run --frozen --no-sync python publish_hub.py --seed <S> --dry-run
uv run --frozen --no-sync python publish_hub.py --seed <S>
```

Reemplaza `<S>` por el seed que indique `make best`. El notebook de inferencia
está en [`normalizador_otomi.ipynb`](normalizador_otomi.ipynb); el modelo
publicado, en [Hugging Face](https://huggingface.co/ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b).
