# Plan del proyecto: normalización ortográfica del otomí

**Actualizado:** 2026-12-10  
**Estado:** experimentos y materiales de entrega preparados.

## Objetivo

Evaluar si un adaptador LoRA de Qwen3.5-0.8B, entrenado con pares de
normalización otomí generados por FST, mejora los resultados publicados en
cinco direcciones entre OTS, OTQ e INALI.

## Estado actual

- **Datos y evaluación:** 4,645 textos de `tsunkua` producen 20,251 ejemplos.
  Los conjuntos fijados de `fstvsicl` contienen 191 frases de prueba y 10 de
  apoyo; la auditoría final de filtraciones reporta cero coincidencias.
- **Corrida:** tres semillas, modos completion/chat y baseline sin entrenar.
  `proyecto/pipeline/out/` contiene puntuaciones, auditorías y figuras. La
  semilla 2 tiene el menor WER promedio en completion (4.28%).
- **Modelo:** publicado en
  [Hugging Face](https://huggingface.co/ElotlMX/otomi-normalizer-lora-qwen3.5-0.8b).
- **Entrega:** están preparados el notebook Colab, la guía end-to-end,
  `MEMORIA.md`, `MEMORIA.pdf` y `bibliografia.bib`.

## Reproducir la corrida

Usa Python 3.12 y sincroniza una sola variante del entorno:

```sh
# Elige una sola variante según el equipo:
uv sync --frozen --extra cpu     # validaciones y preparación de datos
uv sync --frozen --extra cu130   # izta, RTX 3090
```

En cada equipo, clona `fstvsicl` en la raíz y fija la revisión de evaluación:

```sh
git clone https://github.com/MCL-Lab-mx/fstvsicl
git -C fstvsicl checkout 19913d7fcb256eba3512d3c4240a59f1ee40ff81
```

Desde la raíz del repositorio:

```sh
make check
make data
```

En la GPU, el smoke es opcional; limpia sus artefactos antes de entrenar:

```sh
make smoke
make clean-probe
```

La corrida completa —datos, tres semillas, generación, evaluación y gráficas—
se inicia y monitorea así:

```sh
make run
make status
```

`make run` continúa desde los artefactos válidos existentes. Ejecuta una sola
corrida a la vez en la GPU. Para seleccionar la semilla a publicar, usa
`make best`; los resultados y figuras quedan bajo
`proyecto/pipeline/out/`. Consulta la [guía end-to-end](../README.md) para
publicar o inspeccionar cada artefacto.

Al ejecutar scripts manualmente, conserva el entorno elegido con
`uv run --frozen --no-sync`; los objetivos `make` ya aplican esta regla.

## Pendiente antes de entregar

1. Ejecutar el notebook desde un runtime limpio de Colab para verificar la
   clonación de los repositorios y la instalación de dependencias.
2. Entregar `MEMORIA.pdf` y `proyecto/normalizador_otomi.ipynb` en Classroom.

## Referencias del proyecto

- [Memoria](../../MEMORIA.md) · [PDF](../../MEMORIA.pdf) · [bibliografía](../../bibliografia.bib)
- [Notebook](../normalizador_otomi.ipynb)
